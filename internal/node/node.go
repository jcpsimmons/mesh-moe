// Package node wires the backbone, cache, scheduler and transport into the
// inference runtime behind `meshmog maxx`.
package node

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math/rand/v2"
	"os"
	"sync"
	"sync/atomic"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/cache"
	"github.com/jcpsimmons/meshmog/internal/codec"
	"github.com/jcpsimmons/meshmog/internal/engine"
	"github.com/jcpsimmons/meshmog/internal/model"
	"github.com/jcpsimmons/meshmog/internal/scheduler"
	"github.com/jcpsimmons/meshmog/internal/transport"
	"github.com/jcpsimmons/meshmog/internal/verify"
)

// Options configure a Node.
type Options struct {
	Dir             string
	Mode            string // weight_stream | remote_exec | hybrid
	HotBytes        uint64
	WarmBytes       uint64
	PrefetchDepth   int
	PrefetchWorkers int
	Codec           mogv1.CompressionCodec
	AuditRate       float64 // fraction of remote-exec responses re-checked locally
	Hedge           bool
	RemoteRTTms     float64 // hybrid: peers at or under this RTT get remote exec
	Log             *slog.Logger
}

// Node is a running inference runtime.
type Node struct {
	Opt   Options
	M     *model.Manifest
	B     *engine.Backbone
	Cache *cache.TwoTier
	Pool  *transport.Pool
	Reg   *transport.Registry
	Sel   *scheduler.Selector
	Pred  *scheduler.Predictor
	Pref  *scheduler.Prefetcher
	Local map[model.Key]bool
	Log   *slog.Logger

	bytesFetched, remoteCalls atomic.Uint64
	audits                    sync.WaitGroup

	hintMu       sync.Mutex
	hintInFlight map[string]bool
	hintRecent   map[model.Key]time.Time
}

// Open loads the backbone and manifest from dir.
func Open(opt Options, pool *transport.Pool, reg *transport.Registry, sel *scheduler.Selector) (*Node, error) {
	m, err := model.LoadManifest(opt.Dir)
	if err != nil {
		return nil, fmt.Errorf("load manifest (run `meshmog redpill` first): %w", err)
	}
	b, err := engine.LoadBackbone(opt.Dir, m)
	if err != nil {
		return nil, err
	}
	if opt.Log == nil {
		opt.Log = slog.Default()
	}
	if opt.PrefetchWorkers <= 0 {
		opt.PrefetchWorkers = 4
	}
	n := &Node{
		Opt: opt, M: m, B: b, Pool: pool, Reg: reg, Sel: sel, Log: opt.Log,
		Cache:        cache.New(opt.HotBytes, opt.WarmBytes),
		Pred:         scheduler.NewPredictor(b),
		Local:        map[model.Key]bool{},
		hintInFlight: map[string]bool{},
		hintRecent:   map[model.Key]time.Time{},
	}
	for _, k := range model.LocalExperts(opt.Dir, m) {
		n.Local[k] = true
	}
	n.Pref = scheduler.NewPrefetcher(opt.PrefetchWorkers, 256, func(ctx context.Context, k model.Key) error {
		_, err := n.Cache.GetOrLoad(ctx, k, true, n.loader(k, 1))
		return err
	})
	return n, nil
}

func (n *Node) Close() {
	n.Pref.Close()
	n.audits.Wait()
}

// loader returns a cache-fill function: local disk first, then the swarm.
func (n *Node) loader(k model.Key, priority uint32) func(context.Context) (*engine.ExpertWeights, error) {
	return func(ctx context.Context) (*engine.ExpertWeights, error) {
		if n.Local[k] {
			b, err := model.ReadExpert(n.Opt.Dir, n.M, k)
			if err == nil {
				return engine.DecodeExpert(b, n.M.Hidden, n.M.FFN)
			}
			n.Log.Warn("local shard unreadable, falling back to swarm", "expert", k, "err", err)
		}
		b, err := n.fetchHedged(ctx, k, priority)
		if err != nil {
			return nil, err
		}
		return engine.DecodeExpert(b, n.M.Hidden, n.M.FFN)
	}
}

// fetchHedged streams an expert from the best provider, racing the
// runner-up if the primary is slower than expected. Integrity failures
// blacklist the peer and move on to the next provider.
func (n *Node) fetchHedged(ctx context.Context, k model.Key, priority uint32) ([]byte, error) {
	size := n.M.ExpertBytes()
	tried := map[string]bool{}
	var lastErr error
	for attempt := 0; attempt < 4; attempt++ {
		var cands []string
		for _, a := range n.Reg.Providers(k, size) {
			if !tried[a] {
				cands = append(cands, a)
			}
		}
		if len(cands) == 0 {
			break
		}
		race := cands[:1]
		if n.Opt.Hedge && len(cands) > 1 {
			race = cands[:2]
		}
		for _, a := range race {
			tried[a] = true
		}
		b, err := n.race(ctx, k, priority, race, size)
		if err == nil {
			return b, nil
		}
		lastErr = err
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("no peer advertises %s", k)
	}
	return nil, fmt.Errorf("fetch %s: %w", k, lastErr)
}

func (n *Node) race(ctx context.Context, k model.Key, priority uint32, addrs []string, size int) ([]byte, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	type res struct {
		b    []byte
		err  error
		addr string
	}
	out := make(chan res, len(addrs))
	launch := func(a string) {
		go func() {
			t0 := time.Now()
			b, err := n.Pool.FetchExpert(ctx, a, n.M, k, priority)
			if err == nil {
				n.Sel.ObserveTransfer(a, len(b), time.Since(t0))
				n.bytesFetched.Add(uint64(len(b)))
			} else if errors.Is(err, transport.ErrIntegrity) {
				n.Log.Warn("peer failed weight verification; blacklisted", "peer", a, "expert", k, "err", err)
				n.Sel.Blacklist(a)
			} else if ctx.Err() == nil {
				n.Sel.ObserveFailure(a)
			}
			out <- res{b, err, a}
		}()
	}
	launch(addrs[0])
	pending := 1
	var hedge <-chan time.Time
	if len(addrs) > 1 {
		hedge = time.After(n.Sel.HedgeDelay(addrs[0], size))
	}
	var lastErr error
	for pending > 0 {
		select {
		case <-hedge:
			hedge = nil
			launch(addrs[1])
			pending++
		case r := <-out:
			pending--
			if r.err == nil {
				return r.b, nil
			}
			lastErr = r.err
			if hedge != nil { // primary failed before the hedge fired: launch now
				hedge = nil
				launch(addrs[1])
				pending++
			}
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	return nil, lastErr
}

// SessionStats are per-generation counters.
type SessionStats struct {
	Hits, Misses, RemoteCalls, BytesFetched atomic.Uint64
	PrefetchIssued, PrefetchUseful          atomic.Uint64
}

// streamProvider implements weight-streaming: experts are pulled into the
// local cache and computed locally.
type streamProvider struct {
	n  *Node
	st *SessionStats
}

func (p *streamProvider) weights(ctx context.Context, layer int, ids []uint32) ([]*engine.ExpertWeights, error) {
	ws := make([]*engine.ExpertWeights, len(ids))
	errs := make([]error, len(ids))
	var wg sync.WaitGroup
	for i, e := range ids {
		k := model.Key{Layer: uint32(layer), Expert: e}
		if p.n.Pref.Consumed(k) {
			p.st.PrefetchUseful.Add(1)
		}
		if p.n.Cache.Contains(k) {
			p.st.Hits.Add(1)
		} else {
			p.st.Misses.Add(1)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			ws[i], errs[i] = p.n.Cache.GetOrLoad(ctx, k, false, p.n.loader(k, 0))
		}()
	}
	wg.Wait()
	return ws, errors.Join(errs...)
}

func (p *streamProvider) Mix(ctx context.Context, layer int, ids []uint32, wts []float32, x []float32) ([]float32, error) {
	ws, err := p.weights(ctx, layer, ids)
	if err != nil {
		return nil, err
	}
	return engine.MixExperts(x, ws, wts), nil
}

// remoteProvider ships hidden states to peers hosting the selected experts.
// Experts available locally (disk or cache) are computed here. Experts with
// no reachable host fall back to weight streaming.
type remoteProvider struct {
	n       *Node
	st      *SessionStats
	session string
	step    atomic.Uint64
	stream  *streamProvider
	maxRTT  float64 // 0 = any peer
}

type group struct {
	addr string
	idx  []int // positions in ids
}

func (p *remoteProvider) plan(layer int, ids []uint32) (local []int, groups []group) {
	n := p.n
	remaining := map[int]bool{}
	for i, e := range ids {
		k := model.Key{Layer: uint32(layer), Expert: e}
		if n.Local[k] || n.Cache.Contains(k) {
			local = append(local, i)
			continue
		}
		remaining[i] = true
	}
	rtt := map[string]float64{}
	for _, s := range n.Sel.Snapshot() {
		rtt[s.Addr] = s.RTTms
	}
	// Greedy set cover: repeatedly pick the best-ranked peer covering the
	// most remaining experts (fewer round-trips per layer).
	for len(remaining) > 0 {
		cover := map[string][]int{}
		var order []string
		for i := range remaining {
			k := model.Key{Layer: uint32(layer), Expert: ids[i]}
			for _, a := range n.Reg.Providers(k, 0) {
				if p.maxRTT > 0 && rtt[a] > p.maxRTT {
					continue
				}
				if _, seen := cover[a]; !seen {
					order = append(order, a)
				}
				cover[a] = append(cover[a], i)
			}
		}
		best := ""
		for _, a := range order {
			if best == "" || len(cover[a]) > len(cover[best]) {
				best = a
			}
		}
		if best == "" {
			for i := range remaining {
				local = append(local, i) // stream it
			}
			break
		}
		g := group{addr: best}
		for _, i := range cover[best] {
			if remaining[i] {
				g.idx = append(g.idx, i)
				delete(remaining, i)
			}
		}
		sortInts(g.idx)
		groups = append(groups, g)
	}
	sortInts(local)
	return
}

func sortInts(a []int) {
	for i := 1; i < len(a); i++ {
		for j := i; j > 0 && a[j] < a[j-1]; j-- {
			a[j], a[j-1] = a[j-1], a[j]
		}
	}
}

func (p *remoteProvider) Mix(ctx context.Context, layer int, ids []uint32, wts []float32, x []float32) ([]float32, error) {
	local, groups := p.plan(layer, ids)
	partials := make([][]float32, len(groups)+1)
	errs := make([]error, len(groups)+1)
	var wg sync.WaitGroup

	if len(local) > 0 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sub := make([]uint32, len(local))
			sw := make([]float32, len(local))
			for j, i := range local {
				sub[j], sw[j] = ids[i], wts[i]
			}
			partials[0], errs[0] = p.stream.Mix(ctx, layer, sub, sw, x)
		}()
	}
	for gi, g := range groups {
		wg.Add(1)
		go func() {
			defer wg.Done()
			partials[gi+1], errs[gi+1] = p.exec(ctx, layer, ids, wts, x, g)
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	// Single contributor: pass through unchanged (bit-exact with local mode).
	var only []float32
	count := 0
	for _, pt := range partials {
		if pt != nil {
			only = pt
			count++
		}
	}
	if count == 1 {
		return only, nil
	}
	out := make([]float32, len(x))
	for _, pt := range partials {
		for j, v := range pt {
			out[j] += v
		}
	}
	codec.RoundF16(out)
	return out, nil
}

func (p *remoteProvider) exec(ctx context.Context, layer int, ids []uint32, wts []float32, x []float32, g group) ([]float32, error) {
	n := p.n
	req := &mogv1.ExpertExecRequest{
		SessionId: p.session, StepId: p.step.Add(1),
		HiddenState:            codec.EncodeTensor(x, []uint32{uint32(len(x))}, n.Opt.Codec),
		RequestActivationProof: true,
	}
	sub := make([]uint32, len(g.idx))
	sw := make([]float32, len(g.idx))
	for j, i := range g.idx {
		sub[j], sw[j] = ids[i], wts[i]
		req.Targets = append(req.Targets, &mogv1.ExpertCoordinate{LayerId: uint32(layer), ExpertId: ids[i], QuantFormat: n.M.QuantFormat})
		req.RouterWeights = append(req.RouterWeights, wts[i])
	}
	p.st.RemoteCalls.Add(1)
	n.remoteCalls.Add(1)
	t0 := time.Now()
	resp, err := n.Pool.Exec(ctx, g.addr, req)
	_ = t0
	if err != nil {
		n.Sel.ObserveFailure(g.addr)
		n.Log.Debug("remote exec failed; streaming weights instead", "peer", g.addr, "err", err)
		return p.stream.Mix(ctx, layer, sub, sw, x)
	}
	out, err := codec.DecodeTensor(resp.GetAggregatedOutput())
	if err != nil || len(out) != len(x) {
		n.Sel.Audit(g.addr, false)
		return p.stream.Mix(ctx, layer, sub, sw, x)
	}
	if n.Opt.AuditRate > 0 && rand.Float64() < n.Opt.AuditRate {
		n.audit(g.addr, layer, sub, sw, req.GetHiddenState(), out, resp.GetToplocLshProof())
	}
	return out, nil
}

// audit re-runs a remote expert computation locally (asynchronously) against
// the exact wire-encoded input seen by the peer; a mismatch slashes trust.
func (n *Node) audit(addr string, layer int, ids []uint32, wts []float32, hiddenPayload *mogv1.TensorPayload, got []float32, claimed []byte) {
	n.audits.Add(1)
	go func() {
		defer n.audits.Done()
		xIn, err := codec.DecodeTensor(hiddenPayload)
		if err != nil {
			n.Log.Debug("audit decode failed", "err", err)
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
		defer cancel()
		ws := make([]*engine.ExpertWeights, len(ids))
		for i, e := range ids {
			k := model.Key{Layer: uint32(layer), Expert: e}
			w, err := n.Cache.GetOrLoad(ctx, k, false, n.loader(k, 1))
			if err != nil {
				n.Log.Debug("audit skipped", "err", err)
				return
			}
			ws[i] = w
		}
		wantVec := engine.MixExperts(xIn, ws, wts)
		wantProof := verify.Proof(wantVec)
		var ok bool
		if hiddenPayload.GetCodec() == mogv1.CompressionCodec_COMPRESSION_CODEC_FP8_QUANT {
			ok = verify.Match(wantProof, verify.Proof(got)) &&
				verify.Match(wantProof, claimed) &&
				verify.NormClose(wantVec, got, 0.25)
		} else {
			ok = bytes.Equal(codec.F32sToF16Bytes(wantVec), codec.F32sToF16Bytes(got)) &&
				verify.Match(wantProof, claimed)
		}
		n.Sel.Audit(addr, ok)
		if !ok {
			n.Log.Warn("remote exec audit FAILED", "peer", addr, "layer", layer)
		}
	}()
}

// WaitAudits blocks until in-flight audits finish (tests, bench).
func (n *Node) WaitAudits() { n.audits.Wait() }

// GenerateEvent mirrors the control proto without the dependency.
type Token struct {
	ID      int
	Text    string
	Latency time.Duration
}

// Result summarises one generation.
type Result struct {
	PromptTokens, Generated int
	Total                   time.Duration
	Hits, Misses            uint64
	RemoteCalls, Bytes      uint64
	PrefetchIssued          uint64
	PrefetchUseful          uint64
	Logits                  [][]float32 // only when KeepLogits
}

// GenOptions control one generation.
type GenOptions struct {
	Prompt        string
	Mode          string // stream | remote | local | hybrid ("" = node default)
	MaxTokens     int
	PrefetchDepth int // <0 = node default
	Session       string
	KeepLogits    bool
}

func (n *Node) provider(mode, session string, st *SessionStats) (engine.ExpertProvider, error) {
	sp := &streamProvider{n: n, st: st}
	switch mode {
	case "", "default":
		return n.provider(n.Opt.Mode, session, st)
	case "stream", "weight_stream", "local":
		return sp, nil
	case "remote", "remote_exec":
		return &remoteProvider{n: n, st: st, session: session, stream: sp}, nil
	case "hybrid":
		rtt := n.Opt.RemoteRTTms
		if rtt <= 0 {
			rtt = 10
		}
		return &remoteProvider{n: n, st: st, session: session, stream: sp, maxRTT: rtt}, nil
	}
	return nil, fmt.Errorf("unknown mode %q (stream|remote|hybrid)", mode)
}

// Generate runs greedy decoding, calling emit for each generated token.
func (n *Node) Generate(ctx context.Context, g GenOptions, emit func(Token) error) (*Result, error) {
	if g.Session == "" {
		g.Session = fmt.Sprintf("s%x", rand.Uint64())
	}
	if g.MaxTokens <= 0 {
		g.MaxTokens = 32
	}
	depth := g.PrefetchDepth
	if depth < 0 {
		depth = n.Opt.PrefetchDepth
	}
	mode := g.Mode
	if mode == "" {
		mode = n.Opt.Mode
	}
	st := &SessionStats{}
	prov, err := n.provider(mode, g.Session, st)
	if err != nil {
		return nil, err
	}
	remote := mode == "remote" || mode == "remote_exec" || mode == "hybrid"
	bytes0 := n.bytesFetched.Load()

	sess := engine.NewSession(n.B)
	var prev []uint32
	if depth > 0 {
		width := n.M.TopK + (n.M.TopK+1)/2
		sess.OnPreFFN = func(l int, hn []float32, sel []uint32) {
			if l == 0 {
				prev = nil
			}
			n.Pred.Observe(l, prev, sel)
			prev = append(prev[:0:0], sel...)
			for d := 1; d <= depth; d++ {
				pred := n.Pred.Predict(l, hn, sel, l+d, width)
				var hint map[string][]model.Key
				for _, e := range pred {
					k := model.Key{Layer: uint32(l + d), Expert: e}
					if n.Local[k] || n.Cache.Contains(k) {
						continue
					}
					if remote {
						// warm the peer's RAM instead of pulling weights here
						if ps := n.Reg.Providers(k, 0); len(ps) > 0 {
							if hint == nil {
								hint = map[string][]model.Key{}
							}
							hint[ps[0]] = append(hint[ps[0]], k)
						}
						continue
					}
					if n.Pref.Enqueue(k) {
						st.PrefetchIssued.Add(1)
					}
				}
				for a, ks := range hint {
					n.sendHint(a, g.Session, uint32(l), ks)
				}
			}
		}
	}

	res := &Result{}
	t0 := time.Now()
	toks := engine.Encode(g.Prompt)
	res.PromptTokens = len(toks)
	var logits []float32
	for _, t := range toks {
		if logits, err = sess.Step(ctx, t, prov); err != nil {
			return nil, err
		}
	}
	for i := 0; i < g.MaxTokens; i++ {
		if g.KeepLogits {
			res.Logits = append(res.Logits, append([]float32(nil), logits...))
		}
		ts := time.Now()
		next := engine.Argmax(logits)
		if next == engine.TokEOS {
			break
		}
		res.Generated++
		if emit != nil {
			if err := emit(Token{ID: next, Text: engine.DecodeToken(next), Latency: time.Since(ts)}); err != nil {
				return nil, err
			}
		}
		if i < g.MaxTokens-1 {
			if logits, err = sess.Step(ctx, next, prov); err != nil {
				return nil, err
			}
		}
	}
	res.Total = time.Since(t0)
	res.Hits, res.Misses = st.Hits.Load(), st.Misses.Load()
	res.RemoteCalls = st.RemoteCalls.Load()
	res.Bytes = n.bytesFetched.Load() - bytes0
	// Per-session: prefetches this session issued, and demand accesses this
	// session served from a prefetch (possibly one another session issued).
	res.PrefetchIssued = st.PrefetchIssued.Load()
	res.PrefetchUseful = st.PrefetchUseful.Load()
	return res, nil
}

// ExistsDir reports whether a data dir has been initialised.
func ExistsDir(dir string) bool {
	_, err := os.Stat(model.ManifestPath(dir))
	return err == nil
}

func (n *Node) sendHint(addr, session string, layer uint32, keys []model.Key) {
	now := time.Now()
	n.hintMu.Lock()
	if n.hintInFlight[addr] {
		n.hintMu.Unlock()
		return
	}
	var filtered []model.Key
	for _, k := range keys {
		if prev, ok := n.hintRecent[k]; !ok || now.Sub(prev) > 2*time.Second {
			filtered = append(filtered, k)
			n.hintRecent[k] = now
		}
	}
	if len(filtered) == 0 {
		n.hintMu.Unlock()
		return
	}
	if len(n.hintRecent) > 4096 {
		for k, t := range n.hintRecent {
			if now.Sub(t) > 5*time.Second {
				delete(n.hintRecent, k)
			}
		}
	}
	n.hintInFlight[addr] = true
	n.hintMu.Unlock()

	go func() {
		defer func() {
			n.hintMu.Lock()
			delete(n.hintInFlight, addr)
			n.hintMu.Unlock()
		}()
		hctx, cancel := context.WithTimeout(context.Background(), 1500*time.Millisecond)
		defer cancel()
		n.Pool.Hint(hctx, addr, session, layer, filtered)
	}()
}
