package hub

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/catalog"
	"github.com/jcpsimmons/meshmog/internal/clan"
	"github.com/jcpsimmons/meshmog/internal/gguf"
	"github.com/jcpsimmons/meshmog/internal/gpu"
	"github.com/jcpsimmons/meshmog/internal/hw"
	"github.com/jcpsimmons/meshmog/internal/library"
	"github.com/jcpsimmons/meshmog/internal/transport"
)

// RaidRequest starts a raid: one model, led by this machine, with weights
// placed on this machine first and on clanmates as needed.
type RaidRequest struct {
	Fingerprint string   `json:"fingerprint"`
	CatalogID   string   `json:"catalog_id"`
	Members     []string `json:"members"`   // restrict to these peer ids (empty = any clanmate)
	Placement   string   `json:"placement"` // layers (default) | experts
	Ctx         int      `json:"ctx"`
	Slots       int      `json:"slots"` // parallel requests; more than 1 needs Pro
	Solo        bool     `json:"solo"`  // never use clanmates
}

// MaxFreeSlots is how many requests a raid serves at once without Pro.
const (
	MaxFreeSlots = 1
	MaxProSlots  = 4
)

type raid struct {
	h     *Hub
	req   RaidRequest
	model library.Model
	f     *gguf.File

	mu       sync.Mutex
	state    string
	detail   string
	plan     *gpu.Plan
	out      map[string]*transport.TunnelCounters // by peer id
	llama    *gpu.Proc
	url      string
	tps, pps float64
	tokTotal uint64
	tune     []TuneResult
	started  time.Time
	inflight atomic.Int32

	cancel context.CancelFunc
	done   chan struct{}
}

// TuneResult is one auto-tune measurement.
type TuneResult struct {
	Placement string  `json:"placement"`
	TPS       float64 `json:"tps"`
	Error     string  `json:"error,omitempty"`
	Picked    bool    `json:"picked"`
}

var errWaiting = errors.New("waiting for clan memory")

// StartRaid replaces any running raid with a new one.
func (h *Hub) StartRaid(req RaidRequest) error {
	h.mu.Lock()
	eng, ctxDefault := h.engine, h.settings.CtxSize
	h.mu.Unlock()
	if eng == "" {
		return fmt.Errorf("the llama.cpp engine is not installed in %s: run `meshmog engine install`", h.cfg.LlamaBin)
	}
	var lm library.Model
	var ok bool
	switch {
	case req.Fingerprint != "":
		lm, ok = h.Lib.ByFingerprint(req.Fingerprint)
	case req.CatalogID != "":
		_, q, found := h.Cat.Find(req.CatalogID)
		if !found {
			return fmt.Errorf("unknown catalog id %q", req.CatalogID)
		}
		lm, ok = h.Lib.ByCatalogID(req.CatalogID, q.File)
	}
	if !ok {
		return errors.New("that model is not on this machine yet; download it first")
	}
	f, err := h.openModel(lm.Fingerprint)
	if err != nil {
		return err
	}
	if req.Placement == "" || req.Placement == "auto" {
		req.Placement = "layers"
	}
	if req.Placement != "layers" && req.Placement != "experts" {
		return fmt.Errorf("placement %q: want layers or experts", req.Placement)
	}
	if req.Placement == "experts" && !lm.MoE {
		return errors.New("expert placement needs a Mixture-of-Experts model; this one is dense")
	}
	if req.Ctx <= 0 {
		req.Ctx = ctxDefault
	}
	maxSlots := MaxFreeSlots
	if h.Pro() != nil {
		maxSlots = MaxProSlots
	}
	if req.Slots <= 0 {
		req.Slots = 1
	}
	if req.Slots > maxSlots {
		if maxSlots == MaxFreeSlots {
			return fmt.Errorf("parallel slots need a Pro license (free raids serve one request at a time)")
		}
		req.Slots = maxSlots
	}
	h.StopRaid()
	ctx, cancel := context.WithCancel(h.ctx)
	r := &raid{h: h, req: req, model: lm, f: f, state: "planning", out: map[string]*transport.TunnelCounters{},
		started: time.Now(), cancel: cancel, done: make(chan struct{})}
	h.mu.Lock()
	h.raid = r
	h.mu.Unlock()
	go r.supervise(ctx)
	return nil
}

// StopRaid ends the running raid, if any.
func (h *Hub) StopRaid() {
	h.mu.Lock()
	r := h.raid
	h.raid = nil
	h.mu.Unlock()
	if r != nil {
		r.stop()
	}
}

func (h *Hub) currentRaid() *raid {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.raid
}

func (r *raid) stop() {
	r.cancel()
	<-r.done
}

func (r *raid) set(state, detail string) {
	r.mu.Lock()
	changed := r.state != state
	r.state, r.detail = state, detail
	r.mu.Unlock()
	if changed {
		r.h.log.Info("raid", "state", state, "detail", detail, "model", r.model.Name)
	}
}

func (r *raid) ready() (string, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.url, r.state == "ready"
}

func (r *raid) info() *mogv1.RaidInfo {
	r.mu.Lock()
	defer r.mu.Unlock()
	i := &mogv1.RaidInfo{ModelFingerprint: r.model.Fingerprint, ModelName: r.model.Name, State: r.state, Detail: r.detail,
		TokensPerSec: r.tps, PromptPerSec: r.pps, Placement: r.req.Placement, StartedUnix: r.started.Unix(),
		TokensTotal: r.tokTotal, Slots: uint32(r.req.Slots), Queue: uint32(max(0, r.inflight.Load())),
		Members: []string{r.h.ID.ID}}
	if r.state == "ready" && r.inflight.Load() > 0 {
		i.State = "generating"
	}
	if r.plan != nil {
		for _, rm := range r.plan.Remotes {
			i.Members = append(i.Members, rm.PeerID)
		}
	}
	return i
}

// supervise runs the raid and rebuilds it whenever llama-server dies, which
// is what happens when a clanmate's machine drops: the next plan simply
// leaves that machine out.
func (r *raid) supervise(ctx context.Context) {
	defer close(r.done)
	for attempt := 0; ctx.Err() == nil; attempt++ {
		started := time.Now()
		runCtx, cancel := context.WithCancel(ctx)
		err := r.orchestrate(runCtx)
		r.mu.Lock()
		p := r.llama
		r.mu.Unlock()
		dropped := ""
		if err == nil && p != nil {
			dropped = r.watch(ctx, p)
		}
		cancel() // closes this run's tunnels
		p.Stop()
		if ctx.Err() != nil {
			break
		}
		wait := time.Duration(min(attempt+1, 6)) * 2 * time.Second
		switch {
		case errors.Is(err, errWaiting):
			wait, attempt = 4*time.Second, 0
		case err != nil:
			r.set("error", err.Error())
		default:
			if time.Since(started) > 30*time.Second {
				attempt = 0
			}
			why := "the engine stopped (" + gpu.LastLine(p.Tail(40)) + ")"
			if dropped != "" {
				why, wait = dropped+" dropped out", time.Second
			}
			r.set("restarting", why+"; re-planning around whoever is still online")
		}
		r.mu.Lock()
		r.llama, r.url, r.plan = nil, "", nil
		r.out = map[string]*transport.TunnelCounters{}
		r.mu.Unlock()
		select {
		case <-ctx.Done():
		case <-time.After(wait):
		}
	}
	r.mu.Lock()
	p := r.llama
	r.mu.Unlock()
	p.Stop()
	r.set("stopped", "")
}

// watch blocks until the engine exits or a lender's tunnel goes quiet. The
// engine holds one connection per lender for as long as it runs, so a lender
// with none has dropped; it returns that lender's name so the raid rebuilds
// right away instead of failing the next request.
func (r *raid) watch(ctx context.Context, p interface{ Done() <-chan struct{} }) string {
	t := time.NewTicker(2 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-p.Done():
			return ""
		case <-ctx.Done():
			return ""
		case <-t.C:
		}
		r.mu.Lock()
		plan, out := r.plan, r.out
		var gone string
		if plan != nil {
			for _, rm := range plan.Remotes {
				if c := out[rm.PeerID]; c != nil && c.Conns.Load() == 0 {
					gone = rm.Name
					r.h.roster.Offline(rm.PeerID)
				}
			}
		}
		r.mu.Unlock()
		if gone != "" {
			return gone
		}
	}
}

// lenders lists clanmates able to hold part of this model right now,
// fastest link first.
func (r *raid) lenders() []*gpu.Remote {
	h := r.h
	if r.req.Solo {
		return nil
	}
	h.mu.Lock()
	eng := h.engine
	h.mu.Unlock()
	want := map[string]bool{}
	for _, m := range r.req.Members {
		want[m] = true
	}
	type cand struct {
		rm  *gpu.Remote
		rtt time.Duration
	}
	var cs []cand
	for _, e := range h.roster.Entries() {
		m := e.Member
		if !e.Verified || !e.Online() || !m.GetSharing() || !m.GetRpcReady() || m.GetHw().GetBudgetBytes() == 0 {
			continue
		}
		if len(want) > 0 && !want[m.GetPeerId()] {
			continue
		}
		if b := m.GetBusyWith(); b != "" && b != h.ID.ID {
			continue
		}
		if me := m.GetHw().GetEngine(); me != "" && eng != "" && me != eng && me != "unknown" && eng != "unknown" {
			continue
		}
		has := false
		for _, ref := range m.GetModels() {
			has = has || (ref.GetFingerprint() == r.model.Fingerprint && ref.GetState() == "ready")
		}
		if !has {
			continue
		}
		specs := clan.DialSpecs(e)
		if len(specs) == 0 {
			continue
		}
		name, _, _ := hw.Primary(m.GetHw())
		cs = append(cs, cand{&gpu.Remote{Addr: specs[0], Name: m.GetHandle(), PeerID: m.GetPeerId(), GPU: name,
			Budget: m.GetHw().GetBudgetBytes()}, e.RTT})
	}
	sort.SliceStable(cs, func(i, j int) bool { return cs[i].rtt < cs[j].rtt })
	out := make([]*gpu.Remote, len(cs))
	for i, c := range cs {
		out[i] = c.rm
	}
	return out
}

func (r *raid) orchestrate(ctx context.Context) error {
	h := r.h
	if r.currentState() != "waiting" {
		r.set("planning", "matching the model to the clan's memory")
	}
	local := h.profile().GetBudgetBytes()
	plan, err := gpu.NewBudgetPlan(r.f, r.req.Placement, local, r.lenders(), catalog.ContextBytes(r.req.Ctx*r.req.Slots))
	var nofit *gpu.ErrNoFit
	if errors.As(err, &nofit) {
		r.set("waiting", fmt.Sprintf("%s. Waiting for a clanmate with this model to come online and lend memory.", nofit.Error()))
		return errWaiting
	}
	if err != nil {
		return err
	}
	for _, rm := range plan.Remotes {
		lis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			return err
		}
		rm.Endpoint = lis.Addr().String()
		ctr := &transport.TunnelCounters{}
		r.mu.Lock()
		r.out[rm.PeerID] = ctr
		r.mu.Unlock()
		name := rm.Name
		go h.Pool.ServeTunnelLog(ctx, lis, rm.Addr, ctr, func(err error) {
			h.log.Warn("tunnel error", "peer", name, "err", err)
		})
	}
	r.mu.Lock()
	r.plan = plan
	r.mu.Unlock()

	// Each lender caches its share from its own copy of the file, so the
	// weights never cross the network.
	var wg sync.WaitGroup
	for _, rm := range plan.Remotes {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r.set("staging", fmt.Sprintf("%s is loading %s of weights from its own disk", rm.Name, human(rm.Bytes)))
			sctx, cancel := context.WithTimeout(ctx, 30*time.Minute)
			defer cancel()
			resp, err := h.Pool.Stage(sctx, rm.Addr, &mogv1.StageRequest{ModelFingerprint: r.f.Fingerprint, TensorNames: rm.Tensors})
			if err == nil && resp.GetError() != "" {
				err = errors.New(resp.GetError())
			}
			if err != nil {
				h.log.Warn("staging failed; weights will stream over the tunnel instead", "peer", rm.Name, "err", err)
			}
		}()
	}
	wg.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}

	port, err := gpu.FreePort()
	if err != nil {
		return err
	}
	args := []string{"-m", r.model.Path, "--host", "127.0.0.1", "--port", strconv.Itoa(port),
		"-c", strconv.Itoa(r.req.Ctx * r.req.Slots), "-np", strconv.Itoa(r.req.Slots), "-fa", "on", "--jinja", "--reasoning", "off",
		"--no-webui", "--alias", "meshmog", "--no-mmproj"}
	args = append(args, plan.Args()...)
	if len(plan.Remotes) > 0 {
		// Over a network these llama.cpp defaults cost more than they save:
		// context checkpoints copy state back from peer GPUs after every
		// prompt, and op offload ships host-resident weights to a peer.
		args = append(args, "--ctx-checkpoints", "0", "--cache-ram", "0", "--no-op-offload")
	}
	p, err := gpu.Start("llama-server", filepath.Join(h.cfg.LlamaBin, "llama-server"), args,
		[]string{"GGML_RPC_NO_RDMA=1"}, filepath.Join(h.cfg.DataDir, "logs", "llama-server.log"))
	if err != nil {
		return err
	}
	url := "http://127.0.0.1:" + strconv.Itoa(port)
	r.mu.Lock()
	r.llama = p
	r.mu.Unlock()
	t0 := time.Now()
	r.set("loading", "loading the model")
	loadCtx, cancel := context.WithTimeout(ctx, 15*time.Minute)
	defer cancel()
	err = p.WaitHTTP(loadCtx, url+"/health", func() {
		r.set("loading", fmt.Sprintf("loading the model (%s)", time.Since(t0).Round(time.Second)))
	})
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		p.Stop()
		return fmt.Errorf("the engine failed to load the model: %s", gpu.LastLine(p.Tail(40)))
	}
	r.mu.Lock()
	r.url = url
	r.mu.Unlock()
	where := "on this machine"
	if n := len(plan.Remotes); n > 0 {
		where = fmt.Sprintf("across %d machines", n+1)
	}
	r.set("ready", fmt.Sprintf("loaded %s in %s", where, time.Since(t0).Round(100*time.Millisecond)))
	return nil
}

func (r *raid) currentState() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.state
}

var (
	predNRe   = regexp.MustCompile(`"predicted_n":\s*(\d+)`)
	promptNRe = regexp.MustCompile(`"prompt_n":\s*(\d+)`)
	predPSRe  = regexp.MustCompile(`"predicted_per_second":\s*([0-9.eE+-]+)`)
	prmPSRe   = regexp.MustCompile(`"prompt_per_second":\s*([0-9.eE+-]+)`)
	complRe   = regexp.MustCompile(`"completion_tokens":\s*(\d+)`)
	prmTokRe  = regexp.MustCompile(`"prompt_tokens":\s*(\d+)`)
)

// meter watches a response body go by and books the tokens when it ends.
type meter struct {
	io.ReadCloser
	r      *raid
	caller string
	tail   []byte
	once   sync.Once
}

const meterTail = 16 << 10

func (m *meter) Read(p []byte) (int, error) {
	n, err := m.ReadCloser.Read(p)
	if n > 0 {
		m.tail = append(m.tail, p[:n]...)
		if len(m.tail) > 2*meterTail {
			m.tail = append(m.tail[:0], m.tail[len(m.tail)-meterTail:]...)
		}
	}
	if err != nil {
		m.finish()
	}
	return n, err
}

func (m *meter) Close() error {
	m.finish()
	return m.ReadCloser.Close()
}

func lastUint(re *regexp.Regexp, b []byte) uint64 {
	all := re.FindAllSubmatch(b, -1)
	if len(all) == 0 {
		return 0
	}
	v, _ := strconv.ParseUint(string(all[len(all)-1][1]), 10, 64)
	return v
}

func lastFloat(re *regexp.Regexp, b []byte) float64 {
	all := re.FindAllSubmatch(b, -1)
	if len(all) == 0 {
		return 0
	}
	v, _ := strconv.ParseFloat(string(all[len(all)-1][1]), 64)
	return v
}

func (m *meter) finish() {
	m.once.Do(func() {
		r := m.r
		r.inflight.Add(-1)
		gen, prompt := lastUint(predNRe, m.tail), lastUint(promptNRe, m.tail)
		if gen == 0 {
			gen, prompt = lastUint(complRe, m.tail), lastUint(prmTokRe, m.tail)
		}
		tps, pps := lastFloat(predPSRe, m.tail), lastFloat(prmPSRe, m.tail)
		r.mu.Lock()
		r.tokTotal += gen
		if tps > 0 {
			r.tps = tps
		}
		if pps > 0 {
			r.pps = pps
		}
		r.mu.Unlock()
		r.h.bookUsage(m.caller, prompt, gen)
	})
}

func (h *Hub) bookUsage(pid string, prompt, gen uint64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	u := h.usage[pid]
	if u == nil {
		u = &mogv1.UsageEntry{PeerId: pid}
		h.usage[pid] = u
	}
	u.Requests++
	u.PromptTokens += prompt
	u.CompletionTokens += gen
}

var raidClient = &http.Client{Transport: &http.Transport{
	MaxIdleConnsPerHost: 8, IdleConnTimeout: 60 * time.Second, DisableCompression: true,
}}

// do forwards one OpenAI-style request to the raid's engine. caller is the
// peer id the tokens are booked to.
func (r *raid) do(ctx context.Context, method, path string, body []byte, caller string) (*http.Response, error) {
	url, ok := r.ready()
	if !ok {
		return nil, fmt.Errorf("the raid is not ready (%s)", r.currentState())
	}
	req, err := http.NewRequestWithContext(ctx, method, url+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	r.inflight.Add(1)
	resp, err := raidClient.Do(req)
	if err != nil {
		r.inflight.Add(-1)
		return nil, fmt.Errorf("the engine did not answer (a clanmate's machine may have dropped; the raid rebuilds itself, retry in a minute): %w", err)
	}
	resp.Body = &meter{ReadCloser: resp.Body, r: r, caller: caller}
	return resp, nil
}

// Autotune (Pro) measures each placement on the live clan and keeps the
// fastest. It reloads the model once per candidate.
func (h *Hub) Autotune(ctx context.Context) ([]TuneResult, error) {
	if h.Pro() == nil {
		return nil, errors.New("auto-tune needs a Pro license")
	}
	r := h.currentRaid()
	if r == nil {
		return nil, errors.New("start a raid first")
	}
	base := r.req
	cands := []string{"layers"}
	if r.model.MoE {
		cands = append(cands, "experts")
	}
	var results []TuneResult
	best := -1
	for _, pl := range cands {
		req := base
		req.Placement = pl
		res := TuneResult{Placement: pl}
		if cur := h.currentRaid(); cur == nil || cur.req.Placement != pl {
			if err := h.StartRaid(req); err != nil {
				res.Error = err.Error()
				results = append(results, res)
				continue
			}
		}
		tps, err := h.benchRaid(ctx)
		if err != nil {
			res.Error = err.Error()
		}
		res.TPS = tps
		results = append(results, res)
		if err == nil && (best < 0 || tps > results[best].TPS) {
			best = len(results) - 1
		}
	}
	if best < 0 {
		_ = h.StartRaid(base)
		return results, errors.New("no placement could be measured")
	}
	results[best].Picked = true
	if cur := h.currentRaid(); cur == nil || cur.req.Placement != results[best].Placement {
		req := base
		req.Placement = results[best].Placement
		if err := h.StartRaid(req); err != nil {
			return results, err
		}
	}
	if cur := h.currentRaid(); cur != nil {
		cur.mu.Lock()
		cur.tune = results
		cur.mu.Unlock()
	}
	return results, nil
}

// benchRaid waits for the current raid to load, then times a fixed prompt.
func (h *Hub) benchRaid(ctx context.Context) (float64, error) {
	deadline := time.Now().Add(20 * time.Minute)
	for {
		r := h.currentRaid()
		if r == nil {
			return 0, errors.New("raid stopped")
		}
		st := r.currentState()
		if st == "ready" {
			break
		}
		if st == "error" || st == "waiting" || time.Now().After(deadline) {
			return 0, fmt.Errorf("raid did not load (%s)", st)
		}
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(500 * time.Millisecond):
		}
	}
	r := h.currentRaid()
	body, _ := json.Marshal(map[string]any{
		"model": "meshmog", "max_tokens": 96, "temperature": 0,
		"messages": []map[string]string{{"role": "user", "content": "Explain in five sentences how a network packet finds its way across the internet."}},
	})
	var tps float64
	for i := 0; i < 2; i++ { // first pass warms the caches
		resp, err := r.do(ctx, "POST", "/v1/chat/completions", body, h.ID.ID)
		if err != nil {
			return 0, err
		}
		b, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			return 0, fmt.Errorf("engine returned %d", resp.StatusCode)
		}
		tps = lastFloat(predPSRe, b)
	}
	if tps == 0 {
		return 0, errors.New("the engine reported no timings")
	}
	return tps, nil
}

func human(b uint64) string {
	switch {
	case b >= 1e9:
		return fmt.Sprintf("%.1f GB", float64(b)/1e9)
	case b >= 1e6:
		return fmt.Sprintf("%.0f MB", float64(b)/1e6)
	}
	return fmt.Sprintf("%d B", b)
}
