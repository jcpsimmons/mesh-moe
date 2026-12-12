package node

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"
	"google.golang.org/grpc/keepalive"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/gguf"
	"github.com/jcpsimmons/meshmog/internal/gpu"
	"github.com/jcpsimmons/meshmog/internal/identity"
	"github.com/jcpsimmons/meshmog/internal/scheduler"
	"github.com/jcpsimmons/meshmog/internal/transport"
)

// GPUConfig configures the real-model backend (llama.cpp on local and peer GPUs).
type GPUConfig struct {
	DataDir      string // identity, logs and the RPC tensor cache live here
	LlamaBin     string // directory holding ggml-rpc-server and llama-server
	ModelPath    string // GGUF file; every node needs its own copy
	Serve        bool   // offer this GPU to peers (ggml-rpc-server behind Tunnel)
	Client       bool   // run models here, using peer GPUs
	Placement    string // experts | layers
	RemoteLayers int    // layers per peer (0 = equal share)
	CtxSize      int
	AllowPeers   []string // peer ids allowed to use this GPU (required for Serve unless AllowAnyPeer)
	AllowAnyPeer bool     // allow any authenticated peer to use this GPU
	AllowHosts   []string // client-side peer ids allowed as GPU hosts (empty = bootstrap peers only)
	PeerWait     time.Duration
	LocalOnly    bool     // ignore peer GPUs (baseline runs)
	ExtraArgs    []string // passed through to llama-server
}

// GPUDaemon is a running GPU-backend node.
type GPUDaemon struct {
	cfg      DaemonConfig
	g        GPUConfig
	log      *slog.Logger
	ID       *identity.Identity
	Pool     *transport.Pool
	Reg      *transport.Registry
	Sel      *scheduler.Selector
	F        *gguf.File
	PeerAddr string
	CtlAddr  string

	stager   *gpu.Stager
	rpc      *gpu.Proc
	rpcAddr  atomic.Value // string
	llama    *gpu.Proc
	llamaURL string

	mu          sync.Mutex
	plan        *gpu.Plan
	out         map[string]*transport.TunnelCounters // client side, by peer addr
	in          map[string]*transport.TunnelCounters // server side, by caller peer id
	rates       map[*transport.TunnelCounters]*rate2
	baseState   string
	baseDetail  string
	stageDetail string
	lastTPS     float64
	lastPP      float64
	tokTotal    uint64
	genActive   atomic.Int32
	stageActive atomic.Int32

	peerSrv, ctlSrv *grpc.Server
	cancel          context.CancelFunc
	wg              sync.WaitGroup
}

type rate2 struct {
	lastOut, lastIn uint64
	out, in         float64
}

func (d *GPUDaemon) setBaseState(s, detail string) {
	d.mu.Lock()
	changed := d.baseState != s
	d.baseState, d.baseDetail = s, detail
	d.mu.Unlock()
	if changed {
		d.log.Info("gpu backend", "state", s, "detail", detail)
	}
}

func (d *GPUDaemon) effectiveState() (string, string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.baseState == "ready" {
		if d.genActive.Load() > 0 {
			return "generating", ""
		}
		if d.stageActive.Load() > 0 {
			return "staging", d.stageDetail
		}
	}
	return d.baseState, d.baseDetail
}

// StartGPUDaemon brings up a GPU-backend node.
func StartGPUDaemon(ctx context.Context, cfg DaemonConfig, g GPUConfig) (*GPUDaemon, error) {
	log := cfg.Node.Log
	if log == nil {
		log = slog.Default()
	}
	if g.Placement == "" {
		g.Placement = "experts"
	}
	if g.CtxSize == 0 {
		g.CtxSize = 16384
	}
	if g.PeerWait == 0 {
		g.PeerWait = 20 * time.Second
	}
	if cfg.Control != "" && !isLoopbackAddr(cfg.Control) {
		return nil, fmt.Errorf("control address %q must be loopback", cfg.Control)
	}
	if g.Serve && len(g.AllowPeers) == 0 && !g.AllowAnyPeer {
		return nil, errors.New("gpu host refuses to start without --allow-peer (pass --allow-any-peer to allow any authenticated peer)")
	}
	if g.Serve && cfg.Insecure && !isLoopbackAddr(cfg.Listen) {
		return nil, fmt.Errorf("--insecure GPU host is only allowed on loopback (got %s)", cfg.Listen)
	}
	gpu.CleanStalePIDs(filepath.Join(g.DataDir, "logs"))
	f, err := gguf.Open(g.ModelPath)
	if err != nil {
		return nil, err
	}
	id, _, err := identity.LoadOrCreate(g.DataDir)
	if err != nil {
		return nil, err
	}
	peerLis, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return nil, fmt.Errorf("listen %s: %w", cfg.Listen, err)
	}
	adv := cfg.Advertise
	if adv == "" {
		adv = advertiseFor(peerLis.Addr().String())
	}
	var poolID *identity.Identity
	if !cfg.Insecure {
		poolID = id
	}
	d := &GPUDaemon{
		cfg: cfg, g: g, log: log, ID: id, F: f, PeerAddr: adv,
		Pool: transport.NewPool(poolID), Sel: scheduler.NewSelector(),
		out: map[string]*transport.TunnelCounters{}, in: map[string]*transport.TunnelCounters{},
		rates: map[*transport.TunnelCounters]*rate2{}, baseState: "starting",
	}
	d.Reg = transport.NewRegistry(adv, "gguf:"+f.Fingerprint, cfg.Bootstrap, d.Pool, d.Sel)
	d.Reg.Log = log
	d.rpcAddr.Store("")
	ctx, d.cancel = context.WithCancel(ctx)

	cacheRoot := filepath.Join(g.DataDir, "llama-cache")
	if g.Serve {
		if d.stager, err = gpu.NewStager(filepath.Join(cacheRoot, "rpc")); err != nil {
			peerLis.Close()
			return nil, err
		}
	}

	allow := map[string]bool{}
	for _, p := range g.AllowPeers {
		allow[p] = true
	}
	srv := &transport.Server{
		PeerID: id.ID, ListenAddr: adv, ModelID: "gguf:" + f.Fingerprint,
		KnownPeers: d.Reg.Known, Log: log,
		GPU:          d.gpuInfo,
		TunnelTarget: func() string { return d.rpcAddr.Load().(string) },
		TunnelStats:  d.inCounters,
	}
	if g.Serve {
		srv.OnCaller = d.Reg.Learn
		srv.Stage = d.stage
	}
	if len(allow) > 0 {
		srv.TunnelAllow = func(pid string) bool { return allow[pid] }
	}
	srv.Init()
	opts := []grpc.ServerOption{
		grpc.MaxRecvMsgSize(64 << 20),
		grpc.InitialWindowSize(4 << 20),
		grpc.InitialConnWindowSize(16 << 20),
		grpc.WriteBufferSize(1 << 20),
		grpc.ReadBufferSize(1 << 20),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: 5 * time.Second, PermitWithoutStream: true}),
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: 30 * time.Second, Timeout: 10 * time.Second}),
	}
	if !cfg.Insecure {
		opts = append(opts, grpc.Creds(credentials.NewTLS(id.ServerTLS())))
	}
	d.peerSrv = grpc.NewServer(opts...)
	mogv1.RegisterSwarmInferenceServiceServer(d.peerSrv, srv)
	go func() {
		if err := d.peerSrv.Serve(peerLis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			log.Error("peer server", "err", err)
		}
	}()

	if cfg.Control != "" {
		ctlLis, err := net.Listen("tcp", cfg.Control)
		if err != nil {
			d.peerSrv.Stop()
			return nil, fmt.Errorf("listen control %s: %w", cfg.Control, err)
		}
		d.CtlAddr = ctlLis.Addr().String()
		d.ctlSrv = grpc.NewServer()
		mogv1.RegisterLocalControlServiceServer(d.ctlSrv, &GPUControl{D: d})
		go func() {
			if err := d.ctlSrv.Serve(ctlLis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
				log.Error("control server", "err", err)
			}
		}()
	}

	every := cfg.RefreshEvery
	if every <= 0 {
		every = 3 * time.Second
	}
	d.wg.Add(2)
	go func() { defer d.wg.Done(); d.Reg.Run(ctx, every) }()
	go func() { defer d.wg.Done(); d.sampleRates(ctx) }()

	if g.Serve {
		if err := d.startRPC(ctx, cacheRoot); err != nil {
			d.Stop()
			return nil, err
		}
		d.wg.Add(1)
		go func() { defer d.wg.Done(); d.superviseRPC(ctx, cacheRoot) }()
		if !g.Client {
			d.setBaseState("ready", "serving GPU to peers")
		}
	}
	if g.Client {
		d.wg.Add(1)
		go func() { defer d.wg.Done(); d.supervise(ctx) }()
	}
	if len(allow) == 0 && g.Serve {
		log.Warn("gpu.allow_any_peer is enabled: any authenticated peer that can reach this port may use the GPU")
	}
	log.Info("meshmog daemon up (gpu backend)", "peer_id", id.ID, "peer_addr", adv, "control", d.CtlAddr,
		"model", f.Name(), "fingerprint", f.Fingerprint, "layers", f.Layers(), "serve", g.Serve, "client", g.Client)
	return d, nil
}

func (d *GPUDaemon) gpuInfo() *mogv1.GpuInfo {
	gi := gpu.Detect()
	gi.RpcReady = d.rpcAddr.Load().(string) != ""
	gi.ModelName = d.F.Name()
	gi.ModelFingerprint = d.F.Fingerprint
	return gi
}

func (d *GPUDaemon) inCounters(pid string) *transport.TunnelCounters {
	d.mu.Lock()
	defer d.mu.Unlock()
	c := d.in[pid]
	if c == nil {
		if len(d.in) >= 256 {
			for k, v := range d.in {
				if v.Conns.Load() == 0 {
					delete(d.in, k)
					delete(d.rates, v)
				}
			}
		}
		c = &transport.TunnelCounters{}
		d.in[pid] = c
	}
	return c
}

func (d *GPUDaemon) stage(ctx context.Context, req *mogv1.StageRequest) *mogv1.StageResponse {
	d.mu.Lock()
	d.stageDetail = fmt.Sprintf("caching %d tensors for a peer from the local model file", len(req.GetTensorNames()))
	d.mu.Unlock()
	d.stageActive.Add(1)
	defer d.stageActive.Add(-1)
	r := d.stager.Stage(ctx, d.F, req)
	d.log.Info("staged tensors for peer", "staged", r.GetStaged(), "already", r.GetAlready(),
		"bytes", r.GetBytes(), "ms", r.GetElapsedMs(), "err", r.GetError())
	return r
}

func (d *GPUDaemon) startRPC(ctx context.Context, cacheRoot string) error {
	port, err := gpu.FreePort()
	if err != nil {
		return err
	}
	addr := "127.0.0.1:" + strconv.Itoa(port)
	p, err := gpu.Start("ggml-rpc-server", filepath.Join(d.g.LlamaBin, "ggml-rpc-server"),
		[]string{"-H", "127.0.0.1", "-p", strconv.Itoa(port), "-c"},
		[]string{"LLAMA_CACHE=" + cacheRoot}, filepath.Join(d.g.DataDir, "logs", "ggml-rpc-server.log"))
	if err != nil {
		return err
	}
	if err := p.WaitTCP(ctx, addr, 60*time.Second); err != nil {
		p.Stop()
		return err
	}
	d.mu.Lock()
	d.rpc = p
	d.mu.Unlock()
	d.rpcAddr.Store(addr)
	d.log.Info("ggml-rpc-server up (loopback only; peers reach it through the mTLS tunnel)", "addr", addr, "log", p.LogPath)
	return nil
}

func (d *GPUDaemon) superviseRPC(ctx context.Context, cacheRoot string) {
	for attempt := 0; ctx.Err() == nil; attempt++ {
		d.mu.Lock()
		p := d.rpc
		d.mu.Unlock()
		if p != nil {
			started := time.Now()
			select {
			case <-p.Done():
			case <-ctx.Done():
				return
			}
			if ctx.Err() != nil {
				return
			}
			d.rpcAddr.Store("")
			if time.Since(started) > 30*time.Second {
				attempt = 0
			}
			msg := "ggml-rpc-server exited:\n" + p.Tail(10)
			d.log.Warn("ggml-rpc-server exited; restarting", "tail", lastLine(p.Tail(20)))
			if !d.g.Client {
				d.setBaseState("restarting", msg)
			}
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Duration(min(attempt+1, 6)) * time.Second):
		}
		if err := d.startRPC(ctx, cacheRoot); err != nil {
			d.log.Error("restart ggml-rpc-server failed", "err", err)
			if !d.g.Client {
				d.setBaseState("error", err.Error())
			}
			continue
		}
		if !d.g.Client {
			d.setBaseState("ready", "serving GPU to peers")
		}
	}
}

// orchestrate finds allowed bootstrap peer GPUs, stages their tensors, and starts llama-server.
func (d *GPUDaemon) orchestrate(ctx context.Context) {
	var remotes []*gpu.Remote
	bootSet := map[string]bool{}
	for _, b := range d.cfg.Bootstrap {
		bootSet[b] = true
		_, dial := transport.SplitPeerAddr(b)
		bootSet[dial] = true
	}
	allowHosts := map[string]bool{}
	for _, h := range d.g.AllowHosts {
		allowHosts[h] = true
	}
	if !d.g.LocalOnly && len(d.cfg.Bootstrap) > 0 {
		d.setBaseState("discovering", "looking for peer GPUs")
		deadline := time.Now().Add(d.g.PeerWait)
		for ctx.Err() == nil {
			remotes = remotes[:0]
			seenID := map[string]bool{}
			for addr, st := range d.Reg.Statuses() {
				if !bootSet[addr] {
					continue
				}
				pid := st.GetPeerId()
				if len(allowHosts) > 0 && !allowHosts[pid] {
					continue
				}
				if pid != "" && seenID[pid] {
					continue
				}
				if gi := st.GetGpu(); gi.GetRpcReady() && !d.Sel.IsBlacklisted(addr) && !d.Sel.IsOffline(addr) {
					if pid != "" {
						seenID[pid] = true
					}
					remotes = append(remotes, &gpu.Remote{Addr: addr, Name: gi.GetHostname(), PeerID: pid, GPU: gi.GetName()})
				}
			}
			if len(remotes) >= len(d.cfg.Bootstrap) || time.Now().After(deadline) {
				break
			}
			time.Sleep(500 * time.Millisecond)
		}
	}
	if ctx.Err() != nil {
		return
	}
	sort.Slice(remotes, func(i, j int) bool { return remotes[i].Addr < remotes[j].Addr })
	if len(remotes) == 0 && !d.g.LocalOnly && len(d.cfg.Bootstrap) > 0 {
		d.log.Warn("no allowed peer GPUs found; running the whole model locally")
	}
	for _, r := range remotes {
		lis, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			d.setBaseState("error", err.Error())
			return
		}
		r.Endpoint = lis.Addr().String()
		ctr := &transport.TunnelCounters{}
		d.mu.Lock()
		d.out[r.Addr] = ctr
		d.mu.Unlock()
		peerAddr := r.Addr
		go d.Pool.ServeTunnelLog(ctx, lis, peerAddr, ctr, func(err error) {
			d.log.Warn("tunnel error", "peer", peerAddr, "err", err)
			d.mu.Lock()
			if d.baseState != "ready" {
				d.baseDetail = fmt.Sprintf("tunnel %s: %v", peerAddr, err)
			}
			d.mu.Unlock()
		})
	}
	plan, err := gpu.NewPlan(d.F, d.g.Placement, remotes, d.g.RemoteLayers)
	if err != nil {
		d.setBaseState("error", err.Error())
		return
	}
	d.mu.Lock()
	d.plan = plan
	d.mu.Unlock()

	// Stage remote tensors from each peer's own copy of the model.
	var wg sync.WaitGroup
	for _, r := range remotes {
		wg.Add(1)
		go func() {
			defer wg.Done()
			d.setBaseState("staging", fmt.Sprintf("%s is caching %s of tensors from its own model copy", r.Name, human(r.Bytes)))
			sctx, cancel := context.WithTimeout(ctx, 30*time.Minute)
			defer cancel()
			resp, err := d.Pool.Stage(sctx, r.Addr, &mogv1.StageRequest{ModelFingerprint: d.F.Fingerprint, TensorNames: r.Tensors})
			switch {
			case err != nil:
				d.log.Warn("peer staging failed; tensors will stream over the tunnel instead", "peer", r.Name, "err", err)
			case resp.GetError() != "":
				d.log.Warn("peer staging failed; tensors will stream over the tunnel instead", "peer", r.Name, "err", resp.GetError())
			default:
				d.log.Info("peer staged tensors", "peer", r.Name, "new", resp.GetStaged(), "cached", resp.GetAlready(), "ms", resp.GetElapsedMs())
			}
		}()
	}
	wg.Wait()
	if ctx.Err() != nil {
		return
	}

	port, err := gpu.FreePort()
	if err != nil {
		d.setBaseState("error", err.Error())
		return
	}
	args := []string{"-m", d.g.ModelPath, "--host", "127.0.0.1", "--port", strconv.Itoa(port),
		"-c", strconv.Itoa(d.g.CtxSize), "-np", "1", "-fa", "on", "--jinja", "--reasoning", "off",
		"--no-webui", "--alias", "meshmog", "--no-mmproj"}
	args = append(args, plan.Args()...)
	if len(remotes) > 0 {
		// Over a network these llama.cpp defaults cost more than they save:
		// context checkpoints copy recurrent/SWA state back from peer GPUs
		// after every prompt, and op offload ships host-resident weights to a
		// peer for large batches. (User --llama-arg values come later and win.)
		args = append(args, "--ctx-checkpoints", "0", "--cache-ram", "0", "--no-op-offload")
	}
	args = append(args, d.g.ExtraArgs...)
	p, err := gpu.Start("llama-server", filepath.Join(d.g.LlamaBin, "llama-server"), args,
		[]string{"GGML_RPC_NO_RDMA=1"}, filepath.Join(d.g.DataDir, "logs", "llama-server.log"))
	if err != nil {
		d.setBaseState("error", err.Error())
		return
	}
	d.mu.Lock()
	d.llama = p
	d.llamaURL = "http://127.0.0.1:" + strconv.Itoa(port)
	d.mu.Unlock()
	var remoteBytes uint64
	for _, r := range remotes {
		remoteBytes += r.Bytes
	}
	d.setBaseState("loading", "llama-server is loading the model")
	t0 := time.Now()
	loadCtx, loadCancel := context.WithTimeout(ctx, 10*time.Minute)
	defer loadCancel()
	err = p.WaitHTTP(loadCtx, d.llamaURL+"/health", func() {
		var sent uint64
		d.mu.Lock()
		for _, c := range d.out {
			sent += c.OutBytes.Load()
		}
		d.mu.Unlock()
		d.setBaseState("loading", fmt.Sprintf("loading model (%s) · %s sent to peers so far", time.Since(t0).Round(time.Second), human(sent)))
	})
	if err != nil {
		if ctx.Err() == nil {
			d.setBaseState("error", err.Error())
		}
		return
	}
	d.setBaseState("ready", fmt.Sprintf("loaded in %s", time.Since(t0).Round(100*time.Millisecond)))
}

// supervise runs orchestrate and restarts it whenever llama-server dies (for
// example because a peer GPU host restarted or dropped off the network):
// peers are rediscovered, so a lost peer's share falls back to this machine.
func (d *GPUDaemon) supervise(ctx context.Context) {
	for attempt := 0; ctx.Err() == nil; attempt++ {
		started := time.Now()
		runCtx, cancel := context.WithCancel(ctx)
		d.orchestrate(runCtx)
		d.mu.Lock()
		p := d.llama
		d.mu.Unlock()
		if p != nil {
			select {
			case <-p.Done():
			case <-ctx.Done():
			}
		}
		cancel() // closes this run's tunnels
		p.Stop()
		if ctx.Err() != nil {
			return
		}
		if time.Since(started) > 30*time.Second {
			attempt = 0
		}
		d.mu.Lock()
		why := d.baseDetail
		if p != nil {
			why = "llama-server exited (" + lastLine(p.Tail(40)) + "); rediscovering peers"
		}
		for _, c := range d.out {
			delete(d.rates, c)
		}
		d.llama, d.plan = nil, nil
		d.out = map[string]*transport.TunnelCounters{}
		d.mu.Unlock()
		d.setBaseState("restarting", why)
		select {
		case <-ctx.Done():
			return
		case <-time.After(time.Duration(min(attempt+1, 6)) * 2 * time.Second):
		}
	}
}

var backtraceRe = regexp.MustCompile(`^\d+\s+\S+\s+0x[0-9a-f]+`)

// lastLine picks the most telling line of a crash log: an error or crash
// message rather than a backtrace frame.
func lastLine(s string) string {
	var keep []string
	for _, l := range strings.Split(s, "\n") {
		l = strings.TrimSpace(l)
		if l == "" || backtraceRe.MatchString(l) || strings.HasPrefix(l, "WARNING") || strings.HasPrefix(l, "See:") {
			continue
		}
		keep = append(keep, l)
	}
	for i := len(keep) - 1; i >= 0; i-- {
		if strings.Contains(keep[i], "crash") || strings.Contains(keep[i], "error") || strings.Contains(keep[i], "failed") {
			return keep[i]
		}
	}
	if len(keep) > 0 {
		return keep[len(keep)-1]
	}
	return "unknown cause"
}

func (d *GPUDaemon) sampleRates(ctx context.Context) {
	t := time.NewTicker(250 * time.Millisecond)
	defer t.Stop()
	const dt = 0.25
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		d.mu.Lock()
		all := make([]*transport.TunnelCounters, 0, len(d.out)+len(d.in))
		for _, c := range d.out {
			all = append(all, c)
		}
		for _, c := range d.in {
			all = append(all, c)
		}
		for _, c := range all {
			r := d.rates[c]
			if r == nil {
				r = &rate2{lastOut: c.OutBytes.Load(), lastIn: c.InBytes.Load()}
				d.rates[c] = r
			}
			o, i := c.OutBytes.Load(), c.InBytes.Load()
			r.out = 0.5*r.out + 0.5*float64(o-r.lastOut)/dt
			r.in = 0.5*r.in + 0.5*float64(i-r.lastIn)/dt
			r.lastOut, r.lastIn = o, i
		}
		d.mu.Unlock()
	}
}

// Stop shuts everything down, children first.
func (d *GPUDaemon) Stop() {
	d.cancel()
	d.mu.Lock()
	p := d.llama
	rpc := d.rpc
	d.mu.Unlock()
	p.Stop()
	rpc.Stop()
	if d.ctlSrv != nil {
		d.ctlSrv.Stop()
	}
	d.peerSrv.Stop()
	d.wg.Wait()
	d.Pool.Close()
}

func human(b uint64) string {
	const u = 1024
	if b < u {
		return fmt.Sprintf("%d B", b)
	}
	div, exp := uint64(u), 0
	for n := b / u; n >= u; n /= u {
		div *= u
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", float64(b)/float64(div), "KMGTPE"[exp])
}
