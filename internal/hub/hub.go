// Package hub is the always-on meshmog node behind `meshmog up`: it keeps the
// clan roster in sync, lends this machine's GPU to clanmates, leads raids
// (one model split across the clan), and serves the browser app plus an
// OpenAI-compatible API on loopback.
package hub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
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
	"github.com/jcpsimmons/meshmog/internal/catalog"
	"github.com/jcpsimmons/meshmog/internal/clan"
	"github.com/jcpsimmons/meshmog/internal/gguf"
	"github.com/jcpsimmons/meshmog/internal/gpu"
	"github.com/jcpsimmons/meshmog/internal/hw"
	"github.com/jcpsimmons/meshmog/internal/identity"
	"github.com/jcpsimmons/meshmog/internal/library"
	"github.com/jcpsimmons/meshmog/internal/license"
	"github.com/jcpsimmons/meshmog/internal/transport"
)

// Version is stamped by the linker (-X) on release builds.
var Version = "dev"

// Config is everything `meshmog up` needs.
type Config struct {
	DataDir   string
	Listen    string   // peer gRPC (mutual TLS)
	Advertise []string // extra host:port candidates peers should dial
	HTTP      string   // browser app + API; loopback only
	LlamaBin  string   // directory with llama-server and ggml-rpc-server
	ModelDirs []string // scanned for GGUF files; downloads go to the first
	Log       *slog.Logger
	// SyncEvery is the roster gossip interval (default 3s; tests shorten it).
	SyncEvery time.Duration
}

// Settings are the user-editable preferences (hub.json).
type Settings struct {
	Handle       string  `json:"handle"`
	Sharing      bool    `json:"sharing"`       // lend this GPU to the clan
	BudgetGB     float64 `json:"budget_gb"`     // decimal GB; 0 = detect
	AutoDownload bool    `json:"auto_download"` // fetch models a clanmate asks for
	CtxSize      int     `json:"ctx_size"`
}

// Hub is a running node.
type Hub struct {
	cfg  Config
	log  *slog.Logger
	ID   *identity.Identity
	Pool *transport.Pool
	Lib  *library.Library
	Cat  *catalog.Catalog

	PeerAddr string // actual peer listen address
	HTTPAddr string // actual HTTP listen address

	mu       sync.Mutex
	settings Settings
	clan     *clan.State
	roster   *clan.Roster
	pro      *license.Claims
	engine   string
	files    map[string]*gguf.File // opened model headers by fingerprint
	in       map[string]*transport.TunnelCounters
	lent     map[string]*lendStat
	usage    map[string]*mogv1.UsageEntry
	paths    map[string]*pathChoice // measured address order per peer
	raid     *raid

	stager  *gpu.Stager
	rpc     *gpu.Proc
	rpcAddr atomic.Value // string
	rpcKick chan struct{}

	peerSrv *grpc.Server
	httpSrv *http.Server
	cancel  context.CancelFunc
	ctx     context.Context
	wg      sync.WaitGroup
}

type pathChoice struct {
	order []string
	at    time.Time
}

type lendStat struct {
	bytes   uint64
	seconds uint64
}

// Start brings the node up.
func Start(ctx context.Context, cfg Config) (*Hub, error) {
	if cfg.Log == nil {
		cfg.Log = slog.Default()
	}
	if cfg.SyncEvery <= 0 {
		cfg.SyncEvery = 3 * time.Second
	}
	if cfg.HTTP != "" && !isLoopback(cfg.HTTP) {
		return nil, fmt.Errorf("http address %q must be loopback: the app and API have no auth, clanmates reach the model through the mTLS peer channel instead", cfg.HTTP)
	}
	if len(cfg.ModelDirs) == 0 {
		cfg.ModelDirs = []string{filepath.Join(cfg.DataDir, "models")}
	}
	id, _, err := identity.LoadOrCreate(cfg.DataDir)
	if err != nil {
		return nil, err
	}
	h := &Hub{
		cfg: cfg, log: cfg.Log, ID: id, Pool: transport.NewPool(id),
		Lib: library.New(cfg.ModelDirs...), Cat: catalog.Builtin(),
		settings: Settings{Handle: hw.Hostname(), Sharing: true, AutoDownload: true, CtxSize: 16384},
		roster:   clan.NewRoster(id.ID), files: map[string]*gguf.File{},
		in: map[string]*transport.TunnelCounters{}, lent: map[string]*lendStat{}, usage: map[string]*mogv1.UsageEntry{}, paths: map[string]*pathChoice{},
		rpcKick: make(chan struct{}, 1),
	}
	h.Lib.Token = os.Getenv("HF_TOKEN")
	h.rpcAddr.Store("")
	h.loadSettings()
	if h.clan, err = clan.Load(cfg.DataDir); err != nil {
		return nil, err
	}
	h.refreshLicense()
	h.engine = detectEngine(cfg.LlamaBin)
	gpu.CleanStalePIDs(filepath.Join(cfg.DataDir, "logs"))
	if h.stager, err = gpu.NewStager(filepath.Join(cfg.DataDir, "llama-cache", "rpc")); err != nil {
		return nil, err
	}

	peerLis, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return nil, fmt.Errorf("listen %s: %w", cfg.Listen, err)
	}
	h.PeerAddr = peerLis.Addr().String()
	h.ctx, h.cancel = context.WithCancel(ctx)

	srv := &transport.Server{
		PeerID: id.ID, ListenAddr: h.PeerAddr, ModelID: "clan", Log: h.log,
		GPU:          h.gpuInfo,
		TunnelTarget: func() string { return h.rpcAddr.Load().(string) },
		TunnelStats:  h.inCounters,
		TunnelAllow:  h.tunnelAllowed,
		Stage:        h.stage,
	}
	srv.Init()
	h.peerSrv = grpc.NewServer(
		grpc.Creds(credentials.NewTLS(id.ServerTLS())),
		grpc.MaxRecvMsgSize(64<<20),
		grpc.InitialWindowSize(4<<20), grpc.InitialConnWindowSize(16<<20),
		grpc.WriteBufferSize(1<<20), grpc.ReadBufferSize(1<<20),
		grpc.KeepaliveEnforcementPolicy(keepalive.EnforcementPolicy{MinTime: 5 * time.Second, PermitWithoutStream: true}),
		grpc.KeepaliveParams(keepalive.ServerParameters{Time: 30 * time.Second, Timeout: 10 * time.Second}),
	)
	mogv1.RegisterSwarmInferenceServiceServer(h.peerSrv, srv)
	mogv1.RegisterClanServiceServer(h.peerSrv, &clanServer{h: h})
	go func() {
		if err := h.peerSrv.Serve(peerLis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			h.log.Error("peer server", "err", err)
		}
	}()

	if cfg.HTTP != "" {
		httpLis, err := net.Listen("tcp", cfg.HTTP)
		if err != nil {
			h.peerSrv.Stop()
			return nil, fmt.Errorf("listen %s: %w (is another meshmog already running?)", cfg.HTTP, err)
		}
		h.HTTPAddr = httpLis.Addr().String()
		h.httpSrv = &http.Server{Handler: h.routes(), ReadHeaderTimeout: 10 * time.Second}
		go func() {
			if err := h.httpSrv.Serve(httpLis); err != nil && !errors.Is(err, http.ErrServerClosed) {
				h.log.Error("http server", "err", err)
			}
		}()
	}

	go h.Lib.Scan()
	h.wg.Add(3)
	go func() { defer h.wg.Done(); h.syncLoop() }()
	go func() { defer h.wg.Done(); h.superviseRPC() }()
	go func() { defer h.wg.Done(); h.lendClock() }()
	h.log.Info("meshmog up", "peer_id", id.ID, "peer_addr", h.PeerAddr, "app", "http://"+h.HTTPAddr,
		"engine", h.engine, "clan", h.clanName())
	return h, nil
}

// Stop shuts the node down, child processes first.
func (h *Hub) Stop() {
	h.cancel()
	h.mu.Lock()
	r, rpc := h.raid, h.rpc
	h.mu.Unlock()
	if r != nil {
		r.stop()
	}
	rpc.Stop()
	if h.httpSrv != nil {
		sctx, c := context.WithTimeout(context.Background(), 2*time.Second)
		_ = h.httpSrv.Shutdown(sctx)
		c()
	}
	h.peerSrv.Stop()
	h.wg.Wait()
	h.Pool.Close()
}

func isLoopback(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func (h *Hub) settingsPath() string { return filepath.Join(h.cfg.DataDir, "hub.json") }

func (h *Hub) loadSettings() {
	b, err := os.ReadFile(h.settingsPath())
	if err != nil {
		return
	}
	s := h.settings
	if json.Unmarshal(b, &s) == nil {
		if !clan.ValidName(s.Handle) {
			s.Handle = h.settings.Handle
		}
		if s.CtxSize < 2048 {
			s.CtxSize = 16384
		}
		h.settings = s
	}
}

func (h *Hub) saveSettingsLocked() {
	b, _ := json.MarshalIndent(h.settings, "", "  ")
	_ = os.MkdirAll(h.cfg.DataDir, 0o700)
	tmp := h.settingsPath() + ".tmp"
	if os.WriteFile(tmp, b, 0o600) == nil {
		_ = os.Rename(tmp, h.settingsPath())
	}
}

func (h *Hub) clanName() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan == nil {
		return ""
	}
	return h.clan.Name
}

// refreshLicense re-validates the clan's Pro license. Caller need not hold mu.
func (h *Hub) refreshLicense() {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.pro = nil
	if h.clan == nil || h.clan.License == "" {
		return
	}
	if c, err := license.Verify(h.clan.License, h.clan.ID, time.Now()); err == nil {
		h.pro = c
	}
}

// Pro reports the active Pro license, if any.
func (h *Hub) Pro() *license.Claims {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.pro != nil && h.pro.Expires != 0 && time.Now().Unix() > h.pro.Expires {
		h.pro = nil
	}
	return h.pro
}

// Seats is the clan size cap.
func (h *Hub) Seats() int {
	if p := h.Pro(); p != nil {
		if p.Seats > 0 {
			return p.Seats
		}
		return clan.ProSeats
	}
	return clan.FreeSeats
}

// Both "version: 13171 (abc1234)" and "version: 1.1.1-dev (build 0, commit abc1234)".
var versionRe = regexp.MustCompile(`version:[^\n]*?(?:commit |\()([0-9a-f]{7,40})\)`)

// detectEngine identifies the llama.cpp build in dir, or "" when the two
// binaries meshmog needs are not both there.
func detectEngine(dir string) string {
	for _, b := range []string{"llama-server", "ggml-rpc-server"} {
		if st, err := os.Stat(filepath.Join(dir, b)); err != nil || st.IsDir() {
			return ""
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, filepath.Join(dir, "llama-server"), "--version")
	cmd.Env = append(os.Environ(), "LD_LIBRARY_PATH="+dir, "DYLD_LIBRARY_PATH="+dir)
	out, _ := cmd.CombinedOutput()
	if m := versionRe.FindStringSubmatch(string(out)); m != nil {
		return m[1][:7] // short hashes print at different lengths per platform
	}
	return "unknown"
}

// localAddrs lists the host:port candidates peers can try, most useful first:
// configured addresses, then the tailnet address, then private LAN addresses.
func (h *Hub) localAddrs() []string {
	_, port, _ := net.SplitHostPort(h.PeerAddr)
	out := append([]string(nil), h.cfg.Advertise...)
	var tail, lan []string
	_, cgnat, _ := net.ParseCIDR("100.64.0.0/10")
	ifaces, _ := net.Interfaces()
	for _, ifc := range ifaces {
		if ifc.Flags&net.FlagUp == 0 || ifc.Flags&net.FlagLoopback != 0 || virtualIface(ifc.Name) {
			continue
		}
		addrs, _ := ifc.Addrs()
		for _, a := range addrs {
			ipn, ok := a.(*net.IPNet)
			if !ok {
				continue
			}
			ip := ipn.IP.To4()
			if ip == nil || ip.IsLinkLocalUnicast() {
				continue
			}
			switch {
			case cgnat.Contains(ip):
				tail = append(tail, net.JoinHostPort(ip.String(), port))
			case ip.IsPrivate():
				lan = append(lan, net.JoinHostPort(ip.String(), port))
			}
		}
	}
	sort.Strings(lan)
	out = append(append(out, tail...), lan...)
	if host, _, _ := net.SplitHostPort(h.cfg.Listen); host != "" {
		if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
			out = append(out, h.PeerAddr) // loopback-only node (tests, single-machine demos)
		}
	}
	if len(out) > 6 {
		out = out[:6]
	}
	return out
}

// virtualIface spots container and VM bridges, which no friend can dial.
func virtualIface(name string) bool {
	for _, p := range []string{"docker", "br-", "veth", "virbr", "vmnet", "bridge", "awdl", "llw", "anpi", "ap"} {
		if strings.HasPrefix(name, p) {
			return true
		}
	}
	return false
}

// profile is this machine's loadout with the user's budget override applied.
func (h *Hub) profile() *mogv1.HardwareProfile {
	p := hw.Detect()
	h.mu.Lock()
	gbs, eng := h.settings.BudgetGB, h.engine
	h.mu.Unlock()
	if gbs > 0 {
		p.BudgetBytes, p.Manual = uint64(gbs*1e9), true
	}
	p.DiskFree = hw.DiskFree(h.cfg.ModelDirs[0])
	p.Engine = eng
	return p
}

func (h *Hub) gpuInfo() *mogv1.GpuInfo {
	p := h.profile()
	name, api, total := hw.Primary(p)
	return &mogv1.GpuInfo{Name: name, Api: api, VramTotal: total, Hostname: hw.Hostname(),
		RpcReady: h.rpcAddr.Load().(string) != ""}
}

// selfMember describes this node for the roster.
func (h *Hub) selfMember() *mogv1.ClanMember {
	m := &mogv1.ClanMember{
		PeerId: h.ID.ID, Addrs: h.localAddrs(), Hw: h.profile(), Version: Version,
		RpcReady: h.rpcAddr.Load().(string) != "", UpdatedUnixMs: time.Now().UnixMilli(),
	}
	downloading := map[string]bool{}
	for _, d := range h.Lib.Downloads() {
		if d.State == "ready" {
			continue
		}
		ref := &mogv1.ModelRef{File: d.File, Name: d.File, Bytes: d.Bytes, CatalogId: d.CatalogID, State: d.State, Error: d.Error}
		if d.State == "verifying" {
			ref.State, ref.Progress = "downloading", 1
		} else if d.Bytes > 0 {
			ref.Progress = float32(float64(d.Done) / float64(d.Bytes))
		}
		if d.State == "cancelled" {
			continue
		}
		downloading[d.File] = true
		m.Models = append(m.Models, ref)
	}
	for _, lm := range h.Lib.Models(30 * time.Second) {
		if downloading[lm.File] {
			continue
		}
		m.Models = append(m.Models, &mogv1.ModelRef{Fingerprint: lm.Fingerprint, Name: lm.Name, File: lm.File, Bytes: lm.Bytes,
			Layers: uint32(lm.Layers), Arch: lm.Arch, State: "ready", CatalogId: lm.CatalogID, Moe: lm.MoE})
	}
	h.mu.Lock()
	m.Handle, m.Sharing = h.settings.Handle, h.settings.Sharing
	if h.clan != nil {
		m.JoinedUnix = h.clan.JoinedUnix
	}
	for pid, c := range h.in {
		if c.Conns.Load() > 0 {
			m.BusyWith = pid
		}
	}
	for _, u := range h.usage {
		m.Usage = append(m.Usage, &mogv1.UsageEntry{PeerId: u.PeerId, Requests: u.Requests, PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens})
	}
	for pid, l := range h.lent {
		m.Lent = append(m.Lent, &mogv1.LendEntry{PeerId: pid, TunnelBytes: l.bytes, Seconds: l.seconds})
	}
	r := h.raid
	h.mu.Unlock()
	sort.Slice(m.Usage, func(i, j int) bool { return m.Usage[i].PeerId < m.Usage[j].PeerId })
	sort.Slice(m.Lent, func(i, j int) bool { return m.Lent[i].PeerId < m.Lent[j].PeerId })
	if r != nil {
		m.Raid = r.info()
	}
	return m
}

func (h *Hub) inCounters(pid string) *transport.TunnelCounters {
	h.mu.Lock()
	defer h.mu.Unlock()
	c := h.in[pid]
	if c == nil {
		c = &transport.TunnelCounters{}
		h.in[pid] = c
	}
	return c
}

// tunnelAllowed gates this GPU: clanmates only, one borrower at a time.
func (h *Hub) tunnelAllowed(pid string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.clan == nil || !h.settings.Sharing || h.clan.IsBanned(pid) || !h.roster.IsVerified(pid) {
		return false
	}
	for other, c := range h.in {
		if other != pid && c.Conns.Load() > 0 {
			return false
		}
	}
	return true
}

// lendClock accrues, once a second, the GPU time lent to each borrower.
func (h *Hub) lendClock() {
	t := time.NewTicker(time.Second)
	defer t.Stop()
	for {
		select {
		case <-h.ctx.Done():
			return
		case <-t.C:
		}
		h.mu.Lock()
		for pid, c := range h.in {
			b := c.InBytes.Load() + c.OutBytes.Load()
			if c.Conns.Load() == 0 && b == 0 {
				continue
			}
			l := h.lent[pid]
			if l == nil {
				l = &lendStat{}
				h.lent[pid] = l
			}
			if c.Conns.Load() > 0 {
				l.seconds++
			}
			l.bytes = b
		}
		h.mu.Unlock()
	}
}

// openModel returns the parsed header of a local model by fingerprint.
func (h *Hub) openModel(fp string) (*gguf.File, error) {
	h.mu.Lock()
	f := h.files[fp]
	h.mu.Unlock()
	if f != nil {
		if _, err := os.Stat(f.Path); err == nil {
			return f, nil
		}
	}
	lm, ok := h.Lib.ByFingerprint(fp)
	if !ok {
		return nil, fmt.Errorf("model %s is not on this machine", fp)
	}
	f, err := gguf.Open(lm.Path)
	if err != nil {
		return nil, err
	}
	if f.Fingerprint != fp {
		return nil, fmt.Errorf("%s changed on disk", lm.Path)
	}
	h.mu.Lock()
	h.files[fp] = f
	h.mu.Unlock()
	return f, nil
}

func (h *Hub) stage(ctx context.Context, req *mogv1.StageRequest) *mogv1.StageResponse {
	f, err := h.openModel(req.GetModelFingerprint())
	if err != nil {
		return &mogv1.StageResponse{Error: err.Error()}
	}
	r := h.stager.Stage(ctx, f, req)
	h.log.Info("staged tensors for a clanmate", "model", f.Name(), "new", r.GetStaged(), "cached", r.GetAlready(),
		"bytes", r.GetBytes(), "ms", r.GetElapsedMs(), "err", r.GetError())
	return r
}

func (h *Hub) kickRPC() {
	select {
	case h.rpcKick <- struct{}{}:
	default:
	}
}

// superviseRPC keeps ggml-rpc-server running while this node lends its GPU.
// The worker binds to loopback only; clanmates reach it through the mTLS
// Tunnel RPC.
func (h *Hub) superviseRPC() {
	cacheRoot := filepath.Join(h.cfg.DataDir, "llama-cache")
	attempt := 0
	for h.ctx.Err() == nil {
		h.mu.Lock()
		want := h.settings.Sharing && h.engine != "" && h.clan != nil
		p := h.rpc
		h.mu.Unlock()
		running := p != nil && !p.Exited()
		switch {
		case want && !running:
			if p != nil {
				h.rpcAddr.Store("")
				h.log.Warn("GPU worker exited; restarting", "tail", lastLine(p.Tail(20)))
				select {
				case <-h.ctx.Done():
					return
				case <-time.After(time.Duration(min(attempt+1, 6)) * time.Second):
				}
				attempt++
			}
			if err := h.startRPC(cacheRoot); err != nil {
				h.log.Error("start GPU worker", "err", err)
				h.mu.Lock()
				h.rpc = nil
				h.mu.Unlock()
				select {
				case <-h.ctx.Done():
					return
				case <-time.After(10 * time.Second):
				}
				continue
			}
		case !want && running:
			h.rpcAddr.Store("")
			p.Stop()
			h.mu.Lock()
			h.rpc = nil
			h.mu.Unlock()
			attempt = 0
		}
		var done <-chan struct{}
		h.mu.Lock()
		if h.rpc != nil {
			done = h.rpc.Done()
		}
		h.mu.Unlock()
		select {
		case <-h.ctx.Done():
			return
		case <-done:
		case <-h.rpcKick:
		case <-time.After(30 * time.Second):
			attempt = 0
		}
	}
}

func (h *Hub) startRPC(cacheRoot string) error {
	port, err := gpu.FreePort()
	if err != nil {
		return err
	}
	addr := "127.0.0.1:" + strconv.Itoa(port)
	p, err := gpu.Start("ggml-rpc-server", filepath.Join(h.cfg.LlamaBin, "ggml-rpc-server"),
		[]string{"-H", "127.0.0.1", "-p", strconv.Itoa(port), "-c"},
		[]string{"LLAMA_CACHE=" + cacheRoot}, filepath.Join(h.cfg.DataDir, "logs", "ggml-rpc-server.log"))
	if err != nil {
		return err
	}
	if err := p.WaitTCP(h.ctx, addr, 60*time.Second); err != nil {
		p.Stop()
		return err
	}
	h.mu.Lock()
	h.rpc = p
	h.mu.Unlock()
	h.rpcAddr.Store(addr)
	h.log.Info("GPU worker up (loopback only; clanmates reach it through the mTLS tunnel)", "addr", addr)
	return nil
}

var backtraceRe = regexp.MustCompile(`^\d+\s+\S+\s+0x[0-9a-f]+`)

// lastLine picks the most telling line of a crash log.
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
