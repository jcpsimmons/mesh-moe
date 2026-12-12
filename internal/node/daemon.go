package node

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"time"

	"golang.org/x/time/rate"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
	"github.com/jcpsimmons/mesh-moe/internal/cache"
	"github.com/jcpsimmons/mesh-moe/internal/identity"
	"github.com/jcpsimmons/mesh-moe/internal/model"
	"github.com/jcpsimmons/mesh-moe/internal/scheduler"
	"github.com/jcpsimmons/mesh-moe/internal/transport"
)

// DaemonConfig is everything `mesh-moe daemon` needs.
type DaemonConfig struct {
	Node          Options
	Listen        string
	Advertise     string // address peers should dial; defaults to Listen
	Control       string // loopback address for the CLI
	Bootstrap     []string
	ServeExperts  bool
	MaxUploadMbps float64
	Insecure      bool // plaintext gRPC between peers (tests / trusted LAN)
	RefreshEvery  time.Duration
	Tamper        bool // serve corrupted data (verification demo only)
}

// Daemon is a running node with its servers.
type Daemon struct {
	Node     *Node
	Server   *transport.Server
	PeerAddr string
	CtlAddr  string
	ID       *identity.Identity

	peerSrv, ctlSrv *grpc.Server
	cancel          context.CancelFunc
	done            chan struct{}
}

// StartDaemon brings up the peer server, control server and discovery loop.
func StartDaemon(ctx context.Context, cfg DaemonConfig) (*Daemon, error) {
	log := cfg.Node.Log
	if log == nil {
		log = slog.Default()
		cfg.Node.Log = log
	}
	id, _, err := identity.LoadOrCreate(cfg.Node.Dir)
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
	pool := transport.NewPool(poolID)
	sel := scheduler.NewSelector()
	m, err := model.LoadManifest(cfg.Node.Dir)
	if err != nil {
		peerLis.Close()
		return nil, fmt.Errorf("load manifest (run `mesh-moe init` first): %w", err)
	}
	reg := transport.NewRegistry(adv, m.ModelID, cfg.Bootstrap, pool, sel)
	reg.Log = log
	n, err := Open(cfg.Node, pool, reg, sel)
	if err != nil {
		peerLis.Close()
		return nil, err
	}

	srv := &transport.Server{
		Dir: cfg.Node.Dir, M: n.M, PeerID: id.ID, ListenAddr: adv,
		Cache:      cache.New(cfg.Node.WarmBytes/2+1, cfg.Node.WarmBytes/2+1),
		KnownPeers: reg.Known, OnCaller: reg.Learn, Log: log, Tamper: cfg.Tamper,
	}
	if cfg.ServeExperts {
		srv.Hosted = model.LocalExperts(cfg.Node.Dir, n.M)
	}
	if cfg.MaxUploadMbps > 0 {
		bps := cfg.MaxUploadMbps * 1e6 / 8
		srv.Limiter = rate.NewLimiter(rate.Limit(bps), int(max(bps/10, 256<<10)))
		srv.UploadMbps = float32(cfg.MaxUploadMbps)
	}
	srv.Init()

	opts := []grpc.ServerOption{grpc.MaxRecvMsgSize(64 << 20), grpc.InitialWindowSize(4 << 20), grpc.InitialConnWindowSize(16 << 20)}
	if !cfg.Insecure {
		opts = append(opts, grpc.Creds(credentials.NewTLS(id.ServerTLS())))
	}
	peerSrv := grpc.NewServer(opts...)
	moev1.RegisterSwarmInferenceServiceServer(peerSrv, srv)

	d := &Daemon{Node: n, Server: srv, PeerAddr: adv, ID: id, peerSrv: peerSrv, done: make(chan struct{})}
	ctx, d.cancel = context.WithCancel(ctx)

	if cfg.Control != "" {
		ctlLis, err := net.Listen("tcp", cfg.Control)
		if err != nil {
			peerLis.Close()
			return nil, fmt.Errorf("listen control %s: %w", cfg.Control, err)
		}
		d.CtlAddr = ctlLis.Addr().String()
		d.ctlSrv = grpc.NewServer()
		moev1.RegisterLocalControlServiceServer(d.ctlSrv, &ControlServer{N: n})
		go func() {
			if err := d.ctlSrv.Serve(ctlLis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
				log.Error("control server", "err", err)
			}
		}()
	}
	go func() {
		if err := peerSrv.Serve(peerLis); err != nil && !errors.Is(err, grpc.ErrServerStopped) {
			log.Error("peer server", "err", err)
		}
	}()
	every := cfg.RefreshEvery
	if every <= 0 {
		every = 5 * time.Second
	}
	go func() {
		defer close(d.done)
		reg.Run(ctx, every)
	}()
	log.Info("mesh-moe daemon up", "peer_id", id.ID, "peer_addr", adv, "control", d.CtlAddr,
		"model", n.M.ModelID, "serving_experts", len(srv.Hosted), "local_experts", len(n.Local),
		"mode", cfg.Node.Mode, "tls", !cfg.Insecure)
	return d, nil
}

func advertiseFor(listen string) string {
	host, port, err := net.SplitHostPort(listen)
	if err != nil {
		return listen
	}
	if ip := net.ParseIP(host); ip == nil || ip.IsUnspecified() {
		host = "127.0.0.1"
	}
	return net.JoinHostPort(host, port)
}

// Stop shuts everything down.
func (d *Daemon) Stop() {
	d.cancel()
	<-d.done
	if d.ctlSrv != nil {
		d.ctlSrv.Stop()
	}
	d.peerSrv.Stop()
	d.Node.Close()
	d.Node.Pool.Close()
}
