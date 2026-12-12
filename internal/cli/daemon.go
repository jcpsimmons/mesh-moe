package cli

import (
	"context"
	"fmt"
	"os/signal"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/meshmog/internal/codec"
	"github.com/jcpsimmons/meshmog/internal/node"
)

func newDaemon(g *globals) *cobra.Command {
	var (
		listen, advertise, control, mode string
		bootstrap                        []string
		serve, insecureFlag, tamper      bool
		glowie, allowAnyPeer             bool
		localOnly, sigma                 bool
		maxBW                            float64
		backend, gguf, llamaBin, role    string
		placement                        string
		remoteLayers, ctxSize            int
		allow, allowHosts, llamaArgs     []string
	)
	cmd := &cobra.Command{
		Use:     "maxx",
		Aliases: []string{"daemon", "serve"},
		Short:   "VRAM-maxx: run the p2p daemon, discovery, mTLS tunnel, and control API",
		Long: `maxx (alias: daemon, serve) starts the peer node, mTLS transport, gossip
discovery, and loopback control API.

Use --backend llama to split a real GGUF across peer GPUs (pure VRAM-maxxing),
or --backend larping (alias: synthetic) to run the pure-Go reference engine.
Pass --sigma (alias: --local-only) for a lone-wolf single-machine baseline.`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c := g.cfg
			fl := cmd.Flags()
			if fl.Changed("listen") {
				c.Node.ListenAddr = listen
			}
			if fl.Changed("advertise") {
				c.Node.AdvertiseAddr = advertise
			}
			if fl.Changed("control") {
				c.Node.ControlAddr = control
			}
			if fl.Changed("bootstrap") {
				c.Node.BootstrapPeers = bootstrap
			}
			if fl.Changed("serve-experts") {
				c.Node.ServeExperts = serve
			}
			if fl.Changed("max-bandwidth") {
				c.Node.MaxUploadMbps = maxBW
			}
			if fl.Changed("insecure") {
				c.Node.Insecure = insecureFlag
			}
			if fl.Changed("mode") {
				c.Runtime.Mode = mode
			}
			gc := &c.GPU
			set := func(name string, apply func()) {
				if fl.Changed(name) {
					apply()
				}
			}
			set("backend", func() { gc.Backend = backend })
			set("gguf", func() { gc.ModelFile = gguf })
			set("llama-bin", func() { gc.LlamaBin = llamaBin })
			set("role", func() { gc.Role = role })
			set("placement", func() { gc.Placement = placement })
			set("remote-layers", func() { gc.RemoteLayers = remoteLayers })
			set("ctx-size", func() { gc.CtxSize = ctxSize })
			set("allow-peer", func() { gc.AllowPeers = allow })
			set("allow-any-peer", func() { gc.AllowAnyPeer = allowAnyPeer })
			set("allow-host", func() { gc.AllowHosts = allowHosts })
			set("llama-arg", func() { gc.LlamaArgs = llamaArgs })
			ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
			defer stop()
			if gc.Backend == "larping" {
				gc.Backend = "synthetic"
			}
			if gc.Backend == "llama" {
				return runGPUDaemon(ctx, c, localOnly || sigma)
			}
			d, err := node.StartDaemon(ctx, node.DaemonConfig{
				KeyDir: expand(c.DataDir),
				Node: node.Options{
					Dir: c.ModelDir(), Mode: c.Runtime.Mode,
					HotBytes:        uint64(c.Runtime.VRAMCacheMB) << 20,
					WarmBytes:       uint64(c.Runtime.RAMCacheMB) << 20,
					PrefetchDepth:   c.Runtime.PrefetchLookaheadLayers,
					PrefetchWorkers: c.Runtime.PrefetchWorkers,
					Codec:           codec.ParseCodec(c.Runtime.ActivationCompression),
					AuditRate:       c.Runtime.AuditRate,
					Hedge:           c.Runtime.Hedge,
					RemoteRTTms:     c.Runtime.HybridMaxRTTms,
				},
				Listen: c.Node.ListenAddr, Advertise: c.Node.AdvertiseAddr, Control: c.Node.ControlAddr,
				Bootstrap: c.Node.BootstrapPeers, ServeExperts: c.Node.ServeExperts,
				MaxUploadMbps: c.Node.MaxUploadMbps, Insecure: c.Node.Insecure, Tamper: tamper || glowie,
			})
			if err != nil {
				return err
			}
			<-ctx.Done()
			d.Stop()
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVar(&listen, "listen", "0.0.0.0:9443", "peer gRPC listen address")
	f.StringVar(&advertise, "advertise", "", "address peers should dial (default: listen addr, 0.0.0.0 -> 127.0.0.1)")
	f.StringVar(&control, "control", "127.0.0.1:9444", "local control API address (CLI only; keep on loopback)")
	f.StringSliceVar(&bootstrap, "bootstrap", nil, "bootstrap peer addresses (host:port), repeatable")
	f.BoolVar(&serve, "serve-experts", false, "serve local expert shards to peers")
	f.Float64Var(&maxBW, "max-bandwidth", 250, "upload cap in Mbps for served weights")
	f.BoolVar(&insecureFlag, "insecure", false, "plaintext gRPC between peers (default: mutual TLS bound to ed25519 peer ids)")
	f.StringVar(&mode, "mode", "weight_stream", "default execution mode: weight_stream | remote_exec | hybrid")
	f.BoolVar(&tamper, "tamper", false, "serve corrupted data (glowie verification demo only)")
	_ = f.MarkHidden("tamper")
	f.BoolVar(&glowie, "glowie", false, "glowie mode: serve tampered weights/outputs to test Merkle and TOPLOC bans")
	_ = f.MarkHidden("glowie")
	f.StringVar(&backend, "backend", "synthetic", "synthetic|larping (pure-Go reference engine) | llama (real GGUF model on GPUs via llama.cpp)")
	f.StringVar(&gguf, "gguf", "", "llama backend: GGUF model file (every node needs its own copy)")
	f.StringVar(&llamaBin, "llama-bin", "", "llama backend: directory with ggml-rpc-server and llama-server (default ~/.meshmog/llama.cpp/build/bin)")
	f.StringVar(&role, "role", "client", "llama backend: client (run the model here) | host (offer this GPU to peers) | both")
	f.StringVar(&placement, "placement", "experts", "llama backend: experts (routed experts on peer GPUs, backbone local) | layers (whole blocks on peers)")
	f.IntVar(&remoteLayers, "remote-layers", 0, "llama backend: layers assigned to each peer GPU (0 = equal share)")
	f.IntVar(&ctxSize, "ctx-size", 16384, "llama backend: context length")
	f.BoolVar(&localOnly, "local-only", false, "llama backend: ignore peer GPUs and run the whole model here (baseline)")
	f.BoolVar(&sigma, "sigma", false, "llama backend: lone-wolf mode, ignore peer GPUs and run everything locally (alias for --local-only)")
	f.StringArrayVar(&llamaArgs, "llama-arg", nil, "llama backend: extra argument for llama-server (repeatable)")
	f.StringSliceVar(&allow, "allow-peer", nil, "llama backend host: peer id allowed to use this GPU (repeatable; required for host unless --allow-any-peer)")
	f.BoolVar(&allowAnyPeer, "allow-any-peer", false, "llama backend host: allow any authenticated peer to use this GPU")
	f.StringSliceVar(&allowHosts, "allow-host", nil, "llama backend client: peer id allowed to serve as a remote GPU host (repeatable)")
	return cmd
}

func runGPUDaemon(ctx context.Context, c *Config, localOnly bool) error {
	gc := c.GPU
	if gc.ModelFile == "" {
		return fmt.Errorf("--gguf (gpu.model_file) is required with --backend llama")
	}
	var client, serve bool
	switch gc.Role {
	case "client":
		client = true
	case "host":
		serve = true
	case "both":
		client, serve = true, true
	default:
		return fmt.Errorf("--role %q: want client, host or both", gc.Role)
	}
	d, err := node.StartGPUDaemon(ctx, node.DaemonConfig{
		Listen: c.Node.ListenAddr, Advertise: c.Node.AdvertiseAddr, Control: c.Node.ControlAddr,
		Bootstrap: c.Node.BootstrapPeers, Insecure: c.Node.Insecure,
	}, node.GPUConfig{
		DataDir: expand(c.DataDir), LlamaBin: expand(gc.LlamaBin), ModelPath: expand(gc.ModelFile),
		Serve: serve, Client: client, Placement: gc.Placement, RemoteLayers: gc.RemoteLayers,
		CtxSize: gc.CtxSize, AllowPeers: gc.AllowPeers, AllowAnyPeer: gc.AllowAnyPeer, AllowHosts: gc.AllowHosts,
		PeerWait: 20 * time.Second, ExtraArgs: gc.LlamaArgs, LocalOnly: localOnly,
	})
	if err != nil {
		return err
	}
	<-ctx.Done()
	d.Stop()
	return nil
}
