package cli

import (
	"context"
	"os/signal"
	"syscall"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/mesh-moe/internal/codec"
	"github.com/jcpsimmons/mesh-moe/internal/node"
)

func newDaemon(g *globals) *cobra.Command {
	var (
		listen, advertise, control, mode string
		bootstrap                        []string
		serve, insecureFlag, tamper      bool
		maxBW                            float64
	)
	cmd := &cobra.Command{
		Use:   "daemon",
		Short: "Run the p2p node: discovery, gRPC expert server, and local control API",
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
			ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
			defer stop()
			d, err := node.StartDaemon(ctx, node.DaemonConfig{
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
				MaxUploadMbps: c.Node.MaxUploadMbps, Insecure: c.Node.Insecure, Tamper: tamper,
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
	f.BoolVar(&tamper, "tamper", false, "serve corrupted data (verification demo only)")
	_ = f.MarkHidden("tamper")
	return cmd
}
