// Package cli implements the mesh-moe command tree.
package cli

import (
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"

	"github.com/spf13/cobra"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
)

type globals struct {
	configPath string
	jsonOut    bool
	verbose    bool
	cfg        *Config
	out        io.Writer
}

// NewRoot builds the command tree.
func NewRoot() *cobra.Command {
	g := &globals{out: os.Stdout}
	root := &cobra.Command{
		Use:   "mesh-moe",
		Short: "Decentralized hybrid-MoE inference: local dense backbone, swarm-hosted experts",
		Long: `mesh-moe keeps a Mixture-of-Experts model's dense backbone (embeddings,
attention, routers, shared experts) on the local machine and pulls sparse
experts from a peer swarm: either streaming expert weights into a local
two-tier cache (WAN) or shipping hidden states to peers that host them (LAN).`,
		SilenceUsage: true,
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			lvl := slog.LevelInfo
			if g.verbose {
				lvl = slog.LevelDebug
			}
			slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: lvl})))
			c, err := loadConfig(g.configPath)
			if err != nil {
				return err
			}
			g.cfg = c
			return nil
		},
	}
	root.PersistentFlags().StringVar(&g.configPath, "config", "~/.mesh-moe/config.yaml", "config file")
	root.PersistentFlags().BoolVar(&g.jsonOut, "json", false, "machine-readable JSON output")
	root.PersistentFlags().BoolVarP(&g.verbose, "verbose", "v", false, "debug logging")

	cacheCmd := &cobra.Command{Use: "cache", Short: "Inspect the expert cache"}
	cacheCmd.AddCommand(newCacheStatus(g))
	peersCmd := &cobra.Command{Use: "peers", Short: "Inspect swarm peers"}
	peersCmd.AddCommand(newPeersList(g))

	root.AddCommand(newInit(g), newDaemon(g), newRun(g), cacheCmd, peersCmd, newBench(g), newID(g), newGraph(g), newChat(g))
	return root
}

func (g *globals) printJSON(v any) error {
	enc := json.NewEncoder(g.out)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func (g *globals) control() (moev1.LocalControlServiceClient, func(), error) {
	addr := g.cfg.Node.ControlAddr
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, nil, err
	}
	return moev1.NewLocalControlServiceClient(conn), func() { conn.Close() }, nil
}

func daemonHint(err error, addr string) error {
	if status.Code(err) != codes.Unavailable {
		return err
	}
	return fmt.Errorf("%w\n(is the daemon running? start it with `mesh-moe daemon`; control addr %s)", err, addr)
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

func (g *globals) printJSONLine(v any) error {
	return json.NewEncoder(g.out).Encode(v)
}
