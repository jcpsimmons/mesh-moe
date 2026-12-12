// Package cli implements the meshmog command tree.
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

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

type globals struct {
	configPath string
	jsonOut    bool
	verbose    bool
	hub        string
	cfg        *Config
	out        io.Writer
}

// NewRoot builds the command tree.
func NewRoot() *cobra.Command {
	g := &globals{out: os.Stdout}
	root := &cobra.Command{
		Use:   "meshmog",
		Short: "VRAM-maxxing hybrid-MoE inference: dense backbone local, sparse experts across a peer swarm",
		Long: `meshmog keeps a Mixture-of-Experts model's dense backbone (embeddings,
attention, routers, shared experts) on your local box and pools sparse experts
or whole layers across a peer swarm over mutual TLS.

Stop renting cloud APIs like an NPC. Run real GGUFs across your own GPUs
(--backend llama) or larp a full peer swarm on CPU (--backend larping / synthetic).`,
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
	root.PersistentFlags().StringVar(&g.configPath, "config", "~/.meshmog/config.yaml", "config file")
	root.PersistentFlags().BoolVar(&g.jsonOut, "json", false, "machine-readable JSON output")
	root.PersistentFlags().BoolVarP(&g.verbose, "verbose", "v", false, "debug logging")

	root.AddCommand(
		newUp(g),
		newInit(g),
		newDaemon(g),
		newRun(g),
		newCacheCmd(g),
		newFrameCmd(g),
		newBench(g),
		newID(g),
		newGraph(g),
		newChat(g),
		newClanCmd(g),
		newModelsCmd(g),
		newRaidCmd(g),
		newLoadout(g),
		newLicenseCmd(g),
		newEngineCmd(g),
	)
	return root
}

func (g *globals) printJSON(v any) error {
	enc := json.NewEncoder(g.out)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func (g *globals) control() (mogv1.LocalControlServiceClient, func(), error) {
	addr := g.cfg.Node.ControlAddr
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, nil, err
	}
	return mogv1.NewLocalControlServiceClient(conn), func() { conn.Close() }, nil
}

func daemonHint(err error, addr string) error {
	if status.Code(err) != codes.Unavailable {
		return err
	}
	return fmt.Errorf("%w\n(daemon cooked or not running; start it with `meshmog maxx` or `meshmog daemon`; control addr %s)", err, addr)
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
