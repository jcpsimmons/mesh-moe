package cli

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/mesh-moe/internal/identity"
)

func newID(g *globals) *cobra.Command {
	return &cobra.Command{
		Use:   "id",
		Short: "Print this node's peer id (llama backend identity; creates it on first use)",
		Long: `id prints the key-bound peer id the llama-backend daemon presents over mTLS.
Give it to a GPU host's --allow-peer so this node may use that GPU.`,
		RunE: func(*cobra.Command, []string) error {
			id, created, err := identity.LoadOrCreate(expand(g.cfg.DataDir))
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.printJSON(map[string]any{"peer_id": id.ID, "created": created})
			}
			fmt.Fprintln(g.out, id.ID)
			return nil
		},
	}
}
