package cli

import (
	"fmt"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/meshmog/internal/identity"
)

func newID(g *globals) *cobra.Command {
	return &cobra.Command{
		Use:   "id",
		Short: "Print this node's ed25519 peer id (for a GPU host's --allow-peer)",
		Long: `id prints the key-bound peer id this node presents over mutual TLS.
Hand it to a GPU host's --allow-peer so it lets your box hold frame on its VRAM.`,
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
