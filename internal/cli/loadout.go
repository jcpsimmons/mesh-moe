package cli

import (
	"fmt"
	"path/filepath"
	"time"

	"github.com/spf13/cobra"
	"google.golang.org/protobuf/encoding/protojson"

	"github.com/jcpsimmons/meshmog/internal/hw"
)

func newLoadout(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "loadout",
		Short: "This machine's hardware and how much memory it can lend",
		Long:  "loadout inspects this machine directly; it does not need the hub.",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			p := hw.Probe()
			p.DiskFree = hw.DiskFree(filepath.Join(expand(g.cfg.DataDir), "models"))
			if g.jsonOut {
				b, err := protojson.MarshalOptions{EmitUnpopulated: true, UseProtoNames: true, Indent: "  "}.Marshal(p)
				if err != nil {
					return err
				}
				_, err = fmt.Fprintln(g.out, string(b))
				return err
			}
			fmt.Fprintf(g.out, "machine  %s/%s, %s, %d cores\n", p.Os, p.Arch, p.Cpu, p.Cores)
			fmt.Fprintf(g.out, "ram      %s\n", gbs(p.RamBytes))
			if len(p.Accelerators) == 0 {
				fmt.Fprintln(g.out, "gpu      none detected (this machine can lead a raid on CPU, slowly)")
			}
			for _, a := range p.Accelerators {
				fmt.Fprintf(g.out, "gpu      %s (%s), %s\n", a.Name, a.Api, gbs(a.MemTotal))
			}
			note := "reserve kept for the desktop and the KV cache"
			if p.Unified {
				note = "unified memory; room left for the OS and apps"
			}
			fmt.Fprintf(g.out, "budget   %s lendable (%s)\n", gbs(p.BudgetBytes), note)
			fmt.Fprintf(g.out, "disk     %s free for models\n", gbs(p.DiskFree))
			if s, _, err := hubQuick(g); err == nil && s.Settings.BudgetGB > 0 {
				fmt.Fprintf(g.out, "hub      sharing %s of it (set in the app)\n", gbs(uint64(s.Settings.BudgetGB*1e9)))
			}
			return nil
		},
	}
	addHubFlag(g, cmd)
	return cmd
}

// hubQuick asks the hub for its state with a short timeout; callers treat
// any error as "no hub".
func hubQuick(g *globals) (*stateView, []byte, error) {
	c := g.hubClient()
	c.http.Timeout = time.Second
	s, raw, err := c.state()
	return s, raw, err
}
