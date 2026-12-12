package cli

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/spf13/cobra"
)

type fitView struct {
	CatalogID string `json:"catalog_id"`
	Model     struct {
		Name    string  `json:"name"`
		MoE     bool    `json:"moe"`
		ActiveB float64 `json:"active_b"`
	} `json:"model"`
	Quant struct {
		Name  string `json:"name"`
		File  string `json:"file"`
		Bytes u64    `json:"bytes"`
	} `json:"quant"`
	Mode   string `json:"mode"` // solo | clan | nofit
	Shares []struct {
		Handle string `json:"handle"`
	} `json:"shares"`
	Short   u64      `json:"short"`
	EstTPS  float64  `json:"est_tps"`
	Tier    string   `json:"tier"`
	Have    []string `json:"have"`
	Missing []string `json:"missing"`
}

type tierList struct {
	Fits  []fitView `json:"fits"`
	Local []struct {
		Name        string `json:"name"`
		File        string `json:"file"`
		Fingerprint string `json:"fingerprint"`
		Bytes       u64    `json:"bytes"`
		MoE         bool   `json:"moe"`
		InCatalog   bool   `json:"in_catalog"`
	} `json:"local"`
	Ctx int `json:"ctx"`
}

func newModelsCmd(g *globals) *cobra.Command {
	var all bool
	cmd := &cobra.Command{
		Use:   "models",
		Short: "Tier list: which models this clan can run, and how",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			c := g.hubClient()
			raw, err := c.call("GET", "/api/tierlist", nil)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			var tl tierList
			if err := json.Unmarshal(raw, &tl); err != nil {
				return fmt.Errorf("unexpected reply from hub: %w", err)
			}
			self := ""
			if s, _, err := c.state(); err == nil {
				self = s.PeerID
			}
			printTierList(g, &tl, self, all)
			return nil
		},
	}
	addHubFlag(g, cmd)
	cmd.Flags().BoolVar(&all, "all", false, "list every model, not just the top of each group")
	cmd.AddCommand(newModelsPull(g))
	return cmd
}

func printTierList(g *globals, tl *tierList, self string, all bool) {
	groups := []struct{ mode, title string }{
		{"clan", "runs once the clan pools memory"},
		{"solo", "fits on this machine alone"},
		{"nofit", "out of reach for now"},
	}
	fmt.Fprintf(g.out, "context %d tokens\n", tl.Ctx)
	for _, grp := range groups {
		var rows []fitView
		for _, f := range tl.Fits {
			if f.Mode == grp.mode {
				rows = append(rows, f)
			}
		}
		if len(rows) == 0 {
			continue
		}
		more := 0
		limit := 10
		if grp.mode == "nofit" {
			limit = 5
		}
		if !all && len(rows) > limit {
			more, rows = len(rows)-limit, rows[:limit]
		}
		fmt.Fprintf(g.out, "\n%s\n", grp.title)
		tw := g.table()
		fmt.Fprintln(tw, "TIER\tMODEL\tQUANT\tSIZE\tSPEED\tHOW IT RUNS\tON DISK\tID")
		for _, f := range rows {
			tier, speed, how, disk := f.Tier, "", "", ""
			switch f.Mode {
			case "solo":
				how = "solo"
			case "clan":
				var hs []string
				for _, s := range f.Shares {
					hs = append(hs, s.Handle)
				}
				how = "clan: " + strings.Join(hs, " + ")
			default:
				tier, how = "-", "needs "+gbs(uint64(f.Short))+" more"
			}
			if f.Mode != "nofit" {
				speed = "~" + tokps(f.EstTPS)
				switch {
				case len(f.Missing) == 0:
					disk = "yes"
				case contains(f.Have, self):
					disk = fmt.Sprintf("yes, %d need it", len(f.Missing))
				default:
					disk = "no"
				}
			}
			name := f.Model.Name
			if f.Model.MoE && f.Model.ActiveB > 0 {
				name += fmt.Sprintf(" (%gB active)", f.Model.ActiveB)
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", tier, name, f.Quant.Name, gbs(uint64(f.Quant.Bytes)), speed, how, disk, f.CatalogID)
		}
		tw.Flush()
		if more > 0 {
			fmt.Fprintf(g.out, "  ...and %d more (--all)\n", more)
		}
	}
	var local []int
	for i, l := range tl.Local {
		if !l.InCatalog {
			local = append(local, i)
		}
	}
	if len(local) > 0 {
		fmt.Fprintln(g.out, "\nother models on this machine")
		tw := g.table()
		fmt.Fprintln(tw, "MODEL\tSIZE\tFINGERPRINT")
		for _, i := range local {
			l := tl.Local[i]
			fmt.Fprintf(tw, "%s\t%s\t%s\n", l.Name, gbs(uint64(l.Bytes)), l.Fingerprint)
		}
		tw.Flush()
	}
	fmt.Fprintln(g.out, "\nfetch one: meshmog models pull <id>    run one: meshmog raid start <id>")
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

func newModelsPull(g *globals) *cobra.Command {
	var detach, noClan bool
	cmd := &cobra.Command{
		Use:     "pull <id:quant>",
		Short:   "Download a catalog model here and ask clanmates who will hold part of it to fetch theirs",
		Example: "  meshmog models pull gpt-oss-20b:MXFP4",
		Args:    cobra.ExactArgs(1),
		RunE: func(_ *cobra.Command, args []string) error {
			if !strings.Contains(args[0], ":") {
				return fmt.Errorf("use the catalog id with its quant, like gpt-oss-20b:MXFP4 (see `meshmog models`)")
			}
			req := map[string]any{"catalog_id": args[0]}
			if noClan {
				req["clan"] = false
			}
			c := g.hubClient()
			raw, err := c.call("POST", "/api/models/download", req)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			var r struct {
				Download  downloadView      `json:"download"`
				Clanmates map[string]string `json:"clanmates"`
			}
			if err := json.Unmarshal(raw, &r); err != nil {
				return err
			}
			if len(r.Clanmates) > 0 {
				fmt.Fprintf(g.out, "asked %d clanmate(s) to fetch it too\n", len(r.Clanmates))
			}
			if r.Download.State == "ready" {
				fmt.Fprintf(g.out, "%s is already on this machine\n", r.Download.File)
				return nil
			}
			fmt.Fprintf(g.out, "downloading %s\n", r.Download.File)
			if detach {
				return nil
			}
			return waitDownload(g, c, r.Download.File)
		},
	}
	cmd.Flags().BoolVar(&detach, "detach", false, "return without waiting for the download")
	cmd.Flags().BoolVar(&noClan, "no-clan", false, "do not ask clanmates to download it")
	return cmd
}

func waitDownload(g *globals, c *hubClient, file string) error {
	tty := false
	if st, err := os.Stdout.Stat(); err == nil {
		tty = st.Mode()&os.ModeCharDevice != 0
	}
	lastPct := -1
	for {
		s, _, err := c.state()
		if err != nil {
			return err
		}
		var d *downloadView
		for i := range s.Downloads {
			if s.Downloads[i].File == file {
				d = &s.Downloads[i]
			}
		}
		if d == nil {
			return fmt.Errorf("the hub lost track of %s", file)
		}
		switch d.State {
		case "ready":
			if tty {
				fmt.Fprint(g.out, "\r\033[K")
			}
			fmt.Fprintf(g.out, "done: %s (%s)\n", file, gbs(uint64(d.Bytes)))
			return nil
		case "error":
			return fmt.Errorf("download failed: %s", d.Error)
		case "cancelled":
			return fmt.Errorf("download was cancelled")
		}
		pct := 0
		if d.Bytes > 0 {
			pct = int(100 * uint64(d.Done) / uint64(d.Bytes))
		}
		line := fmt.Sprintf("%3d%%  %s of %s  %.0f MB/s", pct, gbs(uint64(d.Done)), gbs(uint64(d.Bytes)), d.BPS/1e6)
		if d.State == "verifying" {
			line = "verifying checksum"
		}
		if tty {
			fmt.Fprintf(g.out, "\r\033[K%s", line)
		} else if pct/10 != lastPct/10 || d.State == "verifying" {
			fmt.Fprintln(g.out, line)
		}
		lastPct = pct
		time.Sleep(time.Second)
	}
}
