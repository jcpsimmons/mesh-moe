package cli

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"
)

// gbs formats bytes in decimal GB, like the browser app.
func gbs(b uint64) string {
	g := float64(b) / 1e9
	if g >= 100 {
		return fmt.Sprintf("%.0f GB", g)
	}
	return fmt.Sprintf("%.1f GB", g)
}

func (g *globals) table() *tabwriter.Writer {
	return tabwriter.NewWriter(g.out, 0, 4, 2, ' ', 0)
}

// dumpJSON writes a raw hub reply, indented.
func (g *globals) dumpJSON(b json.RawMessage) error {
	var buf bytes.Buffer
	if json.Indent(&buf, b, "", "  ") != nil {
		buf.Reset()
		buf.Write(b)
	}
	buf.WriteByte('\n')
	_, err := g.out.Write(buf.Bytes())
	return err
}

func tokps(f float64) string {
	if f >= 10 {
		return fmt.Sprintf("%.0f tok/s", f)
	}
	return fmt.Sprintf("%.1f tok/s", f)
}

func machineLabel(m memberRow) string {
	hw := m.Member.HW
	if len(hw.Accelerators) == 0 {
		return strings.TrimSpace(hw.CPU) + " (cpu)"
	}
	name := m.Accel
	if name == "" {
		name = hw.Accelerators[0].Name
	}
	return name + " (" + hw.Accelerators[0].API + ")"
}

func memTotal(m memberRow) uint64 {
	var t uint64
	for _, a := range m.Member.HW.Accelerators {
		t += uint64(a.MemTotal)
	}
	return t
}

func printClan(g *globals, s *stateView) {
	if s.Clan == nil {
		fmt.Fprintln(g.out, "not in a clan.")
		fmt.Fprintln(g.out, "  create one: meshmog clan create <name>")
		fmt.Fprintln(g.out, "  or join:    meshmog clan join <invite-code>")
		return
	}
	role := "member"
	if s.Clan.Founder {
		role = "founder"
	}
	fmt.Fprintf(g.out, "clan    %s (%d seats, you are %s)\n", s.Clan.Name, s.Clan.Seats, role)
	fmt.Fprintf(g.out, "pooled  %s lendable right now\n", gbs(uint64(s.Pooled)))
	if s.Clan.Mismatch {
		fmt.Fprintln(g.out, "warning: clanmates run a different llama.cpp build; run `meshmog engine install` on every machine")
	}
	fmt.Fprintln(g.out)
	tw := g.table()
	fmt.Fprintln(tw, "NAME\tSTATUS\tMACHINE\tMEMORY\tLENDS\tMODELS\tRTT")
	for _, m := range s.Members {
		name := m.Member.Handle
		if m.Self {
			name += " (you)"
		}
		status := "online"
		switch {
		case !m.Online:
			status = "offline"
		case !m.Verified:
			status = "unverified"
		}
		lends := gbs(uint64(m.Member.HW.BudgetBytes))
		if !m.Member.Sharing {
			lends = "not sharing"
		}
		if !m.Online {
			lends = "-"
		}
		ready := 0
		for _, x := range m.Member.Models {
			if x.State == "ready" {
				ready++
			}
		}
		rtt := ""
		if !m.Self && m.Online {
			rtt = fmt.Sprintf("%.0f ms", m.RTTms)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%d\t%s\n", name, status, machineLabel(m), gbs(memTotal(m)), lends, ready, rtt)
	}
	tw.Flush()
	fmt.Fprintln(g.out)
	printRaidLine(g, s)
}

func printRaidLine(g *globals, s *stateView) {
	switch {
	case s.Raid != nil && s.Raid.Name != "":
		fmt.Fprintf(g.out, "raid    %s, %s", s.Raid.Name, s.Raid.State)
		if s.Raid.TokensPerSec > 0 {
			fmt.Fprintf(g.out, ", %s", tokps(s.Raid.TokensPerSec))
		}
		fmt.Fprintln(g.out)
	case s.Remote != nil:
		fmt.Fprintf(g.out, "raid    %s, led by %s, %s\n", s.Remote.Raid.Name, s.Remote.Handle, s.Remote.Raid.State)
	default:
		fmt.Fprintln(g.out, "raid    none running (meshmog raid start <model>)")
	}
}

// clanReply prints the state a clan mutation returned.
func (g *globals) clanReply(raw json.RawMessage, verb string) error {
	if g.jsonOut {
		return g.dumpJSON(raw)
	}
	var s stateView
	if err := json.Unmarshal(raw, &s); err != nil {
		return err
	}
	if s.Clan == nil {
		fmt.Fprintln(g.out, verb)
		return nil
	}
	fmt.Fprintf(g.out, "%s %q\n\n", verb, s.Clan.Name)
	printClan(g, &s)
	return nil
}

func newClanCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "clan",
		Short: "Manage your clan through the running hub",
		Long:  "clan talks to the hub started by `meshmog up`. Nothing here works until the hub is running.",
	}
	addHubFlag(g, cmd)

	cmd.AddCommand(&cobra.Command{
		Use:   "status",
		Short: "Show the clan roster, what each machine lends and the pooled memory",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			s, raw, err := g.hubClient().state()
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			printClan(g, s)
			return nil
		},
	})

	var handle string
	create := &cobra.Command{
		Use:   "create <name>",
		Short: "Start a new clan with this machine as founder",
		Args:  cobra.ExactArgs(1),
		RunE: func(_ *cobra.Command, args []string) error {
			raw, err := g.hubClient().call("POST", "/api/clan/create", map[string]string{"name": args[0], "handle": handle})
			if err != nil {
				return err
			}
			return g.clanReply(raw, "created clan")
		},
	}
	create.Flags().StringVar(&handle, "handle", "", "name your clanmates see for this machine")
	cmd.AddCommand(create)

	join := &cobra.Command{
		Use:   "join <invite-code>",
		Short: "Join a clan with an invite code from a friend",
		Args:  cobra.ExactArgs(1),
		RunE: func(_ *cobra.Command, args []string) error {
			raw, err := g.hubClient().call("POST", "/api/clan/join", map[string]string{"invite": args[0], "handle": handle})
			if err != nil {
				return err
			}
			return g.clanReply(raw, "joined clan")
		},
	}
	join.Flags().StringVar(&handle, "handle", "", "name your clanmates see for this machine")
	cmd.AddCommand(join)

	cmd.AddCommand(&cobra.Command{
		Use:   "invite",
		Short: "Print an invite code for a friend",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			raw, err := g.hubClient().call("GET", "/api/clan/invite", nil)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			var r struct {
				Invite string   `json:"invite"`
				Addrs  []string `json:"addrs"`
			}
			if err := json.Unmarshal(raw, &r); err != nil {
				return err
			}
			fmt.Fprintln(g.out, r.Invite)
			fmt.Fprintf(os.Stderr, "friends run: meshmog clan join <code>\nit reaches this machine at %s; treat it like a password\n", strings.Join(r.Addrs, " or "))
			return nil
		},
	})

	var yes bool
	leave := &cobra.Command{
		Use:   "leave",
		Short: "Leave the clan; this machine stops lending its GPU",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			c := g.hubClient()
			s, _, err := c.state()
			if err != nil {
				return err
			}
			if s.Clan == nil {
				return fmt.Errorf("not in a clan")
			}
			if !yes && !confirm(fmt.Sprintf("Leave %q? You need a new invite to come back.", s.Clan.Name)) {
				return fmt.Errorf("cancelled")
			}
			raw, err := c.call("POST", "/api/clan/leave", nil)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			fmt.Fprintf(g.out, "left clan %q\n", s.Clan.Name)
			return nil
		},
	}
	leave.Flags().BoolVarP(&yes, "yes", "y", false, "do not ask for confirmation")
	cmd.AddCommand(leave)
	return cmd
}

func confirm(q string) bool {
	fmt.Fprintf(os.Stderr, "%s [y/N] ", q)
	line, _ := bufio.NewReader(os.Stdin).ReadString('\n')
	line = strings.ToLower(strings.TrimSpace(line))
	return line == "y" || line == "yes"
}

func newRaidCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "raid",
		Short: "Run one model across the clan",
		Long: `raid starts, stops and inspects the model this machine leads. Every clan
member can then use it at http://127.0.0.1:9440/v1.`,
	}
	addHubFlag(g, cmd)

	var solo, detach bool
	var ctx int
	start := &cobra.Command{
		Use:   "start <id-or-fingerprint>",
		Short: "Start a raid with a model that is on this machine",
		Long: `start takes a catalog id such as gpt-oss-20b:MXFP4 (see ` + "`meshmog models`" + `) or the
fingerprint of a local GGUF. The model must already be on this machine;
fetch it first with ` + "`meshmog models pull`" + `.`,
		Args: cobra.ExactArgs(1),
		RunE: func(_ *cobra.Command, args []string) error {
			req := map[string]any{"solo": solo}
			if strings.Contains(args[0], ":") {
				req["catalog_id"] = args[0]
			} else {
				req["fingerprint"] = args[0]
			}
			if ctx > 0 {
				req["ctx"] = ctx
			}
			c := g.hubClient()
			raw, err := c.call("POST", "/api/raid/start", req)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			var s stateView
			if err := json.Unmarshal(raw, &s); err != nil {
				return err
			}
			name := args[0]
			if s.Raid != nil && s.Raid.Name != "" {
				name = s.Raid.Name
			}
			fmt.Fprintf(g.out, "starting raid: %s\n", name)
			if detach {
				return nil
			}
			return waitRaid(g, c)
		},
	}
	start.Flags().BoolVar(&solo, "solo", false, "use this machine only, never clanmates")
	start.Flags().IntVar(&ctx, "ctx", 0, "context size in tokens (default: the app setting)")
	start.Flags().BoolVar(&detach, "detach", false, "return without waiting for the model to load")
	cmd.AddCommand(start)

	cmd.AddCommand(&cobra.Command{
		Use:   "stop",
		Short: "Stop the raid this machine leads",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			raw, err := g.hubClient().call("POST", "/api/raid/stop", nil)
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			fmt.Fprintln(g.out, "raid stopped")
			return nil
		},
	})

	cmd.AddCommand(&cobra.Command{
		Use:   "status",
		Short: "Show the running raid and where its layers live",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			s, raw, err := g.hubClient().state()
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			printRaid(g, s)
			return nil
		},
	})
	return cmd
}

// waitRaid follows the raid until it is ready, stuck or failed.
func waitRaid(g *globals, c *hubClient) error {
	last := ""
	deadline := time.Now().Add(30 * time.Minute)
	for time.Now().Before(deadline) {
		s, _, err := c.state()
		if err != nil {
			return err
		}
		r := s.Raid
		if r == nil {
			return fmt.Errorf("the raid went away")
		}
		line := r.State
		if r.Detail != "" {
			line += ": " + r.Detail
		}
		if line != last {
			fmt.Fprintln(g.out, line)
			last = line
		}
		switch r.State {
		case "ready", "generating":
			fmt.Fprintf(g.out, "api  %s\n", s.API)
			return nil
		case "error":
			return fmt.Errorf("raid failed: %s", r.Detail)
		case "waiting":
			return fmt.Errorf("raid is waiting for clan memory; check `meshmog clan status`")
		}
		time.Sleep(2 * time.Second)
	}
	return fmt.Errorf("timed out waiting for the raid; it keeps loading in the hub")
}

func printRaid(g *globals, s *stateView) {
	r := s.Raid
	handle := ""
	if r == nil && s.Remote != nil {
		r, handle = &s.Remote.Raid, s.Remote.Handle
	}
	if r == nil || r.Name == "" {
		fmt.Fprintln(g.out, "no raid running. Start one: meshmog raid start <model>")
		return
	}
	title := "raid  " + r.Name + ", " + r.State
	if handle != "" {
		title += ", led by " + handle
	}
	fmt.Fprintln(g.out, title)
	if r.Detail != "" {
		fmt.Fprintf(g.out, "  %s\n", r.Detail)
	}
	if r.TokensPerSec > 0 {
		fmt.Fprintf(g.out, "  %s decode, %s prefill, %d tokens so far\n", tokps(r.TokensPerSec), tokps(r.PromptPerSec), r.TokensTotal)
	}
	meta := fmt.Sprintf("  placement %s, slots %d", r.Placement, r.Slots)
	if r.StartedUnix > 0 {
		meta += ", up " + time.Since(time.Unix(int64(r.StartedUnix), 0)).Round(time.Second).String()
	}
	fmt.Fprintln(g.out, meta)
	if len(s.RaidPlan) > 0 && handle == "" {
		tw := g.table()
		for _, p := range s.RaidPlan {
			fmt.Fprintf(tw, "  %s\tlayers %s\t%s\n", p.Handle, p.Layers, gbs(uint64(p.Bytes)))
		}
		tw.Flush()
	}
	fmt.Fprintf(g.out, "  api %s\n", s.API)
}

func newLicenseCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{Use: "license", Short: "Pro license for the clan"}
	addHubFlag(g, cmd)
	cmd.AddCommand(&cobra.Command{
		Use:   "set <token>",
		Short: "Install a Pro license token (it reaches clanmates within seconds)",
		Args:  cobra.ExactArgs(1),
		RunE: func(_ *cobra.Command, args []string) error {
			raw, err := g.hubClient().call("POST", "/api/license", map[string]string{"token": args[0]})
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			var s stateView
			if err := json.Unmarshal(raw, &s); err != nil {
				return err
			}
			printLicense(g, &s)
			return nil
		},
	})
	cmd.AddCommand(&cobra.Command{
		Use:   "status",
		Short: "Show the active license",
		Args:  cobra.NoArgs,
		RunE: func(*cobra.Command, []string) error {
			s, raw, err := g.hubClient().state()
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.dumpJSON(raw)
			}
			printLicense(g, s)
			return nil
		},
	})
	return cmd
}

func printLicense(g *globals, s *stateView) {
	if s.Pro == nil {
		fmt.Fprintln(g.out, "no Pro license (free tier: one request at a time)")
		return
	}
	fmt.Fprintf(g.out, "Pro active for %s, %d machines, until %s\n", s.Pro.Email, s.Pro.Seats,
		time.Unix(s.Pro.Expires, 0).UTC().Format("2006-01-02"))
}
