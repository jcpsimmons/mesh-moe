package cli

import (
	"context"
	"fmt"
	"text/tabwriter"
	"time"

	"github.com/spf13/cobra"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func newCacheCmd(g *globals) *cobra.Command {
	var layer, top int
	run := func(cmd *cobra.Command, _ []string) error {
		return runCacheStatus(g, layer, top)
	}
	cmd := &cobra.Command{
		Use:     "cache",
		Aliases: []string{"vram"},
		Short:   "Inspect the two-tier VRAM/RAM expert cache and high-IQ lookahead predictor",
		RunE:    run,
	}
	cmd.Flags().IntVar(&layer, "layer", -1, "only this layer (-1 = all)")
	cmd.Flags().IntVar(&top, "top", 10, "hottest experts to list")
	cmd.AddCommand(newCacheStatus(g))
	return cmd
}

func newCacheStatus(g *globals) *cobra.Command {
	var layer, top int
	cmd := &cobra.Command{
		Use:   "status",
		Short: "Show expert cache hit rate, tier usage, unc evictions, and hottest experts",
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runCacheStatus(g, layer, top)
		},
	}
	cmd.Flags().IntVar(&layer, "layer", -1, "only this layer (-1 = all)")
	cmd.Flags().IntVar(&top, "top", 10, "hottest experts to list")
	return cmd
}

func runCacheStatus(g *globals, layer, top int) error {
	cl, closeFn, err := g.control()
	if err != nil {
		return err
	}
	defer closeFn()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	r, err := cl.CacheStatus(ctx, &mogv1.CacheStatusRequest{Layer: int32(layer), Top: uint32(top)})
	if err != nil {
		return daemonHint(err, g.cfg.Node.ControlAddr)
	}
	if g.jsonOut {
		return g.printJSON(r)
	}
	tot := r.GetHits() + r.GetMisses()
	hr := 0.0
	if tot > 0 {
		hr = 100 * float64(r.GetHits()) / float64(tot)
	}
	fmt.Fprintf(g.out, "hit rate    %.1f%% (%d hits / %d lookups)\n", hr, r.GetHits(), tot)
	fmt.Fprintf(g.out, "hot (VRAM)  %s / %s, %d experts\n", human(r.GetHotBytes()), human(r.GetHotCapacity()), r.GetHotEntries())
	fmt.Fprintf(g.out, "warm (RAM)  %s / %s, %d experts\n", human(r.GetWarmBytes()), human(r.GetWarmCapacity()), r.GetWarmEntries())
	fmt.Fprintf(g.out, "movement    %d promotions, %d demotions, %d evictions (unc)\n", r.GetPromotions(), r.GetDemotions(), r.GetEvictions())
	fmt.Fprintf(g.out, "prefetch    %d issued, %d used, %d dropped (queue full)\n", r.GetPrefetchIssued(), r.GetPrefetchUseful(), r.GetPrefetchDropped())
	if r.GetPredictorTotal() > 0 {
		fmt.Fprintf(g.out, "predictor   %.1f%% high-IQ lookahead hit on L+1 (%d/%d)\n", 100*float64(r.GetPredictorHits())/float64(r.GetPredictorTotal()), r.GetPredictorHits(), r.GetPredictorTotal())
	}
	fmt.Fprintln(g.out)
	tw := tabwriter.NewWriter(g.out, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "LAYER\tEXPERT\tHITS\tTIER")
	for _, h := range r.GetTopExperts() {
		fmt.Fprintf(tw, "%d\t%d\t%d\t%s\n", h.GetLayerId(), h.GetExpertId(), h.GetHits(), h.GetTier())
	}
	return tw.Flush()
}

func newFrameCmd(g *globals) *cobra.Command {
	var sortBy string
	cmd := &cobra.Command{
		Use:     "frame",
		Aliases: []string{"peers", "chads"},
		Short:   "Hold frame: list swarm peers with RTT, bandwidth, trust, aura tier, and glowie audits",
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPeersList(g, sortBy)
		},
	}
	cmd.Flags().StringVar(&sortBy, "sort", "rtt", "rtt | bandwidth | experts")
	cmd.AddCommand(newPeersList(g))
	return cmd
}

func newPeersList(g *globals) *cobra.Command {
	var sortBy string
	cmd := &cobra.Command{
		Use:   "list",
		Short: "List known peers with RTT, bandwidth, advertised experts, trust, and aura tier",
		RunE: func(cmd *cobra.Command, _ []string) error {
			return runPeersList(g, sortBy)
		},
	}
	cmd.Flags().StringVar(&sortBy, "sort", "rtt", "rtt | bandwidth | experts")
	return cmd
}

func peerAuraTier(p *mogv1.PeerInfo) string {
	if p.GetBlacklisted() {
		return "COOKED (glowie)"
	}
	switch t := p.GetTrust(); {
	case t >= 0.95:
		return "gigachad"
	case t >= 0.80:
		return "chad"
	case t >= 0.50:
		return "mid"
	default:
		return "chopped"
	}
}

func runPeersList(g *globals, sortBy string) error {
	cl, closeFn, err := g.control()
	if err != nil {
		return err
	}
	defer closeFn()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	r, err := cl.ListPeers(ctx, &mogv1.ListPeersRequest{Sort: sortBy})
	if err != nil {
		return daemonHint(err, g.cfg.Node.ControlAddr)
	}
	if g.jsonOut {
		return g.printJSON(r)
	}
	tw := tabwriter.NewWriter(g.out, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "PEER\tADDR\tRTT\tBW\tEXPERTS\tRANGES\tTRUST\tAURA\tAUDITS")
	for _, p := range r.GetPeers() {
		id := p.GetPeerId()
		if len(id) > 14 {
			id = id[:14] + "…"
		}
		trust := fmt.Sprintf("%.2f", p.GetTrust())
		if p.GetBlacklisted() {
			trust = "BANNED"
		}
		bw := "-"
		if p.GetBandwidthMbps() > 0 {
			bw = fmt.Sprintf("%.0f Mb/s", p.GetBandwidthMbps())
		}
		fmt.Fprintf(tw, "%s\t%s\t%.2f ms\t%s\t%d\t%s\t%s\t%s\t%d/%d\n", id, p.GetAddr(), p.GetRttMs(), bw,
			p.GetExpertCount(), p.GetExpertRanges(), trust, peerAuraTier(p), p.GetAuditsPassed(), p.GetAuditsPassed()+p.GetAuditsFailed())
	}
	return tw.Flush()
}
