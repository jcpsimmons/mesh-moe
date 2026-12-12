package cli

import (
	"context"
	"fmt"
	"math/rand/v2"
	"sort"
	"sync"
	"time"

	"github.com/spf13/cobra"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

type benchReport struct {
	Mode            string  `json:"mode"`
	Requests        int     `json:"requests"`
	Concurrency     int     `json:"concurrency"`
	PromptLen       int     `json:"prompt_len"`
	GenLen          int     `json:"gen_len"`
	WallSeconds     float64 `json:"wall_seconds"`
	TokensPerSecond float64 `json:"tokens_per_second"`
	LatencyP50ms    float64 `json:"latency_p50_ms"`
	LatencyP95ms    float64 `json:"latency_p95_ms"`
	LatencyMaxms    float64 `json:"latency_max_ms"`
	CacheHitRate    float64 `json:"cache_hit_rate"`
	BytesFetched    uint64  `json:"bytes_fetched"`
	RemoteCalls     uint64  `json:"remote_calls"`
	PrefetchIssued  uint64  `json:"prefetch_issued"`
	PrefetchUsed    uint64  `json:"prefetch_used"`
	Errors          int     `json:"errors"`
}

func newBench(g *globals) *cobra.Command {
	var conc, promptLen, genLen, requests, depth int
	var mode string
	cmd := &cobra.Command{
		Use:     "ratio",
		Aliases: []string{"bench", "mogcheck"},
		Short:   "Ratio benchmark: single-stream latency and concurrent throughput against the swarm",
		RunE: func(cmd *cobra.Command, _ []string) error {
			cl, closeFn, err := g.control()
			if err != nil {
				return err
			}
			defer closeFn()
			if requests <= 0 {
				requests = conc * 2
			}
			const alpha = "abcdefghijklmnopqrstuvwxyz      "
			mkPrompt := func(seed uint64) string {
				r := rand.New(rand.NewPCG(seed, 7))
				b := make([]byte, promptLen)
				for i := range b {
					b[i] = alpha[r.IntN(len(alpha))]
				}
				return string(b)
			}
			var (
				mu                                        sync.Mutex
				lats                                      []float64
				rep                                       = benchReport{Mode: normMode(mode), Requests: requests, Concurrency: conc, PromptLen: promptLen, GenLen: genLen}
				hits, lookups, tokens, pfIssued, pfUseful uint64
				wg                                        sync.WaitGroup
				sem                                       = make(chan struct{}, conc)
			)
			snap := func() (uint64, uint64) {
				ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
				defer cancel()
				r, err := cl.CacheStatus(ctx, &mogv1.CacheStatusRequest{Layer: -1, Top: 1})
				if err != nil {
					return 0, 0
				}
				return r.GetPrefetchIssued(), r.GetPrefetchUseful()
			}
			i0, u0 := snap()
			t0 := time.Now()
			for i := 0; i < requests; i++ {
				wg.Add(1)
				sem <- struct{}{}
				go func() {
					defer wg.Done()
					defer func() { <-sem }()
					ts := time.Now()
					res, err := generate(context.Background(), cl, mkPrompt(uint64(i)), normMode(mode), depth, genLen, nil)
					mu.Lock()
					defer mu.Unlock()
					if err != nil {
						rep.Errors++
						if rep.Errors == 1 {
							fmt.Fprintln(cmd.ErrOrStderr(), daemonHint(err, g.cfg.Node.ControlAddr))
						}
						return
					}
					s := res.Stats
					lats = append(lats, float64(time.Since(ts).Microseconds())/1000)
					hits += s.GetCacheHits()
					lookups += s.GetCacheHits() + s.GetCacheMisses()
					tokens += uint64(s.GetPromptTokens() + s.GetGeneratedTokens())
					rep.BytesFetched += s.GetBytesFetched()
					rep.RemoteCalls += s.GetRemoteCalls()
				}()
			}
			wg.Wait()
			rep.WallSeconds = time.Since(t0).Seconds()
			i1, u1 := snap()
			pfIssued, pfUseful = i1-i0, u1-u0
			rep.TokensPerSecond = float64(tokens) / rep.WallSeconds
			if len(lats) > 0 {
				sort.Float64s(lats)
				pct := func(p float64) float64 { return lats[min(len(lats)-1, int(p*float64(len(lats))))] }
				rep.LatencyP50ms, rep.LatencyP95ms, rep.LatencyMaxms = pct(0.5), pct(0.95), lats[len(lats)-1]
			}
			if lookups > 0 {
				rep.CacheHitRate = float64(hits) / float64(lookups)
			}
			rep.PrefetchIssued, rep.PrefetchUsed = pfIssued, pfUseful
			if g.jsonOut {
				return g.printJSON(rep)
			}
			fmt.Fprintf(g.out, "mode %s | %d requests x (%d prompt + %d gen) @ concurrency %d\n", rep.Mode, requests, promptLen, genLen, conc)
			fmt.Fprintf(g.out, "throughput  %.1f tok/s over %.2fs\n", rep.TokensPerSecond, rep.WallSeconds)
			fmt.Fprintf(g.out, "latency     p50 %.0f ms  p95 %.0f ms  max %.0f ms (per request)\n", rep.LatencyP50ms, rep.LatencyP95ms, rep.LatencyMaxms)
			fmt.Fprintf(g.out, "cache       %.1f%% hit, %s fetched, %d remote calls\n", 100*rep.CacheHitRate, human(rep.BytesFetched), rep.RemoteCalls)
			fmt.Fprintf(g.out, "prefetch    %d issued, %d demand hits served by a prefetch\n", pfIssued, pfUseful)
			if rep.Errors > 0 {
				fmt.Fprintf(g.out, "errors      %d\n", rep.Errors)
			}
			return nil
		},
	}
	f := cmd.Flags()
	f.IntVar(&conc, "concurrency", 1, "requests in flight (1 = single-stream latency)")
	f.IntVar(&promptLen, "prompt-len", 32, "prompt length in tokens (bytes)")
	f.IntVar(&genLen, "gen-len", 32, "tokens to generate per request")
	f.IntVar(&requests, "requests", 0, "total requests (default 2 x concurrency)")
	f.IntVar(&depth, "prefetch-depth", 2, "lookahead layers (0 disables)")
	f.StringVar(&mode, "mode", "stream", "stream | remote | hybrid")
	return cmd
}
