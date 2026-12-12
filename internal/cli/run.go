package cli

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/spf13/cobra"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func normMode(m string) string {
	switch m {
	case "stream", "weight_stream":
		return "stream"
	case "remote", "remote_exec":
		return "remote"
	}
	return m
}

func newRun(g *globals) *cobra.Command {
	var (
		prompt, mode, execMode, promptFile string
		depth, maxTokens, concurrency      int
	)
	cmd := &cobra.Command{
		Use:     "mog",
		Aliases: []string{"run"},
		Short:   "Run inference across the swarm: stream, remote, hybrid, or batch",
		Long: `mog (alias: run) streams tokens from the local meshmog daemon.

--mode stream   pull missing expert weights into the local cache (WAN default)
--mode remote   send hidden states to peers hosting the experts (LAN)
--mode hybrid   remote-exec on low-RTT gigachad peers, stream from the rest
--mode batch    queue prompts (--prompt-file or stdin, one per line) and run
                them --concurrency at a time; emits JSON lines.

With --backend synthetic (or larping) the weights are random, so the output
text is pure schizo noise: what mog demonstrates is the data path (cache hits,
streamed bytes, remote calls). With --backend llama it is a real GGUF model,
and --mode is ignored because placement is fixed at daemon startup.`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			cl, closeFn, err := g.control()
			if err != nil {
				return err
			}
			defer closeFn()
			reqMode := ""
			if cmd.Flags().Changed("mode") {
				reqMode = normMode(mode)
			}
			reqDepth := -1
			if cmd.Flags().Changed("prefetch-depth") {
				reqDepth = depth
			}
			if mode == "batch" {
				batchMode := ""
				if cmd.Flags().Changed("exec-mode") {
					batchMode = normMode(execMode)
				}
				return runBatch(g, cl, promptFile, prompt, batchMode, reqDepth, maxTokens, concurrency)
			}
			if prompt == "" {
				return fmt.Errorf("--prompt is required")
			}
			return runOne(g, cl, prompt, reqMode, reqDepth, maxTokens)
		},
	}
	f := cmd.Flags()
	f.StringVarP(&prompt, "prompt", "p", "", "prompt text")
	f.StringVar(&mode, "mode", "stream", "stream | remote | hybrid | batch")
	f.StringVar(&execMode, "exec-mode", "stream", "execution mode for each prompt in batch mode")
	f.StringVar(&promptFile, "prompt-file", "", "batch mode: file with one prompt per line (default stdin)")
	f.IntVar(&depth, "prefetch-depth", 2, "lookahead layers for expert prefetch (0 disables)")
	f.IntVar(&maxTokens, "max-tokens", 32, "tokens to generate")
	f.IntVar(&concurrency, "concurrency", 4, "batch mode: prompts in flight")
	return cmd
}

func prefetchArg(d int) uint32 {
	if d < 0 {
		return 0 // node config default
	}
	if d == 0 {
		return 0xffffffff // explicit "off"
	}
	return uint32(d)
}

type genOut struct {
	Prompt string               `json:"prompt"`
	Text   string               `json:"text"`
	Stats  *mogv1.GenerateStats `json:"stats"`
	Error  string               `json:"error,omitempty"`
}

func generate(ctx context.Context, cl mogv1.LocalControlServiceClient, prompt, mode string, depth, maxTokens int, onTok func(string)) (*genOut, error) {
	st, err := cl.Generate(ctx, &mogv1.GenerateRequest{Prompt: prompt, Mode: mode, MaxTokens: uint32(maxTokens), PrefetchDepth: prefetchArg(depth)})
	if err != nil {
		return nil, err
	}
	out := &genOut{Prompt: prompt}
	var sb strings.Builder
	for {
		ev, err := st.Recv()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if ev.GetDone() {
			out.Stats = ev.GetStats()
			break
		}
		sb.WriteString(ev.GetText())
		if onTok != nil {
			onTok(ev.GetText())
		}
	}
	out.Text = sb.String()
	return out, nil
}

func runOne(g *globals, cl mogv1.LocalControlServiceClient, prompt, mode string, depth, maxTokens int) error {
	var onTok func(string)
	if !g.jsonOut {
		onTok = func(s string) { fmt.Fprint(g.out, s) }
	}
	res, err := generate(context.Background(), cl, prompt, mode, depth, maxTokens, onTok)
	if err != nil {
		return daemonHint(err, g.cfg.Node.ControlAddr)
	}
	if g.jsonOut {
		return g.printJSON(res)
	}
	s := res.Stats
	tot := time.Duration(s.GetTotalUs()) * time.Microsecond
	if s.GetBackend() == "llama" {
		fmt.Fprintf(g.out, "\n\n-- %d prompt + %d gen tokens in %s · prefill %.1f tok/s · decode %.1f tok/s\n",
			s.GetPromptTokens(), s.GetGeneratedTokens(), tot.Round(time.Millisecond), s.GetPromptTokensPerSec(), s.GetGenTokensPerSec())
		fmt.Fprintf(g.out, "-- peer GPU traffic: %s over the mTLS tunnel in %d frames (%.1f per token)\n",
			human(s.GetBytesFetched()), s.GetRemoteCalls(), float64(s.GetRemoteCalls())/math.Max(1, float64(s.GetGeneratedTokens())))
		return nil
	}
	fmt.Fprintf(g.out, "\n\n-- %s | %d prompt + %d gen tokens in %s (%.1f tok/s)\n", mode, s.GetPromptTokens(), s.GetGeneratedTokens(), tot.Round(time.Millisecond),
		float64(s.GetPromptTokens()+s.GetGeneratedTokens())/tot.Seconds())
	hr := 0.0
	if s.GetCacheHits()+s.GetCacheMisses() > 0 {
		hr = 100 * float64(s.GetCacheHits()) / float64(s.GetCacheHits()+s.GetCacheMisses())
	}
	fmt.Fprintf(g.out, "-- cache %.1f%% hit (%d/%d) | fetched %s | remote calls %d | prefetch %d issued, %d useful\n",
		hr, s.GetCacheHits(), s.GetCacheHits()+s.GetCacheMisses(), human(s.GetBytesFetched()), s.GetRemoteCalls(), s.GetPrefetchIssued(), s.GetPrefetchUseful())
	return nil
}

func runBatch(g *globals, cl mogv1.LocalControlServiceClient, file, single, mode string, depth, maxTokens, conc int) error {
	var prompts []string
	if single != "" {
		prompts = append(prompts, single)
	}
	var r io.Reader = os.Stdin
	if file != "" {
		f, err := os.Open(file)
		if err != nil {
			return err
		}
		defer f.Close()
		r = f
	}
	if file != "" || single == "" {
		sc := bufio.NewScanner(r)
		sc.Buffer(make([]byte, 64<<10), 4<<20)
		for sc.Scan() {
			if line := strings.TrimSpace(sc.Text()); line != "" {
				prompts = append(prompts, line)
			}
		}
		if err := sc.Err(); err != nil {
			return fmt.Errorf("read prompts: %w", err)
		}
	}
	if len(prompts) == 0 {
		return fmt.Errorf("no prompts (use --prompt-file or pipe prompts on stdin)")
	}
	if conc <= 0 {
		conc = 1
	}
	var (
		mu     sync.Mutex
		wg     sync.WaitGroup
		sem    = make(chan struct{}, conc)
		t0     = time.Now()
		failed int
	)
	for _, p := range prompts {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			res, err := generate(context.Background(), cl, p, mode, depth, maxTokens, nil)
			if err != nil {
				res = &genOut{Prompt: p, Error: err.Error()}
			}
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				failed++
			}
			_ = g.printJSONLine(res)
		}()
	}
	wg.Wait()
	fmt.Fprintf(os.Stderr, "batch: %d prompts, %d failed, %s\n", len(prompts), failed, time.Since(t0).Round(time.Millisecond))
	if failed == len(prompts) {
		return daemonHint(fmt.Errorf("all prompts failed"), g.cfg.Node.ControlAddr)
	}
	return nil
}
