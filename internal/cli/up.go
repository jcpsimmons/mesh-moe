package cli

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/meshmog/internal/enginedl"
	"github.com/jcpsimmons/meshmog/internal/hub"
)

func newUp(g *globals) *cobra.Command {
	var (
		listen, httpAddr, llamaBin string
		advertise, modelDirs       []string
		noOpen, noEngine           bool
	)
	cmd := &cobra.Command{
		Use:   "up",
		Short: "Start meshmog: the browser app, your clan, and an OpenAI-compatible API",
		Long: `up starts the always-on node and opens the app in your browser.

From the app you create or join a clan, see what every machine can lend, pick
a model that fits the pooled memory, and start a raid: one model split across
the clan. Every member then has the model at http://127.0.0.1:9440/v1.`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c := g.cfg
			fl := cmd.Flags()
			if !fl.Changed("llama-bin") {
				llamaBin = c.GPU.LlamaBin
			}
			dd := expand(c.DataDir)
			if !fl.Changed("llama-bin") && !enginedl.HasServer(expand(llamaBin)) {
				if bin := enginedl.Newest(filepath.Join(dd, "engine")); bin != "" {
					llamaBin = bin
				} else if !noEngine {
					// First run on a fresh machine: fetch the pinned engine so
					// "install, up" is the whole setup.
					fmt.Fprintln(os.Stderr, "no llama.cpp engine found; downloading the pinned build (skip with --no-engine-install)")
					res, err := enginedl.Install(cmd.Context(), enginedl.Options{
						Client: &http.Client{Timeout: 30 * time.Minute}, Variant: "auto",
						GOOS: runtime.GOOS, GOARCH: runtime.GOARCH,
						Root: filepath.Join(dd, "engine"), Log: os.Stderr,
					})
					if err != nil {
						fmt.Fprintln(os.Stderr, "engine download failed:", err, "\nthe hub will start without one; run: meshmog engine install")
					} else {
						llamaBin = res.BinDir
					}
				}
			}
			dirs := []string{filepath.Join(dd, "models")}
			if len(modelDirs) == 0 {
				modelDirs = c.ModelDirs
			}
			for _, d := range modelDirs {
				dirs = append(dirs, expand(d))
			}
			if home, err := os.UserHomeDir(); err == nil && len(modelDirs) == 0 {
				if st, err := os.Stat(filepath.Join(home, "models")); err == nil && st.IsDir() {
					dirs = append(dirs, filepath.Join(home, "models"))
				}
			}
			ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
			defer stop()
			h, err := hub.Start(ctx, hub.Config{
				DataDir: dd, Listen: listen, Advertise: advertise, HTTP: httpAddr,
				LlamaBin: expand(llamaBin), ModelDirs: dirs,
			})
			if err != nil {
				return err
			}
			url := "http://" + h.HTTPAddr
			fmt.Fprintf(g.out, "meshmog is up\n  app   %s\n  api   %s/v1\n  peer  %s (%s)\n", url, url, h.PeerAddr, h.ID.ID)
			if !noOpen {
				openBrowser(url)
			}
			<-ctx.Done()
			h.Stop()
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVar(&listen, "listen", "0.0.0.0:9443", "peer address clanmates dial (mutual TLS)")
	f.StringSliceVar(&advertise, "advertise", nil, "extra host:port clanmates can dial (LAN and tailnet addresses are found automatically)")
	f.StringVar(&httpAddr, "http", "127.0.0.1:9440", "browser app and API address (loopback only)")
	f.StringVar(&llamaBin, "llama-bin", "", "directory with llama-server and ggml-rpc-server (default: newest `meshmog engine install`, else ~/.meshmog/llama.cpp/build/bin)")
	f.StringSliceVar(&modelDirs, "models", nil, "extra directories to scan for GGUF files (default: ~/models if it exists)")
	f.BoolVar(&noEngine, "no-engine-install", false, "do not download llama.cpp when no engine is found")
	f.BoolVar(&noOpen, "no-open", false, "do not open the browser")
	return cmd
}

func openBrowser(url string) {
	var c *exec.Cmd
	switch runtime.GOOS {
	case "darwin":
		c = exec.Command("open", url)
	case "linux":
		if os.Getenv("DISPLAY") == "" && os.Getenv("WAYLAND_DISPLAY") == "" {
			return
		}
		c = exec.Command("xdg-open", url)
	default:
		return
	}
	_ = c.Start()
}
