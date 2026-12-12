package cli

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"time"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/meshmog/internal/enginedl"
)

func newEngineCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "engine",
		Short: "Manage the llama.cpp engine meshmog runs models with",
	}
	var (
		version, variant, dir string
		force                 bool
	)
	install := &cobra.Command{
		Use:   "install",
		Short: "Download the pinned llama.cpp release into the data directory",
		Long: `install fetches a prebuilt llama.cpp release from GitHub and unpacks it into
<data_dir>/engine/<version>/. Every machine in a clan must run the same
build, so the default version is pinned. meshmog up uses the newest installed
engine when gpu.llama_bin does not point at a working one.

Variants: auto picks the Apple build on macOS and, on Linux, CUDA when
nvidia-smi exists, else Vulkan when vulkaninfo exists, else CPU.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			dd := expand(g.cfg.DataDir)
			if dir != "" {
				dd = expand(dir)
			}
			ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
			defer stop()
			log := cmd.ErrOrStderr()
			if g.jsonOut {
				log = os.Stderr
			}
			res, err := enginedl.Install(ctx, enginedl.Options{
				Client:  &http.Client{Timeout: 30 * time.Minute},
				Tag:     version,
				Variant: variant,
				GOOS:    runtime.GOOS,
				GOARCH:  runtime.GOARCH,
				Root:    filepath.Join(dd, "engine"),
				Log:     log,
				Force:   force,
			})
			if err != nil {
				return err
			}
			if g.jsonOut {
				return g.printJSON(res)
			}
			if res.Download {
				fmt.Fprintf(g.out, "installed llama.cpp %s (%s)\n", res.Tag, res.Variant)
			} else {
				fmt.Fprintf(g.out, "llama.cpp %s is already installed (use --force to download again)\n", res.Tag)
			}
			fmt.Fprintf(g.out, "path    %s\n\n", res.BinDir)
			fmt.Fprintf(g.out, "meshmog up finds it on its own. To pin it, add to %s:\n\ngpu:\n  llama_bin: %s\n", g.configPath, res.BinDir)
			return nil
		},
	}
	f := install.Flags()
	f.StringVar(&version, "version", enginedl.DefaultTag, "llama.cpp release tag, like b13171")
	f.StringVar(&variant, "variant", "auto", "auto, cpu, vulkan or cuda")
	f.StringVar(&dir, "dir", "", "data directory (default from config, ~/.meshmog)")
	f.BoolVar(&force, "force", false, "download again even if this version is installed")
	cmd.AddCommand(install)
	return cmd
}
