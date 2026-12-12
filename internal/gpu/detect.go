// Package gpu runs the real-model GPU backend: llama.cpp processes driven by
// the mesh-moe daemon, with ggml RPC traffic carried over the peer mTLS
// channel and remote tensors staged from each peer's own model copy.
package gpu

import (
	"context"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
)

var (
	detectMu   sync.Mutex
	detectAt   time.Time
	detectLast *moev1.GpuInfo
)

// Detect reports the local accelerator. Results are cached for 2s.
func Detect() *moev1.GpuInfo {
	detectMu.Lock()
	defer detectMu.Unlock()
	if detectLast != nil && time.Since(detectAt) < 2*time.Second {
		return clone(detectLast)
	}
	g := &moev1.GpuInfo{Api: "cpu", Name: runtime.GOARCH + " CPU"}
	g.Hostname, _ = os.Hostname()
	g.Hostname = strings.TrimSuffix(strings.SplitN(g.Hostname, ".", 2)[0], ".local")
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	switch runtime.GOOS {
	case "darwin":
		if out, err := exec.CommandContext(ctx, "sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize").Output(); err == nil {
			l := strings.Split(strings.TrimSpace(string(out)), "\n")
			if len(l) == 2 {
				g.Name = strings.TrimSpace(l[0])
				mem, _ := strconv.ParseUint(strings.TrimSpace(l[1]), 10, 64)
				g.VramTotal = mem * 3 / 4 // Metal's default recommended working set
				g.Api = "metal"
			}
		}
	default:
		out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,memory.used",
			"--format=csv,noheader,nounits").Output()
		if err == nil {
			f := strings.Split(strings.SplitN(strings.TrimSpace(string(out)), "\n", 2)[0], ",")
			if len(f) == 3 {
				g.Name = strings.TrimSpace(f[0])
				t, _ := strconv.ParseUint(strings.TrimSpace(f[1]), 10, 64)
				u, _ := strconv.ParseUint(strings.TrimSpace(f[2]), 10, 64)
				g.VramTotal, g.VramUsed, g.Api = t<<20, u<<20, "cuda"
			}
		}
	}
	detectLast, detectAt = g, time.Now()
	return clone(g)
}

func clone(g *moev1.GpuInfo) *moev1.GpuInfo {
	return &moev1.GpuInfo{Name: g.Name, Api: g.Api, VramTotal: g.VramTotal, VramUsed: g.VramUsed, Hostname: g.Hostname}
}
