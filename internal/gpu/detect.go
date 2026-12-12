// Package gpu runs the real-model GPU backend: llama.cpp processes driven by
// the meshmog daemon, with ggml RPC traffic carried over the peer mTLS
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

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

var (
	detectMu         sync.Mutex
	detectAt         time.Time
	detectLast       *mogv1.GpuInfo
	detectRefreshing bool
)

const detectTTL = 10 * time.Second

// Detect reports the local accelerator. After the initial synchronous probe,
// refreshes happen asynchronously so NodeStatus RTT probes never block on
// nvidia-smi.
func Detect() *mogv1.GpuInfo {
	detectMu.Lock()
	if detectLast != nil {
		snap := clone(detectLast)
		needRefresh := !detectRefreshing && time.Since(detectAt) >= detectTTL
		if needRefresh {
			detectRefreshing = true
			go func() {
				g := probeGPU()
				detectMu.Lock()
				detectLast, detectAt, detectRefreshing = g, time.Now(), false
				detectMu.Unlock()
			}()
		}
		detectMu.Unlock()
		return snap
	}
	detectMu.Unlock()

	g := probeGPU()
	detectMu.Lock()
	detectLast, detectAt = g, time.Now()
	detectMu.Unlock()
	return clone(g)
}

func probeGPU() *mogv1.GpuInfo {
	g := &mogv1.GpuInfo{Api: "cpu", Name: runtime.GOARCH + " CPU"}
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
	return g
}

func clone(g *mogv1.GpuInfo) *mogv1.GpuInfo {
	return &mogv1.GpuInfo{Name: g.Name, Api: g.Api, VramTotal: g.VramTotal, VramUsed: g.VramUsed, Hostname: g.Hostname}
}
