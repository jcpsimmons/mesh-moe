// Package hw detects a machine's loadout: CPU, RAM, accelerators and how much
// memory it can lend to a clan for model weights.
package hw

import (
	"context"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

const (
	gib = 1 << 30
	// Headroom kept free on a discrete GPU for the desktop, KV cache growth
	// and allocator slack.
	discreteReserve = 1536 << 20
	ttl             = 10 * time.Second
)

var (
	mu         sync.Mutex
	last       *mogv1.HardwareProfile
	lastAt     time.Time
	refreshing bool
)

// Detect returns the cached loadout, refreshing it in the background once it
// is older than ten seconds so callers on hot paths (RTT probes, roster
// gossip) never block on nvidia-smi.
func Detect() *mogv1.HardwareProfile {
	mu.Lock()
	if last != nil {
		snap := clone(last)
		if !refreshing && time.Since(lastAt) >= ttl {
			refreshing = true
			go func() {
				p := Probe()
				mu.Lock()
				last, lastAt, refreshing = p, time.Now(), false
				mu.Unlock()
			}()
		}
		mu.Unlock()
		return snap
	}
	mu.Unlock()
	p := Probe()
	mu.Lock()
	last, lastAt = p, time.Now()
	mu.Unlock()
	return clone(p)
}

func clone(p *mogv1.HardwareProfile) *mogv1.HardwareProfile {
	c := &mogv1.HardwareProfile{Os: p.Os, Arch: p.Arch, Cpu: p.Cpu, Cores: p.Cores, RamBytes: p.RamBytes,
		BudgetBytes: p.BudgetBytes, DiskFree: p.DiskFree, Engine: p.Engine, Unified: p.Unified, Manual: p.Manual}
	for _, a := range p.Accelerators {
		c.Accelerators = append(c.Accelerators, &mogv1.Accelerator{Name: a.Name, Api: a.Api, MemTotal: a.MemTotal, MemFree: a.MemFree})
	}
	return c
}

// Probe inspects the machine synchronously.
func Probe() *mogv1.HardwareProfile {
	p := &mogv1.HardwareProfile{Os: runtime.GOOS, Arch: runtime.GOARCH, Cores: uint32(runtime.NumCPU()), Cpu: runtime.GOARCH + " CPU"}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	switch runtime.GOOS {
	case "darwin":
		probeDarwin(ctx, p)
	default:
		probeLinux(ctx, p)
	}
	p.BudgetBytes = Budget(p)
	return p
}

func probeDarwin(ctx context.Context, p *mogv1.HardwareProfile) {
	out, err := exec.CommandContext(ctx, "sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize").Output()
	if err != nil {
		return
	}
	l := strings.Split(strings.TrimSpace(string(out)), "\n")
	if len(l) != 2 {
		return
	}
	p.Cpu = strings.TrimSpace(l[0])
	p.RamBytes, _ = strconv.ParseUint(strings.TrimSpace(l[1]), 10, 64)
	if runtime.GOARCH == "arm64" {
		// Apple Silicon: one pool. Metal's recommended working set is ~75% of RAM.
		p.Unified = true
		ws := p.RamBytes * 3 / 4
		p.Accelerators = []*mogv1.Accelerator{{Name: p.Cpu, Api: "metal", MemTotal: ws, MemFree: ws}}
	}
}

func probeLinux(ctx context.Context, p *mogv1.HardwareProfile) {
	if b, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			if k, v, ok := strings.Cut(line, ":"); ok && strings.TrimSpace(k) == "model name" {
				p.Cpu = strings.TrimSpace(v)
				break
			}
		}
	}
	if b, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(b), "\n") {
			if rest, ok := strings.CutPrefix(line, "MemTotal:"); ok {
				kb, _ := strconv.ParseUint(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(rest), "kB")), 10, 64)
				p.RamBytes = kb << 10
				break
			}
		}
	}
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,memory.used",
		"--format=csv,noheader,nounits").Output()
	if err == nil {
		p.Accelerators = append(p.Accelerators, ParseNvidiaSMI(string(out))...)
	}
}

// ParseNvidiaSMI reads `name, total MiB, used MiB` CSV rows, one per GPU.
func ParseNvidiaSMI(out string) []*mogv1.Accelerator {
	var accs []*mogv1.Accelerator
	for _, line := range strings.Split(strings.TrimSpace(out), "\n") {
		f := strings.Split(line, ",")
		if len(f) != 3 {
			continue
		}
		total, err1 := strconv.ParseUint(strings.TrimSpace(f[1]), 10, 64)
		used, err2 := strconv.ParseUint(strings.TrimSpace(f[2]), 10, 64)
		if err1 != nil || err2 != nil || total == 0 {
			continue
		}
		used = min(used, total)
		accs = append(accs, &mogv1.Accelerator{Name: strings.TrimSpace(f[0]), Api: "cuda", MemTotal: total << 20, MemFree: (total - used) << 20})
	}
	return accs
}

// Budget is the memory a machine can lend for model weights by default.
//
//	discrete GPUs: total VRAM minus a fixed reserve per card
//	Apple Silicon: the Metal working set minus room for the OS and apps
//	no accelerator: nothing (CPU-only nodes can still lead a raid, slowly)
func Budget(p *mogv1.HardwareProfile) uint64 {
	var b uint64
	for _, a := range p.Accelerators {
		switch a.Api {
		case "metal":
			reserve := uint64(4 * gib)
			if a.MemTotal > reserve {
				b += a.MemTotal - reserve
			}
		case "cpu":
		default:
			if a.MemTotal > discreteReserve {
				b += a.MemTotal - discreteReserve
			}
		}
	}
	return b
}

// DiskFree reports free bytes on the filesystem holding dir.
func DiskFree(dir string) uint64 {
	var st syscall.Statfs_t
	for d := dir; d != ""; {
		if err := syscall.Statfs(d, &st); err == nil {
			return uint64(st.Bavail) * uint64(st.Bsize)
		}
		i := strings.LastIndexByte(d, '/')
		if i <= 0 {
			break
		}
		d = d[:i]
	}
	return 0
}

// Primary names the machine's main accelerator for display.
func Primary(p *mogv1.HardwareProfile) (name, api string, total uint64) {
	if len(p.GetAccelerators()) == 0 {
		return p.GetCpu(), "cpu", 0
	}
	a := p.Accelerators[0]
	name, api = a.Name, a.Api
	for _, x := range p.Accelerators {
		total += x.MemTotal
	}
	if n := len(p.Accelerators); n > 1 {
		name = strconv.Itoa(n) + "x " + name
	}
	return
}

// Hostname is the short machine name.
func Hostname() string {
	h, _ := os.Hostname()
	return strings.TrimSuffix(strings.SplitN(h, ".", 2)[0], ".local")
}
