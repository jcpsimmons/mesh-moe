package gpu

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Proc is a supervised child process (ggml-rpc-server or llama-server).
type Proc struct {
	Name    string
	LogPath string
	cmd     *exec.Cmd
	done    chan struct{}
	err     error
}

// Start launches bin with args, logging to logPath.
func Start(name, bin string, args, env []string, logPath string) (*Proc, error) {
	if _, err := os.Stat(bin); err != nil {
		return nil, fmt.Errorf("%s binary not found at %s (build llama.cpp with -DGGML_RPC=ON; see `make llama`)", name, bin)
	}
	if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
		return nil, err
	}
	lf, err := os.Create(logPath)
	if err != nil {
		return nil, err
	}
	cmd := exec.Command(bin, args...)
	binDir := filepath.Dir(bin)
	cmd.Env = append(withLibDir(os.Environ(), binDir), env...)
	cmd.Stdout, cmd.Stderr = lf, lf
	cmd.SysProcAttr = sysProcAttr()
	fmt.Fprintf(lf, "# %s %s\n", bin, strings.Join(args, " "))
	if err := cmd.Start(); err != nil {
		lf.Close()
		return nil, err
	}
	pidPath := filepath.Join(filepath.Dir(logPath), name+".pid")
	_ = os.WriteFile(pidPath, []byte(strconv.Itoa(cmd.Process.Pid)), 0o644)
	p := &Proc{Name: name, LogPath: logPath, cmd: cmd, done: make(chan struct{})}
	go func() {
		p.err = cmd.Wait()
		_ = os.Remove(pidPath)
		lf.Close()
		close(p.done)
	}()
	return p, nil
}

// CleanStalePIDs kills leftover llama-server or ggml-rpc-server processes from
// an unclean exit whose PIDs were recorded in logDir.
func CleanStalePIDs(logDir string) {
	for _, name := range []string{"llama-server", "ggml-rpc-server"} {
		pidPath := filepath.Join(logDir, name+".pid")
		b, err := os.ReadFile(pidPath)
		if err != nil {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
		if err != nil || pid <= 1 {
			_ = os.Remove(pidPath)
			continue
		}
		out, err := exec.Command("ps", "-p", strconv.Itoa(pid), "-o", "comm=").Output()
		if err == nil && strings.Contains(filepath.Base(strings.TrimSpace(string(out))), name) {
			_ = syscall.Kill(-pid, syscall.SIGTERM)
			time.Sleep(300 * time.Millisecond)
			_ = syscall.Kill(-pid, syscall.SIGKILL)
		}
		_ = os.Remove(pidPath)
	}
}

// Exited reports whether the process has ended.
func (p *Proc) Exited() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}

// Done is closed when the process exits.
func (p *Proc) Done() <-chan struct{} { return p.done }

// Stop terminates the process group, escalating to SIGKILL after 5s.
func (p *Proc) Stop() {
	if p == nil || p.Exited() {
		return
	}
	pgid := -p.cmd.Process.Pid
	_ = syscall.Kill(pgid, syscall.SIGTERM)
	select {
	case <-p.done:
	case <-time.After(5 * time.Second):
		_ = syscall.Kill(pgid, syscall.SIGKILL)
		<-p.done
	}
}

// Tail returns the last n lines of the process log.
func (p *Proc) Tail(n int) string {
	b, _ := os.ReadFile(p.LogPath)
	lines := bytes.Split(bytes.TrimSpace(b), []byte("\n"))
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return string(bytes.Join(lines, []byte("\n")))
}

// WaitTCP waits until addr accepts connections or the process dies.
func (p *Proc) WaitTCP(ctx context.Context, addr string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if p.Exited() {
			return fmt.Errorf("%s exited: %v\n%s", p.Name, p.err, p.Tail(15))
		}
		c, err := net.DialTimeout("tcp", addr, 300*time.Millisecond)
		if err == nil {
			c.Close()
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
	return fmt.Errorf("%s did not open %s within %s", p.Name, addr, timeout)
}

// WaitHTTP waits until url returns 200 or the process dies.
func (p *Proc) WaitHTTP(ctx context.Context, url string, tick func()) error {
	cl := &http.Client{Timeout: 2 * time.Second}
	for {
		if p.Exited() {
			return fmt.Errorf("%s exited: %v\n%s", p.Name, p.err, p.Tail(25))
		}
		if resp, err := cl.Get(url); err == nil {
			resp.Body.Close()
			if resp.StatusCode == 200 {
				return nil
			}
		}
		if tick != nil {
			tick()
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(500 * time.Millisecond):
		}
	}
}

// FreePort returns a free loopback TCP port.
func FreePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// withLibDir prepends dir to LD_LIBRARY_PATH and DYLD_LIBRARY_PATH so moved
// llama.cpp builds still resolve sibling libggml / libllama shared libraries.
func withLibDir(env []string, dir string) []string {
	out := make([]string, 0, len(env)+2)
	seen := map[string]bool{}
	for _, kv := range env {
		switch {
		case strings.HasPrefix(kv, "LD_LIBRARY_PATH="):
			seen["LD_LIBRARY_PATH"] = true
			v := strings.TrimPrefix(kv, "LD_LIBRARY_PATH=")
			if v != "" {
				kv = "LD_LIBRARY_PATH=" + dir + ":" + v
			} else {
				kv = "LD_LIBRARY_PATH=" + dir
			}
		case strings.HasPrefix(kv, "DYLD_LIBRARY_PATH="):
			seen["DYLD_LIBRARY_PATH"] = true
			v := strings.TrimPrefix(kv, "DYLD_LIBRARY_PATH=")
			if v != "" {
				kv = "DYLD_LIBRARY_PATH=" + dir + ":" + v
			} else {
				kv = "DYLD_LIBRARY_PATH=" + dir
			}
		}
		out = append(out, kv)
	}
	if !seen["LD_LIBRARY_PATH"] {
		out = append(out, "LD_LIBRARY_PATH="+dir)
	}
	if !seen["DYLD_LIBRARY_PATH"] {
		out = append(out, "DYLD_LIBRARY_PATH="+dir)
	}
	return out
}

var backtraceRe = regexp.MustCompile(`^\d+\s+\S+\s+0x[0-9a-f]+`) // macOS crash backtrace frames

// LastLine returns the last non-empty line of process output, for one-line
// error messages.
func LastLine(s string) string {
	var keep []string
	for _, l := range strings.Split(s, "\n") {
		l = strings.TrimSpace(l)
		if l == "" || backtraceRe.MatchString(l) || strings.HasPrefix(l, "WARNING") || strings.HasPrefix(l, "See:") {
			continue
		}
		keep = append(keep, l)
	}
	for i := len(keep) - 1; i >= 0; i-- {
		if strings.Contains(keep[i], "crash") || strings.Contains(keep[i], "error") || strings.Contains(keep[i], "failed") {
			return keep[i]
		}
	}
	if len(keep) > 0 {
		return keep[len(keep)-1]
	}
	return "unknown cause"
}
