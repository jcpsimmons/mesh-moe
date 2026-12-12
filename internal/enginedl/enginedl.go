// Package enginedl installs a pinned llama.cpp prebuilt release (llama-server
// and ggml-rpc-server) into the meshmog data directory.
package enginedl

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

const (
	// DefaultTag is the llama.cpp release every meshmog node should run: the
	// ggml RPC protocol is version-checked between machines.
	DefaultTag  = "b13171"
	DefaultRepo = "ggml-org/llama.cpp"

	maxTotal = 16 << 30 // extracted bytes
)

// Asset is one downloadable file of a release.
type Asset struct {
	Name string `json:"name"`
	URL  string `json:"browser_download_url"`
	Size int64  `json:"size"`
}

// ListAssets fetches a release's asset list from the GitHub API.
func ListAssets(ctx context.Context, c *http.Client, apiBase, repo, tag string) ([]Asset, error) {
	u := strings.TrimRight(apiBase, "/") + "/repos/" + repo + "/releases/tags/" + tag
	req, err := http.NewRequestWithContext(ctx, "GET", u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "meshmog")
	if t := os.Getenv("GITHUB_TOKEN"); t != "" {
		req.Header.Set("Authorization", "Bearer "+t)
	}
	resp, err := c.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, fmt.Errorf("llama.cpp release %q not found", tag)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("github api: %s", resp.Status)
	}
	var rel struct {
		Assets []Asset `json:"assets"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&rel); err != nil {
		return nil, err
	}
	return rel.Assets, nil
}

// Variants are the accepted --variant values.
var Variants = []string{"auto", "cpu", "vulkan", "cuda"}

// AutoVariant picks the build for this machine. have reports whether a
// command is on PATH.
func AutoVariant(goos, goarch string, have func(string) bool) string {
	if goos == "darwin" {
		return "cpu" // the macOS build includes Metal
	}
	switch {
	case have("nvidia-smi"):
		return "cuda"
	case have("vulkaninfo"):
		return "vulkan"
	}
	return "cpu"
}

// HaveCmd reports whether a command is on PATH.
func HaveCmd(name string) bool {
	_, err := exec.LookPath(name)
	return err == nil
}

var cudaRe = regexp.MustCompile(`^ubuntu-cuda-(\d+(?:\.\d+)*)-(x64|arm64)$`)

// Pick chooses the release asset for an OS, architecture and variant.
// variant must already be resolved (cpu, vulkan or cuda).
func Pick(assets []Asset, tag, goos, goarch, variant string) (Asset, error) {
	arch := map[string]string{"amd64": "x64", "arm64": "arm64"}[goarch]
	if arch == "" || (goos != "darwin" && goos != "linux") {
		return Asset{}, unsupported(goos, goarch)
	}
	prefix := "llama-" + tag + "-bin-"
	byKey := map[string]Asset{}
	for _, a := range assets {
		if !strings.HasPrefix(a.Name, prefix) || !strings.HasSuffix(a.Name, ".tar.gz") {
			continue
		}
		byKey[strings.TrimSuffix(strings.TrimPrefix(a.Name, prefix), ".tar.gz")] = a
	}
	if goos == "darwin" {
		if variant != "cpu" {
			return Asset{}, fmt.Errorf("variant %q is not available on macOS (the macOS build already uses Metal)", variant)
		}
		if a, ok := byKey["macos-"+arch]; ok {
			return a, nil
		}
		return Asset{}, fmt.Errorf("release %s has no macOS %s build", tag, arch)
	}
	switch variant {
	case "cpu":
		if a, ok := byKey["ubuntu-"+arch]; ok {
			return a, nil
		}
	case "vulkan":
		if a, ok := byKey["ubuntu-vulkan-"+arch]; ok {
			return a, nil
		}
	case "cuda":
		// Several CUDA versions ship side by side; the oldest runs on the
		// widest range of drivers.
		var best Asset
		var bestVer []int
		for k, a := range byKey {
			m := cudaRe.FindStringSubmatch(k)
			if m == nil || m[2] != arch {
				continue
			}
			if v := parseVer(m[1]); bestVer == nil || cmpVer(v, bestVer) < 0 {
				best, bestVer = a, v
			}
		}
		if bestVer != nil {
			return best, nil
		}
	default:
		return Asset{}, fmt.Errorf("unknown variant %q (use auto, cpu, vulkan or cuda)", variant)
	}
	return Asset{}, fmt.Errorf("release %s has no %s build for linux/%s", tag, variant, goarch)
}

func unsupported(goos, goarch string) error {
	return fmt.Errorf("no prebuilt llama.cpp for %s/%s: build it from source (see `make llama`) and set gpu.llama_bin", goos, goarch)
}

func parseVer(s string) []int {
	var v []int
	for _, p := range strings.Split(s, ".") {
		n, _ := strconv.Atoi(p)
		v = append(v, n)
	}
	return v
}

func cmpVer(a, b []int) int {
	for i := 0; i < len(a) || i < len(b); i++ {
		var x, y int
		if i < len(a) {
			x = a[i]
		}
		if i < len(b) {
			y = b[i]
		}
		if x != y {
			if x < y {
				return -1
			}
			return 1
		}
	}
	return 0
}

// Options controls Install.
type Options struct {
	Client  *http.Client
	APIBase string // default https://api.github.com
	Repo    string // default ggml-org/llama.cpp
	Tag     string // default DefaultTag
	Variant string // auto | cpu | vulkan | cuda
	GOOS    string
	GOARCH  string
	Root    string // engine directory; the release lands in Root/<tag>
	Have    func(string) bool
	Log     io.Writer
	Force   bool
}

// Result says where the engine landed.
type Result struct {
	Tag      string `json:"tag"`
	Asset    string `json:"asset"`
	Variant  string `json:"variant"`
	Dir      string `json:"dir"`
	BinDir   string `json:"bin_dir"`
	Download bool   `json:"downloaded"`
}

// Install downloads and unpacks a release. It is a no-op when that tag is
// already installed (unless Force is set).
func Install(ctx context.Context, o Options) (*Result, error) {
	if o.Client == nil {
		o.Client = http.DefaultClient
	}
	if o.APIBase == "" {
		o.APIBase = "https://api.github.com"
	}
	if o.Repo == "" {
		o.Repo = DefaultRepo
	}
	if o.Tag == "" {
		o.Tag = DefaultTag
	}
	if o.Variant == "" {
		o.Variant = "auto"
	}
	if o.Have == nil {
		o.Have = HaveCmd
	}
	if o.Log == nil {
		o.Log = io.Discard
	}
	if !validTag(o.Tag) {
		return nil, fmt.Errorf("bad version %q (expected something like %s)", o.Tag, DefaultTag)
	}
	if o.GOOS != "darwin" && o.GOOS != "linux" || (o.GOARCH != "amd64" && o.GOARCH != "arm64") {
		return nil, unsupported(o.GOOS, o.GOARCH)
	}
	variant := o.Variant
	if variant != "auto" && !contains(Variants, variant) {
		return nil, fmt.Errorf("unknown variant %q (use auto, cpu, vulkan or cuda)", variant)
	}
	if o.GOOS == "darwin" && variant != "auto" && variant != "cpu" {
		return nil, fmt.Errorf("variant %q is not available on macOS (the macOS build already uses Metal)", variant)
	}
	if variant == "auto" {
		variant = AutoVariant(o.GOOS, o.GOARCH, o.Have)
	}
	dest := filepath.Join(o.Root, o.Tag)
	if !o.Force {
		if bin, err := FindBin(dest); err == nil {
			return &Result{Tag: o.Tag, Variant: variant, Dir: dest, BinDir: bin}, nil
		}
	}
	assets, err := ListAssets(ctx, o.Client, o.APIBase, o.Repo, o.Tag)
	if err != nil {
		return nil, err
	}
	a, err := Pick(assets, o.Tag, o.GOOS, o.GOARCH, variant)
	if err != nil {
		return nil, err
	}
	if err := os.MkdirAll(o.Root, 0o755); err != nil {
		return nil, err
	}
	tmp, err := os.MkdirTemp(o.Root, "."+o.Tag+"-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(tmp)
	arc := filepath.Join(tmp, a.Name)
	fmt.Fprintf(o.Log, "downloading %s (%.0f MB)\n", a.Name, float64(a.Size)/1e6)
	if err := download(ctx, o.Client, a.URL, arc, a.Size, o.Log); err != nil {
		return nil, err
	}
	out := filepath.Join(tmp, "out")
	fmt.Fprintf(o.Log, "unpacking\n")
	if err := Extract(arc, out); err != nil {
		return nil, err
	}
	bin, err := FindBin(out)
	if err != nil {
		return nil, err
	}
	rel, _ := filepath.Rel(out, bin)
	if err := os.RemoveAll(dest); err != nil {
		return nil, err
	}
	if err := os.Rename(out, dest); err != nil {
		return nil, err
	}
	return &Result{Tag: o.Tag, Asset: a.Name, Variant: variant, Dir: dest, BinDir: filepath.Join(dest, rel), Download: true}, nil
}

func contains(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

var tagRe = regexp.MustCompile(`^b\d{1,9}$`)

func validTag(t string) bool { return tagRe.MatchString(t) }

func download(ctx context.Context, c *http.Client, url, dst string, size int64, log io.Writer) error {
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "meshmog")
	resp, err := c.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download failed: %s", resp.Status)
	}
	f, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer f.Close()
	if resp.ContentLength > 0 {
		size = resp.ContentLength
	}
	pr := &progress{w: f, total: size, log: log}
	if _, err := io.Copy(pr, resp.Body); err != nil {
		return err
	}
	if size > 0 && pr.n != size {
		return fmt.Errorf("download truncated: got %d of %d bytes", pr.n, size)
	}
	return f.Close()
}

type progress struct {
	w     io.Writer
	n     int64
	total int64
	next  int64
	log   io.Writer
}

func (p *progress) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	p.n += int64(n)
	if p.total > 0 && p.n >= p.next {
		fmt.Fprintf(p.log, "  %3d%%\n", p.n*100/p.total)
		p.next = p.n + p.total/10
	}
	return n, err
}

// FindBin returns the directory under root that holds both llama-server and
// ggml-rpc-server.
func FindBin(root string) (string, error) {
	var found string
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil || found != "" {
			return nil
		}
		if !d.IsDir() && d.Name() == "llama-server" {
			if st, err := os.Stat(filepath.Join(filepath.Dir(p), "ggml-rpc-server")); err == nil && !st.IsDir() {
				found = filepath.Dir(p)
			}
		}
		return nil
	})
	if found == "" {
		return "", fmt.Errorf("no directory with llama-server and ggml-rpc-server under %s", root)
	}
	return found, nil
}

// HasServer reports whether dir holds llama-server and ggml-rpc-server.
func HasServer(dir string) bool {
	for _, n := range []string{"llama-server", "ggml-rpc-server"} {
		if st, err := os.Stat(filepath.Join(dir, n)); err != nil || st.IsDir() {
			return false
		}
	}
	return true
}

// Newest returns the bin directory of the highest installed tag under root,
// or "" when nothing usable is installed.
func Newest(root string) string {
	ents, err := os.ReadDir(root)
	if err != nil {
		return ""
	}
	type cand struct {
		n   int
		dir string
	}
	var cs []cand
	for _, e := range ents {
		if !e.IsDir() || !tagRe.MatchString(e.Name()) {
			continue
		}
		n, _ := strconv.Atoi(e.Name()[1:])
		cs = append(cs, cand{n, filepath.Join(root, e.Name())})
	}
	sort.Slice(cs, func(i, j int) bool { return cs[i].n > cs[j].n })
	for _, c := range cs {
		if bin, err := FindBin(c.dir); err == nil {
			return bin
		}
	}
	return ""
}

// Extract unpacks a .tar.gz or .zip into dst. Entries that would land outside
// dst (absolute paths, "..", links pointing out) are rejected.
func Extract(archive, dst string) error {
	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	root, err := filepath.EvalSymlinks(dst)
	if err != nil {
		return err
	}
	switch {
	case strings.HasSuffix(archive, ".zip"):
		return extractZip(archive, root)
	case strings.HasSuffix(archive, ".tar.gz"), strings.HasSuffix(archive, ".tgz"):
		return extractTar(archive, root)
	}
	return fmt.Errorf("unsupported archive %s", filepath.Base(archive))
}

var errUnsafe = errors.New("unsafe path in archive")

// target maps an entry name to a path under root, or fails.
func target(root, name string) (string, error) {
	name = strings.ReplaceAll(name, "\\", "/")
	if name == "" || strings.HasPrefix(name, "/") || filepath.IsAbs(name) {
		return "", fmt.Errorf("%w: %q", errUnsafe, name)
	}
	for _, part := range strings.Split(name, "/") {
		if part == ".." {
			return "", fmt.Errorf("%w: %q", errUnsafe, name)
		}
	}
	p := filepath.Join(root, filepath.FromSlash(name))
	if p != root && !strings.HasPrefix(p, root+string(filepath.Separator)) {
		return "", fmt.Errorf("%w: %q", errUnsafe, name)
	}
	return p, nil
}

// prepare creates the parent directory and checks that no symlink on the way
// leads outside root.
func prepare(root, p string) error {
	parent := filepath.Dir(p)
	if err := os.MkdirAll(parent, 0o755); err != nil {
		return err
	}
	real, err := filepath.EvalSymlinks(parent)
	if err != nil {
		return err
	}
	if real != root && !strings.HasPrefix(real, root+string(filepath.Separator)) {
		return fmt.Errorf("%w: %q resolves outside the target", errUnsafe, p)
	}
	return nil
}

func linkOK(root, p, link string) error {
	if filepath.IsAbs(link) || strings.HasPrefix(link, "/") {
		return fmt.Errorf("%w: link target %q", errUnsafe, link)
	}
	t := filepath.Join(filepath.Dir(p), filepath.FromSlash(link))
	if t != root && !strings.HasPrefix(t, root+string(filepath.Separator)) {
		return fmt.Errorf("%w: link target %q", errUnsafe, link)
	}
	return nil
}

func extractTar(archive, root string) error {
	f, err := os.Open(archive)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()
	tr := tar.NewReader(gz)
	var total int64
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		switch h.Typeflag {
		case tar.TypeXGlobalHeader:
			continue
		case tar.TypeDir:
			p, err := target(root, strings.TrimSuffix(h.Name, "/"))
			if err != nil {
				return err
			}
			if p == root {
				continue
			}
			if err := prepare(root, p); err != nil {
				return err
			}
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			p, err := target(root, h.Name)
			if err != nil {
				return err
			}
			if total += h.Size; total > maxTotal {
				return errors.New("archive is too large")
			}
			if err := writeFile(root, p, tr, h.FileInfo().Mode().Perm()); err != nil {
				return err
			}
		case tar.TypeSymlink:
			p, err := target(root, h.Name)
			if err != nil {
				return err
			}
			if err := linkOK(root, p, h.Linkname); err != nil {
				return err
			}
			if err := prepare(root, p); err != nil {
				return err
			}
			_ = os.Remove(p)
			if err := os.Symlink(h.Linkname, p); err != nil {
				return err
			}
		case tar.TypeLink:
			p, err := target(root, h.Name)
			if err != nil {
				return err
			}
			src, err := target(root, h.Linkname)
			if err != nil {
				return err
			}
			if err := prepare(root, p); err != nil {
				return err
			}
			_ = os.Remove(p)
			if err := os.Link(src, p); err != nil {
				return err
			}
		default:
			// devices, fifos and the like have no place in an engine archive
			return fmt.Errorf("%w: %q has unsupported type %c", errUnsafe, h.Name, h.Typeflag)
		}
	}
}

func extractZip(archive, root string) error {
	zr, err := zip.OpenReader(archive)
	if err != nil {
		return err
	}
	defer zr.Close()
	var total int64
	for _, zf := range zr.File {
		p, err := target(root, strings.TrimSuffix(zf.Name, "/"))
		if err != nil {
			return err
		}
		if p == root {
			continue
		}
		mode := zf.Mode()
		switch {
		case mode.IsDir() || strings.HasSuffix(zf.Name, "/"):
			if err := prepare(root, p); err != nil {
				return err
			}
			if err := os.MkdirAll(p, 0o755); err != nil {
				return err
			}
		case mode.IsRegular():
			if total += int64(zf.UncompressedSize64); total > maxTotal {
				return errors.New("archive is too large")
			}
			rc, err := zf.Open()
			if err != nil {
				return err
			}
			err = writeFile(root, p, rc, mode.Perm())
			rc.Close()
			if err != nil {
				return err
			}
		default:
			return fmt.Errorf("%w: %q has unsupported type", errUnsafe, zf.Name)
		}
	}
	return nil
}

func writeFile(root, p string, r io.Reader, perm os.FileMode) error {
	if err := prepare(root, p); err != nil {
		return err
	}
	_ = os.Remove(p)
	if perm == 0 {
		perm = 0o644
	}
	f, err := os.OpenFile(p, os.O_CREATE|os.O_WRONLY|os.O_EXCL, perm|0o200)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, r); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
