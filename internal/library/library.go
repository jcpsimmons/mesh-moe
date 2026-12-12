// Package library tracks the GGUF model files on this machine and downloads
// new ones from Hugging Face.
package library

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/jcpsimmons/meshmog/internal/gguf"
	"github.com/jcpsimmons/meshmog/internal/hw"
)

// Model is one local GGUF file.
type Model struct {
	Path        string `json:"path"`
	File        string `json:"file"`
	Name        string `json:"name"`
	Arch        string `json:"arch"`
	Fingerprint string `json:"fingerprint"`
	Bytes       uint64 `json:"bytes"`
	Layers      int    `json:"layers"`
	MoE         bool   `json:"moe"`
	CatalogID   string `json:"catalog_id,omitempty"`
	ModUnix     int64  `json:"mod_unix"`
}

// Download is the progress of one fetch.
type Download struct {
	CatalogID string  `json:"catalog_id"`
	File      string  `json:"file"`
	URL       string  `json:"url"`
	Bytes     uint64  `json:"bytes"`
	Done      uint64  `json:"done"`
	BPS       float64 `json:"bps"`
	State     string  `json:"state"` // downloading | verifying | ready | error | cancelled
	Error     string  `json:"error,omitempty"`
	cancel    context.CancelFunc
}

// Library scans model directories and owns downloads. Dirs[0] receives downloads.
type Library struct {
	Dirs   []string
	Client *http.Client
	// BaseURL is the Hugging Face origin; tests point it at a local server.
	BaseURL string
	Token   string // optional HF token for gated repos

	mu        sync.Mutex
	models    map[string]*Model // by path
	cache     map[string]*Model // header parse cache, by path
	downloads map[string]*Download
	scanned   time.Time
}

func New(dirs ...string) *Library {
	return &Library{
		Dirs: dirs, BaseURL: "https://huggingface.co",
		Client: &http.Client{Transport: &http.Transport{
			Proxy: http.ProxyFromEnvironment, ResponseHeaderTimeout: 30 * time.Second, IdleConnTimeout: 60 * time.Second,
		}},
		models: map[string]*Model{}, cache: map[string]*Model{}, downloads: map[string]*Download{},
	}
}

func (l *Library) cachePath() string { return filepath.Join(l.Dirs[0], ".meshmog-library.json") }

// Scan walks the model directories (three levels deep) and parses the header
// of every new or changed GGUF. Sidecar files and split-file parts are
// skipped: a split model cannot be staged tensor by tensor.
func (l *Library) Scan() {
	l.mu.Lock()
	if len(l.cache) == 0 {
		if b, err := os.ReadFile(l.cachePath()); err == nil {
			var saved []*Model
			if json.Unmarshal(b, &saved) == nil {
				for _, m := range saved {
					l.cache[m.Path] = m
				}
			}
		}
	}
	cache := l.cache
	l.mu.Unlock()

	found := map[string]*Model{}
	dirty := false
	for _, root := range l.Dirs {
		root = filepath.Clean(root)
		depth0 := strings.Count(root, string(filepath.Separator))
		_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
			if err != nil {
				return nil
			}
			if d.IsDir() {
				if strings.Count(p, string(filepath.Separator))-depth0 > 3 || (p != root && strings.HasPrefix(d.Name(), ".")) {
					return filepath.SkipDir
				}
				return nil
			}
			name := d.Name()
			lower := strings.ToLower(name)
			if !strings.HasSuffix(lower, ".gguf") || sidecar(lower) || splitPart(lower) {
				return nil
			}
			info, err := d.Info()
			if err != nil || info.Size() < 1<<20 {
				return nil
			}
			if c := cache[p]; c != nil && c.Bytes == uint64(info.Size()) && c.ModUnix == info.ModTime().Unix() {
				found[p] = c
				return nil
			}
			f, err := gguf.Open(p)
			if err != nil || f.Layers() == 0 {
				return nil
			}
			m := &Model{Path: p, File: name, Name: f.Name(), Arch: f.Arch(), Fingerprint: f.Fingerprint,
				Bytes: f.FileSize, Layers: f.Layers(), ModUnix: info.ModTime().Unix()}
			n, _ := f.Sum(func(t gguf.Tensor) bool { return gguf.ExpertRe.MatchString(t.Name) })
			m.MoE = n > 0
			found[p] = m
			dirty = true
			return nil
		})
	}
	l.mu.Lock()
	for p, m := range found {
		if old := l.cache[p]; old != nil && old.CatalogID != "" && m.CatalogID == "" {
			m.CatalogID = old.CatalogID
		}
	}
	if len(found) != len(l.cache) {
		dirty = true
	}
	l.models, l.cache, l.scanned = found, found, time.Now()
	l.mu.Unlock()
	if dirty {
		l.saveCache()
	}
}

func (l *Library) saveCache() {
	l.mu.Lock()
	list := make([]*Model, 0, len(l.cache))
	for _, m := range l.cache {
		list = append(list, m)
	}
	l.mu.Unlock()
	sort.Slice(list, func(i, j int) bool { return list[i].Path < list[j].Path })
	b, _ := json.MarshalIndent(list, "", " ")
	if os.MkdirAll(l.Dirs[0], 0o755) != nil {
		return
	}
	tmp := l.cachePath() + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, l.cachePath())
	}
}

// sidecar spots files that sit next to a model but are not one: vision
// projectors, importance matrices and speculative-decoding draft heads.
func sidecar(lower string) bool {
	for _, p := range []string{"mmproj", "imatrix", "mtp-", "dflash", "dspark", "eagle3"} {
		if strings.Contains(lower, p) {
			return true
		}
	}
	return false
}

func splitPart(lower string) bool {
	i := strings.LastIndex(lower, "-of-")
	return i > 0 && strings.HasSuffix(lower, ".gguf") && len(lower)-i <= len("-of-00000.gguf")
}

// Models lists local models, largest first. It rescans when the last scan is
// older than maxAge.
func (l *Library) Models(maxAge time.Duration) []Model {
	l.mu.Lock()
	stale := time.Since(l.scanned) > maxAge
	l.mu.Unlock()
	if stale {
		l.Scan()
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]Model, 0, len(l.models))
	for _, m := range l.models {
		out = append(out, *m)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Bytes != out[j].Bytes {
			return out[i].Bytes > out[j].Bytes
		}
		return out[i].Path < out[j].Path
	})
	return out
}

// ByFingerprint finds a local model.
func (l *Library) ByFingerprint(fp string) (Model, bool) {
	for _, m := range l.Models(time.Minute) {
		if m.Fingerprint == fp {
			return m, true
		}
	}
	return Model{}, false
}

// ByCatalogID finds a local model that was downloaded from the catalog, or
// one whose file name matches.
func (l *Library) ByCatalogID(id, file string) (Model, bool) {
	for _, m := range l.Models(time.Minute) {
		if (id != "" && m.CatalogID == id) || (file != "" && m.File == file) {
			return m, true
		}
	}
	return Model{}, false
}

// Downloads returns a snapshot of active and finished downloads.
func (l *Library) Downloads() []Download {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]Download, 0, len(l.downloads))
	for _, d := range l.downloads {
		c := *d
		c.cancel = nil
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].File < out[j].File })
	return out
}

// Spec says what to fetch.
type Spec struct {
	CatalogID string
	Repo      string // "org/name"
	File      string
	Bytes     uint64
	SHA256    string // hex; verified when set
}

// ErrNoSpace means the file does not fit on the model disk.
var ErrNoSpace = errors.New("not enough free disk space")

// Start begins (or resumes) a download in the background. It is idempotent
// per file: a second call while one is running returns the running download.
func (l *Library) Start(spec Spec) (*Download, error) {
	if spec.Repo == "" || spec.File == "" || strings.Contains(spec.File, "..") || strings.ContainsAny(spec.File, "/\\") ||
		strings.Count(spec.Repo, "/") != 1 || strings.Contains(spec.Repo, "..") {
		return nil, fmt.Errorf("bad download spec %s/%s", spec.Repo, spec.File)
	}
	dst := filepath.Join(l.Dirs[0], spec.File)
	l.mu.Lock()
	if d := l.downloads[spec.File]; d != nil && (d.State == "downloading" || d.State == "verifying") {
		c := *d
		l.mu.Unlock()
		return &c, nil
	}
	l.mu.Unlock()
	if st, err := os.Stat(dst); err == nil && (spec.Bytes == 0 || uint64(st.Size()) == spec.Bytes) {
		l.tag(dst, spec.CatalogID)
		return &Download{CatalogID: spec.CatalogID, File: spec.File, Bytes: uint64(st.Size()), Done: uint64(st.Size()), State: "ready"}, nil
	}
	if err := os.MkdirAll(l.Dirs[0], 0o755); err != nil {
		return nil, err
	}
	var have uint64
	if st, err := os.Stat(dst + ".part"); err == nil {
		have = uint64(st.Size())
	}
	if free := hw.DiskFree(l.Dirs[0]); spec.Bytes > have && free < spec.Bytes-have+(2<<30) {
		return nil, fmt.Errorf("%w: %s needs %.1f GB, %.1f GB free in %s", ErrNoSpace, spec.File,
			float64(spec.Bytes-have)/1e9, float64(free)/1e9, l.Dirs[0])
	}
	ctx, cancel := context.WithCancel(context.Background())
	d := &Download{CatalogID: spec.CatalogID, File: spec.File, Bytes: spec.Bytes, Done: have, State: "downloading",
		URL: l.BaseURL + "/" + spec.Repo + "/resolve/main/" + spec.File, cancel: cancel}
	l.mu.Lock()
	l.downloads[spec.File] = d
	l.mu.Unlock()
	c := *d
	go l.run(ctx, d, spec, dst)
	return &c, nil
}

// Cancel stops a running download, keeping the partial file for resume.
func (l *Library) Cancel(file string) {
	l.mu.Lock()
	d := l.downloads[file]
	l.mu.Unlock()
	if d != nil && d.cancel != nil {
		d.cancel()
	}
}

func (l *Library) set(d *Download, f func()) {
	l.mu.Lock()
	f()
	l.mu.Unlock()
}

func (l *Library) run(ctx context.Context, d *Download, spec Spec, dst string) {
	err := l.fetch(ctx, d, spec, dst)
	l.set(d, func() {
		switch {
		case err == nil:
			d.State, d.Done = "ready", d.Bytes
		case ctx.Err() != nil:
			d.State = "cancelled"
		default:
			d.State, d.Error = "error", err.Error()
		}
		d.BPS = 0
	})
	if err == nil {
		l.Scan()
		l.tag(dst, spec.CatalogID)
	}
}

func (l *Library) tag(path, catalogID string) {
	if catalogID == "" {
		return
	}
	l.mu.Lock()
	m := l.models[path]
	changed := m != nil && m.CatalogID != catalogID
	if changed {
		m.CatalogID = catalogID
	}
	l.mu.Unlock()
	if changed {
		l.saveCache()
	}
}

func (l *Library) fetch(ctx context.Context, d *Download, spec Spec, dst string) error {
	part := dst + ".part"
	for attempt := 0; ; attempt++ {
		err := l.fetchOnce(ctx, d, part)
		if err == nil {
			break
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		var fatal fatalError
		if errors.As(err, &fatal) || attempt >= 8 {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Duration(min(attempt+1, 5)) * 2 * time.Second):
		}
	}
	st, err := os.Stat(part)
	if err != nil {
		return err
	}
	if spec.Bytes != 0 && uint64(st.Size()) != spec.Bytes {
		return fmt.Errorf("size mismatch: got %d bytes, want %d", st.Size(), spec.Bytes)
	}
	if spec.SHA256 != "" {
		l.set(d, func() { d.State = "verifying" })
		sum, err := fileSHA256(ctx, part)
		if err != nil {
			return err
		}
		if !strings.EqualFold(sum, spec.SHA256) {
			_ = os.Remove(part)
			return fmt.Errorf("sha256 mismatch (got %s); the partial file was deleted", sum[:16])
		}
	}
	return os.Rename(part, dst)
}

type fatalError struct{ error }

func (l *Library) fetchOnce(ctx context.Context, d *Download, part string) error {
	fh, err := os.OpenFile(part, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return fatalError{err}
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return fatalError{err}
	}
	have := uint64(st.Size())
	if d.Bytes != 0 && have >= d.Bytes {
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, "GET", d.URL, nil)
	if err != nil {
		return fatalError{err}
	}
	if have > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", have))
	}
	if l.Token != "" {
		req.Header.Set("Authorization", "Bearer "+l.Token)
	}
	req.Header.Set("User-Agent", "meshmog")
	resp, err := l.Client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
		if have > 0 { // server ignored the range: start over
			if err := fh.Truncate(0); err != nil {
				return fatalError{err}
			}
			have = 0
		}
		if resp.ContentLength > 0 {
			l.set(d, func() { d.Bytes = uint64(resp.ContentLength) })
		}
	case http.StatusPartialContent:
		if resp.ContentLength > 0 {
			l.set(d, func() { d.Bytes = have + uint64(resp.ContentLength) })
		}
	case http.StatusRequestedRangeNotSatisfiable:
		return nil
	case http.StatusUnauthorized, http.StatusForbidden:
		return fatalError{fmt.Errorf("Hugging Face refused the download (%s): the repo may be gated; set HF_TOKEN", resp.Status)}
	case http.StatusNotFound:
		return fatalError{fmt.Errorf("file not found on Hugging Face: %s", d.URL)}
	default:
		return fmt.Errorf("download failed: %s", resp.Status)
	}
	l.set(d, func() { d.Done = have })
	buf := make([]byte, 1<<20)
	last, lastDone := time.Now(), have
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			if _, werr := fh.Write(buf[:n]); werr != nil {
				return fatalError{werr}
			}
			have += uint64(n)
			if dt := time.Since(last); dt >= 500*time.Millisecond {
				bps := float64(have-lastDone) / dt.Seconds()
				l.set(d, func() { d.Done, d.BPS = have, 0.6*d.BPS+0.4*bps })
				last, lastDone = time.Now(), have
			}
		}
		if rerr == io.EOF {
			l.set(d, func() { d.Done = have })
			return nil
		}
		if rerr != nil {
			return rerr
		}
	}
}

func fileSHA256(ctx context.Context, path string) (string, error) {
	fh, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer fh.Close()
	h := sha256.New()
	buf := make([]byte, 4<<20)
	for {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		n, err := fh.Read(buf)
		h.Write(buf[:n])
		if err == io.EOF {
			return hex.EncodeToString(h.Sum(nil)), nil
		}
		if err != nil {
			return "", err
		}
	}
}
