package library

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	repo = "org/repo"
	file = "model.gguf"
)

func payload(n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(i*31 + i/251)
	}
	return b
}

func sum(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func newLib(t *testing.T, srv *httptest.Server) (*Library, string) {
	t.Helper()
	dir := t.TempDir()
	l := New(dir)
	l.BaseURL = srv.URL
	l.Client = srv.Client()
	return l, dir
}

// serveFile answers GET /org/repo/resolve/main/model.gguf, honouring Range
// like Hugging Face does. It records the Range headers it saw.
func serveFile(t *testing.T, body []byte, ranges *[]string) *httptest.Server {
	t.Helper()
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/"+repo+"/resolve/main/"+file {
			http.NotFound(w, r)
			return
		}
		if ranges != nil {
			mu.Lock()
			*ranges = append(*ranges, r.Header.Get("Range"))
			mu.Unlock()
		}
		http.ServeContent(w, r, file, time.Time{}, strings.NewReader(string(body)))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func waitDone(t *testing.T, l *Library, name string) Download {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		for _, d := range l.Downloads() {
			if d.File == name && d.State != "downloading" && d.State != "verifying" {
				return d
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("download of %s did not finish: %+v", name, l.Downloads())
	return Download{}
}

func TestDownload(t *testing.T) {
	body := payload(300 << 10)
	srv := serveFile(t, body, nil)
	l, dir := newLib(t, srv)
	d, err := l.Start(Spec{CatalogID: "m:Q4", Repo: repo, File: file, Bytes: uint64(len(body)), SHA256: sum(body)})
	if err != nil {
		t.Fatal(err)
	}
	if d.URL != srv.URL+"/"+repo+"/resolve/main/"+file {
		t.Errorf("url %s", d.URL)
	}
	got := waitDone(t, l, file)
	if got.State != "ready" || got.Done != uint64(len(body)) {
		t.Fatalf("state %+v", got)
	}
	b, err := os.ReadFile(filepath.Join(dir, file))
	if err != nil || sum(b) != sum(body) {
		t.Fatalf("file content wrong: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, file+".part")); !os.IsNotExist(err) {
		t.Error(".part should be renamed away")
	}
	// Starting again with the file in place reports ready without a request.
	srv.Close()
	d, err = l.Start(Spec{Repo: repo, File: file, Bytes: uint64(len(body))})
	if err != nil || d.State != "ready" {
		t.Errorf("second start: %+v %v", d, err)
	}
}

func TestResumeFromPart(t *testing.T) {
	body := payload(400 << 10)
	var ranges []string
	srv := serveFile(t, body, &ranges)
	l, dir := newLib(t, srv)
	have := 123456
	if err := os.WriteFile(filepath.Join(dir, file+".part"), body[:have], 0o644); err != nil {
		t.Fatal(err)
	}
	d, err := l.Start(Spec{Repo: repo, File: file, Bytes: uint64(len(body)), SHA256: sum(body)})
	if err != nil {
		t.Fatal(err)
	}
	if d.Done != uint64(have) {
		t.Errorf("progress should start at %d, got %d", have, d.Done)
	}
	if got := waitDone(t, l, file); got.State != "ready" {
		t.Fatalf("state %+v", got)
	}
	if len(ranges) != 1 || ranges[0] != "bytes=123456-" {
		t.Errorf("ranges %v", ranges)
	}
	b, _ := os.ReadFile(filepath.Join(dir, file))
	if sum(b) != sum(body) {
		t.Error("resumed file differs from the source")
	}
}

func TestServerIgnoresRange(t *testing.T) {
	body := payload(200 << 10)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(body) // always 200, whole file
	}))
	defer srv.Close()
	l, dir := newLib(t, srv)
	os.WriteFile(filepath.Join(dir, file+".part"), []byte("stale partial bytes"), 0o644)
	if _, err := l.Start(Spec{Repo: repo, File: file, Bytes: uint64(len(body)), SHA256: sum(body)}); err != nil {
		t.Fatal(err)
	}
	if got := waitDone(t, l, file); got.State != "ready" {
		t.Fatalf("state %+v", got)
	}
	b, _ := os.ReadFile(filepath.Join(dir, file))
	if sum(b) != sum(body) {
		t.Error("stale prefix was kept")
	}
}

func TestSHA256Mismatch(t *testing.T) {
	body := payload(100 << 10)
	srv := serveFile(t, body, nil)
	l, dir := newLib(t, srv)
	if _, err := l.Start(Spec{Repo: repo, File: file, Bytes: uint64(len(body)), SHA256: strings.Repeat("0", 64)}); err != nil {
		t.Fatal(err)
	}
	got := waitDone(t, l, file)
	if got.State != "error" || !strings.Contains(got.Error, "sha256 mismatch") {
		t.Fatalf("want sha256 error, got %+v", got)
	}
	for _, name := range []string{file, file + ".part"} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Errorf("%s should not exist after a bad checksum", name)
		}
	}
}

func TestSizeMismatch(t *testing.T) {
	body := payload(50 << 10)
	srv := serveFile(t, body, nil)
	l, dir := newLib(t, srv)
	if _, err := l.Start(Spec{Repo: repo, File: file, Bytes: uint64(len(body)) + 10}); err != nil {
		t.Fatal(err)
	}
	got := waitDone(t, l, file)
	if got.State != "error" || !strings.Contains(got.Error, "size mismatch") {
		t.Fatalf("want size error, got %+v", got)
	}
	if _, err := os.Stat(filepath.Join(dir, file)); !os.IsNotExist(err) {
		t.Error("a short file must not be installed")
	}
}

func TestNotFoundIsFatal(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	defer srv.Close()
	l, _ := newLib(t, srv)
	if _, err := l.Start(Spec{Repo: repo, File: file}); err != nil {
		t.Fatal(err)
	}
	got := waitDone(t, l, file)
	if got.State != "error" || !strings.Contains(got.Error, "not found") {
		t.Fatalf("got %+v", got)
	}
}

func TestStartRejectsBadSpec(t *testing.T) {
	l := New(t.TempDir())
	for _, s := range []Spec{
		{Repo: repo, File: "../x.gguf"},
		{Repo: repo, File: "a/b.gguf"},
		{Repo: "norepo", File: file},
		{Repo: "a/b/c", File: file},
		{Repo: "../b", File: file},
		{Repo: repo},
	} {
		if _, err := l.Start(s); err == nil {
			t.Errorf("%+v accepted", s)
		}
	}
}

func TestCancelKeepsPart(t *testing.T) {
	const sent = 4096
	first := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "1000000")
		w.Write(payload(sent))
		w.(http.Flusher).Flush()
		close(first)
		<-r.Context().Done()
	}))
	defer srv.Close()
	l, dir := newLib(t, srv)
	if _, err := l.Start(Spec{Repo: repo, File: file, Bytes: 1000000}); err != nil {
		t.Fatal(err)
	}
	select {
	case <-first:
	case <-time.After(5 * time.Second):
		t.Fatal("server never saw the request")
	}
	// Wait for the bytes to reach disk so the cancel lands mid-stream.
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if st, err := os.Stat(filepath.Join(dir, file+".part")); err == nil && st.Size() == sent {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	l.Cancel(file)
	got := waitDone(t, l, file)
	if got.State != "cancelled" {
		t.Fatalf("state %+v", got)
	}
	st, err := os.Stat(filepath.Join(dir, file+".part"))
	if err != nil || st.Size() != sent {
		t.Errorf(".part should be kept for resume: %v %v", st, err)
	}
	if _, err := os.Stat(filepath.Join(dir, file)); !os.IsNotExist(err) {
		t.Error("cancelled download must not produce the final file")
	}
	l.Cancel("unknown.gguf") // no-op
}

func TestDuplicateStartReturnsRunning(t *testing.T) {
	release := make(chan struct{})
	var hits int
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		hits++
		mu.Unlock()
		<-release
	}))
	defer srv.Close()
	defer close(release)
	l, _ := newLib(t, srv)
	spec := Spec{Repo: repo, File: file, Bytes: 10}
	if _, err := l.Start(spec); err != nil {
		t.Fatal(err)
	}
	d, err := l.Start(spec)
	if err != nil || d.State != "downloading" {
		t.Fatalf("%+v %v", d, err)
	}
	l.Cancel(file)
	waitDone(t, l, file)
	mu.Lock()
	defer mu.Unlock()
	if hits > 1 {
		t.Errorf("server saw %d requests", hits)
	}
}

// writeGGUF writes a small valid GGUF of at least 1 MiB (the scan ignores
// anything smaller).
func writeGGUF(t *testing.T, path string) {
	t.Helper()
	var b []byte
	u32 := func(v uint32) { b = binary.LittleEndian.AppendUint32(b, v) }
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }
	b = append(b, "GGUF"...)
	u32(3)
	u64(1) // tensors
	u64(2) // kv
	str("general.architecture")
	u32(8)
	str("toy")
	str("toy.block_count")
	u32(4)
	u32(2)
	const n = 300000
	str("blk.0.attn_q.weight")
	u32(1)
	u64(n)
	u32(0) // F32
	u64(0)
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	b = append(b, make([]byte, n*4)...)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestScanFilters(t *testing.T) {
	root := t.TempDir()
	keep := []string{
		"good.gguf",
		"sub/nested.gguf",
		"a/b/c/deepest-ok.gguf",
		"Upper-Case.GGUF",
	}
	skip := []string{
		"model-mmproj-F16.gguf",
		"imatrix.gguf",
		"MTP-draft.gguf",
		"model-dflash.gguf",
		"model-dspark.gguf",
		"model-eagle3.gguf",
		"big-00001-of-00003.gguf",
		"big-00003-of-00003.gguf",
		".hidden/model.gguf",
		"a/b/c/d/too-deep.gguf",
	}
	for _, p := range append(append([]string{}, keep...), skip...) {
		writeGGUF(t, filepath.Join(root, p))
	}
	// Not a GGUF, and a GGUF under 1 MiB.
	if err := os.WriteFile(filepath.Join(root, "junk.gguf"), make([]byte, 2<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "small.gguf"), []byte("GGUF"), 0o644); err != nil {
		t.Fatal(err)
	}
	l := New(root)
	l.Scan()
	var got []string
	for _, m := range l.Models(time.Hour) {
		rel, _ := filepath.Rel(root, m.Path)
		got = append(got, rel)
		if m.Arch != "toy" || m.Layers != 2 {
			t.Errorf("%s parsed wrong: %+v", rel, m)
		}
	}
	sort.Strings(got)
	want := append([]string{}, keep...)
	sort.Strings(want)
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("scan found %v\nwant %v", got, want)
	}
	// The second scan reads the cache and finds the same set.
	l2 := New(root)
	l2.Scan()
	if n := len(l2.Models(time.Hour)); n != len(keep) {
		t.Errorf("rescan found %d", n)
	}
}

func TestSidecarAndSplitPart(t *testing.T) {
	for name, want := range map[string]bool{
		"model-q4_k_m.gguf":     false,
		"qwen3-mmproj-f16.gguf": true,
		"imatrix-unsloth.gguf":  true,
		"mtp-head.gguf":         true,
		"llama-dflash.gguf":     true,
		"llama-dspark.gguf":     true,
		"foo-eagle3-q8.gguf":    true,
		"deepseek-v3":           false,
	} {
		if got := sidecar(strings.ToLower(name)); got != want {
			t.Errorf("sidecar(%q) = %v", name, got)
		}
	}
	for name, want := range map[string]bool{
		"model-00001-of-00004.gguf": true,
		"model-00004-of-00004.gguf": true,
		"model-q4_k_m.gguf":         false,
		"out-of-memory.gguf":        false,
		"model-00001-of-00004.bin":  false,
	} {
		if got := splitPart(name); got != want {
			t.Errorf("splitPart(%q) = %v", name, got)
		}
	}
}
