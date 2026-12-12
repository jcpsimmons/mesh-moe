package enginedl

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func assets(tag string, suffixes ...string) []Asset {
	var out []Asset
	for _, s := range suffixes {
		out = append(out, Asset{Name: "llama-" + tag + "-bin-" + s + ".tar.gz"})
	}
	return out
}

func TestPick(t *testing.T) {
	const tag = "b1"
	all := assets(tag, "macos-arm64", "macos-x64", "ubuntu-x64", "ubuntu-arm64", "ubuntu-vulkan-x64",
		"ubuntu-cuda-13.5-x64", "ubuntu-cuda-12.8-x64", "ubuntu-cuda-13.5-arm64", "ubuntu-rocm-10.0-x64", "win-cpu-x64")
	all = append(all, Asset{Name: "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"})
	cases := []struct {
		os, arch, variant, want string
		fail                    bool
	}{
		{"darwin", "arm64", "cpu", "llama-b1-bin-macos-arm64.tar.gz", false},
		{"darwin", "amd64", "cpu", "llama-b1-bin-macos-x64.tar.gz", false},
		{"darwin", "arm64", "cuda", "", true},
		{"linux", "amd64", "cpu", "llama-b1-bin-ubuntu-x64.tar.gz", false},
		{"linux", "amd64", "vulkan", "llama-b1-bin-ubuntu-vulkan-x64.tar.gz", false},
		{"linux", "amd64", "cuda", "llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", false},
		{"linux", "arm64", "cpu", "llama-b1-bin-ubuntu-arm64.tar.gz", false},
		{"linux", "arm64", "cuda", "llama-b1-bin-ubuntu-cuda-13.5-arm64.tar.gz", false},
		{"linux", "arm64", "vulkan", "", true},
		{"linux", "amd64", "rocm", "", true},
		{"windows", "amd64", "cpu", "", true},
		{"linux", "386", "cpu", "", true},
	}
	for _, c := range cases {
		a, err := Pick(all, tag, c.os, c.arch, c.variant)
		if c.fail {
			if err == nil {
				t.Errorf("%v: want error, got %s", c, a.Name)
			}
			continue
		}
		if err != nil || a.Name != c.want {
			t.Errorf("%v: got %q, %v", c, a.Name, err)
		}
	}
	if _, err := Pick(all, "b2", "linux", "amd64", "cpu"); err == nil {
		t.Error("wrong tag should find nothing")
	}
}

func TestCudaVersionOrder(t *testing.T) {
	a := assets("b1", "ubuntu-cuda-12.10-x64", "ubuntu-cuda-12.9-x64")
	got, err := Pick(a, "b1", "linux", "amd64", "cuda")
	if err != nil || !strings.Contains(got.Name, "12.9") {
		t.Fatalf("got %v %v", got.Name, err)
	}
}

func TestAutoVariant(t *testing.T) {
	has := func(names ...string) func(string) bool {
		return func(n string) bool {
			for _, x := range names {
				if x == n {
					return true
				}
			}
			return false
		}
	}
	if v := AutoVariant("darwin", "arm64", has("nvidia-smi")); v != "cpu" {
		t.Errorf("darwin: %s", v)
	}
	if v := AutoVariant("linux", "amd64", has("nvidia-smi", "vulkaninfo")); v != "cuda" {
		t.Errorf("cuda: %s", v)
	}
	if v := AutoVariant("linux", "amd64", has("vulkaninfo")); v != "vulkan" {
		t.Errorf("vulkan: %s", v)
	}
	if v := AutoVariant("linux", "amd64", has()); v != "cpu" {
		t.Errorf("cpu: %s", v)
	}
}

type ent struct {
	name, body, link string
	typ              byte
	mode             int64
}

func makeTar(t *testing.T, ents []ent) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "a.tar.gz")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	gz := gzip.NewWriter(f)
	tw := tar.NewWriter(gz)
	for _, e := range ents {
		if e.typ == 0 {
			e.typ = tar.TypeReg
		}
		if e.mode == 0 {
			e.mode = 0o644
		}
		h := &tar.Header{Name: e.name, Typeflag: e.typ, Mode: e.mode, Linkname: e.link}
		if e.typ == tar.TypeReg {
			h.Size = int64(len(e.body))
		}
		if err := tw.WriteHeader(h); err != nil {
			t.Fatal(err)
		}
		if e.typ == tar.TypeReg {
			tw.Write([]byte(e.body))
		}
	}
	tw.Close()
	gz.Close()
	f.Close()
	return p
}

func TestExtractTar(t *testing.T) {
	arc := makeTar(t, []ent{
		{name: "llama-b1/", typ: tar.TypeDir, mode: 0o755},
		{name: "llama-b1/llama-server", body: "x", mode: 0o755},
		{name: "llama-b1/ggml-rpc-server", body: "y", mode: 0o755},
		{name: "llama-b1/libggml.so.0", body: "lib"},
		{name: "llama-b1/libggml.so", typ: tar.TypeSymlink, link: "libggml.so.0"},
	})
	dst := t.TempDir()
	if err := Extract(arc, dst); err != nil {
		t.Fatal(err)
	}
	bin, err := FindBin(dst)
	if err != nil || filepath.Base(bin) != "llama-b1" {
		t.Fatalf("FindBin %q %v", bin, err)
	}
	st, err := os.Stat(filepath.Join(bin, "llama-server"))
	if err != nil || st.Mode().Perm()&0o100 == 0 {
		t.Errorf("exec bit lost: %v %v", st, err)
	}
	if l, err := os.Readlink(filepath.Join(bin, "libggml.so")); err != nil || l != "libggml.so.0" {
		t.Errorf("symlink: %q %v", l, err)
	}
}

func TestExtractTarRejects(t *testing.T) {
	bad := map[string][]ent{
		"dotdot":        {{name: "../evil", body: "x"}},
		"nested dotdot": {{name: "a/../../evil", body: "x"}},
		"absolute":      {{name: "/tmp/evil", body: "x"}},
		"link out":      {{name: "l", typ: tar.TypeSymlink, link: "../outside"}},
		"link abs":      {{name: "l", typ: tar.TypeSymlink, link: "/etc"}},
		"hardlink out":  {{name: "h", typ: tar.TypeLink, link: "../x"}},
		"through link": {
			{name: "x", typ: tar.TypeDir, mode: 0o755},
			{name: "x/l", typ: tar.TypeSymlink, link: ".."},
			{name: "x/l/l2", typ: tar.TypeSymlink, link: ".."},
			{name: "x/l/l2/evil", body: "x"},
		},
		"device": {{name: "dev", typ: tar.TypeChar}},
	}
	for name, ents := range bad {
		parent := t.TempDir()
		dst := filepath.Join(parent, "dst")
		if err := Extract(makeTar(t, ents), dst); err == nil {
			t.Errorf("%s: want error", name)
		}
		for _, p := range []string{filepath.Join(parent, "evil"), filepath.Join(parent, "outside"), "/tmp/evil"} {
			if _, err := os.Lstat(p); err == nil {
				t.Errorf("%s: %s was created", name, p)
				os.Remove(p)
			}
		}
	}
}

func TestExtractZip(t *testing.T) {
	mk := func(names ...string) string {
		p := filepath.Join(t.TempDir(), "a.zip")
		f, _ := os.Create(p)
		zw := zip.NewWriter(f)
		for _, n := range names {
			w, _ := zw.Create(n)
			w.Write([]byte("x"))
		}
		zw.Close()
		f.Close()
		return p
	}
	dst := t.TempDir()
	if err := Extract(mk("bin/llama-server", "bin/ggml-rpc-server"), dst); err != nil {
		t.Fatal(err)
	}
	if _, err := FindBin(dst); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"../evil", "/abs/evil", "a/../../evil", `..\evil`} {
		parent := t.TempDir()
		if err := Extract(mk(n), filepath.Join(parent, "dst")); err == nil {
			t.Errorf("%q: want error", n)
		}
		if _, err := os.Stat(filepath.Join(parent, "evil")); err == nil {
			t.Errorf("%q escaped", n)
		}
	}
}

func TestNewest(t *testing.T) {
	root := t.TempDir()
	mkBin := func(tag string) {
		d := filepath.Join(root, tag, "llama-"+tag)
		os.MkdirAll(d, 0o755)
		os.WriteFile(filepath.Join(d, "llama-server"), nil, 0o755)
		os.WriteFile(filepath.Join(d, "ggml-rpc-server"), nil, 0o755)
	}
	mkBin("b900")
	mkBin("b13171")
	os.MkdirAll(filepath.Join(root, "b99999"), 0o755) // empty: skipped
	got := Newest(root)
	if !strings.Contains(got, "b13171") {
		t.Errorf("got %q", got)
	}
	if Newest(filepath.Join(root, "missing")) != "" {
		t.Error("missing root should give empty")
	}
}

func TestInstallFromServer(t *testing.T) {
	arc := makeTar(t, []ent{
		{name: "llama-b7/llama-server", body: "s", mode: 0o755},
		{name: "llama-b7/ggml-rpc-server", body: "r", mode: 0o755},
	})
	body, _ := os.ReadFile(arc)
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/o/r/releases/tags/b7":
			json.NewEncoder(w).Encode(map[string]any{"assets": []Asset{
				{Name: "llama-b7-bin-ubuntu-x64.tar.gz", URL: srv.URL + "/dl", Size: int64(len(body))},
			}})
		case "/dl":
			w.Write(body)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()
	root := t.TempDir()
	o := Options{Client: srv.Client(), APIBase: srv.URL, Repo: "o/r", Tag: "b7", Variant: "auto",
		GOOS: "linux", GOARCH: "amd64", Root: root, Have: func(string) bool { return false }}
	res, err := Install(context.Background(), o)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Download || res.Variant != "cpu" || !HasServer(res.BinDir) || !strings.HasPrefix(res.BinDir, filepath.Join(root, "b7")) {
		t.Errorf("result %+v", res)
	}
	srv.Close() // a second call must not touch the network
	res, err = Install(context.Background(), o)
	if err != nil || res.Download {
		t.Errorf("reinstall: %+v %v", res, err)
	}
	if _, err := Install(context.Background(), Options{Tag: "main", GOOS: "linux", GOARCH: "amd64", Root: root}); err == nil {
		t.Error("bad tag accepted")
	}
	if _, err := Install(context.Background(), Options{GOOS: "windows", GOARCH: "amd64", Root: root}); err == nil || !strings.Contains(err.Error(), "from source") {
		t.Errorf("windows error: %v", err)
	}
}
