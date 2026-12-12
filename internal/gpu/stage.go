package gpu

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"io"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/gguf"
)

// HashThreshold mirrors ggml-rpc: only tensors strictly larger than this are
// sent by hash (and so can be served from the server's cache).
const HashThreshold = 10 << 20

// Stager writes tensors from a local GGUF into the ggml-rpc-server cache
// directory under their FNV-1a-64 content hash, exactly as the server would
// after receiving them. A client that later uploads the same tensor sends
// only the hash; the bytes never cross the network.
type Stager struct {
	Dir string // <LLAMA_CACHE>/rpc

	mu    sync.Mutex
	index map[string]string // fingerprint/tensor -> hash file name

	Done, Total atomic.Uint64 // progress of the current Stage call, bytes
}

func NewStager(dir string) (*Stager, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	if stale, err := filepath.Glob(filepath.Join(dir, ".stage-*")); err == nil {
		for _, p := range stale {
			_ = os.Remove(p)
		}
	}
	s := &Stager{Dir: dir, index: map[string]string{}}
	if b, err := os.ReadFile(s.indexPath()); err == nil {
		_ = json.Unmarshal(b, &s.index)
	}
	return s, nil
}

func (s *Stager) indexPath() string { return filepath.Join(s.Dir, "meshmog-index.json") }

func (s *Stager) saveIndex() {
	s.mu.Lock()
	b, _ := json.MarshalIndent(s.index, "", " ")
	s.mu.Unlock()
	tmp := s.indexPath() + ".tmp"
	if os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, s.indexPath())
	}
}

// Stage caches the named tensors of f. Unknown names are an error; tensors at
// or below HashThreshold are skipped (ggml-rpc always sends those inline).
func (s *Stager) Stage(ctx context.Context, f *gguf.File, req *mogv1.StageRequest) *mogv1.StageResponse {
	t0 := time.Now()
	resp := &mogv1.StageResponse{}
	if fp := req.GetModelFingerprint(); fp != "" && fp != f.Fingerprint {
		resp.Error = fmt.Sprintf("model fingerprint mismatch: have %s, asked for %s", f.Fingerprint, fp)
		return resp
	}
	byName := make(map[string]gguf.Tensor, len(f.Tensors))
	for _, t := range f.Tensors {
		byName[t.Name] = t
	}
	var todo []gguf.Tensor
	var total uint64
	for _, n := range req.GetTensorNames() {
		t, ok := byName[n]
		if !ok {
			resp.Error = "unknown tensor " + n
			return resp
		}
		if t.Size <= HashThreshold {
			continue
		}
		todo = append(todo, t)
		total += t.Size
	}
	s.Done.Store(0)
	s.Total.Store(total)
	fh, err := os.Open(f.Path)
	if err != nil {
		resp.Error = err.Error()
		return resp
	}
	defer fh.Close()

	var (
		mu       sync.Mutex
		firstErr error
		wg       sync.WaitGroup
		ch       = make(chan gguf.Tensor)
	)
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 2<<20)
			for t := range ch {
				already, err := s.stageOne(fh, f.Fingerprint, t, buf)
				mu.Lock()
				switch {
				case err != nil && firstErr == nil:
					firstErr = err
				case err == nil && already:
					resp.Already++
				case err == nil:
					resp.Staged++
					resp.Bytes += t.Size
				}
				mu.Unlock()
				s.Done.Add(t.Size)
			}
		}()
	}
	for _, t := range todo {
		if ctx.Err() != nil {
			break
		}
		ch <- t
	}
	close(ch)
	wg.Wait()
	s.saveIndex()
	if firstErr != nil {
		resp.Error = firstErr.Error()
	} else if ctx.Err() != nil {
		resp.Error = ctx.Err().Error()
	}
	resp.ElapsedMs = uint32(time.Since(t0).Milliseconds())
	return resp
}

func (s *Stager) stageOne(fh *os.File, fingerprint string, t gguf.Tensor, buf []byte) (already bool, err error) {
	key := fingerprint + "/" + t.Name
	s.mu.Lock()
	name := s.index[key]
	s.mu.Unlock()
	if name != "" {
		if st, err := os.Stat(filepath.Join(s.Dir, name)); err == nil && uint64(st.Size()) == t.Size {
			return true, nil
		}
	}
	tmp, err := os.CreateTemp(s.Dir, ".stage-*")
	if err != nil {
		return false, err
	}
	defer os.Remove(tmp.Name())
	h := fnv.New64a()
	if _, err := io.CopyBuffer(io.MultiWriter(tmp, h), io.NewSectionReader(fh, int64(t.Offset), int64(t.Size)), buf); err != nil {
		tmp.Close()
		return false, err
	}
	if err := tmp.Close(); err != nil {
		return false, err
	}
	name = fmt.Sprintf("%016x", h.Sum64())
	dst := filepath.Join(s.Dir, name)
	if st, err := os.Stat(dst); err == nil && uint64(st.Size()) == t.Size {
		already = true
	} else if err := os.Rename(tmp.Name(), dst); err != nil {
		return false, err
	}
	s.mu.Lock()
	s.index[key] = name
	s.mu.Unlock()
	return already, nil
}
