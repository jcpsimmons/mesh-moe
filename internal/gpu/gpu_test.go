package gpu

import (
	"context"
	"encoding/binary"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"strings"
	"testing"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
	"github.com/jcpsimmons/mesh-moe/internal/gguf"
)

// toy GGUF: 4 layers, each with an attention tensor and a big expert tensor.
func toy(t *testing.T) *gguf.File {
	t.Helper()
	var b []byte
	u32 := func(v uint32) { b = binary.LittleEndian.AppendUint32(b, v) }
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }
	type tt struct {
		name string
		ne   uint64
	}
	var ts []tt
	for l := 0; l < 4; l++ {
		ts = append(ts, tt{fmt.Sprintf("blk.%d.attn_q.weight", l), 64},
			tt{fmt.Sprintf("blk.%d.ffn_up_exps.weight", l), (HashThreshold / 4) + 1024})
	}
	ts = append(ts, tt{"output.weight", 64})
	b = append(b, "GGUF"...)
	u32(3)
	u64(uint64(len(ts)))
	u64(2)
	str("general.architecture")
	u32(8)
	str("toy")
	str("toy.block_count")
	u32(4)
	u32(4)
	off := uint64(0)
	for _, x := range ts {
		str(x.name)
		u32(1)
		u64(x.ne)
		u32(0)
		u64(off)
		off += (x.ne*4 + 31) / 32 * 32
	}
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	data := make([]byte, off)
	for i := range data {
		data[i] = byte(i*31 + i>>9)
	}
	b = append(b, data...)
	p := filepath.Join(t.TempDir(), "toy.gguf")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := gguf.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestPlanExperts(t *testing.T) {
	f := toy(t)
	r := &Remote{Addr: "bigbox:9443", Endpoint: "127.0.0.1:5000"}
	p, err := NewPlan(f, "experts", []*Remote{r}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if Ranges(r.Layers) != "0-1" || len(r.Tensors) != 2 {
		t.Fatalf("layers %s tensors %v", Ranges(r.Layers), r.Tensors)
	}
	for _, n := range r.Tensors {
		if !strings.Contains(n, "_exps") {
			t.Fatalf("non-expert tensor %s placed remote", n)
		}
	}
	args := strings.Join(p.Args(), " ")
	want := `--rpc 127.0.0.1:5000 -ngl 999 -ts 0,1 -ot blk\.(0|1)\.ffn_(gate|up|down|gate_up)_exps\.=RPC0[127.0.0.1:5000]`
	if args != want {
		t.Fatalf("args\n got %s\nwant %s", args, want)
	}
}

// llamaLayerDevice reproduces llama.cpp's layer -> device assignment.
func llamaLayerDevice(ts []float64, nLayer, il int) int {
	sum := 0.0
	splits := make([]float64, len(ts))
	for i, v := range ts {
		sum += v
		splits[i] = sum
	}
	x := float64(il) / float64(nLayer+1)
	for i := range splits {
		if splits[i]/sum > x {
			return i
		}
	}
	return len(ts)
}

func TestPlanLayersMatchesLlamaSplit(t *testing.T) {
	f := toy(t)
	for per := 1; per <= 3; per++ {
		r := &Remote{Endpoint: "127.0.0.1:5000"}
		p, err := NewPlan(f, "layers", []*Remote{r}, per)
		if err != nil {
			t.Fatal(err)
		}
		args := p.Args()
		var tsArg string
		for i, a := range args {
			if a == "-ts" {
				tsArg = args[i+1]
			}
		}
		var ts []float64
		for _, s := range strings.Split(tsArg, ",") {
			var v float64
			fmt.Sscan(s, &v)
			ts = append(ts, v)
		}
		for il := 0; il < p.NLayers; il++ {
			dev := llamaLayerDevice(ts, p.NLayers, il)
			wantRemote := p.Owner[il] == 0
			if (dev == 0) != wantRemote {
				t.Fatalf("per=%d layer %d: llama device %d, plan owner %d (ts %s)", per, il, dev, p.Owner[il], tsArg)
			}
		}
	}
}

func TestStagerMatchesRPCHash(t *testing.T) {
	f := toy(t)
	dir := t.TempDir()
	s, err := NewStager(f, dir)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{"blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight"}
	resp := s.Stage(context.Background(), &moev1.StageRequest{ModelFingerprint: f.Fingerprint, TensorNames: names})
	if resp.GetError() != "" || resp.GetStaged() != 1 {
		t.Fatalf("stage: %+v", resp)
	}
	// ggml-rpc names cache files by FNV-1a-64 of the tensor bytes.
	var tn gguf.Tensor
	for _, x := range f.Tensors {
		if x.Name == names[0] {
			tn = x
		}
	}
	raw, _ := os.ReadFile(f.Path)
	h := fnv.New64a()
	h.Write(raw[tn.Offset : tn.Offset+tn.Size])
	cached, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("%016x", h.Sum64())))
	if err != nil || uint64(len(cached)) != tn.Size {
		t.Fatalf("cache file missing or wrong size: %v", err)
	}
	again := s.Stage(context.Background(), &moev1.StageRequest{TensorNames: names})
	if again.GetAlready() != 1 || again.GetStaged() != 0 {
		t.Fatalf("restage: %+v", again)
	}
	bad := s.Stage(context.Background(), &moev1.StageRequest{ModelFingerprint: "nope", TensorNames: names})
	if bad.GetError() == "" {
		t.Fatal("fingerprint mismatch accepted")
	}
}
