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

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/gguf"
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
	s, err := NewStager(dir)
	if err != nil {
		t.Fatal(err)
	}
	names := []string{"blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight"}
	resp := s.Stage(context.Background(), f, &mogv1.StageRequest{ModelFingerprint: f.Fingerprint, TensorNames: names})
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
	again := s.Stage(context.Background(), f, &mogv1.StageRequest{TensorNames: names})
	if again.GetAlready() != 1 || again.GetStaged() != 0 {
		t.Fatalf("restage: %+v", again)
	}
	bad := s.Stage(context.Background(), f, &mogv1.StageRequest{ModelFingerprint: "nope", TensorNames: names})
	if bad.GetError() == "" {
		t.Fatal("fingerprint mismatch accepted")
	}
}

func budgetFor(bytes uint64) uint64 { return (bytes+(512<<20))*100/94 + 1<<20 }

func TestBudgetPlanSoloWhenItFits(t *testing.T) {
	f := toy(t)
	p, err := NewBudgetPlan(f, "layers", 8<<30, []*Remote{{PeerID: "a", Budget: 8 << 30}}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Remotes) != 0 {
		t.Fatalf("model fits locally but %d remotes were used", len(p.Remotes))
	}
	for l, o := range p.Owner {
		if o != -1 {
			t.Fatalf("layer %d not local", l)
		}
	}
}

func TestBudgetPlanUsesFewestPeers(t *testing.T) {
	f := toy(t)
	_, layer := f.Sum(func(x gguf.Tensor) bool { return gguf.Layer(x.Name) == 0 })
	// Local holds ~1 layer; the first remote can take the other three, so the
	// second (slower) remote must stay out of the path.
	a := &Remote{PeerID: "a", Budget: budgetFor(3*layer + layer/2)}
	b := &Remote{PeerID: "b", Budget: budgetFor(4 * layer)}
	p, err := NewBudgetPlan(f, "layers", budgetFor(layer+layer/2), []*Remote{a, b}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Remotes) != 1 || p.Remotes[0] != a {
		t.Fatalf("want only remote a, got %d remotes", len(p.Remotes))
	}
	if len(a.Layers) == 0 || a.Layers[0] != 0 {
		t.Fatalf("remote should hold the first layers, got %v", a.Layers)
	}
	var local int
	for _, o := range p.Owner {
		if o == -1 {
			local++
		}
	}
	if local == 0 || local+len(a.Layers) != 4 {
		t.Fatalf("bad split: local=%d remote=%v", local, a.Layers)
	}
	if a.Bytes > Usable(a.Budget) || p.LocalBytes > Usable(budgetFor(layer+layer/2)) {
		t.Fatalf("plan exceeds a budget: remote %d local %d", a.Bytes, p.LocalBytes)
	}
	if !strings.Contains(strings.Join(p.Args(), " "), "--rpc") {
		t.Fatal("args missing --rpc")
	}
}

func TestBudgetPlanSpillsToSecondPeer(t *testing.T) {
	f := toy(t)
	_, layer := f.Sum(func(x gguf.Tensor) bool { return gguf.Layer(x.Name) == 0 })
	a := &Remote{PeerID: "a", Budget: budgetFor(layer + layer/2)}
	b := &Remote{PeerID: "b", Budget: budgetFor(2*layer + layer/2)}
	p, err := NewBudgetPlan(f, "layers", budgetFor(layer+layer/2), []*Remote{a, b}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Remotes) != 2 {
		t.Fatalf("want 2 remotes, got %d", len(p.Remotes))
	}
	seen := 0
	for _, r := range p.Remotes {
		seen += len(r.Layers)
		if r.Bytes > Usable(r.Budget) {
			t.Fatalf("remote %s over budget", r.PeerID)
		}
	}
	for _, o := range p.Owner {
		if o == -1 {
			seen++
		}
	}
	if seen != 4 {
		t.Fatalf("layers lost: %d of 4 placed", seen)
	}
}

func TestBudgetPlanNoFit(t *testing.T) {
	f := toy(t)
	_, err := NewBudgetPlan(f, "layers", budgetFor(1<<20), []*Remote{{PeerID: "a", Budget: budgetFor(1 << 20)}}, 0)
	var nf *ErrNoFit
	if err == nil || !errorsAs(err, &nf) || nf.Need <= nf.Have {
		t.Fatalf("want ErrNoFit, got %v", err)
	}
}

func errorsAs(err error, target **ErrNoFit) bool {
	e, ok := err.(*ErrNoFit)
	if ok {
		*target = e
	}
	return ok
}
