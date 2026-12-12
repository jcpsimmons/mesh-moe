package gguf

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// writeGGUF writes a minimal v3 GGUF with the given tensors (all F32).
func writeGGUF(t *testing.T, tensors map[string][]uint64, order []string) string {
	t.Helper()
	var b []byte
	u32 := func(v uint32) { b = binary.LittleEndian.AppendUint32(b, v) }
	u64 := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	str := func(s string) { u64(uint64(len(s))); b = append(b, s...) }
	b = append(b, "GGUF"...)
	u32(3)
	u64(uint64(len(order)))
	u64(2)
	str("general.architecture")
	u32(8)
	str("toy")
	str("toy.block_count")
	u32(4)
	u32(2)
	off := uint64(0)
	offs := map[string]uint64{}
	for _, n := range order {
		dims := tensors[n]
		str(n)
		u32(uint32(len(dims)))
		ne := uint64(1)
		for _, d := range dims {
			u64(d)
			ne *= d
		}
		u32(0) // F32
		u64(off)
		offs[n] = off
		off += (ne*4 + 31) / 32 * 32
	}
	for len(b)%32 != 0 {
		b = append(b, 0)
	}
	data := make([]byte, off)
	for i := range data {
		data[i] = byte(i * 7)
	}
	b = append(b, data...)
	p := filepath.Join(t.TempDir(), "toy.gguf")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestOpen(t *testing.T) {
	order := []string{"token_embd.weight", "blk.0.ffn_up_exps.weight", "blk.1.attn_q.weight", "blk.1.ffn_down_exps.weight"}
	p := writeGGUF(t, map[string][]uint64{
		order[0]: {8, 4}, order[1]: {16, 3}, order[2]: {5}, order[3]: {16, 3},
	}, order)
	f, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	if f.Arch() != "toy" || f.Layers() != 2 || len(f.Tensors) != 4 {
		t.Fatalf("arch=%q layers=%d tensors=%d", f.Arch(), f.Layers(), len(f.Tensors))
	}
	if f.Tensors[0].Size != 8*4*4 || f.Tensors[2].Size != 20 {
		t.Fatalf("sizes %d %d", f.Tensors[0].Size, f.Tensors[2].Size)
	}
	if f.Tensors[0].Offset%32 != 0 || f.Tensors[1].Offset != f.Tensors[0].Offset+128 {
		t.Fatalf("offsets %d %d", f.Tensors[0].Offset, f.Tensors[1].Offset)
	}
	n, bytes := f.Sum(func(t Tensor) bool { return ExpertRe.MatchString(t.Name) })
	if n != 2 || bytes != 2*16*3*4 {
		t.Fatalf("experts n=%d bytes=%d", n, bytes)
	}
	if Layer("blk.12.attn_q.weight") != 12 || Layer("output.weight") != -1 {
		t.Fatal("Layer()")
	}
	g, _ := Open(p)
	if f.Fingerprint == "" || g.Fingerprint != f.Fingerprint {
		t.Fatal("fingerprint not stable")
	}
}

func TestOpenRejectsAbsurdHeaderCounts(t *testing.T) {
	var b []byte
	b = append(b, "GGUF"...)
	b = binary.LittleEndian.AppendUint32(b, 3)
	b = binary.LittleEndian.AppendUint64(b, 1<<40) // absurd nt
	b = binary.LittleEndian.AppendUint64(b, 0)
	p := filepath.Join(t.TempDir(), "bad.gguf")
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(p); err == nil {
		t.Fatal("expected absurd tensor count to fail")
	}
}
