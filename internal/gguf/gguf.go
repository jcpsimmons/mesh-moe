// Package gguf reads the header of a GGUF model file: metadata key/values and
// the tensor index (name, type, shape, absolute byte range). It never loads
// tensor data; callers stream the ranges they need.
package gguf

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"regexp"
	"sort"
	"strconv"
)

// typeInfo is {block size, bytes per block}, generated from ggml_blck_size /
// ggml_type_size at llama.cpp 29b52d39.
var typeInfo = map[uint32][2]uint64{
	0: {1, 4}, 1: {1, 2}, 2: {32, 18}, 3: {32, 20}, 6: {32, 22}, 7: {32, 24}, 8: {32, 34}, 9: {32, 36},
	10: {256, 84}, 11: {256, 110}, 12: {256, 144}, 13: {256, 176}, 14: {256, 210}, 15: {256, 292},
	16: {256, 66}, 17: {256, 74}, 18: {256, 98}, 19: {256, 50}, 20: {32, 18}, 21: {256, 110},
	22: {256, 82}, 23: {256, 136}, 24: {1, 1}, 25: {1, 2}, 26: {1, 4}, 27: {1, 8}, 28: {1, 8},
	29: {256, 56}, 30: {1, 2}, 34: {256, 54}, 35: {256, 66}, 39: {32, 17}, 40: {64, 36},
	41: {128, 18}, 42: {64, 18}, 43: {1, 1},
}

var typeNames = map[uint32]string{
	0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
	10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
	17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
	24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
	35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

// Tensor is one entry of the tensor index.
type Tensor struct {
	Name   string
	Type   uint32
	Dims   []uint64
	Offset uint64 // absolute offset in the file
	Size   uint64 // exact ggml_nbytes; 0 if the type is unknown
}

// TypeName is the ggml type name, e.g. "Q4_K".
func (t Tensor) TypeName() string {
	if n, ok := typeNames[t.Type]; ok {
		return n
	}
	return "type" + strconv.Itoa(int(t.Type))
}

// File is a parsed GGUF header.
type File struct {
	Path        string
	Version     uint32
	KV          map[string]any
	Tensors     []Tensor
	DataOffset  uint64
	FileSize    uint64
	Fingerprint string // sha256(header bytes || file size), short hex
}

// Arch is general.architecture.
func (f *File) Arch() string { s, _ := f.KV["general.architecture"].(string); return s }

// Name is general.name (falls back to the architecture).
func (f *File) Name() string {
	if s, ok := f.KV["general.name"].(string); ok && s != "" {
		return s
	}
	return f.Arch()
}

// Uint reads an integer metadata value with the architecture prefix, e.g. "block_count".
func (f *File) Uint(key string) uint64 {
	v, ok := f.KV[f.Arch()+"."+key]
	if !ok {
		return 0
	}
	switch x := v.(type) {
	case uint8:
		return uint64(x)
	case uint16:
		return uint64(x)
	case uint32:
		return uint64(x)
	case uint64:
		return x
	case int32:
		return uint64(x)
	case int64:
		return uint64(x)
	}
	return 0
}

// Layers is <arch>.block_count.
func (f *File) Layers() int { return int(f.Uint("block_count")) }

var blkRe = regexp.MustCompile(`^blk\.(\d+)\.`)

// Layer returns the block index of a tensor name, or -1.
func Layer(name string) int {
	m := blkRe.FindStringSubmatch(name)
	if m == nil {
		return -1
	}
	n, _ := strconv.Atoi(m[1])
	return n
}

// ExpertRe matches routed-expert weight tensors (not shared experts).
var ExpertRe = regexp.MustCompile(`^blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.`)

// Sum adds the sizes of the tensors matching keep.
func (f *File) Sum(keep func(Tensor) bool) (n int, bytes uint64) {
	for _, t := range f.Tensors {
		if keep(t) {
			n++
			bytes += t.Size
		}
	}
	return
}

type reader struct {
	r     *bufio.Reader
	n     uint64
	limit uint64
	err   error
}

func (r *reader) read(p []byte) {
	if r.err != nil {
		return
	}
	var k int
	k, r.err = io.ReadFull(r.r, p)
	r.n += uint64(k)
}
func (r *reader) u8() uint8   { var b [1]byte; r.read(b[:]); return b[0] }
func (r *reader) u16() uint16 { var b [2]byte; r.read(b[:]); return binary.LittleEndian.Uint16(b[:]) }
func (r *reader) u32() uint32 { var b [4]byte; r.read(b[:]); return binary.LittleEndian.Uint32(b[:]) }
func (r *reader) u64() uint64 { var b [8]byte; r.read(b[:]); return binary.LittleEndian.Uint64(b[:]) }
func (r *reader) str() string {
	n := r.u64()
	if r.err != nil || n > 1<<24 {
		if r.err == nil {
			r.err = fmt.Errorf("gguf: string length %d too large", n)
		}
		return ""
	}
	b := make([]byte, n)
	r.read(b)
	return string(b)
}

func (r *reader) value(t uint32) any {
	switch t {
	case 0:
		return r.u8()
	case 1:
		return int8(r.u8())
	case 2:
		return r.u16()
	case 3:
		return int16(r.u16())
	case 4:
		return r.u32()
	case 5:
		return int32(r.u32())
	case 6:
		return r.u32() // float32 bits; not needed
	case 7:
		return r.u8() != 0
	case 8:
		return r.str()
	case 9:
		et := r.u32()
		n := r.u64()
		if et == 8 || n <= 64 {
			out := make([]any, 0, min(n, 64))
			for i := uint64(0); i < n && r.err == nil; i++ {
				v := r.value(et)
				if i < 64 {
					out = append(out, v)
				}
			}
			return out
		}
		// large numeric arrays (token scores etc.): skip
		sz := map[uint32]uint64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
		if sz == 0 {
			r.err = fmt.Errorf("gguf: array of type %d", et)
			return nil
		}
		if n > (r.limit-r.n)/sz {
			r.err = fmt.Errorf("gguf: array of %d x %d bytes exceeds file size", n, sz)
			return nil
		}
		_, err := r.r.Discard(int(n * sz))
		r.n += n * sz
		if err != nil {
			r.err = err
		}
		return fmt.Sprintf("[%d items]", n)
	case 10:
		return r.u64()
	case 11:
		return int64(r.u64())
	case 12:
		return r.u64() // float64 bits
	}
	r.err = fmt.Errorf("gguf: unknown value type %d", t)
	return nil
}

// Open parses the header of a GGUF file.
func Open(path string) (*File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return nil, err
	}
	r := &reader{r: bufio.NewReaderSize(fh, 1<<20), limit: uint64(st.Size())}
	var magic [4]byte
	r.read(magic[:])
	if string(magic[:]) != "GGUF" {
		return nil, fmt.Errorf("%s: not a GGUF file", path)
	}
	f := &File{Path: path, KV: map[string]any{}, FileSize: uint64(st.Size())}
	f.Version = r.u32()
	nt := r.u64()
	nkv := r.u64()
	if nt > 1<<20 || nkv > 1<<20 {
		return nil, fmt.Errorf("%s: absurd header counts (tensors=%d kv=%d)", path, nt, nkv)
	}
	for i := uint64(0); i < nkv && r.err == nil; i++ {
		k := r.str()
		f.KV[k] = r.value(r.u32())
	}
	rel := make([]uint64, 0, min(nt, 65536))
	for i := uint64(0); i < nt && r.err == nil; i++ {
		t := Tensor{Name: r.str()}
		nd := r.u32()
		if nd > 16 {
			r.err = fmt.Errorf("tensor %s has %d dims (>16)", t.Name, nd)
			break
		}
		for d := uint32(0); d < nd; d++ {
			t.Dims = append(t.Dims, r.u64())
		}
		t.Type = r.u32()
		rel = append(rel, r.u64())
		if ti, ok := typeInfo[t.Type]; ok {
			ne := uint64(1)
			for _, d := range t.Dims {
				ne *= d
			}
			t.Size = ne / ti[0] * ti[1]
		}
		f.Tensors = append(f.Tensors, t)
	}
	if r.err != nil {
		return nil, fmt.Errorf("%s: %w", path, r.err)
	}
	align := uint64(32)
	if a, ok := f.KV["general.alignment"].(uint32); ok && a > 0 {
		align = uint64(a)
	}
	f.DataOffset = (r.n + align - 1) / align * align
	for i := range f.Tensors {
		f.Tensors[i].Offset = f.DataOffset + rel[i]
	}
	// Sanity: sizes must fit before the next tensor.
	idx := make([]int, len(f.Tensors))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return f.Tensors[idx[a]].Offset < f.Tensors[idx[b]].Offset })
	for j, i := range idx {
		end := f.FileSize
		if j+1 < len(idx) {
			end = f.Tensors[idx[j+1]].Offset
		}
		if t := f.Tensors[i]; t.Offset+t.Size > end {
			return nil, fmt.Errorf("%s: tensor %s overruns its range", path, t.Name)
		}
	}
	h := sha256.New()
	if _, err := io.Copy(h, io.NewSectionReader(fh, 0, int64(f.DataOffset))); err != nil {
		return nil, err
	}
	var sz [8]byte
	binary.LittleEndian.PutUint64(sz[:], f.FileSize)
	h.Write(sz[:])
	f.Fingerprint = hex.EncodeToString(h.Sum(nil))[:16]
	return f, nil
}
