package model

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"hash/fnv"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/jcpsimmons/mesh-moe/internal/codec"
)

// Preset is a model shape. Synthetic models are deterministic in (preset, seed):
// every node that runs `init` with the same values derives byte-identical
// shards, so the manifest Merkle root doubles as a swarm compatibility check.
type Preset struct {
	ID         string
	NumLayers  int
	NumExperts int
	TopK       int
	Hidden     int
	FFN        int
	Heads      int
	Vocab      int
}

// Presets available to `mesh-moe init --model`.
var Presets = map[string]Preset{
	"synthetic-tiny":  {ID: "synthetic-tiny", NumLayers: 4, NumExperts: 16, TopK: 2, Hidden: 64, FFN: 128, Heads: 4, Vocab: 259},
	"synthetic-small": {ID: "synthetic-small", NumLayers: 8, NumExperts: 32, TopK: 4, Hidden: 128, FFN: 256, Heads: 4, Vocab: 259},
	"synthetic-base":  {ID: "synthetic-base", NumLayers: 16, NumExperts: 64, TopK: 8, Hidden: 256, FFN: 512, Heads: 8, Vocab: 259},
}

// ExpertFilter decides which expert shards to write locally.
type ExpertFilter func(Key) bool

// tensorRand returns a PRNG seeded by (seed, tensor name).
func tensorRand(seed uint64, name string) *rand.Rand {
	h := fnv.New64a()
	h.Write([]byte(name))
	return rand.New(rand.NewPCG(seed, h.Sum64()))
}

func randTensor(r *rand.Rand, n int, scale float64) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(r.NormFloat64() * scale)
	}
	return out
}

// SyntheticExpert derives one expert's fp16 shard bytes.
func SyntheticExpert(p Preset, seed uint64, k Key) []byte {
	r := tensorRand(seed, k.String())
	in := 1 / math.Sqrt(float64(p.Hidden))
	out := 1 / math.Sqrt(float64(p.FFN))
	w1 := randTensor(r, p.FFN*p.Hidden, in)
	w3 := randTensor(r, p.FFN*p.Hidden, in)
	w2 := randTensor(r, p.Hidden*p.FFN, out)
	buf := make([]byte, 0, 3*p.FFN*p.Hidden*2)
	buf = append(buf, codec.F32sToF16Bytes(w1)...)
	buf = append(buf, codec.F32sToF16Bytes(w3)...)
	buf = append(buf, codec.F32sToF16Bytes(w2)...)
	return buf
}

// SyntheticBackbone derives the dense backbone shard bytes (see BackboneLayout).
func SyntheticBackbone(p Preset, seed uint64) []byte {
	lay := NewBackboneLayout(p.NumLayers, p.NumExperts, p.Hidden, p.FFN, p.Vocab)
	vals := make([]float32, lay.Total)
	h := 1 / math.Sqrt(float64(p.Hidden))
	for _, t := range lay.Tensors {
		dst := vals[t.Offset : t.Offset+t.Size]
		switch t.Kind {
		case "norm":
			for i := range dst {
				dst[i] = 1
			}
		case "embed":
			copy(dst, randTensor(tensorRand(seed, t.Name), t.Size, 1))
		case "router":
			// Give routers structure: experts get a small persistent bias so
			// routing is skewed like real MoE models (some experts are hot).
			r := tensorRand(seed, t.Name)
			copy(dst, randTensor(r, t.Size, 2*h))
		case "ffn_out":
			copy(dst, randTensor(tensorRand(seed, t.Name), t.Size, 1/math.Sqrt(float64(p.FFN))))
		default:
			copy(dst, randTensor(tensorRand(seed, t.Name), t.Size, h))
		}
	}
	return codec.F32sToF16Bytes(vals)
}

func digest(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// GenerateSynthetic writes a synthetic model into dir. All digests are always
// computed (so the manifest is complete), but only experts passing keep are
// written to disk.
func GenerateSynthetic(dir string, p Preset, seed uint64, keep ExpertFilter) (*Manifest, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	m := &Manifest{
		ModelID: p.ID, Arch: "mesh-moe-ref", QuantFormat: "F16",
		NumLayers: p.NumLayers, NumExperts: p.NumExperts, TopK: p.TopK,
		Hidden: p.Hidden, FFN: p.FFN, Heads: p.Heads, Vocab: p.Vocab, Seed: seed,
	}
	bb := SyntheticBackbone(p, seed)
	if err := os.WriteFile(BackbonePath(dir), bb, 0o644); err != nil {
		return nil, err
	}
	m.Backbone = ExpertEntry{Bytes: uint64(len(bb)), SHA256: digest(bb)}

	for _, k := range m.AllKeys() {
		b := SyntheticExpert(p, seed, k)
		m.Experts = append(m.Experts, ExpertEntry{Layer: k.Layer, Expert: k.Expert, Bytes: uint64(len(b)), SHA256: digest(b)})
		if keep != nil && keep(k) {
			path := ExpertPath(dir, k)
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				return nil, err
			}
			if err := os.WriteFile(path, b, 0o644); err != nil {
				return nil, err
			}
		}
	}
	root, err := ComputeMerkleRoot(m.Experts)
	if err != nil {
		return nil, err
	}
	m.MerkleRoot = root
	if err := m.Save(dir); err != nil {
		return nil, err
	}
	return m, nil
}

// PresetFor returns the preset for a manifest's model id.
func PresetFor(id string) (Preset, error) {
	p, ok := Presets[id]
	if !ok {
		return Preset{}, fmt.Errorf("unknown model %q (available: synthetic-tiny, synthetic-small, synthetic-base)", id)
	}
	return p, nil
}
