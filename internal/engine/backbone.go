package engine

import (
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/jcpsimmons/mesh-moe/internal/codec"
	"github.com/jcpsimmons/mesh-moe/internal/model"
)

// Backbone holds the dense, always-local parameters: embeddings, attention,
// routers, and the shared expert of every layer.
type Backbone struct {
	M      *model.Manifest
	layout *model.BackboneLayout
	buf    []float32
	Layers []LayerWeights
	Embed  []float32
	Final  []float32
}

// LayerWeights are views into the backbone buffer for one block.
type LayerWeights struct {
	AttnNorm, Wq, Wk, Wv, Wo, FFNNorm, Router []float32
	Shared                                    *ExpertWeights
}

// LoadBackbone reads and verifies backbone.bin.
func LoadBackbone(dir string, m *model.Manifest) (*Backbone, error) {
	b, err := os.ReadFile(model.BackbonePath(dir))
	if err != nil {
		return nil, err
	}
	if d := sha256hex(b); d != m.Backbone.SHA256 {
		return nil, fmt.Errorf("backbone digest mismatch")
	}
	return NewBackbone(m, codec.F16BytesToF32s(b, nil))
}

// NewBackbone wraps a decoded flat buffer.
func NewBackbone(m *model.Manifest, buf []float32) (*Backbone, error) {
	lay := model.NewBackboneLayout(m.NumLayers, m.NumExperts, m.Hidden, m.FFN, m.Vocab)
	if len(buf) != lay.Total {
		return nil, fmt.Errorf("backbone has %d values, layout wants %d", len(buf), lay.Total)
	}
	bb := &Backbone{M: m, layout: lay, buf: buf, Embed: lay.Slice(buf, "embed"), Final: lay.Slice(buf, "final_norm")}
	for i := 0; i < m.NumLayers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		bb.Layers = append(bb.Layers, LayerWeights{
			AttnNorm: lay.Slice(buf, p+"attn_norm"),
			Wq:       lay.Slice(buf, p+"wq"), Wk: lay.Slice(buf, p+"wk"),
			Wv: lay.Slice(buf, p+"wv"), Wo: lay.Slice(buf, p+"wo"),
			FFNNorm: lay.Slice(buf, p+"ffn_norm"),
			Router:  lay.Slice(buf, p+"router"),
			Shared: &ExpertWeights{
				W1: lay.Slice(buf, p+"shared_w1"), W3: lay.Slice(buf, p+"shared_w3"),
				W2: lay.Slice(buf, p+"shared_w2"), Hidden: m.Hidden, FFN: m.FFN,
			},
		})
	}
	return bb, nil
}

func rmsNorm(x, w []float32) []float32 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := float32(1 / math.Sqrt(ss/float64(len(x))+1e-6))
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = v * inv * w[i]
	}
	return out
}

// matVec computes W x for W [rows x cols] row-major.
func matVec(w, x []float32, rows int) []float32 {
	cols := len(x)
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		row := w[r*cols : (r+1)*cols]
		var s float32
		for k, v := range x {
			s += row[k] * v
		}
		out[r] = s
	}
	return out
}

// RouterLogits returns layer l's router scores for a normalised hidden state.
func (b *Backbone) RouterLogits(l int, hn []float32) []float32 {
	return matVec(b.Layers[l].Router, hn, b.M.NumExperts)
}

// TopK picks the k highest scores and softmax-normalises over them.
// Returned experts are sorted ascending by id (canonical mixing order).
func TopK(logits []float32, k int) (ids []uint32, weights []float32) {
	idx := make([]int, len(logits))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	idx = idx[:k]
	sort.Ints(idx)
	var mx float32 = -math.MaxFloat32
	for _, i := range idx {
		if logits[i] > mx {
			mx = logits[i]
		}
	}
	var sum float64
	ex := make([]float64, k)
	for j, i := range idx {
		ex[j] = math.Exp(float64(logits[i] - mx))
		sum += ex[j]
	}
	for j, i := range idx {
		ids = append(ids, uint32(i))
		weights = append(weights, float32(ex[j]/sum))
	}
	return
}
