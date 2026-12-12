package engine

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"math"

	"github.com/jcpsimmons/mesh-moe/internal/codec"
)

func sha256hex(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

// ExpertProvider computes the routed-expert mixture for one layer. x is the
// fp16-rounded normalised hidden state; experts are sorted ascending. The
// node package supplies implementations for local, weight-stream, and
// remote-exec modes.
type ExpertProvider interface {
	Mix(ctx context.Context, layer int, experts []uint32, weights []float32, x []float32) ([]float32, error)
}

// LayerHook is called with each layer's pre-FFN state, before experts are
// resolved. The prefetcher uses it to predict experts for upcoming layers
// while the current layer's experts are still in flight.
type LayerHook func(layer int, normed []float32, selected []uint32)

// Session is one sequence's decode state (KV cache).
type Session struct {
	B        *Backbone
	K, V     [][][]float32 // [layer][pos][hidden]
	Pos      int
	OnPreFFN LayerHook
}

func NewSession(b *Backbone) *Session {
	return &Session{B: b, K: make([][][]float32, b.M.NumLayers), V: make([][][]float32, b.M.NumLayers)}
}

// Step runs one token through the model and returns next-token logits.
func (s *Session) Step(ctx context.Context, token int, p ExpertProvider) ([]float32, error) {
	m := s.B.M
	hd := m.Hidden
	x := make([]float32, hd)
	copy(x, s.B.Embed[token*hd:(token+1)*hd])

	for l := 0; l < m.NumLayers; l++ {
		lw := &s.B.Layers[l]
		// --- causal multi-head self-attention ---
		xn := rmsNorm(x, lw.AttnNorm)
		q := matVec(lw.Wq, xn, hd)
		k := matVec(lw.Wk, xn, hd)
		v := matVec(lw.Wv, xn, hd)
		s.K[l] = append(s.K[l], k)
		s.V[l] = append(s.V[l], v)
		heads := m.Heads
		dh := hd / heads
		att := make([]float32, hd)
		scale := float32(1 / math.Sqrt(float64(dh)))
		for h := 0; h < heads; h++ {
			lo, hi := h*dh, (h+1)*dh
			scores := make([]float64, len(s.K[l]))
			mx := math.Inf(-1)
			for t, kt := range s.K[l] {
				var dot float32
				for i := lo; i < hi; i++ {
					dot += q[i] * kt[i]
				}
				scores[t] = float64(dot * scale)
				mx = math.Max(mx, scores[t])
			}
			var sum float64
			for t := range scores {
				scores[t] = math.Exp(scores[t] - mx)
				sum += scores[t]
			}
			for t, vt := range s.V[l] {
				w := float32(scores[t] / sum)
				for i := lo; i < hi; i++ {
					att[i] += w * vt[i]
				}
			}
		}
		o := matVec(lw.Wo, att, hd)
		for i := range x {
			x[i] += o[i]
		}

		// --- MoE FFN: shared expert (local) + routed experts (provider) ---
		hn := rmsNorm(x, lw.FFNNorm)
		codec.RoundF16(hn)
		ids, weights := TopK(s.B.RouterLogits(l, hn), m.TopK)
		if s.OnPreFFN != nil {
			s.OnPreFFN(l, hn, ids)
		}
		routed, err := p.Mix(ctx, l, ids, weights, hn)
		if err != nil {
			return nil, err
		}
		shared := make([]float32, hd)
		lw.Shared.Forward(hn, shared)
		for i := range x {
			x[i] += shared[i] + routed[i]
		}
	}
	s.Pos++
	xf := rmsNorm(x, s.B.Final)
	return matVec(s.B.Embed, xf, m.Vocab), nil // tied LM head
}

// Argmax returns the index of the largest logit.
func Argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
