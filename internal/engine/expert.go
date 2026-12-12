// Package engine is the compute layer. The reference backend here is pure Go
// (float32 math over fp16 weights) so the whole system builds and runs with no
// native toolchain. bridge.go defines the Backend seam where a CGo binding to
// llama.cpp / MLX slots in for real GGUF models.
package engine

import (
	"fmt"
	"math"

	"github.com/jcpsimmons/mesh-moe/internal/codec"
)

// ExpertWeights is a decoded expert FFN (SwiGLU): out = W2 · (silu(W1 x) * (W3 x)).
type ExpertWeights struct {
	W1, W3 []float32 // [ffn x hidden]
	W2     []float32 // [hidden x ffn]
	Hidden int
	FFN    int
	Raw    int // size of the fp16 shard, for cache accounting
}

// DecodeExpert turns an fp16 shard into float32 matrices.
func DecodeExpert(b []byte, hidden, ffn int) (*ExpertWeights, error) {
	n := hidden * ffn
	if len(b) != 3*n*2 {
		return nil, fmt.Errorf("expert shard is %d bytes, want %d", len(b), 3*n*2)
	}
	all := codec.F16BytesToF32s(b, nil)
	return &ExpertWeights{W1: all[:n], W3: all[n : 2*n], W2: all[2*n:], Hidden: hidden, FFN: ffn, Raw: len(b)}, nil
}

func silu(x float32) float32 { return x / (1 + float32(math.Exp(float64(-x)))) }

// Forward computes the expert output for x into out (overwrites out).
func (w *ExpertWeights) Forward(x, out []float32) {
	h, f := w.Hidden, w.FFN
	act := make([]float32, f)
	for i := 0; i < f; i++ {
		r1 := w.W1[i*h : (i+1)*h]
		r3 := w.W3[i*h : (i+1)*h]
		var a, b float32
		for k, xv := range x {
			a += r1[k] * xv
			b += r3[k] * xv
		}
		act[i] = silu(a) * b
	}
	for j := 0; j < h; j++ {
		r := w.W2[j*f : (j+1)*f]
		var s float32
		for i, av := range act {
			s += r[i] * av
		}
		out[j] = s
	}
}

// MixExperts is the canonical weighted expert mixture. Both the local path and
// the remote-execution server call exactly this function with experts in the
// same order, so outputs are bit-identical. x must already be fp16-rounded;
// the result is fp16-rounded (it crosses the wire in remote mode).
func MixExperts(x []float32, experts []*ExpertWeights, weights []float32) []float32 {
	out := make([]float32, len(x))
	tmp := make([]float32, len(x))
	for i, e := range experts {
		e.Forward(x, tmp)
		wt := weights[i]
		for j, v := range tmp {
			out[j] += wt * v
		}
	}
	codec.RoundF16(out)
	return out
}
