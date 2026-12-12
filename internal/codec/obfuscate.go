package codec

import (
	"math"
	"math/rand/v2"
)

// Orthogonal is a dense orthogonal matrix Q (Q^T Q = I) generated from a seed.
//
// Obfuscation scheme: for an expert FFN f(x) = W2 · act(W1 x, W3 x), the
// rotated expert f'(y) = (Q W2) · act(W1 Q^T y, W3 Q^T y) satisfies
// f'(Q x) = Q f(x). A peer holding rotated weights computes on Q x and returns
// Q f(x) without seeing x or f(x) in the model's native basis. The client
// rotates outgoing hidden states with Apply and un-rotates results with
// ApplyT. Rotated weights must be produced by whoever knows Q (the client)
// and placed with the peer; see RotateExpert.
type Orthogonal struct {
	N int
	Q []float32 // row-major N x N
}

// NewOrthogonal builds Q by modified Gram-Schmidt on a seeded Gaussian matrix.
func NewOrthogonal(n int, seed uint64) *Orthogonal {
	r := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	a := make([]float64, n*n)
	for i := range a {
		a[i] = r.NormFloat64()
	}
	for i := 0; i < n; i++ {
		row := a[i*n : (i+1)*n]
		for j := 0; j < i; j++ {
			prev := a[j*n : (j+1)*n]
			var dot float64
			for k := range row {
				dot += row[k] * prev[k]
			}
			for k := range row {
				row[k] -= dot * prev[k]
			}
		}
		var norm float64
		for _, x := range row {
			norm += x * x
		}
		norm = math.Sqrt(norm)
		for k := range row {
			row[k] /= norm
		}
	}
	q := make([]float32, n*n)
	for i, x := range a {
		q[i] = float32(x)
	}
	return &Orthogonal{N: n, Q: q}
}

// Apply returns Q x.
func (o *Orthogonal) Apply(x []float32) []float32 {
	out := make([]float32, o.N)
	for i := 0; i < o.N; i++ {
		row := o.Q[i*o.N : (i+1)*o.N]
		var s float32
		for k, v := range row {
			s += v * x[k]
		}
		out[i] = s
	}
	return out
}

// ApplyT returns Q^T x.
func (o *Orthogonal) ApplyT(x []float32) []float32 {
	out := make([]float32, o.N)
	for i := 0; i < o.N; i++ {
		xi := x[i]
		row := o.Q[i*o.N : (i+1)*o.N]
		for k, v := range row {
			out[k] += v * xi
		}
	}
	return out
}

// RotateExpert returns rotated copies of an expert's matrices.
// w1, w3 are [ffn x hidden] row-major; w2 is [hidden x ffn] row-major.
// W1' = W1 Q^T, W3' = W3 Q^T, W2' = Q W2.
func (o *Orthogonal) RotateExpert(w1, w3, w2 []float32, ffn int) (r1, r3, r2 []float32) {
	n := o.N
	rotIn := func(w []float32) []float32 {
		out := make([]float32, len(w))
		for f := 0; f < ffn; f++ {
			row := w[f*n : (f+1)*n]
			// (W Q^T)[f,i] = sum_k W[f,k] Q[i,k]
			for i := 0; i < n; i++ {
				q := o.Q[i*n : (i+1)*n]
				var s float32
				for k := 0; k < n; k++ {
					s += row[k] * q[k]
				}
				out[f*n+i] = s
			}
		}
		return out
	}
	r1, r3 = rotIn(w1), rotIn(w3)
	r2 = make([]float32, len(w2))
	for i := 0; i < n; i++ {
		q := o.Q[i*n : (i+1)*n]
		for k := 0; k < n; k++ {
			qk := q[k]
			src := w2[k*ffn : (k+1)*ffn]
			dst := r2[i*ffn : (i+1)*ffn]
			for f := range src {
				dst[f] += qk * src[f]
			}
		}
	}
	return
}
