// Package verify implements cheap execution-integrity commitments.
package verify

import (
	"math"
	"math/bits"
	"math/rand/v2"
	"sync"
)

// TOPLOC-style locality-sensitive commitment: the sign pattern of the output
// projected onto 128 fixed random directions. Honest peers using a different
// kernel or reduction order still produce nearly identical bit patterns
// (small Hamming distance); a peer that skips the expert or returns garbage
// does not. Projections are fixed per hidden size so client and server agree.

const proofBits = 128

var (
	projMu sync.Mutex
	projs  = map[int][]float32{}
)

func projections(n int) []float32 {
	projMu.Lock()
	defer projMu.Unlock()
	if p, ok := projs[n]; ok {
		return p
	}
	r := rand.New(rand.NewPCG(0x70710c, uint64(n)))
	p := make([]float32, proofBits*n)
	for i := range p {
		p[i] = float32(r.NormFloat64())
	}
	projs[n] = p
	return p
}

// Proof returns a 16-byte LSH commitment of v.
func Proof(v []float32) []byte {
	n := len(v)
	p := projections(n)
	out := make([]byte, proofBits/8)
	for b := 0; b < proofBits; b++ {
		row := p[b*n : (b+1)*n]
		var s float32
		for i, x := range v {
			s += row[i] * x
		}
		if s >= 0 {
			out[b/8] |= 1 << (b % 8)
		}
	}
	return out
}

// Distance is the Hamming distance between two proofs (or -1 on size mismatch).
func Distance(a, b []byte) int {
	if len(a) != len(b) {
		return -1
	}
	d := 0
	for i := range a {
		d += bits.OnesCount8(a[i] ^ b[i])
	}
	return d
}

// Match accepts proofs within a small tolerance.
func Match(a, b []byte) bool {
	d := Distance(a, b)
	return d >= 0 && d <= 6
}

// NormClose reports whether the L2 norms of a and b agree within relTol.
func NormClose(a, b []float32, relTol float64) bool {
	if len(a) != len(b) {
		return false
	}
	var sa, sb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		if math.IsNaN(fa) || math.IsNaN(fb) || math.IsInf(fa, 0) || math.IsInf(fb, 0) {
			return false
		}
		sa += fa * fa
		sb += fb * fb
	}
	na, nb := math.Sqrt(sa), math.Sqrt(sb)
	mx := math.Max(na, nb)
	if mx < 1e-6 {
		return true
	}
	return math.Abs(na-nb)/mx <= relTol
}
