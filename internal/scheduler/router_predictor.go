// Package scheduler decides what to fetch, from whom, and when.
package scheduler

import (
	"sort"
	"sync"

	"github.com/jcpsimmons/mesh-moe/internal/engine"
)

// Predictor guesses which experts upcoming layers will pick while the current
// layer is still computing. It blends two signals:
//
//  1. Router lookahead: apply layer L+d's router to layer L's normalised
//     hidden state. The residual stream changes slowly between adjacent
//     layers, so this is a strong, free predictor (the backbone holds every
//     router locally).
//  2. Learned transitions: counts of (expert at L) -> (expert at L+1)
//     co-selection, plus last token's choice at the same layer (temporal
//     locality across tokens).
type Predictor struct {
	B *engine.Backbone

	mu      sync.Mutex
	trans   [][][]uint32 // [layer][from][to] for layer -> layer+1
	last    [][]uint32   // last token's selection per layer
	hits    uint64
	total   uint64
	pending map[int][]uint32 // layer -> predicted set awaiting scoring
}

func NewPredictor(b *engine.Backbone) *Predictor {
	m := b.M
	p := &Predictor{B: b, pending: map[int][]uint32{}}
	p.trans = make([][][]uint32, m.NumLayers)
	for l := range p.trans {
		p.trans[l] = make([][]uint32, m.NumExperts)
		for e := range p.trans[l] {
			p.trans[l][e] = make([]uint32, m.NumExperts)
		}
	}
	p.last = make([][]uint32, m.NumLayers)
	return p
}

// Observe records the actual selection at layer l (and scores any pending
// prediction for it). prev is the selection at l-1 for this token.
func (p *Predictor) Observe(l int, prev, cur []uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if pred, ok := p.pending[l]; ok {
		set := map[uint32]bool{}
		for _, e := range pred {
			set[e] = true
		}
		for _, e := range cur {
			p.total++
			if set[e] {
				p.hits++
			}
		}
		delete(p.pending, l)
	}
	if l > 0 {
		for _, a := range prev {
			for _, b := range cur {
				p.trans[l-1][a][b]++
			}
		}
	}
	p.last[l] = append(p.last[l][:0], cur...)
}

// Predict returns up to width experts for layer target given layer l's
// normalised hidden state and selection.
func (p *Predictor) Predict(l int, hn []float32, selected []uint32, target, width int) []uint32 {
	m := p.B.M
	if target >= m.NumLayers {
		return nil
	}
	logits := p.B.RouterLogits(target, hn)
	score := make([]float64, m.NumExperts)
	// rank-based router score so the transition prior has comparable scale
	order := make([]int, len(logits))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool { return logits[order[a]] > logits[order[b]] })
	for rank, e := range order {
		score[e] += float64(len(order)-rank) / float64(len(order))
	}
	p.mu.Lock()
	if target == l+1 {
		var tot float64
		for _, a := range selected {
			for _, c := range p.trans[l][a] {
				tot += float64(c)
			}
		}
		if tot > 0 {
			for _, a := range selected {
				for b, c := range p.trans[l][a] {
					score[b] += 0.75 * float64(c) / tot * float64(len(selected))
				}
			}
		}
	}
	for _, e := range p.last[target] {
		score[e] += 0.35
	}
	p.mu.Unlock()

	idx := make([]int, m.NumExperts)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return score[idx[a]] > score[idx[b]] })
	if width > len(idx) {
		width = len(idx)
	}
	out := make([]uint32, width)
	for i := 0; i < width; i++ {
		out[i] = uint32(idx[i])
	}
	if target == l+1 {
		p.mu.Lock()
		p.pending[target] = out
		p.mu.Unlock()
	}
	return out
}

// Accuracy is the fraction of actually-selected experts (at L+1) that were
// in the prediction set.
func (p *Predictor) Accuracy() (hits, total uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.hits, p.total
}
