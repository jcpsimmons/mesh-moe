package model

import "fmt"

// TensorSpec locates one tensor inside the flat backbone buffer.
type TensorSpec struct {
	Name   string
	Kind   string
	Offset int
	Size   int
}

// BackboneLayout is the fixed ordering of dense tensors in backbone.bin:
//
//	embed [vocab x hidden]  (tied with the LM head)
//	per layer l: attn_norm, wq, wk, wv, wo, ffn_norm, router [experts x hidden],
//	             shared_w1, shared_w3 [ffn x hidden], shared_w2 [hidden x ffn]
//	final_norm [hidden]
type BackboneLayout struct {
	Tensors []TensorSpec
	byName  map[string]int
	Total   int
}

func NewBackboneLayout(layers, experts, hidden, ffn, vocab int) *BackboneLayout {
	l := &BackboneLayout{byName: map[string]int{}}
	add := func(name, kind string, n int) {
		l.byName[name] = len(l.Tensors)
		l.Tensors = append(l.Tensors, TensorSpec{Name: name, Kind: kind, Offset: l.Total, Size: n})
		l.Total += n
	}
	add("embed", "embed", vocab*hidden)
	for i := 0; i < layers; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_norm", "norm", hidden)
		add(p+"wq", "proj", hidden*hidden)
		add(p+"wk", "proj", hidden*hidden)
		add(p+"wv", "proj", hidden*hidden)
		add(p+"wo", "proj", hidden*hidden)
		add(p+"ffn_norm", "norm", hidden)
		add(p+"router", "router", experts*hidden)
		add(p+"shared_w1", "proj", ffn*hidden)
		add(p+"shared_w3", "proj", ffn*hidden)
		add(p+"shared_w2", "ffn_out", hidden*ffn)
	}
	add("final_norm", "norm", hidden)
	return l
}

// Slice returns the named tensor from a flat buffer.
func (l *BackboneLayout) Slice(buf []float32, name string) []float32 {
	t := l.Tensors[l.byName[name]]
	return buf[t.Offset : t.Offset+t.Size]
}
