package gpu

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/jcpsimmons/mesh-moe/internal/gguf"
)

// Remote is one peer GPU in the plan.
type Remote struct {
	Addr     string // peer mesh-moe address
	Name     string // hostname
	PeerID   string
	GPU      string
	Endpoint string // local tunnel endpoint llama.cpp dials (127.0.0.1:port)
	Layers   []int
	Tensors  []string // tensors placed on this peer
	Bytes    uint64
}

// Plan says which tensors live on which device.
//
//	experts: the dense backbone (embeddings, attention / linear attention,
//	         routers, shared experts, hyper-connections) stays local; routed
//	         expert tensors of the assigned layers go to the peer GPU.
//	layers:  whole transformer blocks go to the peer (pipeline split): fewer
//	         network round trips per token, but the backbone is split too.
type Plan struct {
	Placement  string
	NLayers    int
	Owner      []int // per layer: -1 local, else index into Remotes
	Remotes    []*Remote
	LocalBytes uint64 // resident on the local GPU
	DiskBytes  uint64 // read from disk on demand (n-gram embedding tables)
}

// diskResident tensors are mmapped and paged from disk by llama.cpp rather
// than uploaded to a GPU.
func diskResident(name string) bool { return name == "per_layer_token_embd.weight" }

// NewPlan assigns the first layers to the remotes, perRemote each
// (0 = an equal share with the local GPU), the rest stay local.
func NewPlan(f *gguf.File, placement string, remotes []*Remote, perRemote int) (*Plan, error) {
	n := f.Layers()
	if n == 0 {
		return nil, fmt.Errorf("%s: no block_count in metadata", f.Path)
	}
	if placement != "experts" && placement != "layers" {
		return nil, fmt.Errorf("placement %q: want experts or layers", placement)
	}
	p := &Plan{Placement: placement, NLayers: n, Owner: make([]int, n), Remotes: remotes}
	for i := range p.Owner {
		p.Owner[i] = -1
	}
	if perRemote <= 0 && len(remotes) > 0 {
		perRemote = n / (len(remotes) + 1)
	}
	next := 0
	for ri, r := range remotes {
		r.Layers, r.Tensors, r.Bytes = nil, nil, 0
		for k := 0; k < perRemote && next < n; k++ {
			p.Owner[next] = ri
			r.Layers = append(r.Layers, next)
			next++
		}
	}
	for _, t := range f.Tensors {
		o := -1
		if l := gguf.Layer(t.Name); l >= 0 && l < n {
			o = p.Owner[l]
			if placement == "experts" && !gguf.ExpertRe.MatchString(t.Name) {
				o = -1
			}
		}
		if o < 0 {
			if diskResident(t.Name) {
				p.DiskBytes += t.Size
			} else {
				p.LocalBytes += t.Size
			}
			continue
		}
		remotes[o].Tensors = append(remotes[o].Tensors, t.Name)
		remotes[o].Bytes += t.Size
	}
	return p, nil
}

// Args returns the llama.cpp device-placement flags for this plan. Remote
// devices come first in llama.cpp's device list, the local GPU last.
func (p *Plan) Args() []string {
	if len(p.Remotes) == 0 {
		return []string{"-ngl", "999"}
	}
	eps := make([]string, len(p.Remotes))
	for i, r := range p.Remotes {
		eps[i] = r.Endpoint
	}
	args := []string{"--rpc", strings.Join(eps, ","), "-ngl", "999"}
	units := float64(p.NLayers + 1) // llama.cpp splits n_layer + output
	ts := make([]string, 0, len(p.Remotes)+1)
	switch p.Placement {
	case "experts":
		// all blocks are "assigned" to the local GPU; -ot moves expert tensors.
		for range p.Remotes {
			ts = append(ts, "0")
		}
		ts = append(ts, "1")
		var ot []string
		for _, r := range p.Remotes {
			if len(r.Layers) == 0 {
				continue
			}
			ot = append(ot, fmt.Sprintf(`blk\.(%s)\.ffn_(gate|up|down|gate_up)_exps\.=RPC0[%s]`, layerAlt(r.Layers), r.Endpoint))
		}
		args = append(args, "-ts", strings.Join(ts, ","))
		if len(ot) > 0 {
			args = append(args, "-ot", strings.Join(ot, ","))
		}
	case "layers":
		// llama.cpp puts layer il on the first device whose cumulative split
		// exceeds il/(n+1); offsets of 0.5 land each boundary between layers.
		prev := 0.0
		end := 0
		for _, r := range p.Remotes {
			end += len(r.Layers)
			b := float64(end) - 0.5
			if len(r.Layers) == 0 {
				b = prev
			}
			ts = append(ts, strconv.FormatFloat(b-prev, 'f', 2, 64))
			prev = b
		}
		ts = append(ts, strconv.FormatFloat(units-prev, 'f', 2, 64))
		args = append(args, "-ts", strings.Join(ts, ","))
	}
	return args
}

func layerAlt(ls []int) string {
	s := make([]string, len(ls))
	for i, l := range ls {
		s[i] = strconv.Itoa(l)
	}
	return strings.Join(s, "|")
}

// Ranges renders layer lists like "0-19".
func Ranges(ls []int) string {
	if len(ls) == 0 {
		return "none"
	}
	var parts []string
	start, prev := ls[0], ls[0]
	flush := func() {
		if start == prev {
			parts = append(parts, strconv.Itoa(start))
		} else {
			parts = append(parts, fmt.Sprintf("%d-%d", start, prev))
		}
	}
	for _, l := range ls[1:] {
		if l == prev+1 {
			prev = l
			continue
		}
		flush()
		start, prev = l, l
	}
	flush()
	return strings.Join(parts, ",")
}
