package gpu

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/jcpsimmons/meshmog/internal/gguf"
)

// Remote is one peer GPU in the plan.
type Remote struct {
	Addr     string // peer meshmog address
	Name     string // hostname
	PeerID   string
	GPU      string
	Endpoint string // local tunnel endpoint llama.cpp dials (127.0.0.1:port)
	Layers   []int
	Tensors  []string // tensors placed on this peer
	Bytes    uint64
	Budget   uint64 // memory the peer offers (NewBudgetPlan)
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

// ErrNoFit means the model does not fit in the offered memory.
type ErrNoFit struct{ Need, Have uint64 }

func (e *ErrNoFit) Error() string {
	return fmt.Sprintf("model needs %.1f GiB but the selected machines offer %.1f GiB", float64(e.Need)/(1<<30), float64(e.Have)/(1<<30))
}

// Usable is how much of a memory budget the planner fills with weights; the
// rest is left for the KV cache, compute buffers and allocator slack.
func Usable(budget uint64) uint64 {
	const slack = 512 << 20
	u := budget / 100 * 94
	if u <= slack {
		return 0
	}
	return u - slack
}

// NewBudgetPlan places a model by memory instead of by layer count.
//
// Every extra machine in the path adds a network round trip per token, so the
// plan uses as few peers as possible: the local machine first, then remotes in
// the order given (callers sort them fastest link first) until the model fits.
// Layers are then shared among the chosen machines in proportion to their
// usable memory, which leaves the same relative headroom on each.
//
// ctxBytes is the estimated KV cache size; it is charged to the local budget.
// Remotes that end up with no layers are dropped from the plan.
func NewBudgetPlan(f *gguf.File, placement string, localBudget uint64, remotes []*Remote, ctxBytes uint64) (*Plan, error) {
	n := f.Layers()
	if n == 0 {
		return nil, fmt.Errorf("%s: no block_count in metadata", f.Path)
	}
	if placement != "experts" && placement != "layers" {
		return nil, fmt.Errorf("placement %q: want experts or layers", placement)
	}
	// movable[l] is what leaves this machine when layer l goes to a peer.
	movable := make([]uint64, n)
	var fixed, disk uint64
	for _, t := range f.Tensors {
		l := gguf.Layer(t.Name)
		switch {
		case diskResident(t.Name):
			disk += t.Size
		case l < 0 || l >= n, placement == "experts" && !gguf.ExpertRe.MatchString(t.Name):
			fixed += t.Size
		default:
			movable[l] += t.Size
		}
	}
	var total uint64
	for _, b := range movable {
		total += b
	}
	localCap := Usable(localBudget)
	if localCap > fixed+ctxBytes {
		localCap -= fixed + ctxBytes
	} else {
		localCap = 0
	}

	p := &Plan{Placement: placement, NLayers: n, Owner: make([]int, n), DiskBytes: disk}
	for i := range p.Owner {
		p.Owner[i] = -1
	}
	for _, r := range remotes {
		r.Layers, r.Tensors, r.Bytes = nil, nil, 0
	}
	if total > localCap {
		// Smallest prefix of remotes that makes the model fit.
		caps := []uint64{}
		sum := localCap
		for _, r := range remotes {
			if sum >= total {
				break
			}
			c := Usable(r.Budget)
			caps = append(caps, c)
			sum += c
		}
		if sum < total {
			return nil, &ErrNoFit{Need: total + fixed + ctxBytes, Have: sum + fixed + ctxBytes}
		}
		used := remotes[:len(caps)]
		// Share layers in proportion to capacity; layers [0, k) go to the
		// remotes in order, the tail stays local next to the output head.
		next := 0
		var assigned uint64
		for ri, r := range used {
			target := uint64(float64(total) * float64(caps[ri]) / float64(sum))
			var got uint64
			for next < n {
				lastRemote := ri == len(used)-1
				over := got+movable[next] > caps[ri]
				enough := got >= target && !(lastRemote && total-assigned > localCap)
				if over || enough {
					break
				}
				p.Owner[next] = ri
				r.Layers = append(r.Layers, next)
				got += movable[next]
				assigned += movable[next]
				next++
			}
		}
		if total-assigned > localCap {
			return nil, &ErrNoFit{Need: total + fixed + ctxBytes, Have: sum + fixed + ctxBytes}
		}
		for _, r := range used {
			if len(r.Layers) > 0 {
				p.Remotes = append(p.Remotes, r)
			}
		}
		// Re-index owners after dropping empty remotes.
		idx := map[*Remote]int{}
		for i, r := range p.Remotes {
			idx[r] = i
		}
		for l, o := range p.Owner {
			if o >= 0 {
				p.Owner[l] = idx[used[o]]
			}
		}
	}
	for _, t := range f.Tensors {
		if diskResident(t.Name) {
			continue
		}
		o := -1
		if l := gguf.Layer(t.Name); l >= 0 && l < n {
			o = p.Owner[l]
			if placement == "experts" && !gguf.ExpertRe.MatchString(t.Name) {
				o = -1
			}
		}
		if o < 0 {
			p.LocalBytes += t.Size
			continue
		}
		p.Remotes[o].Tensors = append(p.Remotes[o].Tensors, t.Name)
		p.Remotes[o].Bytes += t.Size
	}
	return p, nil
}
