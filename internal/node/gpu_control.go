package node

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"sort"
	"strings"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/gpu"
	"github.com/jcpsimmons/meshmog/internal/transport"
)

// GPUControl is the local control API of a GPU-backend node.
type GPUControl struct {
	mogv1.UnimplementedLocalControlServiceServer
	D *GPUDaemon
}

type chatChunk struct {
	Choices []struct {
		Delta struct {
			Content string `json:"content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
	Timings *struct {
		PromptN  int     `json:"prompt_n"`
		PromptPS float64 `json:"prompt_per_second"`
		PredN    int     `json:"predicted_n"`
		PredPS   float64 `json:"predicted_per_second"`
		PromptMS float64 `json:"prompt_ms"`
		PredMS   float64 `json:"predicted_ms"`
	} `json:"timings"`
}

func (c *GPUControl) Generate(req *mogv1.GenerateRequest, st mogv1.LocalControlService_GenerateServer) error {
	d := c.D
	d.mu.Lock()
	state, detail, url := d.state, d.detail, d.llamaURL
	d.mu.Unlock()
	if state != "ready" && state != "generating" {
		return status.Errorf(codes.Unavailable, "model not ready (%s: %s)", state, detail)
	}
	maxTok := int(req.GetMaxTokens())
	if maxTok == 0 {
		maxTok = 256
	}
	body, _ := json.Marshal(map[string]any{
		"model":    "meshmog",
		"messages": chatMessages(req),
		"stream":   true, "max_tokens": maxTok,
		"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
		"timings_per_token": false,
	})
	hreq, err := http.NewRequestWithContext(st.Context(), "POST", url+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return err
	}
	hreq.Header.Set("Content-Type", "application/json")

	framesBefore, bytesBefore := d.tunnelTotals()
	d.genActive.Add(1)
	d.setState("generating", "")
	defer func() {
		if d.genActive.Add(-1) == 0 {
			d.setState("ready", "")
		}
	}()
	t0 := time.Now()
	resp, err := http.DefaultClient.Do(hreq)
	if err != nil {
		return status.Errorf(codes.Unavailable, "llama-server: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		var b bytes.Buffer
		_, _ = b.ReadFrom(resp.Body)
		return status.Errorf(codes.Internal, "llama-server %d: %s", resp.StatusCode, strings.TrimSpace(b.String()))
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	stats := &mogv1.GenerateStats{Backend: "llama"}
	last := time.Now()
	for sc.Scan() {
		line := sc.Bytes()
		if !bytes.HasPrefix(line, []byte("data: ")) {
			continue
		}
		data := bytes.TrimPrefix(line, []byte("data: "))
		if bytes.Equal(data, []byte("[DONE]")) {
			break
		}
		var ch chatChunk
		if json.Unmarshal(data, &ch) != nil {
			continue
		}
		if ch.Timings != nil {
			stats.PromptTokens = uint32(ch.Timings.PromptN)
			stats.GeneratedTokens = uint32(ch.Timings.PredN)
			stats.GenTokensPerSec, stats.PromptTokensPerSec = ch.Timings.PredPS, ch.Timings.PromptPS
			d.mu.Lock()
			d.lastTPS, d.lastPP = ch.Timings.PredPS, ch.Timings.PromptPS
			d.tokTotal += uint64(ch.Timings.PredN)
			d.mu.Unlock()
		}
		for _, choice := range ch.Choices {
			if choice.Delta.Content == "" {
				continue
			}
			now := time.Now()
			if err := st.Send(&mogv1.GenerateEvent{Text: choice.Delta.Content, StepLatencyUs: uint32(now.Sub(last).Microseconds())}); err != nil {
				return err
			}
			last = now
		}
	}
	if err := sc.Err(); err != nil {
		if st.Context().Err() != nil {
			return err
		}
		return status.Errorf(codes.Unavailable, "llama-server stopped mid-generation (%v): a peer GPU probably dropped; the daemon restarts it automatically, retry in a minute", err)
	}
	framesAfter, bytesAfter := d.tunnelTotals()
	stats.TotalUs = uint64(time.Since(t0).Microseconds())
	stats.RemoteCalls = framesAfter - framesBefore
	stats.BytesFetched = bytesAfter - bytesBefore
	return st.Send(&mogv1.GenerateEvent{Done: true, Stats: stats})
}

// tunnelTotals sums client-side tunnel frames sent and bytes both ways.
func (d *GPUDaemon) tunnelTotals() (frames, bytes uint64) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, c := range d.out {
		frames += c.OutFrames.Load()
		bytes += c.OutBytes.Load() + c.InBytes.Load()
	}
	return
}

func (c *GPUControl) CacheStatus(context.Context, *mogv1.CacheStatusRequest) (*mogv1.CacheStatusResponse, error) {
	return nil, status.Error(codes.Unimplemented, "cache status applies to the synthetic/larping backend; the GPU backend keeps weights resident (see `meshmog aura`)")
}

func (c *GPUControl) ListPeers(_ context.Context, _ *mogv1.ListPeersRequest) (*mogv1.ListPeersResponse, error) {
	d := c.D
	r := &mogv1.ListPeersResponse{}
	sts := d.Reg.Statuses()
	for _, p := range d.Sel.Snapshot() {
		holds := ""
		if gi := sts[p.Addr].GetGpu(); gi != nil {
			holds = gi.GetName()
		}
		if pl := d.currentPlan(); pl != nil {
			for _, rm := range pl.Remotes {
				if rm.Addr == p.Addr {
					holds += " · " + pl.Placement + " L" + gpu.Ranges(rm.Layers)
				}
			}
		}
		r.Peers = append(r.Peers, &mogv1.PeerInfo{PeerId: p.ID, Addr: p.Addr, RttMs: p.RTTms, ExpertRanges: holds,
			Trust: p.Trust, Blacklisted: p.Blacklisted})
	}
	sort.Slice(r.Peers, func(i, j int) bool { return r.Peers[i].Addr < r.Peers[j].Addr })
	return r, nil
}

func (d *GPUDaemon) currentPlan() *gpu.Plan {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.plan
}

func (c *GPUControl) Topology(context.Context, *mogv1.TopologyRequest) (*mogv1.TopologyResponse, error) {
	d := c.D
	self := d.gpuInfo()
	d.mu.Lock()
	plan := d.plan
	r := &mogv1.TopologyResponse{
		Model: d.F.Name(), Backend: "llama", NLayers: uint32(d.F.Layers()),
		State: d.state, StateDetail: d.detail, TokensPerSec: d.lastTPS, PromptPerSec: d.lastPP, TokensTotal: d.tokTotal,
	}
	d.mu.Unlock()

	role := "client"
	switch {
	case d.g.Serve && !d.g.Client:
		role = "gpu-host"
	case d.g.Serve && d.g.Client:
		role = "client+gpu-host"
	}
	me := &mogv1.TopologyNode{PeerId: d.ID.ID, Addr: d.PeerAddr, Name: self.GetHostname(), Self: true, Role: role,
		Gpu: self.GetName(), Api: self.GetApi(), VramTotal: self.GetVramTotal(), VramUsed: self.GetVramUsed(), Online: true}
	if plan != nil {
		r.Placement = plan.Placement
		r.LayerOwner = make([]string, plan.NLayers)
		local := []int{}
		for l, o := range plan.Owner {
			if o < 0 {
				r.LayerOwner[l] = d.ID.ID
				local = append(local, l)
			} else {
				r.LayerOwner[l] = plan.Remotes[o].PeerID
			}
		}
		if plan.Placement == "experts" {
			me.Holds = "backbone + experts L" + gpu.Ranges(local)
		} else {
			me.Holds = "layers " + gpu.Ranges(local) + " + output"
		}
		if me.Api == "metal" {
			me.VramUsed = plan.LocalBytes
		}
	} else if d.g.Serve {
		me.Holds = "GPU offered to peers"
	}
	r.Nodes = append(r.Nodes, me)

	sts := d.Reg.Statuses()
	rtt := map[string]float64{}
	seen := map[string]time.Time{}
	for _, p := range d.Sel.Snapshot() {
		rtt[p.Addr] = p.RTTms
		seen[p.Addr] = p.LastSeen
	}
	byID := map[string]string{} // peer id -> addr
	addrs := make([]string, 0, len(sts))
	for a := range sts {
		addrs = append(addrs, a)
	}
	sort.Strings(addrs)
	for _, a := range addrs {
		st := sts[a]
		gi := st.GetGpu()
		n := &mogv1.TopologyNode{PeerId: st.GetPeerId(), Addr: a, Name: gi.GetHostname(), Gpu: gi.GetName(), Api: gi.GetApi(),
			VramTotal: gi.GetVramTotal(), VramUsed: gi.GetVramUsed(), RttMs: rtt[a], Online: time.Since(seen[a]) < 15*time.Second}
		switch {
		case gi.GetRpcReady():
			n.Role = "gpu-host"
		default:
			n.Role = "client"
		}
		if plan != nil {
			for _, rm := range plan.Remotes {
				if rm.Addr == a {
					if plan.Placement == "experts" {
						n.Holds = "experts L" + gpu.Ranges(rm.Layers)
					} else {
						n.Holds = "layers " + gpu.Ranges(rm.Layers)
					}
				}
			}
		}
		byID[st.GetPeerId()] = a
		r.Nodes = append(r.Nodes, n)
	}

	d.mu.Lock()
	edge := func(to string, c *transport.TunnelCounters) *mogv1.TopologyEdge {
		e := &mogv1.TopologyEdge{From: d.ID.ID, To: to, TxBytes: c.OutBytes.Load(), RxBytes: c.InBytes.Load(),
			Frames: c.OutFrames.Load(), Conns: uint32(max(0, c.Conns.Load()))}
		if rt := d.rates[c]; rt != nil {
			e.TxBps, e.RxBps = rt.out, rt.in
		}
		return e
	}
	for a, c := range d.out {
		e := edge(sts[a].GetPeerId(), c)
		e.RttMs = rtt[a]
		r.Edges = append(r.Edges, e)
	}
	for pid, c := range d.in {
		e := edge(pid, c)
		e.RttMs = rtt[byID[pid]]
		r.Edges = append(r.Edges, e)
	}
	d.mu.Unlock()
	sort.Slice(r.Edges, func(i, j int) bool { return r.Edges[i].To < r.Edges[j].To })
	return r, nil
}

func chatMessages(req *mogv1.GenerateRequest) []map[string]string {
	msgs := make([]map[string]string, 0, len(req.GetHistory())+1)
	for _, t := range req.GetHistory() {
		role := t.GetRole()
		if role != "assistant" {
			role = "user"
		}
		msgs = append(msgs, map[string]string{"role": role, "content": t.GetContent()})
	}
	return append(msgs, map[string]string{"role": "user", "content": req.GetPrompt()})
}
