package node

import (
	"context"
	"fmt"
	"time"

	"sort"
	"strings"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/model"
)

// ControlServer exposes the node to the local CLI.
type ControlServer struct {
	mogv1.UnimplementedLocalControlServiceServer
	N *Node
}

func (c *ControlServer) Generate(req *mogv1.GenerateRequest, st mogv1.LocalControlService_GenerateServer) error {
	depth := int(req.GetPrefetchDepth())
	switch req.GetPrefetchDepth() {
	case 0:
		depth = -1 // node default
	case 0xffffffff:
		depth = 0 // explicitly off
	}
	res, err := c.N.Generate(st.Context(), GenOptions{
		Prompt: req.GetPrompt(), Mode: req.GetMode(), MaxTokens: int(req.GetMaxTokens()),
		PrefetchDepth: depth, Session: req.GetSessionId(),
	}, func(t Token) error {
		return st.Send(&mogv1.GenerateEvent{TokenId: uint32(t.ID), Text: t.Text, StepLatencyUs: uint32(t.Latency.Microseconds())})
	})
	if err != nil {
		return err
	}
	return st.Send(&mogv1.GenerateEvent{Done: true, Stats: &mogv1.GenerateStats{
		PromptTokens: uint32(res.PromptTokens), GeneratedTokens: uint32(res.Generated),
		TotalUs: uint64(res.Total.Microseconds()), CacheHits: res.Hits, CacheMisses: res.Misses,
		RemoteCalls: res.RemoteCalls, BytesFetched: res.Bytes,
		PrefetchIssued: res.PrefetchIssued, PrefetchUseful: res.PrefetchUseful,
	}})
}

func (c *ControlServer) CacheStatus(_ context.Context, req *mogv1.CacheStatusRequest) (*mogv1.CacheStatusResponse, error) {
	s := c.N.Cache.Stats()
	r := &mogv1.CacheStatusResponse{
		Hits: s.Hits, Misses: s.Misses, Evictions: s.Evictions, Promotions: s.Promotions, Demotions: s.Demotions,
		HotBytes: s.HotBytes, HotCapacity: s.HotCap, WarmBytes: s.WarmBytes, WarmCapacity: s.WarmCap,
		HotEntries: uint32(s.HotEntries), WarmEntries: uint32(s.WarmEntries),
		PrefetchIssued: c.N.Pref.Issued.Load(), PrefetchUseful: c.N.Pref.Useful.Load(), PrefetchDropped: c.N.Pref.Dropped.Load(),
	}
	r.PredictorHits, r.PredictorTotal = c.N.Pred.Accuracy()
	top := int(req.GetTop())
	if top == 0 {
		top = 10
	}
	for _, h := range c.N.Cache.TopHeat(int(req.GetLayer()), top) {
		r.TopExperts = append(r.TopExperts, &mogv1.ExpertHeat{LayerId: h.Key.Layer, ExpertId: h.Key.Expert, Hits: h.Hits, Tier: h.Tier})
	}
	return r, nil
}

func (c *ControlServer) ListPeers(_ context.Context, req *mogv1.ListPeersRequest) (*mogv1.ListPeersResponse, error) {
	r := &mogv1.ListPeersResponse{}
	for _, p := range c.N.Sel.Snapshot() {
		hosted := c.N.Reg.Hosted(p.Addr)
		id := p.ID
		if id == "" {
			id = c.N.Reg.PeerID(p.Addr)
		}
		r.Peers = append(r.Peers, &mogv1.PeerInfo{
			PeerId: id, Addr: p.Addr, RttMs: p.RTTms, BandwidthMbps: p.BandwidthMbps,
			ExpertCount: uint32(len(hosted)), ExpertRanges: model.DescribeRanges(hosted),
			Trust: p.Trust, Blacklisted: p.Blacklisted, AuditsPassed: p.AuditsPassed, AuditsFailed: p.AuditsFailed,
		})
	}
	switch strings.ToLower(req.GetSort()) {
	case "bandwidth":
		sort.Slice(r.Peers, func(i, j int) bool { return r.Peers[i].BandwidthMbps > r.Peers[j].BandwidthMbps })
	case "experts":
		sort.Slice(r.Peers, func(i, j int) bool { return r.Peers[i].ExpertCount > r.Peers[j].ExpertCount })
	default:
		sort.Slice(r.Peers, func(i, j int) bool {
			a, b := r.Peers[i].RttMs, r.Peers[j].RttMs
			if a == 0 {
				return false
			}
			return b == 0 || a < b
		})
	}
	return r, nil
}

// Topology describes the synthetic swarm for `meshmog aura`. Weight
// streaming and remote exec go over unary/streaming RPCs, not tunnels, so
// edges carry observed bandwidth rather than live byte counters.
func (c *ControlServer) Topology(context.Context, *mogv1.TopologyRequest) (*mogv1.TopologyResponse, error) {
	n := c.N
	r := &mogv1.TopologyResponse{Model: n.M.ModelID, Backend: "synthetic", Placement: "experts", NLayers: uint32(n.M.NumLayers), State: "ready"}
	selfID := "self"
	r.Nodes = append(r.Nodes, &mogv1.TopologyNode{PeerId: selfID, Name: "this node", Self: true, Role: "client",
		Gpu: "pure-Go reference engine", Api: "cpu", Online: true,
		Holds:     fmt.Sprintf("backbone + %d local experts", len(n.Local)),
		VramTotal: n.Cache.Stats().HotCap, VramUsed: n.Cache.Stats().HotBytes})
	owner := make([]string, n.M.NumLayers)
	for _, p := range n.Sel.Snapshot() {
		hosted := n.Reg.Hosted(p.Addr)
		id := p.ID
		if id == "" {
			id = n.Reg.PeerID(p.Addr)
		}
		r.Nodes = append(r.Nodes, &mogv1.TopologyNode{PeerId: id, Addr: p.Addr, Name: p.Addr, Role: "expert-host",
			Gpu: "pure-Go reference engine", Api: "cpu", Holds: "experts " + model.DescribeRanges(hosted),
			RttMs: p.RTTms, Online: !p.Blacklisted && time.Since(p.LastSeen) < 30*time.Second})
		r.Edges = append(r.Edges, &mogv1.TopologyEdge{From: selfID, To: id, RttMs: p.RTTms, RxBps: p.BandwidthMbps * 1e6 / 8})
		for _, k := range hosted {
			if int(k.Layer) < len(owner) && owner[k.Layer] == "" {
				owner[k.Layer] = id
			}
		}
	}
	for l := range owner {
		if owner[l] == "" {
			owner[l] = selfID
		}
	}
	r.LayerOwner = owner
	return r, nil
}
