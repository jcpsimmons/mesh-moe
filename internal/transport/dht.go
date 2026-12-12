package transport

import (
	"context"
	"log/slog"
	"sort"
	"sync"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
	"github.com/jcpsimmons/meshmog/internal/model"
	"github.com/jcpsimmons/meshmog/internal/scheduler"
)

// Registry is the control plane: peer discovery, expert provider records, and
// RTT probing.
//
// Current implementation: bootstrap + gossip. Each refresh probes every known
// address with NodeStatus (which doubles as the RTT probe), records the
// experts it advertises, and learns new addresses from its known_peers list.
// That converges on full membership for swarms of tens to low hundreds of
// nodes. The Providers/Refresh interface is what a libp2p Kademlia backend
// (provider records keyed by model/layer/expert) replaces for larger swarms.
const (
	maxKnownPeers      = 256
	maxGossipPerResp   = 64
	evictAfterFailures = 20
)

type Registry struct {
	Self     string
	ModelID  string
	Merkle   string
	Pool     *Pool
	Selector *scheduler.Selector
	Log      *slog.Logger

	mu        sync.RWMutex
	addrs     map[string]bool
	byDial    map[string]bool
	bootstrap map[string]bool
	failures  map[string]int
	ids       map[string]string
	providers map[model.Key][]string
	hosted    map[string][]model.Key
	status    map[string]*mogv1.StatusResponse
}

func NewRegistry(self, modelID string, bootstrap []string, pool *Pool, sel *scheduler.Selector) *Registry {
	r := &Registry{
		Self: self, ModelID: modelID, Pool: pool, Selector: sel, Log: slog.Default(),
		addrs: map[string]bool{}, byDial: map[string]bool{}, bootstrap: map[string]bool{}, failures: map[string]int{},
		ids:       map[string]string{},
		providers: map[model.Key][]string{}, hosted: map[string][]model.Key{},
		status: map[string]*mogv1.StatusResponse{},
	}
	for _, a := range bootstrap {
		_, dial := SplitPeerAddr(a)
		if a != "" && dial != self {
			r.addrs[a] = true
			r.byDial[dial] = true
			r.bootstrap[a] = true
		}
	}
	return r
}

// Learn adds an address (e.g. a peer that probed us) up to the table cap.
func (r *Registry) Learn(addr string) {
	_, dial := SplitPeerAddr(addr)
	if addr == "" || dial == r.Self {
		return
	}
	r.mu.Lock()
	if !r.addrs[addr] && !r.byDial[dial] && len(r.addrs) < maxKnownPeers {
		r.addrs[addr] = true
		r.byDial[dial] = true
	}
	r.mu.Unlock()
}

// Refresh probes every known peer, then immediately probes any addresses
// learned through gossip (up to a few rounds) so membership converges in one
// call instead of one tick per hop.
func (r *Registry) Refresh(ctx context.Context) {
	probed := map[string]bool{}
	for round := 0; round < 4; round++ {
		r.mu.RLock()
		var addrs []string
		for a := range r.addrs {
			if !probed[a] {
				addrs = append(addrs, a)
			}
		}
		r.mu.RUnlock()
		if len(addrs) == 0 {
			return
		}
		for _, a := range addrs {
			probed[a] = true
		}
		r.probe(ctx, addrs)
	}
}

func (r *Registry) probe(ctx context.Context, addrs []string) {

	var wg sync.WaitGroup
	for _, a := range addrs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			pctx, cancel := context.WithTimeout(ctx, 3*time.Second)
			defer cancel()
			st, rtt, err := r.Pool.Status(pctx, a, r.Self)
			if err != nil {
				r.Selector.ObserveFailure(a)
				r.Log.Debug("peer probe failed", "addr", a, "err", err)
				var evict bool
				r.mu.Lock()
				delete(r.status, a)
				delete(r.hosted, a)
				r.failures[a]++
				if !r.bootstrap[a] && r.failures[a] >= evictAfterFailures {
					_, dial := SplitPeerAddr(a)
					delete(r.addrs, a)
					delete(r.byDial, dial)
					delete(r.ids, a)
					delete(r.failures, a)
					evict = true
				}
				r.rebuildLocked()
				r.mu.Unlock()
				if evict {
					r.Pool.Drop(a)
				}
				return
			}
			if st.GetModelId() != r.ModelID {
				r.Log.Debug("peer serves another model", "addr", a, "model", st.GetModelId())
				r.mu.Lock()
				delete(r.status, a)
				delete(r.hosted, a)
				r.rebuildLocked()
				r.mu.Unlock()
				return
			}
			r.Selector.ObserveRTT(a, st.GetPeerId(), rtt)
			keys := make([]model.Key, 0, len(st.GetHostedExperts()))
			for _, c := range st.GetHostedExperts() {
				keys = append(keys, model.Key{Layer: c.GetLayerId(), Expert: c.GetExpertId()})
			}
			r.mu.Lock()
			r.failures[a] = 0
			r.ids[a] = st.GetPeerId()
			r.status[a] = st
			r.hosted[a] = keys
			added := 0
			for _, g := range st.GetKnownPeers() {
				if added >= maxGossipPerResp || len(r.addrs) >= maxKnownPeers {
					break
				}
				_, dial := SplitPeerAddr(g)
				if g != "" && dial != r.Self && !r.addrs[g] && !r.byDial[dial] {
					r.addrs[g] = true
					r.byDial[dial] = true
					added++
				}
			}
			r.rebuildLocked()
			r.mu.Unlock()
		}()
	}
	wg.Wait()
}

func (r *Registry) rebuildLocked() {
	r.providers = map[model.Key][]string{}
	for a, keys := range r.hosted {
		for _, k := range keys {
			r.providers[k] = append(r.providers[k], a)
		}
	}
	for k := range r.providers {
		sort.Strings(r.providers[k])
	}
}

// Run refreshes on an interval until ctx ends.
func (r *Registry) Run(ctx context.Context, every time.Duration) {
	r.Refresh(ctx)
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			r.Refresh(ctx)
		}
	}
}

// Providers lists peers advertising k, best-ranked first, blacklist removed.
func (r *Registry) Providers(k model.Key, bytes int) []string {
	r.mu.RLock()
	p := append([]string(nil), r.providers[k]...)
	r.mu.RUnlock()
	return r.Selector.Rank(p, bytes)
}

// Known returns every address this node knows (for gossip), including itself.
func (r *Registry) Known() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := []string{}
	if r.Self != "" {
		out = append(out, r.Self)
	}
	for a := range r.addrs {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// Hosted returns what a peer advertised.
func (r *Registry) Hosted(addr string) []model.Key {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.hosted[addr]
}

// PeerID returns the id a peer reported.
func (r *Registry) PeerID(addr string) string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.ids[addr]
}

// Statuses returns the latest advertisement of every live same-model peer.
func (r *Registry) Statuses() map[string]*mogv1.StatusResponse {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make(map[string]*mogv1.StatusResponse, len(r.status))
	for a, s := range r.status {
		out[a] = s
	}
	return out
}
