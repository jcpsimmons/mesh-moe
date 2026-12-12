// Package cache is the two-tier expert cache: a "hot" tier standing in for
// device VRAM and a "warm" tier for pinned host RAM. With the pure-Go
// reference backend both tiers live in host memory; the split, budgets,
// promotion and demotion logic are what a device backend plugs into.
package cache

import (
	"container/list"
	"context"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/jcpsimmons/mesh-moe/internal/engine"
	"github.com/jcpsimmons/mesh-moe/internal/model"
)

type entry struct {
	key  model.Key
	w    *engine.ExpertWeights
	tier int // 0 hot, 1 warm
	el   *list.Element
}

// Stats is a snapshot of cache counters.
type Stats struct {
	Hits, Misses, Evictions, Promotions, Demotions uint64
	HotBytes, HotCap, WarmBytes, WarmCap           uint64
	HotEntries, WarmEntries                        int
}

// Heat is per-expert hit counts.
type Heat struct {
	Key  model.Key
	Hits uint64
	Tier string
}

// TwoTier is an LRU with byte budgets per tier. A warm hit promotes to hot;
// hot overflow demotes to warm; warm overflow evicts.
type TwoTier struct {
	mu     sync.Mutex
	items  map[model.Key]*entry
	lru    [2]*list.List // front = most recent
	bytes  [2]uint64
	cap    [2]uint64
	heat   map[model.Key]uint64
	loader Group

	hits, misses, evictions, promotions, demotions atomic.Uint64
}

// New creates a cache with byte budgets for each tier.
func New(hotBytes, warmBytes uint64) *TwoTier {
	return &TwoTier{
		items: map[model.Key]*entry{},
		lru:   [2]*list.List{list.New(), list.New()},
		cap:   [2]uint64{hotBytes, warmBytes},
		heat:  map[model.Key]uint64{},
	}
}

// Get returns a cached expert, promoting warm entries to hot.
func (c *TwoTier) Get(k model.Key) (*engine.ExpertWeights, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.items[k]
	if !ok {
		c.misses.Add(1)
		return nil, false
	}
	c.hits.Add(1)
	c.heat[k]++
	if e.tier == 1 {
		c.moveLocked(e, 0)
		c.promotions.Add(1)
		c.balanceLocked()
	} else {
		c.lru[0].MoveToFront(e.el)
	}
	return e.w, true
}

// Contains reports presence without touching LRU order or counters.
func (c *TwoTier) Contains(k model.Key) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	_, ok := c.items[k]
	return ok
}

// Put inserts into the hot tier (prefetched entries go warm via PutWarm).
func (c *TwoTier) Put(k model.Key, w *engine.ExpertWeights) { c.put(k, w, 0) }

// PutWarm inserts into the warm tier, used for speculative prefetches so they
// cannot evict experts that are actually in use.
func (c *TwoTier) PutWarm(k model.Key, w *engine.ExpertWeights) { c.put(k, w, 1) }

func (c *TwoTier) put(k model.Key, w *engine.ExpertWeights, tier int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if e, ok := c.items[k]; ok {
		e.w = w
		if tier < e.tier {
			c.moveLocked(e, tier)
		}
		c.lru[e.tier].MoveToFront(e.el)
		c.balanceLocked()
		return
	}
	if c.cap[0]+c.cap[1] < uint64(w.Raw) {
		return // larger than whole cache; caller keeps its own reference
	}
	e := &entry{key: k, w: w, tier: tier}
	e.el = c.lru[tier].PushFront(e)
	c.bytes[tier] += uint64(w.Raw)
	c.items[k] = e
	c.balanceLocked()
}

func (c *TwoTier) moveLocked(e *entry, tier int) {
	c.lru[e.tier].Remove(e.el)
	c.bytes[e.tier] -= uint64(e.w.Raw)
	e.tier = tier
	e.el = c.lru[tier].PushFront(e)
	c.bytes[tier] += uint64(e.w.Raw)
}

func (c *TwoTier) balanceLocked() {
	for c.bytes[0] > c.cap[0] && c.lru[0].Len() > 0 {
		e := c.lru[0].Back().Value.(*entry)
		c.moveLocked(e, 1)
		c.demotions.Add(1)
	}
	for c.bytes[1] > c.cap[1] && c.lru[1].Len() > 0 {
		e := c.lru[1].Back().Value.(*entry)
		c.lru[1].Remove(e.el)
		c.bytes[1] -= uint64(e.w.Raw)
		delete(c.items, e.key)
		c.evictions.Add(1)
	}
}

// GetOrLoad returns the expert from cache or loads it exactly once across
// concurrent callers (singleflight). prefetch=true inserts warm.
func (c *TwoTier) GetOrLoad(ctx context.Context, k model.Key, prefetch bool, load func(context.Context) (*engine.ExpertWeights, error)) (*engine.ExpertWeights, error) {
	if prefetch {
		if c.Contains(k) {
			return nil, nil
		}
	} else if w, ok := c.Get(k); ok {
		return w, nil
	}
	w, err, _ := c.loader.Do(ctx, k, func(ctx context.Context) (*engine.ExpertWeights, error) {
		w, err := load(ctx)
		if err != nil {
			return nil, err
		}
		if prefetch {
			c.PutWarm(k, w)
		} else {
			c.Put(k, w)
		}
		return w, nil
	})
	if err == nil && !prefetch {
		// A demand load that joined an in-flight prefetch should end hot.
		c.Put(k, w)
	}
	return w, err
}

// Stats returns counters.
func (c *TwoTier) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return Stats{
		Hits: c.hits.Load(), Misses: c.misses.Load(), Evictions: c.evictions.Load(),
		Promotions: c.promotions.Load(), Demotions: c.demotions.Load(),
		HotBytes: c.bytes[0], HotCap: c.cap[0], WarmBytes: c.bytes[1], WarmCap: c.cap[1],
		HotEntries: c.lru[0].Len(), WarmEntries: c.lru[1].Len(),
	}
}

// TopHeat returns the n most-hit experts (layer < 0 means all layers).
func (c *TwoTier) TopHeat(layer, n int) []Heat {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]Heat, 0, len(c.heat))
	for k, h := range c.heat {
		if layer >= 0 && int(k.Layer) != layer {
			continue
		}
		tier := "evicted"
		if e, ok := c.items[k]; ok {
			tier = [2]string{"hot", "warm"}[e.tier]
		}
		out = append(out, Heat{Key: k, Hits: h, Tier: tier})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Hits != out[j].Hits {
			return out[i].Hits > out[j].Hits
		}
		if out[i].Key.Layer != out[j].Key.Layer {
			return out[i].Key.Layer < out[j].Key.Layer
		}
		return out[i].Key.Expert < out[j].Key.Expert
	})
	if n > 0 && len(out) > n {
		out = out[:n]
	}
	return out
}
