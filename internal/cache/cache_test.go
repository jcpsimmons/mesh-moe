package cache

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jcpsimmons/mesh-moe/internal/engine"
	"github.com/jcpsimmons/mesh-moe/internal/model"
)

func w() *engine.ExpertWeights { return &engine.ExpertWeights{Raw: 100} }

func TestTwoTierPromoteDemoteEvict(t *testing.T) {
	c := New(200, 200) // 2 hot, 2 warm
	for e := uint32(0); e < 4; e++ {
		c.Put(model.Key{Expert: e}, w())
	}
	s := c.Stats()
	if s.HotEntries != 2 || s.WarmEntries != 2 || s.Demotions != 2 {
		t.Fatalf("after 4 puts: %+v", s)
	}
	// expert 0 is warm (demoted first); a hit promotes it
	if _, ok := c.Get(model.Key{Expert: 0}); !ok {
		t.Fatal("expert 0 should be warm")
	}
	if c.Stats().Promotions != 1 {
		t.Fatal("expected promotion")
	}
	c.Put(model.Key{Expert: 4}, w())
	c.Put(model.Key{Expert: 5}, w())
	s = c.Stats()
	if s.Evictions == 0 || s.HotBytes > 200 || s.WarmBytes > 200 {
		t.Fatalf("budgets not enforced: %+v", s)
	}
	if _, ok := c.Get(model.Key{Expert: 1}); ok {
		t.Fatal("expert 1 should have been evicted (LRU)")
	}
}

func TestPrefetchGoesWarm(t *testing.T) {
	c := New(100, 300)
	c.Put(model.Key{Expert: 9}, w())
	c.PutWarm(model.Key{Expert: 1}, w())
	if _, ok := c.Get(model.Key{Expert: 9}); !ok {
		t.Fatal("prefetch must not evict the hot working set")
	}
}

func TestSingleflightDedupes(t *testing.T) {
	c := New(1<<20, 1<<20)
	var loads atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 32; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := c.GetOrLoad(context.Background(), model.Key{Layer: 1, Expert: 2}, false, func(context.Context) (*engine.ExpertWeights, error) {
				loads.Add(1)
				time.Sleep(20 * time.Millisecond)
				return w(), nil
			})
			if err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if loads.Load() != 1 {
		t.Fatalf("loads = %d, want 1", loads.Load())
	}
}
