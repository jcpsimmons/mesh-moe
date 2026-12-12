package scheduler

import (
	"context"
	"sync"
	"sync/atomic"

	"github.com/jcpsimmons/mesh-moe/internal/model"
)

// Prefetcher runs background expert fetches on a bounded worker pool so
// network I/O overlaps with local attention/router compute. Requests for
// keys already queued are dropped; the cache's singleflight dedupes against
// demand loads that race a prefetch.
type Prefetcher struct {
	fetch  func(ctx context.Context, k model.Key) error
	queue  chan model.Key
	mu     sync.Mutex
	queued map[model.Key]bool
	done   map[model.Key]bool // prefetched and not yet consumed
	wg     sync.WaitGroup
	cancel context.CancelFunc

	Issued, Useful, Dropped atomic.Uint64
}

func NewPrefetcher(workers, depth int, fetch func(context.Context, model.Key) error) *Prefetcher {
	ctx, cancel := context.WithCancel(context.Background())
	p := &Prefetcher{
		fetch: fetch, queue: make(chan model.Key, depth), cancel: cancel,
		queued: map[model.Key]bool{}, done: map[model.Key]bool{},
	}
	for i := 0; i < workers; i++ {
		p.wg.Add(1)
		go p.worker(ctx)
	}
	return p
}

func (p *Prefetcher) worker(ctx context.Context) {
	defer p.wg.Done()
	for {
		select {
		case <-ctx.Done():
			return
		case k := <-p.queue:
			err := p.fetch(ctx, k)
			p.mu.Lock()
			delete(p.queued, k)
			if err == nil {
				p.done[k] = true
			}
			p.mu.Unlock()
		}
	}
}

// Enqueue schedules k unless it is already queued; drops when the queue is full
// (prefetch is best-effort and must never block the forward pass). Reports
// whether a new fetch was queued.
func (p *Prefetcher) Enqueue(k model.Key) bool {
	p.mu.Lock()
	if p.queued[k] {
		p.mu.Unlock()
		return false
	}
	p.queued[k] = true
	p.mu.Unlock()
	select {
	case p.queue <- k:
		p.Issued.Add(1)
		return true
	default:
		p.mu.Lock()
		delete(p.queued, k)
		p.mu.Unlock()
		p.Dropped.Add(1)
		return false
	}
}

// Consumed marks a demand access; reports (and counts) whether a completed
// prefetch got there first. Each prefetch is counted useful at most once.
func (p *Prefetcher) Consumed(k model.Key) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.done[k] {
		delete(p.done, k)
		p.Useful.Add(1)
		return true
	}
	return false
}

func (p *Prefetcher) Close() {
	p.cancel()
	p.wg.Wait()
}
