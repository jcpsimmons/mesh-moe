package scheduler

import (
	"sort"
	"sync"
	"time"
)

// PeerStats tracks one peer's observed performance and trust.
type PeerStats struct {
	ID            string
	Addr          string
	RTTms         float64 // EWMA
	BandwidthMbps float64 // EWMA of observed transfer throughput
	Trust         float64 // 0..1, starts at 0.5
	Failures      int
	Offline       bool // transient liveness mark; cleared on ObserveRTT
	Blacklisted   bool // integrity ban (permanent)
	AuditsPassed  uint64
	AuditsFailed  uint64
	LastSeen      time.Time
}

// Selector ranks peers by EWMA RTT, bandwidth and trust.
type Selector struct {
	mu    sync.Mutex
	peers map[string]*PeerStats // keyed by addr
	alpha float64
}

func NewSelector() *Selector { return &Selector{peers: map[string]*PeerStats{}, alpha: 0.3} }

func (s *Selector) get(addr string) *PeerStats {
	p, ok := s.peers[addr]
	if !ok {
		p = &PeerStats{Addr: addr, Trust: 0.5}
		s.peers[addr] = p
	}
	return p
}

func ewma(old, v, a float64) float64 {
	if old == 0 {
		return v
	}
	return a*v + (1-a)*old
}

// ObserveRTT records a probe round-trip and clears transient liveness marks.
func (s *Selector) ObserveRTT(addr, id string, d time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	if id != "" {
		p.ID = id
	}
	p.RTTms = ewma(p.RTTms, float64(d.Microseconds())/1000, s.alpha)
	p.LastSeen = time.Now()
	p.Failures = 0
	p.Offline = false
	if !p.Blacklisted && p.Trust < 0.5 {
		p.Trust = 0.5
	}
}

// ObserveTransfer records a completed transfer for bandwidth estimation.
func (s *Selector) ObserveTransfer(addr string, bytes int, d time.Duration) {
	if d <= 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	mbps := float64(bytes) * 8 / d.Seconds() / 1e6
	p.BandwidthMbps = ewma(p.BandwidthMbps, mbps, s.alpha)
	p.Trust = min(1, p.Trust+0.01)
	p.Failures = 0
}

// ObserveFailure records a transient transport/probe failure; repeated failures
// mark the peer offline until the next successful probe.
func (s *Selector) ObserveFailure(addr string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	p.Failures++
	p.Trust = max(0, p.Trust-0.1)
	if p.Failures >= 5 {
		p.Offline = true
	}
}

// Blacklist immediately bans a peer (integrity violation).
func (s *Selector) Blacklist(addr string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	p.Blacklisted = true
	p.Trust = 0
}

// Audit records a spot-check outcome; a failure slashes trust.
func (s *Selector) Audit(addr string, ok bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	if ok {
		p.AuditsPassed++
		p.Trust = min(1, p.Trust+0.05)
		return
	}
	p.AuditsFailed++
	p.Trust = max(0, p.Trust-0.5)
	if p.Trust < 0.1 {
		p.Blacklisted = true
	}
}

// Score: lower is better. Roughly "expected ms to move bytes", trust-weighted.
func (s *Selector) scoreLocked(p *PeerStats, bytes int) float64 {
	rtt := p.RTTms
	if rtt == 0 {
		rtt = 50
	}
	bw := p.BandwidthMbps
	if bw == 0 {
		bw = 100
	}
	xfer := float64(bytes) * 8 / (bw * 1e6) * 1000
	return (rtt + xfer) / (0.25 + p.Trust)
}

// Rank orders candidate addrs best-first, dropping blacklisted peers.
func (s *Selector) Rank(addrs []string, bytes int) []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	type sc struct {
		a string
		v float64
	}
	var out []sc
	for _, a := range addrs {
		p := s.get(a)
		if p.Blacklisted || p.Offline {
			continue
		}
		out = append(out, sc{a, s.scoreLocked(p, bytes)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].v < out[j].v })
	r := make([]string, len(out))
	for i, x := range out {
		r[i] = x.a
	}
	return r
}

// HedgeDelay is how long to wait on the primary before racing a second peer.
func (s *Selector) HedgeDelay(addr string, bytes int) time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.get(addr)
	ms := s.scoreLocked(p, bytes) * (0.25 + p.Trust) * 2 // ~2x expected
	return time.Duration(max(ms, 5) * float64(time.Millisecond))
}

// Snapshot copies all peer stats.
func (s *Selector) Snapshot() []PeerStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]PeerStats, 0, len(s.peers))
	for _, p := range s.peers {
		out = append(out, *p)
	}
	return out
}

// IsBlacklisted reports whether addr is permanently banned for integrity violations.
func (s *Selector) IsBlacklisted(addr string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.get(addr).Blacklisted
}

// IsOffline reports whether addr is temporarily offline from repeated failures.
func (s *Selector) IsOffline(addr string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.get(addr).Offline
}
