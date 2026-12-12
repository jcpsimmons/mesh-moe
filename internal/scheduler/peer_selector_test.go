package scheduler

import (
	"testing"
	"time"
)

func TestSelectorLivenessVsBlacklist(t *testing.T) {
	s := NewSelector()
	for i := 0; i < 5; i++ {
		s.ObserveFailure("peer-a:9443")
	}
	if !s.IsOffline("peer-a:9443") {
		t.Fatal("expected peer-a to be marked offline after 5 failures")
	}
	if s.IsBlacklisted("peer-a:9443") {
		t.Fatal("transient failures must not permanently blacklist")
	}
	if ranked := s.Rank([]string{"peer-a:9443"}, 1024); len(ranked) != 0 {
		t.Fatalf("offline peer should be excluded from Rank, got %v", ranked)
	}
	// Restarted host responds again -> clears Offline.
	s.ObserveRTT("peer-a:9443", "mm1a", 5*time.Millisecond)
	if s.IsOffline("peer-a:9443") {
		t.Fatal("ObserveRTT should clear transient Offline status")
	}
	if ranked := s.Rank([]string{"peer-a:9443"}, 1024); len(ranked) != 1 {
		t.Fatalf("recovered peer should be ranked again, got %v", ranked)
	}
	// Integrity blacklist remains permanent across probes.
	s.Blacklist("peer-a:9443")
	s.ObserveRTT("peer-a:9443", "mm1a", 5*time.Millisecond)
	if !s.IsBlacklisted("peer-a:9443") {
		t.Fatal("Blacklist must remain permanent")
	}
	if ranked := s.Rank([]string{"peer-a:9443"}, 1024); len(ranked) != 0 {
		t.Fatalf("blacklisted peer must remain excluded, got %v", ranked)
	}
}
