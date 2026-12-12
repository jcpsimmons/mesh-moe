package node

import (
	"context"
	"io"
	"log/slog"
	"math"
	"testing"
	"time"

	moev1 "github.com/jcpsimmons/mesh-moe/gen/mesh_moe/v1"
	"github.com/jcpsimmons/mesh-moe/internal/model"
)

const seed = 1234

func mkdir(t *testing.T, sel string) string {
	t.Helper()
	dir := t.TempDir()
	keep, err := model.ParseExpertSelector(sel)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := model.GenerateSynthetic(dir, model.Presets["synthetic-tiny"], seed, keep); err != nil {
		t.Fatal(err)
	}
	return dir
}

var quiet = slog.New(slog.NewTextHandler(io.Discard, nil))

func start(t *testing.T, dir, mode string, serve bool, boot []string, mut func(*DaemonConfig)) *Daemon {
	t.Helper()
	cfg := DaemonConfig{
		Node: Options{Dir: dir, Mode: mode, HotBytes: 4 << 20, WarmBytes: 8 << 20, PrefetchDepth: 2,
			Codec: moev1.CompressionCodec_COMPRESSION_CODEC_BYTE_SPLIT_ZSTD, Hedge: true, Log: quiet},
		Listen: "127.0.0.1:0", Bootstrap: boot, ServeExperts: serve, RefreshEvery: time.Hour,
	}
	if mut != nil {
		mut(&cfg)
	}
	d, err := StartDaemon(context.Background(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(d.Stop)
	return d
}

func gen(t *testing.T, n *Node, mode string) *Result {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	r, err := n.Generate(ctx, GenOptions{Prompt: "mesh-moe parity", Mode: mode, MaxTokens: 12, PrefetchDepth: -1, KeepLogits: true}, nil)
	if err != nil {
		t.Fatalf("%s: %v", mode, err)
	}
	return r
}

func sameLogits(t *testing.T, name string, a, b *Result) {
	t.Helper()
	if len(a.Logits) != len(b.Logits) {
		t.Fatalf("%s: %d vs %d steps", name, len(a.Logits), len(b.Logits))
	}
	for s := range a.Logits {
		for i := range a.Logits[s] {
			if a.Logits[s][i] != b.Logits[s][i] {
				t.Fatalf("%s: step %d logit %d: %v != %v (not bit-exact)", name, s, i, a.Logits[s][i], b.Logits[s][i])
			}
		}
	}
}

// Phase 1 acceptance: local, weight-streamed and remote-executed forward
// passes produce bit-identical logits.
func TestBitExactParityAcrossModes(t *testing.T) {
	full := start(t, mkdir(t, "all"), "stream", true, nil, nil)
	client := start(t, mkdir(t, "none"), "stream", false, []string{full.PeerAddr}, nil)
	client.Node.Reg.Refresh(context.Background())

	ref := gen(t, full.Node, "stream") // every expert on local disk
	streamed := gen(t, client.Node, "stream")
	if streamed.Misses == 0 || streamed.Bytes == 0 {
		t.Fatalf("client should have streamed weights: %+v", streamed)
	}
	sameLogits(t, "weight-stream", ref, streamed)

	fresh := start(t, mkdir(t, "none"), "remote", false, []string{full.PeerAddr}, nil)
	fresh.Node.Reg.Refresh(context.Background())
	remote := gen(t, fresh.Node, "remote")
	if remote.RemoteCalls == 0 {
		t.Fatal("remote mode made no remote calls")
	}
	sameLogits(t, "remote-exec", ref, remote)
}

// Experts split across two peers (each hosting half) plus gossip discovery:
// the client only bootstraps from A and must learn B through A.
func TestSplitSwarmAndGossip(t *testing.T) {
	a := start(t, mkdir(t, "0-7"), "stream", true, nil, nil)
	b := start(t, mkdir(t, "8-15"), "stream", true, []string{a.PeerAddr}, nil)
	b.Node.Reg.Refresh(context.Background()) // B probes A, so A learns B (inbound)
	client := start(t, mkdir(t, "none"), "stream", false, []string{a.PeerAddr}, nil)
	client.Node.Reg.Refresh(context.Background()) // learns B via A's known_peers and probes it
	if got := len(client.Node.Reg.Known()); got != 3 {
		t.Fatalf("client knows %d addrs, want 3 (self, A, B): %v", got, client.Node.Reg.Known())
	}
	ref := gen(t, start(t, mkdir(t, "all"), "stream", false, nil, nil).Node, "stream")
	sameLogits(t, "split-swarm stream", ref, gen(t, client.Node, "stream"))

	rc := start(t, mkdir(t, "none"), "remote", false, []string{a.PeerAddr}, nil)
	rc.Node.Reg.Refresh(context.Background())
	r := gen(t, rc.Node, "remote")
	if r.RemoteCalls == 0 || r.Bytes != 0 {
		t.Fatalf("remote mode should execute remotely without pulling weights: %+v", r)
	}
	// Two peers -> partial sums are added client-side, so results match
	// within fp16 rounding rather than bit-exactly.
	var maxDiff float64
	for s := range ref.Logits {
		for i := range ref.Logits[s] {
			maxDiff = max(maxDiff, math.Abs(float64(ref.Logits[s][i]-r.Logits[s][i])))
		}
	}
	t.Logf("split remote-exec max |logit diff| = %.2e", maxDiff)
	if maxDiff > 0.05 {
		t.Fatalf("split remote exec diverged: %g", maxDiff)
	}
}

// A peer serving corrupted weights is caught by digest verification,
// blacklisted, and the honest peer completes the request with exact output.
func TestTamperedWeightsBlacklisted(t *testing.T) {
	bad := start(t, mkdir(t, "all"), "stream", true, nil, func(c *DaemonConfig) { c.Tamper = true })
	good := start(t, mkdir(t, "all"), "stream", true, nil, nil)
	client := start(t, mkdir(t, "none"), "stream", false, []string{bad.PeerAddr, good.PeerAddr}, nil)
	client.Node.Reg.Refresh(context.Background())
	// make the bad peer look best so it is tried first
	client.Node.Sel.ObserveRTT(bad.PeerAddr, "", time.Microsecond)
	client.Node.Sel.ObserveRTT(good.PeerAddr, "", 50*time.Millisecond)

	ref := gen(t, good.Node, "stream")
	sameLogits(t, "after tamper", ref, gen(t, client.Node, "stream"))
	if !client.Node.Sel.IsBlacklisted(bad.PeerAddr) {
		t.Fatal("tampering peer was not blacklisted")
	}
}

// Remote execution with 100% audit: a peer returning wrong activations
// fails the TOPLOC spot check and loses trust.
func TestRemoteExecAuditSlashes(t *testing.T) {
	bad := start(t, mkdir(t, "all"), "stream", true, nil, func(c *DaemonConfig) { c.Tamper = true })
	good := start(t, mkdir(t, "all"), "stream", true, nil, nil)
	client := start(t, mkdir(t, "none"), "remote", false, []string{bad.PeerAddr, good.PeerAddr}, func(c *DaemonConfig) {
		c.Node.AuditRate = 1
		c.Node.Hedge = false
	})
	client.Node.Reg.Refresh(context.Background())
	client.Node.Sel.ObserveRTT(bad.PeerAddr, "", time.Microsecond) // bad peer ranks first
	client.Node.Sel.ObserveRTT(good.PeerAddr, "", 50*time.Millisecond)
	if _, err := client.Node.Generate(context.Background(), GenOptions{Prompt: "x", Mode: "remote", MaxTokens: 2, PrefetchDepth: 0}, nil); err != nil {
		t.Fatal(err)
	}
	client.Node.WaitAudits()
	for _, p := range client.Node.Sel.Snapshot() {
		if p.Addr == bad.PeerAddr {
			if p.AuditsFailed == 0 || !p.Blacklisted {
				t.Fatalf("bad peer not slashed: %+v", p)
			}
			return
		}
	}
	t.Fatal("bad peer missing from selector")
}

func TestPrefetchIsUseful(t *testing.T) {
	full := start(t, mkdir(t, "all"), "stream", true, nil, nil)
	client := start(t, mkdir(t, "none"), "stream", false, []string{full.PeerAddr}, nil)
	client.Node.Reg.Refresh(context.Background())
	r, err := client.Node.Generate(context.Background(), GenOptions{Prompt: "lookahead prefetch test prompt", MaxTokens: 16, PrefetchDepth: 2}, nil)
	if err != nil {
		t.Fatal(err)
	}
	h, tot := client.Node.Pred.Accuracy()
	t.Logf("prefetch issued=%d useful=%d; predictor L+1 recall %d/%d; cache hits=%d misses=%d",
		r.PrefetchIssued, r.PrefetchUseful, h, tot, r.Hits, r.Misses)
	if r.PrefetchIssued == 0 || tot == 0 {
		t.Fatal("prefetcher idle")
	}
	if float64(h)/float64(tot) < 0.5 {
		t.Fatalf("predictor recall too low: %d/%d", h, tot)
	}
}
