package hub

import (
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/jcpsimmons/meshmog/internal/license"
)

func startHub(t *testing.T) *Hub {
	t.Helper()
	dir := t.TempDir()
	h, err := Start(context.Background(), Config{
		DataDir: dir, Listen: "127.0.0.1:0", HTTP: "127.0.0.1:0", LlamaBin: dir, SyncEvery: 100 * time.Millisecond,
		Log: slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(h.Stop)
	return h
}

func waitFor(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for i := 0; i < 100; i++ {
		if ok() {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func online(h *Hub) int {
	n := 0
	for _, e := range h.roster.Entries() {
		if e.Verified && e.Online() {
			n++
		}
	}
	return n
}

func TestClanFormsAndGossips(t *testing.T) {
	a, b, c := startHub(t), startHub(t), startHub(t)
	if err := a.CreateClan("test clan"); err != nil {
		t.Fatal(err)
	}
	inv, err := a.Invite()
	if err != nil {
		t.Fatal(err)
	}
	if err := b.JoinClan(inv); err != nil {
		t.Fatal(err)
	}
	// c joins through b: it must still meet a through gossip.
	invB, _ := b.Invite()
	if err := c.JoinClan(invB); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "full mesh", func() bool { return online(a) == 2 && online(b) == 2 && online(c) == 2 })
	if err := a.JoinClan(inv); err == nil {
		t.Fatal("joined own invite")
	}

	// A stranger with a different clan secret is refused.
	d := startHub(t)
	if err := d.CreateClan("other"); err != nil {
		t.Fatal(err)
	}
	if a.tunnelAllowed(d.ID.ID) {
		t.Fatal("stranger allowed onto the GPU")
	}
	if !a.tunnelAllowed(b.ID.ID) {
		t.Fatal("clanmate refused")
	}

	// A fourth member fits the free cap, a fifth does not.
	e, f := startHub(t), startHub(t)
	if err := e.JoinClan(inv); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "four members", func() bool { return online(a) == 3 })
	err = f.JoinClan(inv)
	if err == nil || !strings.Contains(err.Error(), "full") {
		t.Fatalf("fifth machine joined a free clan: %v", err)
	}

	// A Pro license raises the cap and spreads by gossip.
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	old := license.PublicKey
	license.PublicKey = pub
	defer func() { license.PublicKey = old }()
	tok := license.Issue(priv, license.Claims{Email: "x@y.z", Plan: "clan-pro", Seats: 16, Expires: time.Now().Add(time.Hour).Unix()})
	if _, err := a.SetLicense(tok); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "license gossip", func() bool { return b.Pro() != nil && c.Pro() != nil })
	if err := f.JoinClan(inv); err != nil {
		t.Fatalf("fifth machine could not join a Pro clan: %v", err)
	}

	// Leaving drops the member's access.
	if err := b.LeaveClan(); err != nil {
		t.Fatal(err)
	}
	if b.tunnelAllowed(a.ID.ID) {
		t.Fatal("a node with no clan still lends its GPU")
	}
}

func TestHTTPGuardsAndState(t *testing.T) {
	h := startHub(t)
	base := "http://" + h.HTTPAddr
	resp, err := http.Get(base + "/api/state")
	if err != nil {
		t.Fatal(err)
	}
	var st State
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil || st.PeerID != h.ID.ID || len(st.Members) != 1 {
		t.Fatalf("state: %+v %v", st, err)
	}
	resp.Body.Close()

	req, _ := http.NewRequest("POST", base+"/api/clan/create", strings.NewReader(`{"name":"x"}`))
	req.Header.Set("Origin", "https://evil.example")
	if resp, _ := http.DefaultClient.Do(req); resp.StatusCode != http.StatusForbidden {
		t.Fatalf("cross-origin POST got %d", resp.StatusCode)
	}
	req, _ = http.NewRequest("GET", base+"/api/state", nil)
	req.Host = "evil.example"
	if resp, _ := http.DefaultClient.Do(req); resp.StatusCode != http.StatusForbidden {
		t.Fatalf("rebinding Host got %d", resp.StatusCode)
	}

	resp, _ = http.Post(base+"/v1/chat/completions", "application/json", strings.NewReader(`{}`))
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("no-raid completion got %d", resp.StatusCode)
	}
	resp, _ = http.Get(base + "/api/tierlist")
	var tl struct{ Fits []json.RawMessage }
	if err := json.NewDecoder(resp.Body).Decode(&tl); err != nil || len(tl.Fits) < 10 {
		t.Fatalf("tier list: %d fits, %v", len(tl.Fits), err)
	}
}

func TestNonLoopbackHTTPRefused(t *testing.T) {
	_, err := Start(context.Background(), Config{DataDir: t.TempDir(), Listen: "127.0.0.1:0", HTTP: "0.0.0.0:0"})
	if err == nil {
		t.Fatal("app bound to a public address")
	}
}
