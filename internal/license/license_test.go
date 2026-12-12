package license

import (
	"crypto/ed25519"
	"crypto/rand"
	"testing"
	"time"
)

func TestVerify(t *testing.T) {
	pub, priv, _ := ed25519.GenerateKey(rand.Reader)
	old := PublicKey
	PublicKey = pub
	defer func() { PublicKey = old }()
	now := time.Unix(1_800_000_000, 0)
	tok := Issue(priv, Claims{Email: "a@b.c", Plan: "clan-pro", Seats: 16, Expires: now.Add(time.Hour).Unix()})
	if c, err := Verify(tok, "anyclan", now); err != nil || c.Seats != 16 {
		t.Fatalf("valid license rejected: %v", err)
	}
	if _, err := Verify(tok, "", now.Add(2*time.Hour)); err == nil {
		t.Fatal("expired license accepted")
	}
	bound := Issue(priv, Claims{ClanID: "abc", Expires: now.Add(time.Hour).Unix()})
	if _, err := Verify(bound, "xyz", now); err == nil {
		t.Fatal("license accepted for the wrong clan")
	}
	if _, err := Verify(bound, "abc", now); err != nil {
		t.Fatal(err)
	}
	_, otherPriv, _ := ed25519.GenerateKey(rand.Reader)
	if _, err := Verify(Issue(otherPriv, Claims{}), "", now); err == nil {
		t.Fatal("forged license accepted")
	}
	for _, bad := range []string{"", "MMPRO1.", "MMPRO1.a.b", "nope"} {
		if _, err := Verify(bad, "", now); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
}
