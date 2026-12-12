package clan

import (
	"testing"
	"time"

	mogv1 "github.com/jcpsimmons/meshmog/gen/meshmog/v1"
)

func TestInviteRoundTrip(t *testing.T) {
	c, err := New("Night Shift", "mm1founder")
	if err != nil {
		t.Fatal(err)
	}
	code := c.InviteCode("mm1founder", []string{"100.1.2.3:9443", "192.168.1.5:9443"})
	inv, err := ParseInvite("  " + code + "\n")
	if err != nil {
		t.Fatal(err)
	}
	j := Join(inv)
	if j.ID != c.ID || j.Name != "Night Shift" || len(j.Seeds) != 2 || j.Seeds[0] != "mm1founder@100.1.2.3:9443" {
		t.Fatalf("bad join state: %+v", j)
	}
	for _, bad := range []string{"", "hello", "mmclan1.!!!", "mmclan1.e30"} {
		if _, err := ParseInvite(bad); err == nil {
			t.Fatalf("accepted bad invite %q", bad)
		}
	}
}

func TestProofBindsPeerAndClan(t *testing.T) {
	c, _ := New("a", "mm1x")
	other, _ := New("a", "mm1x")
	p := Proof(c.Secret, c.ID, "mm1alice")
	if err := c.Verify(c.ID, "mm1alice", p); err != nil {
		t.Fatal(err)
	}
	if c.Verify(c.ID, "mm1bob", p) == nil {
		t.Fatal("proof replayed under another peer id")
	}
	if other.Verify(other.ID, "mm1alice", p) == nil {
		t.Fatal("proof accepted by another clan")
	}
	if c.Verify(c.ID, "", p) == nil {
		t.Fatal("proof accepted without a TLS identity")
	}
	c.Banned = []string{"mm1alice"}
	if c.Verify(c.ID, "mm1alice", p) == nil {
		t.Fatal("banned peer accepted")
	}
	var none *State
	if none.Verify("x", "mm1alice", p) == nil {
		t.Fatal("nil clan accepted a proof")
	}
}

func TestSaveLoad(t *testing.T) {
	dir := t.TempDir()
	if s, err := Load(dir); s != nil || err != nil {
		t.Fatalf("empty dir: %v %v", s, err)
	}
	c, _ := New("lan-party", "mm1x")
	if err := c.Save(dir); err != nil {
		t.Fatal(err)
	}
	got, err := Load(dir)
	if err != nil || got.ID != c.ID || got.Name != c.Name {
		t.Fatalf("load: %+v %v", got, err)
	}
	if err := Remove(dir); err != nil {
		t.Fatal(err)
	}
	if s, _ := Load(dir); s != nil {
		t.Fatal("clan survived Remove")
	}
}

func TestRosterHearsayNeverVerifies(t *testing.T) {
	r := NewRoster("mm1self")
	r.Hearsay(&mogv1.ClanMember{PeerId: "mm1bob", Handle: "bob", UpdatedUnixMs: 1})
	if r.IsVerified("mm1bob") {
		t.Fatal("hearsay verified a peer")
	}
	r.Hearsay(&mogv1.ClanMember{PeerId: "mm1self"})
	r.Hearsay(&mogv1.ClanMember{PeerId: "evil"})
	if r.Len() != 1 {
		t.Fatalf("roster has %d rows, want 1", r.Len())
	}
	r.Direct(&mogv1.ClanMember{PeerId: "mm1bob", Handle: "bob", Addrs: []string{"h:1"}}, "mm1bob@h:2", 5*time.Millisecond)
	e, _ := r.Get("mm1bob")
	if !e.Verified || !e.Online() || e.RTT == 0 {
		t.Fatalf("direct row: %+v", e)
	}
	// Hearsay must not overwrite a live member's own description.
	r.Hearsay(&mogv1.ClanMember{PeerId: "mm1bob", Handle: "mallory", UpdatedUnixMs: 1 << 60})
	if e, _ := r.Get("mm1bob"); e.Member.Handle != "bob" {
		t.Fatal("hearsay replaced a live member's record")
	}
	if got := DialSpecs(e); len(got) != 2 || got[0] != "mm1bob@h:2" || got[1] != "mm1bob@h:1" {
		t.Fatalf("dial specs: %v", got)
	}
}
