package catalog

import (
	"strings"
	"testing"
)

func TestBuiltinIsSane(t *testing.T) {
	c := Builtin()
	if len(c.Models) < 10 {
		t.Fatalf("catalog has %d models", len(c.Models))
	}
	seen := map[string]bool{}
	for _, m := range c.Models {
		if m.ID == "" || m.Repo == "" || strings.Count(m.Repo, "/") != 1 || len(m.Quants) == 0 || m.Layers == 0 {
			t.Fatalf("incomplete entry %+v", m)
		}
		if seen[m.ID] {
			t.Fatalf("duplicate id %s", m.ID)
		}
		seen[m.ID] = true
		for _, q := range m.Quants {
			if q.Bytes < 1<<30 || len(q.SHA256) != 64 || !strings.HasSuffix(q.File, ".gguf") || strings.Contains(q.File, "-of-") {
				t.Fatalf("%s: bad quant %+v", m.ID, q)
			}
			if _, _, ok := c.Find(m.ID + ":" + q.Name); !ok {
				t.Fatalf("Find(%s:%s) failed", m.ID, q.Name)
			}
		}
	}
}

func find(fits []Fit, id string) *Fit {
	for i := range fits {
		if fits[i].CatalogID == id {
			return &fits[i]
		}
	}
	return nil
}

func TestRecommendSoloClanNoFit(t *testing.T) {
	c := Builtin()
	me := Machine{PeerID: "me", Handle: "me", Self: true, Enabled: true, Budget: 22 * gib, MsPerB: 3.6}
	friend := Machine{PeerID: "fr", Handle: "friend", Enabled: true, Budget: 30 * gib, MsPerB: 2.2, RTTms: 1}
	off := Machine{PeerID: "off", Handle: "afk", Enabled: false, Budget: 200 * gib, MsPerB: 2.2}

	alone := c.Recommend([]Machine{me}, 16384)
	if f := find(alone, "qwen3-30b-a3b:Q4_K_M"); f == nil || f.Mode != "solo" {
		t.Fatalf("18.6 GB model should run solo on 22 GB: %+v", f)
	}
	if f := find(alone, "qwen4-35b-a3b:Q4_K_M"); f == nil || f.Mode != "nofit" || f.Short == 0 {
		t.Fatalf("37 GB model should not fit 22 GB alone: %+v", f)
	}

	clan := c.Recommend([]Machine{me, friend, off}, 16384)
	f := find(clan, "qwen4-35b-a3b:Q4_K_M")
	if f == nil || f.Mode != "clan" || len(f.Shares) != 2 || f.Shares[0].PeerID != "me" || f.EstTPS <= 0 {
		t.Fatalf("37 GB model should split across two machines: %+v", f)
	}
	var total uint64
	for _, s := range f.Shares {
		total += s.Bytes
	}
	if total != f.Need {
		t.Fatalf("shares sum to %d, need %d", total, f.Need)
	}
	if g := find(clan, "gpt-oss-120b:MXFP4"); g == nil || g.Mode != "nofit" {
		t.Fatalf("offline machines must not count toward the pool: %+v", g)
	}
	// Runnable entries always rank above ones that do not fit.
	sawNoFit := false
	for _, x := range clan {
		if x.Mode == "nofit" {
			sawNoFit = true
		} else if sawNoFit {
			t.Fatalf("%s (%s) ranked below a model that does not fit", x.CatalogID, x.Mode)
		}
	}
}

func TestRecommendPenalisesSlowLinks(t *testing.T) {
	c := Builtin()
	me := Machine{PeerID: "me", Self: true, Enabled: true, Budget: 22 * gib, MsPerB: 3.6}
	lan := Machine{PeerID: "fr", Enabled: true, Budget: 30 * gib, MsPerB: 2.2, RTTms: 0.5}
	wan := lan
	wan.RTTms = 60
	a := find(c.Recommend([]Machine{me, lan}, 16384), "qwen4-35b-a3b:Q4_K_M")
	b := find(c.Recommend([]Machine{me, wan}, 16384), "qwen4-35b-a3b:Q4_K_M")
	if a.EstTPS <= b.EstTPS {
		t.Fatalf("LAN estimate %.1f should beat WAN estimate %.1f", a.EstTPS, b.EstTPS)
	}
}
