package model

import "testing"

func TestSelectorAndRanges(t *testing.T) {
	f, err := ParseExpertSelector("L0-1:0-3,8")
	if err != nil {
		t.Fatal(err)
	}
	cases := map[Key]bool{{0, 2}: true, {1, 3}: true, {2, 3}: false, {5, 8}: true, {5, 7}: false}
	for k, want := range cases {
		if f(k) != want {
			t.Errorf("%s: got %v", k, !want)
		}
	}
	keys := []Key{{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}, {2, 5}}
	if got := DescribeRanges(keys); got != "L0-1:E0-2 L2:E5" {
		t.Errorf("ranges = %q", got)
	}
}

func TestSyntheticDeterministicAndVerified(t *testing.T) {
	p := Presets["synthetic-tiny"]
	a, err := GenerateSynthetic(t.TempDir(), p, 7, func(Key) bool { return false })
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	b, err := GenerateSynthetic(dir, p, 7, func(k Key) bool { return k.Expert < 2 })
	if err != nil {
		t.Fatal(err)
	}
	if a.MerkleRoot != b.MerkleRoot || a.MerkleRoot == "" {
		t.Fatal("same seed must give same merkle root")
	}
	m, err := LoadManifest(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := len(LocalExperts(dir, m)); got != 2*p.NumLayers {
		t.Fatalf("local experts = %d", got)
	}
	if _, err := ReadExpert(dir, m, Key{0, 0}); err != nil {
		t.Fatal(err)
	}
	m.Experts[3].SHA256 = a.Experts[4].SHA256
	if m.Verify() == nil {
		t.Fatal("tampered manifest should fail merkle check")
	}
}
