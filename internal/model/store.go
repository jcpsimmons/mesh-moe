package model

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

// LocalExperts scans dir for expert shards present on disk.
func LocalExperts(dir string, m *Manifest) []Key {
	var out []Key
	for _, k := range m.AllKeys() {
		if fi, err := os.Stat(ExpertPath(dir, k)); err == nil && fi.Size() > 0 {
			out = append(out, k)
		}
	}
	return out
}

// ReadExpert reads one shard and verifies it against the manifest.
func ReadExpert(dir string, m *Manifest, k Key) ([]byte, error) {
	b, err := os.ReadFile(ExpertPath(dir, k))
	if err != nil {
		return nil, err
	}
	if err := VerifyExpert(m, k, b); err != nil {
		return nil, err
	}
	return b, nil
}

// VerifyExpert checks shard bytes against the manifest digest.
func VerifyExpert(m *Manifest, k Key, b []byte) error {
	e, ok := m.Entry(k)
	if !ok {
		return fmt.Errorf("%s not in manifest", k)
	}
	s := sha256.Sum256(b)
	if hex.EncodeToString(s[:]) != e.SHA256 {
		return fmt.Errorf("%s digest mismatch", k)
	}
	return nil
}

// ParseExpertSelector parses "all", "none", "0-15" (expert ids, every layer),
// or "L0-3:0-15" (layers:experts). Comma-separated parts are unioned.
func ParseExpertSelector(s string) (ExpertFilter, error) {
	s = strings.TrimSpace(s)
	switch s {
	case "", "none":
		return func(Key) bool { return false }, nil
	case "all":
		return func(Key) bool { return true }, nil
	}
	type rng struct{ lo, hi uint32 }
	parse := func(t string) (rng, error) {
		a, b, found := strings.Cut(t, "-")
		lo, err := strconv.ParseUint(a, 10, 32)
		if err != nil {
			return rng{}, fmt.Errorf("bad range %q", t)
		}
		hi := lo
		if found {
			if hi, err = strconv.ParseUint(b, 10, 32); err != nil {
				return rng{}, fmt.Errorf("bad range %q", t)
			}
		}
		return rng{uint32(lo), uint32(hi)}, nil
	}
	type part struct {
		layers  *rng
		experts rng
	}
	var parts []part
	for _, p := range strings.Split(s, ",") {
		p = strings.TrimSpace(p)
		var pt part
		if lp, ep, ok := strings.Cut(p, ":"); ok {
			lr, err := parse(strings.TrimPrefix(lp, "L"))
			if err != nil {
				return nil, err
			}
			pt.layers = &lr
			p = ep
		}
		er, err := parse(p)
		if err != nil {
			return nil, err
		}
		pt.experts = er
		parts = append(parts, pt)
	}
	return func(k Key) bool {
		for _, p := range parts {
			if p.layers != nil && (k.Layer < p.layers.lo || k.Layer > p.layers.hi) {
				continue
			}
			if k.Expert >= p.experts.lo && k.Expert <= p.experts.hi {
				return true
			}
		}
		return false
	}, nil
}

// DescribeRanges compresses a key set into "L0-7:E0-15" style ranges.
func DescribeRanges(keys []Key) string {
	if len(keys) == 0 {
		return "-"
	}
	byLayer := map[uint32][]uint32{}
	for _, k := range keys {
		byLayer[k.Layer] = append(byLayer[k.Layer], k.Expert)
	}
	// group layers with identical expert sets
	sig := func(es []uint32) string {
		sort.Slice(es, func(i, j int) bool { return es[i] < es[j] })
		var b strings.Builder
		for i := 0; i < len(es); {
			j := i
			for j+1 < len(es) && es[j+1] == es[j]+1 {
				j++
			}
			if b.Len() > 0 {
				b.WriteByte(',')
			}
			if i == j {
				fmt.Fprintf(&b, "%d", es[i])
			} else {
				fmt.Fprintf(&b, "%d-%d", es[i], es[j])
			}
			i = j + 1
		}
		return b.String()
	}
	layers := make([]uint32, 0, len(byLayer))
	for l := range byLayer {
		layers = append(layers, l)
	}
	sort.Slice(layers, func(i, j int) bool { return layers[i] < layers[j] })
	var out []string
	for i := 0; i < len(layers); {
		s := sig(byLayer[layers[i]])
		j := i
		for j+1 < len(layers) && layers[j+1] == layers[j]+1 && sig(byLayer[layers[j+1]]) == s {
			j++
		}
		if i == j {
			out = append(out, fmt.Sprintf("L%d:E%s", layers[i], s))
		} else {
			out = append(out, fmt.Sprintf("L%d-%d:E%s", layers[i], layers[j], s))
		}
		i = j + 1
	}
	return strings.Join(out, " ")
}
