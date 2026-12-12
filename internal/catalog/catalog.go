// Package catalog is the curated list of open-weight models meshmog knows how
// to fetch, plus the recommender that ranks them against a clan's pooled
// hardware.
package catalog

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
)

//go:embed catalog.json
var raw []byte

type Quant struct {
	Name   string `json:"name"`
	File   string `json:"file"`
	Bytes  uint64 `json:"bytes"`
	SHA256 string `json:"sha256"`
}

type Model struct {
	ID        string   `json:"id"`
	Name      string   `json:"name"`
	Publisher string   `json:"publisher"`
	Repo      string   `json:"repo"`
	License   string   `json:"license"`
	ParamsB   float64  `json:"params_b"`
	ActiveB   float64  `json:"active_b"` // parameters touched per token; 0 = unknown
	MoE       bool     `json:"moe"`
	Layers    int      `json:"layers"`
	Context   int      `json:"context"`
	Arch      string   `json:"arch"`
	Tags      []string `json:"tags"`
	Blurb     string   `json:"blurb"`
	Quants    []Quant  `json:"quants"`
}

type Catalog struct {
	Generated string  `json:"generated"`
	Source    string  `json:"source"`
	Models    []Model `json:"models"`
}

var builtin = func() *Catalog {
	var c Catalog
	if err := json.Unmarshal(raw, &c); err != nil {
		panic("catalog.json: " + err.Error())
	}
	return &c
}()

// Builtin returns the embedded catalog.
func Builtin() *Catalog { return builtin }

// Find resolves "<model id>:<quant>".
func (c *Catalog) Find(catalogID string) (*Model, *Quant, bool) {
	id, qn, ok := strings.Cut(catalogID, ":")
	if !ok {
		return nil, nil, false
	}
	for i := range c.Models {
		if c.Models[i].ID != id {
			continue
		}
		for j := range c.Models[i].Quants {
			if c.Models[i].Quants[j].Name == qn {
				return &c.Models[i], &c.Models[i].Quants[j], true
			}
		}
	}
	return nil, nil, false
}

// FindFile resolves a GGUF file name to its catalog entry.
func (c *Catalog) FindFile(file string) (*Model, *Quant, bool) {
	for i := range c.Models {
		for j := range c.Models[i].Quants {
			if c.Models[i].Quants[j].File == file {
				return &c.Models[i], &c.Models[i].Quants[j], true
			}
		}
	}
	return nil, nil, false
}

// Machine is one clan member as the recommender sees it.
type Machine struct {
	PeerID  string
	Handle  string
	Self    bool
	Budget  uint64  // memory offered for weights
	RTTms   float64 // 0 for self
	MsPerB  float64 // decode cost: milliseconds per billion active parameters
	Files   map[string]bool
	Enabled bool // online and lending
}

// Share is one machine's part of a fit.
type Share struct {
	PeerID string `json:"peer_id"`
	Handle string `json:"handle"`
	Bytes  uint64 `json:"bytes"`
}

// Fit is one model/quant ranked against the clan.
type Fit struct {
	CatalogID string   `json:"catalog_id"`
	Model     *Model   `json:"model"`
	Quant     *Quant   `json:"quant"`
	Need      uint64   `json:"need"`    // weights + context estimate
	Mode      string   `json:"mode"`    // solo | clan | nofit
	Shares    []Share  `json:"shares"`  // who holds what (self first)
	Short     uint64   `json:"short"`   // bytes missing when Mode is nofit
	EstTPS    float64  `json:"est_tps"` // rough decode estimate, tokens/s
	Tier      string   `json:"tier"`    // S | A | B | C | D | -
	Have      []string `json:"have"`    // peer ids that already hold the file
	Missing   []string `json:"missing"` // sharing peers that would need to download it
	Why       string   `json:"why"`
	Score     float64  `json:"-"`
}

const gib = 1 << 30

// usable mirrors gpu.Usable without importing it (catalog stays dependency-free).
func usable(budget uint64) uint64 {
	const slack = 512 << 20
	u := budget / 100 * 94
	if u <= slack {
		return 0
	}
	return u - slack
}

// ContextBytes estimates KV cache memory for a context length. It is a
// deliberately conservative flat model: about 1 GiB per 16k tokens.
func ContextBytes(ctx int) uint64 {
	if ctx <= 0 {
		ctx = 16384
	}
	return uint64(ctx) * gib / 16384
}

// Recommend ranks every catalog quant for the given machines (self first).
// The allocation mirrors the runtime planner: fill this machine, then add
// peers fastest link first until the model fits.
func (c *Catalog) Recommend(machines []Machine, ctx int) []Fit {
	var self *Machine
	var peers []Machine
	for i := range machines {
		if machines[i].Self {
			self = &machines[i]
		} else if machines[i].Enabled && machines[i].Budget > 0 {
			peers = append(peers, machines[i])
		}
	}
	if self == nil {
		return nil
	}
	sort.SliceStable(peers, func(i, j int) bool { return peers[i].RTTms < peers[j].RTTms })
	ctxB := ContextBytes(ctx)
	var fits []Fit
	for i := range c.Models {
		m := &c.Models[i]
		for j := range m.Quants {
			q := &m.Quants[j]
			f := Fit{CatalogID: m.ID + ":" + q.Name, Model: m, Quant: q, Need: q.Bytes + ctxB,
				Shares: []Share{}, Have: []string{}, Missing: []string{}}
			active := m.ActiveB
			if active == 0 {
				active = m.ParamsB // dense: every token touches every weight
				if m.MoE {
					active = m.ParamsB / 4 // sparsity unpublished: guess conservatively
				}
			}
			remain := f.Need
			take := func(mc *Machine) uint64 {
				n := min(remain, usable(mc.Budget))
				if n > 0 {
					f.Shares = append(f.Shares, Share{PeerID: mc.PeerID, Handle: mc.Handle, Bytes: n})
					remain -= n
				}
				return n
			}
			var ms float64 // per-token decode time
			if n := take(self); n > 0 {
				ms += active * self.MsPerB * float64(n) / float64(f.Need)
			}
			for k := range peers {
				if remain == 0 {
					break
				}
				if n := take(&peers[k]); n > 0 {
					ms += active*peers[k].MsPerB*float64(n)/float64(f.Need) + peers[k].RTTms
				}
			}
			switch {
			case remain > 0:
				f.Mode, f.Tier, f.Short = "nofit", "-", remain
				f.Shares = []Share{}
				f.Why = "needs " + gb(remain) + " more pooled memory"
			case len(f.Shares) == 1 && f.Shares[0].PeerID == self.PeerID:
				f.Mode = "solo"
				f.Why = "fits on this machine alone"
			default:
				f.Mode = "clan"
				names := make([]string, 0, len(f.Shares))
				for _, s := range f.Shares {
					names = append(names, s.Handle)
				}
				f.Why = "split across " + strings.Join(names, " + ")
			}
			if f.Mode != "nofit" && ms > 0 {
				f.EstTPS = math.Round(1000/ms*10) / 10
				f.Tier = tier(f.EstTPS)
			}
			for _, mc := range machines {
				if !mc.Self && !mc.Enabled {
					continue
				}
				if mc.Files[q.File] {
					f.Have = append(f.Have, mc.PeerID)
				} else {
					for _, s := range f.Shares {
						if s.PeerID == mc.PeerID {
							f.Missing = append(f.Missing, mc.PeerID)
						}
					}
				}
			}
			f.Score = score(&f)
			fits = append(fits, f)
		}
	}
	sort.SliceStable(fits, func(i, j int) bool { return fits[i].Score > fits[j].Score })
	return fits
}

func tier(tps float64) string {
	switch {
	case tps >= 30:
		return "S"
	case tps >= 15:
		return "A"
	case tps >= 7:
		return "B"
	case tps >= 2:
		return "C"
	}
	return "D"
}

var quantBits = regexp.MustCompile(`(?i)(?:^|[-_])(?:i?q|tq|fp)(\d)`)

// quality is a rough capability score: bigger models and gentler quants win.
func quality(m *Model, q *Quant) float64 {
	bits := 4.0
	if mm := quantBits.FindStringSubmatch(q.Name); mm != nil {
		bits = float64(mm[1][0] - '0')
	}
	if strings.Contains(strings.ToUpper(q.Name), "FP4") {
		bits = 4.5
	}
	pen := 1.0
	switch {
	case bits <= 1:
		pen = 0.45
	case bits <= 2:
		pen = 0.65
	case bits <= 3:
		pen = 0.85
	case bits >= 8:
		pen = 1.06
	case bits >= 6:
		pen = 1.04
	case bits >= 5:
		pen = 1.02
	}
	return math.Log2(1+m.ParamsB) * pen
}

// score orders the tier list: runnable beats not runnable, then capability
// weighted by whether it is fast enough to be pleasant.
func score(f *Fit) float64 {
	if f.Mode == "nofit" {
		return -float64(f.Short) / gib
	}
	speed := math.Min(f.EstTPS, 40) / 40 // saturates: 40 tok/s is plenty
	s := quality(f.Model, f.Quant) * (0.35 + 0.65*math.Sqrt(speed))
	if f.EstTPS < 2 {
		s *= 0.3
	}
	if len(f.Missing) == 0 {
		s += 0.25 // already on disk everywhere it is needed
	}
	return 100 + s
}

func gb(b uint64) string {
	if v := float64(b) / 1e9; v >= 10 {
		return fmt.Sprintf("%.0f GB", v)
	} else {
		return fmt.Sprintf("%.1f GB", v)
	}
}

// MsPerB estimates decode cost (milliseconds per billion active parameters
// per token) from an accelerator name. Calibrated on the two machines the
// project was measured on (M4 Max: 72 tok/s on a 3B-active Q4 model) and
// scaled by published memory bandwidth for the rest. It only feeds the
// tier-list estimate; real numbers come from running the model.
func MsPerB(accelName, api string) float64 {
	n := strings.ToLower(accelName)
	has := func(s ...string) bool {
		for _, x := range s {
			if strings.Contains(n, x) {
				return true
			}
		}
		return false
	}
	switch {
	case api == "cpu" || api == "":
		return 45
	case has("5090"):
		return 2.2
	case has("4090", "5080"):
		return 2.8
	case has("3090", "4080", "5070 ti", "a6000", "6000 ada"):
		return 3.6
	case has("5070", "4070", "3080", "7900"):
		return 4.6
	case has("ultra"):
		return 3.4
	case has("max"):
		return 4.6
	case has("pro") && api == "metal":
		return 7.5
	case api == "metal":
		return 11
	}
	return 6
}
