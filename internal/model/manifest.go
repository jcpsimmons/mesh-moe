// Package model defines the on-disk model layout: a manifest with per-expert
// digests and a Merkle root, the dense backbone, and per-expert shard files.
package model

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
)

// Key identifies one expert.
type Key struct {
	Layer  uint32 `json:"layer"`
	Expert uint32 `json:"expert"`
}

func (k Key) String() string { return fmt.Sprintf("L%d/E%d", k.Layer, k.Expert) }

// ExpertEntry is the manifest record for one expert shard.
type ExpertEntry struct {
	Layer  uint32 `json:"layer"`
	Expert uint32 `json:"expert"`
	Bytes  uint64 `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// Manifest describes a split MoE model.
type Manifest struct {
	ModelID     string        `json:"model_id"`
	Arch        string        `json:"arch"`
	QuantFormat string        `json:"quant_format"`
	NumLayers   int           `json:"num_layers"`
	NumExperts  int           `json:"num_experts_per_layer"`
	TopK        int           `json:"top_k"`
	Hidden      int           `json:"hidden_dim"`
	FFN         int           `json:"ffn_dim"`
	Heads       int           `json:"num_heads"`
	Vocab       int           `json:"vocab_size"`
	Seed        uint64        `json:"seed"`
	Backbone    ExpertEntry   `json:"backbone"` // Layer/Expert unused
	Experts     []ExpertEntry `json:"experts"`
	MerkleRoot  string        `json:"merkle_root"`

	indexOnce sync.Once
	index     map[Key]int
}

// ExpertBytes is the size of one expert shard (W1, W3, W2 in fp16).
func (m *Manifest) ExpertBytes() int { return 3 * m.Hidden * m.FFN * 2 }

// Entry returns the manifest record for k.
func (m *Manifest) Entry(k Key) (ExpertEntry, bool) {
	m.indexOnce.Do(func() {
		m.index = make(map[Key]int, len(m.Experts))
		for i, e := range m.Experts {
			m.index[Key{e.Layer, e.Expert}] = i
		}
	})
	i, ok := m.index[k]
	if !ok {
		return ExpertEntry{}, false
	}
	return m.Experts[i], true
}

// ComputeMerkleRoot hashes expert digests (sorted by layer, expert) pairwise.
func ComputeMerkleRoot(entries []ExpertEntry) (string, error) {
	sorted := append([]ExpertEntry(nil), entries...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Layer != sorted[j].Layer {
			return sorted[i].Layer < sorted[j].Layer
		}
		return sorted[i].Expert < sorted[j].Expert
	})
	level := make([][]byte, 0, len(sorted))
	for _, e := range sorted {
		d, err := hex.DecodeString(e.SHA256)
		if err != nil {
			return "", err
		}
		h := sha256.Sum256(append([]byte{0x00}, d...)) // leaf domain tag
		level = append(level, h[:])
	}
	if len(level) == 0 {
		return "", nil
	}
	for len(level) > 1 {
		next := make([][]byte, 0, (len(level)+1)/2)
		for i := 0; i < len(level); i += 2 {
			if i+1 == len(level) {
				next = append(next, level[i])
				continue
			}
			buf := append([]byte{0x01}, level[i]...)
			buf = append(buf, level[i+1]...)
			h := sha256.Sum256(buf)
			next = append(next, h[:])
		}
		level = next
	}
	return hex.EncodeToString(level[0]), nil
}

// Verify checks that the manifest's Merkle root matches its expert digests.
func (m *Manifest) Verify() error {
	root, err := ComputeMerkleRoot(m.Experts)
	if err != nil {
		return err
	}
	if root != m.MerkleRoot {
		return fmt.Errorf("manifest merkle root mismatch: have %s, computed %s", m.MerkleRoot, root)
	}
	return nil
}

// Paths for a model directory.
func ManifestPath(dir string) string { return filepath.Join(dir, "manifest.json") }
func BackbonePath(dir string) string { return filepath.Join(dir, "backbone.bin") }
func ExpertPath(dir string, k Key) string {
	return filepath.Join(dir, "experts", fmt.Sprintf("L%03d", k.Layer), fmt.Sprintf("E%03d.bin", k.Expert))
}

// LoadManifest reads and verifies a manifest.
func LoadManifest(dir string) (*Manifest, error) {
	b, err := os.ReadFile(ManifestPath(dir))
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, fmt.Errorf("parse manifest: %w", err)
	}
	if err := m.Verify(); err != nil {
		return nil, err
	}
	return &m, nil
}

// Save writes the manifest.
func (m *Manifest) Save(dir string) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(ManifestPath(dir), b, 0o644)
}

// AllKeys lists every expert in the model.
func (m *Manifest) AllKeys() []Key {
	out := make([]Key, 0, m.NumLayers*m.NumExperts)
	for l := 0; l < m.NumLayers; l++ {
		for e := 0; e < m.NumExperts; e++ {
			out = append(out, Key{uint32(l), uint32(e)})
		}
	}
	return out
}
