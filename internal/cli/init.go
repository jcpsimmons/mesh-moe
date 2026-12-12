package cli

import (
	"fmt"
	"os"

	"github.com/spf13/cobra"

	"github.com/jcpsimmons/meshmog/internal/identity"
	"github.com/jcpsimmons/meshmog/internal/model"
)

func newInit(g *globals) *cobra.Command {
	var (
		modelID, dataDir, experts string
		vramMB                    int
		seed                      uint64
		force                     bool
	)
	cmd := &cobra.Command{
		Use:     "redpill",
		Aliases: []string{"init"},
		Short:   "Redpill this node: write the local dense backbone, Merkle manifest, and ed25519 identity",
		Long: `redpill (alias: init) bootstraps a node off normie single-box inference: it
writes the dense backbone (embeddings, attention, routers, shared experts), a
manifest whose per-expert SHA-256 digests are pinned by a Merkle root so glowie
peers cannot poison your weights, and an ed25519 node identity.

Built-in larping presets (synthetic-tiny, synthetic-small, synthetic-base) are
derived deterministically from --seed, so every node with the same model and
seed agrees on the Merkle root. --experts picks which shards to keep on disk:
"none" for a pure client, "all", "0-15", or "L0-3:0-15".`,
		RunE: func(cmd *cobra.Command, _ []string) error {
			c := g.cfg
			if cmd.Flags().Changed("model") {
				c.Model.ID = modelID
			}
			if cmd.Flags().Changed("data-dir") {
				c.DataDir = dataDir
			}
			if cmd.Flags().Changed("vram-budget") {
				c.Runtime.VRAMCacheMB = vramMB
			}
			if cmd.Flags().Changed("seed") {
				c.Model.Seed = seed
			}
			p, err := model.PresetFor(c.Model.ID)
			if err != nil {
				return err
			}
			keep, err := model.ParseExpertSelector(experts)
			if err != nil {
				return err
			}
			dir := c.ModelDir()
			if _, err := os.Stat(model.ManifestPath(dir)); err == nil && !force {
				return fmt.Errorf("%s already initialised (use --force to regenerate)", dir)
			}
			if force {
				_ = os.RemoveAll(dir + "/experts")
			}
			m, err := model.GenerateSynthetic(dir, p, c.Model.Seed, keep)
			if err != nil {
				return err
			}
			c.Model.NumLayers, c.Model.NumExpertsPerLayer, c.Model.TopK = m.NumLayers, m.NumExperts, m.TopK
			if c.Model.Dir == "" {
				c.Model.Dir = dir
			}
			id, created, err := identity.LoadOrCreate(expand(c.DataDir))
			if err != nil {
				return err
			}
			if err := saveConfig(g.configPath, c); err != nil {
				return err
			}
			local := len(model.LocalExperts(dir, m))
			if g.jsonOut {
				return g.printJSON(map[string]any{
					"model_id": m.ModelID, "dir": dir, "merkle_root": m.MerkleRoot, "peer_id": id.ID,
					"identity_created": created, "experts_total": len(m.Experts), "experts_local": local,
					"expert_bytes": m.ExpertBytes(), "backbone_bytes": m.Backbone.Bytes, "config": g.configPath,
				})
			}
			fmt.Fprintf(g.out, "model      %s (%d layers x %d experts, top-%d, hidden %d)\n", m.ModelID, m.NumLayers, m.NumExperts, m.TopK, m.Hidden)
			fmt.Fprintf(g.out, "dir        %s\n", dir)
			fmt.Fprintf(g.out, "backbone   %s\n", human(m.Backbone.Bytes))
			fmt.Fprintf(g.out, "experts    %d local of %d (%s each)\n", local, len(m.Experts), human(uint64(m.ExpertBytes())))
			fmt.Fprintf(g.out, "merkle     %s\n", m.MerkleRoot)
			fmt.Fprintf(g.out, "peer id    %s\n", id.ID)
			fmt.Fprintf(g.out, "config     %s\n", g.configPath)
			return nil
		},
	}
	f := cmd.Flags()
	f.StringVar(&modelID, "model", "synthetic-small", "model preset")
	f.StringVar(&dataDir, "data-dir", defaultDataDir(), "data directory")
	f.IntVar(&vramMB, "vram-budget", 6144, "hot (VRAM) expert cache budget in MiB")
	f.Uint64Var(&seed, "seed", 1, "synthetic weight seed (must match across the swarm)")
	f.StringVar(&experts, "experts", "none", `expert shards to keep locally: none | all | 0-15 | L0-3:0-15`)
	f.BoolVar(&force, "force", false, "regenerate an existing model directory")
	return cmd
}
