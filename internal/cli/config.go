package cli

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/viper"
	"go.yaml.in/yaml/v3"
)

// Config mirrors ~/.mesh-moe/config.yaml.
type Config struct {
	DataDir string        `mapstructure:"data_dir" yaml:"data_dir"`
	Node    NodeConfig    `mapstructure:"node" yaml:"node"`
	Model   ModelConfig   `mapstructure:"model" yaml:"model"`
	Runtime RuntimeConfig `mapstructure:"runtime" yaml:"runtime"`
	GPU     GPUSection    `mapstructure:"gpu" yaml:"gpu"`
}

// GPUSection configures the real-model backend (llama.cpp on local + peer GPUs).
type GPUSection struct {
	Backend      string   `mapstructure:"backend" yaml:"backend"`             // synthetic | llama
	ModelFile    string   `mapstructure:"model_file" yaml:"model_file"`       // GGUF; each node needs its own copy
	LlamaBin     string   `mapstructure:"llama_bin" yaml:"llama_bin"`         // dir with ggml-rpc-server + llama-server
	Role         string   `mapstructure:"role" yaml:"role"`                   // client | host | both
	Placement    string   `mapstructure:"placement" yaml:"placement"`         // experts | layers
	RemoteLayers int      `mapstructure:"remote_layers" yaml:"remote_layers"` // layers per peer GPU (0 = equal share)
	CtxSize      int      `mapstructure:"ctx_size" yaml:"ctx_size"`
	AllowPeers   []string `mapstructure:"allow_peers" yaml:"allow_peers"` // peer ids allowed to use this GPU
	LlamaArgs    []string `mapstructure:"llama_args" yaml:"llama_args"`   // extra llama-server arguments
}

type NodeConfig struct {
	ListenAddr     string   `mapstructure:"listen_addr" yaml:"listen_addr"`
	AdvertiseAddr  string   `mapstructure:"advertise_addr" yaml:"advertise_addr"`
	ControlAddr    string   `mapstructure:"control_addr" yaml:"control_addr"`
	BootstrapPeers []string `mapstructure:"bootstrap_peers" yaml:"bootstrap_peers"`
	MaxUploadMbps  float64  `mapstructure:"max_upload_mbps" yaml:"max_upload_mbps"`
	ServeExperts   bool     `mapstructure:"serve_experts" yaml:"serve_experts"`
	Insecure       bool     `mapstructure:"insecure" yaml:"insecure"`
}

type ModelConfig struct {
	ID                 string `mapstructure:"id" yaml:"id"`
	Dir                string `mapstructure:"dir" yaml:"dir"`
	Seed               uint64 `mapstructure:"seed" yaml:"seed"`
	NumLayers          int    `mapstructure:"num_layers" yaml:"num_layers"`
	NumExpertsPerLayer int    `mapstructure:"num_experts_per_layer" yaml:"num_experts_per_layer"`
	TopK               int    `mapstructure:"top_k" yaml:"top_k"`
}

type ObfuscationConfig struct {
	Enabled                bool   `mapstructure:"enabled" yaml:"enabled"`
	OrthogonalSeedRotation string `mapstructure:"orthogonal_seed_rotation" yaml:"orthogonal_seed_rotation"`
}

type RuntimeConfig struct {
	Mode                    string            `mapstructure:"mode" yaml:"mode"`
	VRAMCacheMB             int               `mapstructure:"vram_cache_mb" yaml:"vram_cache_mb"`
	RAMCacheMB              int               `mapstructure:"ram_cache_mb" yaml:"ram_cache_mb"`
	PrefetchLookaheadLayers int               `mapstructure:"prefetch_lookahead_layers" yaml:"prefetch_lookahead_layers"`
	PrefetchWorkers         int               `mapstructure:"prefetch_workers" yaml:"prefetch_workers"`
	ActivationCompression   string            `mapstructure:"activation_compression" yaml:"activation_compression"`
	AuditRate               float64           `mapstructure:"audit_rate" yaml:"audit_rate"`
	Hedge                   bool              `mapstructure:"hedge" yaml:"hedge"`
	HybridMaxRTTms          float64           `mapstructure:"hybrid_max_rtt_ms" yaml:"hybrid_max_rtt_ms"`
	ClientObfuscation       ObfuscationConfig `mapstructure:"client_obfuscation" yaml:"client_obfuscation"`
}

func defaultDataDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ".mesh-moe"
	}
	return filepath.Join(home, ".mesh-moe")
}

func defaults() Config {
	dd := defaultDataDir()
	return Config{
		DataDir: dd,
		Node: NodeConfig{
			ListenAddr: "0.0.0.0:9443", ControlAddr: "127.0.0.1:9444", MaxUploadMbps: 250,
		},
		Model: ModelConfig{ID: "synthetic-small", Seed: 1},
		Runtime: RuntimeConfig{
			Mode: "weight_stream", VRAMCacheMB: 6144, RAMCacheMB: 16384,
			PrefetchLookaheadLayers: 2, PrefetchWorkers: 4,
			ActivationCompression: "byte_split_zstd", AuditRate: 0.02, Hedge: true, HybridMaxRTTms: 10,
			ClientObfuscation: ObfuscationConfig{OrthogonalSeedRotation: "per_session"},
		},
		GPU: GPUSection{
			Backend: "synthetic", LlamaBin: filepath.Join(dd, "llama.cpp", "build", "bin"),
			Role: "client", Placement: "experts", CtxSize: 16384,
		},
	}
}

// ModelDir resolves where the model lives.
func (c *Config) ModelDir() string {
	if c.Model.Dir != "" {
		return expand(c.Model.Dir)
	}
	return filepath.Join(expand(c.DataDir), "models", c.Model.ID)
}

func expand(p string) string {
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			return filepath.Join(home, p[2:])
		}
	}
	return p
}

// loadConfig reads the config file (if present) over the defaults.
func loadConfig(path string) (*Config, error) {
	cfg := defaults()
	v := viper.New()
	v.SetConfigFile(expand(path))
	v.SetEnvPrefix("MESH_MOE")
	v.SetEnvKeyReplacer(strings.NewReplacer(".", "_"))
	v.AutomaticEnv()
	if err := v.ReadInConfig(); err != nil {
		if !os.IsNotExist(err) && !strings.Contains(err.Error(), "no such file") {
			return nil, fmt.Errorf("read config %s: %w", path, err)
		}
	}
	if err := v.Unmarshal(&cfg); err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	return &cfg, nil
}

func saveConfig(path string, c *Config) error {
	path = expand(path)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := yaml.Marshal(c)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}
