package config

import (
	"encoding/json"
	"os"
	"path/filepath"
)

// Config holds user preferences stored locally in settings.json.
type Config struct {
	Layout        string  `json:"layout"`         // "isiri10", "isiri11", or "legacy10"
	EnableSlips   bool    `json:"enable_slips"`   // allow 1-key typing slip correction
	EnableSplit   bool    `json:"enable_split"`   // allow missing-space word splitting
	EnableLearn   bool    `json:"enable_learn"`   // learn user words, bigrams & trigrams locally
	ShowOverlay   bool    `json:"show_overlay"`   // show floating RTL candidate bar
	AutoZWNJ      bool    `json:"auto_zwnj"`      // prefer words with proper ZWNJ
	StartEnabled  bool    `json:"start_enabled"`  // start keyboard active on launch
	DoubleTapMs   int     `json:"double_tap_ms"`  // Right Alt double-tap window
	BeamWidth     int     `json:"beam_width"`     // sentence beam search width
	MaxCandidates int     `json:"max_candidates"` // max candidates per word
	LMWeight      float64 `json:"lm_weight"`      // exponent lambda on P(text)
	FwdWeight     float64 `json:"fwd_weight"`     // weight of forward MKN trigram
	BwdWeight     float64 `json:"bwd_weight"`     // weight of backward bigram P(w_t|w_{t+1})
	SkipWeight    float64 `json:"skip_weight"`    // weight of skip-bigram P(w_t|w_{t-2})
	StyleWeight   float64 `json:"style_weight"`   // weight of colloquial/formal consistency
	EOSWeight     float64 `json:"eos_weight"`     // weight of end-of-sentence prob
	LLM           LLMConf `json:"llm"`
}

// LLMConf configures an optional local neural language model scorer.
type LLMConf struct {
	Enabled    bool    `json:"enabled"`
	Provider   string  `json:"provider"`     // "llamacpp" (exact logprob), "ollama", or "openai"
	BaseURL    string  `json:"base_url"`     // e.g. "http://127.0.0.1:8080"
	Model      string  `json:"model"`        // model name for ollama/openai
	TimeoutMs  int     `json:"timeout_ms"`   // request timeout in ms
	Shortlist  int     `json:"shortlist"`    // top N beam hypotheses scored by neural LM
	Weight     float64 `json:"weight"`       // weight of neural LM logP vs statistical NMLM
	AutoStart  bool    `json:"auto_start"`   // auto-start bundled llama-server if present
	ServerPath string  `json:"server_path"`  // optional explicit path to llama-server.exe
	ModelPath  string  `json:"model_path"`   // optional explicit path to .gguf model file
	Threads    int     `json:"threads"`      // CPU threads for auto-started llama-server (0 = auto)
}

// Default returns high-accuracy NMLM v2 defaults.
func Default() Config {
	return Config{
		Layout:        "isiri10",
		EnableSlips:   true,
		EnableSplit:   true,
		EnableLearn:   true,
		ShowOverlay:   true,
		AutoZWNJ:      true,
		StartEnabled:  false,
		DoubleTapMs:   360,
		BeamWidth:     48,
		MaxCandidates: 28,
		LMWeight:      0.94,
		FwdWeight:     0.68,
		BwdWeight:     0.24,
		SkipWeight:    0.08,
		StyleWeight:   0.00,
		EOSWeight:     0.75,
		LLM: LLMConf{
			Enabled:   false,
			Provider:  "llamacpp",
			BaseURL:   "http://127.0.0.1:8080",
			Model:     "Qwen3-0.6B-Q8_0.gguf",
			TimeoutMs: 600,
			Shortlist: 10,
			Weight:    0.88,
			AutoStart: true,
			Threads:   0,
		},
	}
}

// Dir returns the application data directory for Naimer FA.
func Dir() string {
	if custom := os.Getenv("NAIMER_FA_DIR"); custom != "" {
		return custom
	}
	if cfgDir, err := os.UserConfigDir(); err == nil && cfgDir != "" {
		return filepath.Join(cfgDir, "NaimerFA")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".naimer-fa")
}

// ModelsDir returns the directory where optional GGUF models are stored.
func ModelsDir() string {
	return filepath.Join(Dir(), "models")
}

// SettingsPath returns the path to settings.json.
func SettingsPath() string {
	return filepath.Join(Dir(), "settings.json")
}

// Load reads settings.json, returning defaults if missing or invalid.
func Load() Config {
	cfg := Default()
	b, err := os.ReadFile(SettingsPath())
	if err != nil {
		return cfg
	}
	_ = json.Unmarshal(b, &cfg)
	if cfg.Layout != "isiri10" && cfg.Layout != "isiri11" && cfg.Layout != "legacy10" {
		cfg.Layout = "isiri10"
	}
	if cfg.DoubleTapMs < 120 || cfg.DoubleTapMs > 1000 {
		cfg.DoubleTapMs = 360
	}
	if cfg.BeamWidth < 4 || cfg.BeamWidth > 128 {
		cfg.BeamWidth = 48
	}
	if cfg.MaxCandidates < 4 || cfg.MaxCandidates > 64 {
		cfg.MaxCandidates = 28
	}
	if cfg.LMWeight < 0.2 || cfg.LMWeight > 2.0 {
		cfg.LMWeight = 0.94
	}
	if cfg.FwdWeight <= 0 {
		cfg.FwdWeight = 0.68
	}
	if cfg.BwdWeight < 0 {
		cfg.BwdWeight = 0.24
	}
	if cfg.SkipWeight < 0 {
		cfg.SkipWeight = 0.08
	}
	if cfg.StyleWeight < 0 {
		cfg.StyleWeight = 0.00
	}
	if cfg.EOSWeight < 0 {
		cfg.EOSWeight = 0.75
	}
	if cfg.LLM.TimeoutMs < 100 || cfg.LLM.TimeoutMs > 10000 {
		cfg.LLM.TimeoutMs = 600
	}
	if cfg.LLM.Shortlist < 2 || cfg.LLM.Shortlist > 24 {
		cfg.LLM.Shortlist = 10
	}
	if cfg.LLM.Weight <= 0 || cfg.LLM.Weight > 1.0 {
		cfg.LLM.Weight = 0.88
	}
	if cfg.LLM.Provider == "" {
		cfg.LLM.Provider = "llamacpp"
	}
	return cfg
}

// Save writes settings.json to disk.
func Save(cfg Config) error {
	if err := os.MkdirAll(Dir(), 0o700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(SettingsPath(), b, 0o600)
}
