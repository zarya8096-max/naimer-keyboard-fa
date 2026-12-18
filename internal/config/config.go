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
	EnableLearn   bool    `json:"enable_learn"`   // learn user words & bigrams locally
	ShowOverlay   bool    `json:"show_overlay"`   // show floating RTL candidate bar
	AutoZWNJ      bool    `json:"auto_zwnj"`      // prefer words with proper ZWNJ
	StartEnabled  bool    `json:"start_enabled"`  // start keyboard active on launch
	LLM           LLMConf `json:"llm"`
	DoubleTapMs   int     `json:"double_tap_ms"`  // Right Alt double-tap window
	BeamWidth     int     `json:"beam_width"`     // sentence beam search width
	MaxCandidates int     `json:"max_candidates"` // max candidates per word
}

// LLMConf configures an optional local LLM reranker (Ollama or OpenAI-compatible).
type LLMConf struct {
	Enabled   bool   `json:"enabled"`
	Provider  string `json:"provider"`   // "ollama" or "openai"
	BaseURL   string `json:"base_url"`   // e.g. "http://127.0.0.1:11434"
	Model     string `json:"model"`      // e.g. "qwen2.5:1.5b" or "qwen3:0.6b"
	TimeoutMs int    `json:"timeout_ms"` // request timeout in ms
}

// Default returns sensible defaults.
func Default() Config {
	return Config{
		Layout:        "isiri10",
		EnableSlips:   true,
		EnableLearn:   true,
		ShowOverlay:   true,
		AutoZWNJ:      true,
		StartEnabled:  false,
		DoubleTapMs:   360,
		BeamWidth:     16,
		MaxCandidates: 12,
		LLM: LLMConf{
			Enabled:   false,
			Provider:  "ollama",
			BaseURL:   "http://127.0.0.1:11434",
			Model:     "qwen2.5:1.5b",
			TimeoutMs: 450,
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
	if cfg.BeamWidth < 4 || cfg.BeamWidth > 64 {
		cfg.BeamWidth = 16
	}
	if cfg.MaxCandidates < 3 || cfg.MaxCandidates > 32 {
		cfg.MaxCandidates = 12
	}
	if cfg.LLM.TimeoutMs < 100 || cfg.LLM.TimeoutMs > 5000 {
		cfg.LLM.TimeoutMs = 450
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
