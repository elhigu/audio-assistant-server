package config

// Speculative-close config knobs:
//   - endpointing.speculative_close_seconds (float, default 1.0, 0 = off):
//     soft-close the utterance early once the silence run reaches the knob;
//     must satisfy 0 < v < silence_threshold_seconds when positive.
//   - llm.speculative_stop_prefix (bool, default true): in cumulative mode,
//     also stop in-flight prefix runs when the speaker resumes.

import (
	"strings"
	"testing"
)

func TestDefaults_SpeculativeKnobs(t *testing.T) {
	cfg := Defaults()
	if cfg.Endpointing.SpeculativeCloseSeconds != 1.0 {
		t.Errorf("Endpointing.SpeculativeCloseSeconds = %v, want 1.0", cfg.Endpointing.SpeculativeCloseSeconds)
	}
	if !cfg.LLM.SpeculativeStopPrefix {
		t.Error("LLM.SpeculativeStopPrefix = false, want true")
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Defaults().Validate() = %v, want nil", err)
	}
}

func TestValidate_SpeculativeCloseSeconds(t *testing.T) {
	invalid := []struct {
		name   string
		mutate func(*Config)
		want   string
	}{
		{"negative", func(c *Config) { c.Endpointing.SpeculativeCloseSeconds = -0.5 }, "endpointing.speculative_close_seconds"},
		{"equal to silence threshold", func(c *Config) { c.Endpointing.SpeculativeCloseSeconds = 2.0 }, "endpointing.speculative_close_seconds"},
		{"above silence threshold", func(c *Config) { c.Endpointing.SpeculativeCloseSeconds = 2.5 }, "endpointing.speculative_close_seconds"},
	}
	for _, tt := range invalid {
		t.Run("invalid/"+tt.name, func(t *testing.T) {
			cfg := Defaults()
			tt.mutate(cfg)
			err := cfg.Validate()
			if err == nil {
				t.Fatalf("Validate() = nil, want error mentioning %q", tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Validate() error = %q, want it to mention %q", err.Error(), tt.want)
			}
		})
	}

	valid := []struct {
		name   string
		mutate func(*Config)
	}{
		{"zero (off)", func(c *Config) { c.Endpointing.SpeculativeCloseSeconds = 0 }},
		{"below silence threshold", func(c *Config) { c.Endpointing.SpeculativeCloseSeconds = 1.5 }},
	}
	for _, tt := range valid {
		t.Run("valid/"+tt.name, func(t *testing.T) {
			cfg := Defaults()
			tt.mutate(cfg)
			if err := cfg.Validate(); err != nil {
				t.Fatalf("Validate() = %v, want nil", err)
			}
		})
	}
}

func TestLoad_SpeculativeKeys(t *testing.T) {
	path := writeConfig(t, `
endpointing:
  speculative_close_seconds: 0.75
llm:
  speculative_stop_prefix: false
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if cfg.Endpointing.SpeculativeCloseSeconds != 0.75 {
		t.Errorf("SpeculativeCloseSeconds = %v, want 0.75", cfg.Endpointing.SpeculativeCloseSeconds)
	}
	if cfg.LLM.SpeculativeStopPrefix {
		t.Error("SpeculativeStopPrefix = true, want false (explicit false)")
	}

	// Absent keys keep the built-in defaults.
	path2 := writeConfig(t, `
endpointing:
  silence_threshold_seconds: 2.5
`)
	cfg2, err := Load(path2)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path2, err)
	}
	if cfg2.Endpointing.SpeculativeCloseSeconds != 1.0 {
		t.Errorf("absent speculative_close_seconds = %v, want default 1.0", cfg2.Endpointing.SpeculativeCloseSeconds)
	}
	if !cfg2.LLM.SpeculativeStopPrefix {
		t.Error("absent speculative_stop_prefix = false, want default true")
	}
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
