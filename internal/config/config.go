// Package config loads the audio server's YAML configuration.
//
// Semantics mirror the Python oracle (src/audio_server/config.py): built-in
// defaults are deep-merged under the user's YAML (recurse only when both
// sides are maps; a non-dict value replaces the whole subtree), an explicitly
// requested path (arg or AUDIO_SERVER_CONFIG env) must exist, and the
// implicit default path falls back to Defaults() when missing.
package config

import (
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"maps"
	"os"
	"slices"
	"strings"

	"gopkg.in/yaml.v3"
)

const (
	defaultConfigPath = "config/config.yaml"
	envConfigPath     = "AUDIO_SERVER_CONFIG"
)

// Config is the full server configuration. Section shapes and default values
// mirror the Python oracle's defaults plus the Go rewrite's new sections
// (endpointing, semantic, llm) from the approved design spec.
type Config struct {
	WakePhrase  string                  `yaml:"wake_phrase"`
	Wakeword    WakewordConfig          `yaml:"wakeword"`
	UDP         UDPConfig               `yaml:"udp"`
	Microphone  MicrophoneConfig        `yaml:"microphone"`
	SpeakerID   SpeakerIDConfig         `yaml:"speaker_id"`
	STT         STTConfig               `yaml:"stt"`
	API         APIConfig               `yaml:"api"`
	State       StateConfig             `yaml:"state"`
	Endpointing EndpointingConfig       `yaml:"endpointing"`
	Semantic    SemanticConfig          `yaml:"semantic"`
	LLM         LLMConfig               `yaml:"llm"`
	TTS         TTSConfig               `yaml:"tts"`
	Telegram    TelegramConfig          `yaml:"telegram"`
	Diagnostics DiagnosticsConfig       `yaml:"diagnostics"`
	Devices     map[string]DeviceConfig `yaml:"devices"`

	Orchestrator OrchestratorConfig `yaml:"orchestrator"`
}

// OrchestratorConfig bounds the wake-word orchestrator's device table
// (the UDP path mints one device id per source ip:port, so a sender
// rotating through ephemeral ports would otherwise grow every per-device
// resource without bound). Zero values resolve to the orchestrator
// defaults: 16 devices and a 30 s idle age.
type OrchestratorConfig struct {
	// MaxDevices caps the device table (pipelines, wake-word scorers,
	// store entries). At the cap a NEW device id is admitted only by
	// evicting an IDLE device; actively streaming devices are never
	// evicted. 0 = default (16).
	MaxDevices int `yaml:"max_devices"`
	// DeviceIdleEvictSeconds is how long a device must go unseen before
	// it counts as an eviction victim. 0 = default (30 s).
	DeviceIdleEvictSeconds float64 `yaml:"device_idle_evict_seconds"`
}

// TTSConfig configures the speak-back TTS service (Supertonic; wire
// dialect via API — native /v1/tts or OpenAI-compatible /v1/audio/speech;
// emits 44.1 kHz WAV, raw-PCM engines fall back). Off by
// default: speak-back is opt-in via tts.enabled.
// TimeoutSeconds bounds one synthesis request; the tts package clamps
// values below 120 up to its default (config validates range only).
type TTSConfig struct {
	Enabled bool `yaml:"enabled"`
	// API selects the wire dialect: "" or "native" = Supertonic native
	// /v1/tts; "openai" = audio.cpp OpenAI-compatible /v1/audio/speech.
	API     string `yaml:"api"`
	BaseURL string `yaml:"base_url"`
	Model   string `yaml:"model"`
	Voice   string `yaml:"voice"`
	// Language is an optional per-request language hint (e.g. "fi");
	// empty omits the field entirely.
	Language string `yaml:"language"`
	// Steps is the native endpoint's flow-matching step count for the
	// FIRST (latency-critical) chunk; 0 (or a negative value) omits the
	// field and the server default applies.
	Steps int `yaml:"steps"`
	// StepsRest is the step count for the chunks AFTER the first: the
	// later chunks synthesize while the earlier audio plays, so they can
	// afford a higher quality count (owner A/B 2026-12-16: 4 acceptable,
	// 8 good). 0 (or absent) falls back to Steps.
	StepsRest      int `yaml:"steps_rest"`
	TimeoutSeconds int `yaml:"timeout_seconds"`
	// SynthTimeoutSeconds bounds ONE speak-back synthesis call (default
	// 30): the half-duplex gate is held from the first enqueued audio, so a
	// TTS server that hangs on a later chunk must fail the chunk early
	// instead of muting every device for the client timeout's whole
	// (clamped-up-to-120 s) duration. An explicit 0 leaves the tts
	// client's own timeout in charge.
	SynthTimeoutSeconds int `yaml:"synth_timeout_seconds"`
}

// TelegramConfig configures the speak-back Telegram mirror: one message
// per utterance (the combined spoken text) via the Bot API sendMessage.
// Off by default. The bot token is NEVER configured here — BotTokenEnv
// names the environment variable the sender reads at call time.
type TelegramConfig struct {
	Enabled     bool   `yaml:"enabled"`
	BotTokenEnv string `yaml:"bot_token_env"`
	ChatID      string `yaml:"chat_id"`
	BaseURL     string `yaml:"base_url"`
}

// DiagnosticsConfig configures the session-diagnostics bundle writer (the
// TUI 'd' key / POST /api/diagnostics/write): Dir is the root the
// timestamped <UTC-stamp>-session bundles are written into, CWD-relative
// by convention (the repo root is the established working directory).
type DiagnosticsConfig struct {
	Dir string `yaml:"dir"`
}

// DeviceConfig is one entry of the optional devices: metadata map, keyed by
// device id (the local mic's stable id, or a UDP source id). All fields are
// optional: unknown/partial entries fall back to raw ids everywhere and
// never crash the server.
type DeviceConfig struct {
	Name     string `yaml:"name"`
	Location string `yaml:"location"`
	// Speaker is the optional per-device output-device override (reserved
	// for the future playback router; v1 plays to the local default output).
	Speaker string `yaml:"speaker"`
}

type WakewordConfig struct {
	Backend         string  `yaml:"backend"`
	Threshold       float64 `yaml:"threshold"`
	CooldownSeconds float64 `yaml:"cooldown_seconds"`
}

type UDPConfig struct {
	Host string `yaml:"host"`
	Port int    `yaml:"port"`
}

type MicrophoneConfig struct {
	Enabled     bool `yaml:"enabled"`
	DeviceIndex *int `yaml:"device_index"`
	SampleRate  int  `yaml:"sample_rate"`
}

type SpeakerIDConfig struct {
	AcceptThreshold float64 `yaml:"accept_threshold"`
}

type STTConfig struct {
	Mode                string  `yaml:"mode"`
	LocalModel          string  `yaml:"local_model"`
	LocalModelPath      *string `yaml:"local_model_path"`
	ServiceBaseURL      string  `yaml:"service_base_url"`
	ProbeTimeoutSeconds float64 `yaml:"probe_timeout_seconds"`

	// Wyoming streaming STT (internal/stt/wyoming). An empty WyomingURL
	// keeps the feature off (the HTTP transcription path only); a
	// tcp://host:port URL streams each utterance's audio while the speaker
	// talks. WyomingLanguage empty = the server auto-detects.
	// WyomingTimeoutSeconds bounds the audio-stop → final-transcript wait;
	// <= 0 resolves to the server's pinned STT request timeout.
	WyomingURL            string  `yaml:"wyoming_url"`
	WyomingLanguage       string  `yaml:"wyoming_language"`
	WyomingTimeoutSeconds float64 `yaml:"wyoming_timeout_seconds"`
}

type APIConfig struct {
	Host string `yaml:"host"`
	Port int    `yaml:"port"`
}

type StateConfig struct {
	RecentEventsMax int `yaml:"recent_events_max"`
	RecentErrorsMax int `yaml:"recent_errors_max"`
}

type EndpointingConfig struct {
	VadModelPath            string  `yaml:"vad_model_path"`
	VadThreshold            float64 `yaml:"vad_threshold"`
	MinSpeechMS             int     `yaml:"min_speech_ms"`
	SilenceThresholdSeconds float64 `yaml:"silence_threshold_seconds"`
	MaxUtteranceSeconds     float64 `yaml:"max_utterance_seconds"`
	MaxWaitForSpeechSeconds float64 `yaml:"max_wait_for_speech_seconds"`
	PreRollSeconds          float64 `yaml:"pre_roll_seconds"`
	// MaxAutoContinuations bounds how many times one wakeword Trigger
	// chain may auto-continue a cap-closed utterance while the speaker is
	// still talking (runaway guard). 0 means unlimited.
	MaxAutoContinuations int `yaml:"max_auto_continuations"`
	// SpeculativeCloseSeconds soft-closes the utterance EARLY (sends the
	// last raw partial snapshot as a speculative [FINAL]) once the trailing
	// silence run reaches this duration. 0 disables. When positive it must
	// be < SilenceThresholdSeconds. Effective only with wyoming streaming
	// partials (no partials → no speculative text).
	SpeculativeCloseSeconds float64 `yaml:"speculative_close_seconds"`
}

type SemanticConfig struct {
	Enabled               bool     `yaml:"enabled"`
	SmartTurnModelPath    string   `yaml:"smart_turn_model_path"`
	SmartTurnThreshold    float64  `yaml:"smart_turn_threshold"`
	EndKeywords           []string `yaml:"end_keywords"`
	KeywordSilenceSeconds float64  `yaml:"keyword_silence_seconds"`
	LLMCheckEnabled       bool     `yaml:"llm_check_enabled"`
}

type LLMConfig struct {
	Enabled  bool   `yaml:"enabled"`
	BaseURL  string `yaml:"base_url"`
	Model    string `yaml:"model"`
	AutoSend bool   `yaml:"auto_send"`
	// StreamPieces streams each utterance to the LLM in incremental pieces
	// of LOCKED words only (two-snapshot confirmation + a 3-word speculative
	// margin — the LLM never sees a word a later STT snapshot could still
	// revise). Effective ONLY when enabled && auto_send && stream_pieces are
	// all true; otherwise the flag is inert (no validation error) and the
	// plain AutoSender behavior is unchanged.
	StreamPieces bool `yaml:"stream_pieces"`
	// SendMode selects how finalized transcripts reach the LLM: batch |
	// steer | cumulative. When non-empty it must be one of ValidSendModes();
	// an explicitly empty value is legal here and resolves to "steer"
	// downstream (Task 7 wiring), NOT in config.
	SendMode string       `yaml:"send_mode"`
	Hermes   HermesConfig `yaml:"hermes"`
	// SpeculativeStopPrefix (default true): in cumulative send mode, also
	// stop in-flight prefix runs when the speaker resumes after a
	// speculative soft close. Gating knob only; cumulative prefix runs are
	// stopped either way to keep the gateway's one-active-run discipline.
	SpeculativeStopPrefix bool `yaml:"speculative_stop_prefix"`
	// ParkedFinalMaxAgeSeconds is the maximum time a close may sit parked
	// behind a conflicting run before the streamer gives up on it (record
	// finished "failed", one WARN, never delivered). Zero or negative falls
	// back to the streamer default (30 s).
	ParkedFinalMaxAgeSeconds float64 `yaml:"parked_final_max_age_seconds"`
}

// HermesConfig configures the Hermes streaming voice backend (Path A runs +
// Path B chat completions). The API key is never part of the config — it is
// resolved at startup by internal/hermes.ResolveAPIKey from EnvFile (or the
// HERMES_API_KEY process env var). BaseURL and Model default to empty: the
// shipped config/config.yaml supplies them; an empty BaseURL with streaming
// on is the "not configured" state handled in Task 7, not here.
type HermesConfig struct {
	BaseURL   string `yaml:"base_url"`
	Model     string `yaml:"model"`
	SessionID string `yaml:"session_id"`
	// TimeoutSeconds bounds per-request Hermes HTTP timeouts. Values below
	// 300 are accepted as-is here; the >= 300 s clamp happens in Task 7
	// wiring (doc §6: never blind-retry a run-creating POST after a
	// timeout).
	TimeoutSeconds int    `yaml:"timeout_seconds"`
	EnvFile        string `yaml:"env_file"`
}

// validSendModes are the accepted llm.send_mode values (case-sensitive).
var validSendModes = []string{"batch", "steer", "cumulative"}

// ValidSendModes returns the accepted llm.send_mode values. The result is a
// fresh slice; callers may mutate it freely.
func ValidSendModes() []string {
	return slices.Clone(validSendModes)
}

// validSTTModes are the accepted stt.mode values. "local" is the Python
// oracle's legacy code default; the stt package (Task 9) resolves it to the
// fallback mode with a warning — config only validates membership here.
var validSTTModes = []string{"local", "service_strict", "service_with_fallback", "mock"}

// Defaults returns the built-in configuration: the Python oracle's defaults
// (src/audio_server/config.py) plus the Go rewrite's endpointing/semantic/llm
// sections. Each call returns an independent copy.
func Defaults() *Config {
	cfg := &Config{}
	if err := decodeMap(defaultMap(), cfg); err != nil {
		// defaultMap is a fixed literal of scalars; failure is unreachable.
		panic("config: internal error decoding built-in defaults: " + err.Error())
	}
	return cfg
}

// defaultMap is the single source of truth for built-in defaults, as the
// YAML-shaped map the Python oracle deep-merges into.
func defaultMap() map[string]any {
	return map[string]any{
		"wake_phrase": "Hey Jarvis",
		"wakeword": map[string]any{
			"backend":          "openwakeword",
			"threshold":        0.5,
			"cooldown_seconds": 2.0,
		},
		"udp": map[string]any{
			"host": "0.0.0.0",
			"port": 5005,
		},
		"microphone": map[string]any{
			"enabled":      false,
			"device_index": nil,
			"sample_rate":  16000,
		},
		"speaker_id": map[string]any{
			"accept_threshold": 0.80,
		},
		"stt": map[string]any{
			// Python CODE defaults (src/audio_server/config.py). The repo's
			// config/config.yaml overrides these with
			// service_with_fallback / http://127.0.0.1:9899 — an operator
			// override applied through Load, not baked into Defaults().
			"mode":                  "local",
			"local_model":           "tiny",
			"local_model_path":      nil,
			"service_base_url":      "http://127.0.0.1:9000",
			"probe_timeout_seconds": 2.0,
			// Wyoming streaming STT off by default (empty URL = the HTTP
			// path only; the repo config/config.yaml opts in).
			"wyoming_url":             "",
			"wyoming_language":        "",
			"wyoming_timeout_seconds": 0,
		},
		"api": map[string]any{
			"host": "127.0.0.1",
			"port": 8080,
		},
		"state": map[string]any{
			"recent_events_max": 50,
			"recent_errors_max": 20,
		},
		"orchestrator": map[string]any{
			// Mirrors the orchestrator's own zero-resolve defaults
			// (maxTrackedDevices / defaultDeviceIdleEvict).
			"max_devices":               16,
			"device_idle_evict_seconds": 30.0,
		},
		"endpointing": map[string]any{
			"vad_model_path":              "",
			"vad_threshold":               0.5,
			"min_speech_ms":               250,
			"silence_threshold_seconds":   2.0,
			"max_utterance_seconds":       30.0,
			"max_wait_for_speech_seconds": 10.0,
			"pre_roll_seconds":            1.0,
			"max_auto_continuations":      6,
			"speculative_close_seconds":   1.0,
		},
		"semantic": map[string]any{
			"enabled":                 false,
			"smart_turn_model_path":   "",
			"smart_turn_threshold":    0.5,
			"end_keywords":            []any{"over", "loppu"},
			"keyword_silence_seconds": 0.3,
			"llm_check_enabled":       false,
		},
		"llm": map[string]any{
			"enabled":                 false,
			"base_url":                "http://127.0.0.1:1234/v1",
			"model":                   "",
			"auto_send":               false,
			"stream_pieces":           false,
			"send_mode":               "steer",
			"speculative_stop_prefix": true,
			// Zero = the streamer default (30 s); negative is rejected.
			"parked_final_max_age_seconds": 30,
			// hermes.base_url and hermes.model default to empty (absent
			// from this map): the shipped config/config.yaml supplies them.
			// The API key is NEVER part of the config — ResolveAPIKey reads
			// it from env_file / HERMES_API_KEY at startup.
			"hermes": map[string]any{
				"session_id":      "audio-server-voice",
				"timeout_seconds": 300,
				"env_file":        "~/hermes.env",
			},
		},
		// Speak-back TTS is opt-in; devices: is an optional metadata map
		// (absent = empty, raw ids used everywhere).
		"tts": map[string]any{
			"enabled":               false,
			"base_url":              "",
			"model":                 "",
			"voice":                 "",
			"language":              "",
			"steps":                 0,
			"steps_rest":            0,
			"timeout_seconds":       120,
			"synth_timeout_seconds": 30,
		},
		// The Telegram mirror is opt-in; the token comes from the env var
		// BotTokenEnv names (never from config).
		"telegram": map[string]any{
			"enabled":       false,
			"bot_token_env": "TELEGRAM_BOT_TOKEN",
			"chat_id":       "",
			"base_url":      "https://api.telegram.org",
		},
		// Session diagnostics bundles (TUI 'd' / POST /api/diagnostics/write).
		"diagnostics": map[string]any{
			"dir": "diagnostics",
		},
	}
}

// Load resolves and loads the configuration.
//
// Precedence: explicit path argument → AUDIO_SERVER_CONFIG env → the implicit
// "config/config.yaml" relative to the CWD. An explicitly requested path that
// does not exist is an error ("config file not found: <path>"); a missing
// implicit path falls back to Defaults(). The loaded YAML is deep-merged over
// the built-in defaults and validated.
func Load(path string) (*Config, error) {
	explicit := path
	if explicit == "" {
		explicit = os.Getenv(envConfigPath)
	}
	file := defaultConfigPath
	if explicit != "" {
		file = explicit
	}

	data, err := os.ReadFile(file)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			if explicit != "" {
				return nil, fmt.Errorf("config file not found: %s", explicit)
			}
			return Defaults(), nil
		}
		return nil, fmt.Errorf("config: reading %s: %w", file, err)
	}

	user := map[string]any{}
	if len(data) > 0 {
		if err := yaml.Unmarshal(data, &user); err != nil {
			return nil, fmt.Errorf("config: parsing %s: %w", file, err)
		}
	}
	warnLegacyKeys(user)

	cfg := &Config{}
	if err := decodeMap(deepMerge(defaultMap(), user), cfg); err != nil {
		return nil, fmt.Errorf("config: decoding %s: %w", file, err)
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("config %s: %w", file, err)
	}
	return cfg, nil
}

// deepMerge mirrors Python's _merge_configs: recurse when both sides hold
// maps, otherwise the override value replaces the whole subtree. Unknown keys
// are kept (struct decoding ignores them). The base map is never mutated.
//
// One deliberate departure from the oracle: a nil override over
// a defaults MAP is skipped instead of replacing it. A YAML section with no
// real keys under it ("state:" followed only by comments, "llm.hermes:" with
// nothing beneath) parses as nil, and letting that nil through zeroed the
// section's defaults (RecentEventsMax=0 kept no events; Validate accepted
// the zeros). An empty section now means "leave the section as it is".
func deepMerge(base, override map[string]any) map[string]any {
	result := maps.Clone(base)
	if result == nil {
		result = map[string]any{}
	}
	for key, value := range override {
		if baseMap, ok := result[key].(map[string]any); ok {
			if overrideMap, ok := value.(map[string]any); ok {
				result[key] = deepMerge(baseMap, overrideMap)
				continue
			}
			if value == nil {
				continue // empty section: keep the defaults map
			}
		}
		result[key] = value
	}
	return result
}

// warnLegacyKeys logs a warning for removed config keys. Legacy configs stay
// loadable — the key is simply ignored (superseded by endpointing.pre_roll_seconds).
func warnLegacyKeys(user map[string]any) {
	capture, ok := user["capture"].(map[string]any)
	if !ok {
		return
	}
	if _, ok := capture["post_capture_seconds"]; ok {
		slog.Warn("legacy config key ignored; superseded by endpointing.pre_roll_seconds",
			"key", "capture.post_capture_seconds")
	}
}

// decodeMap round-trips a merged defaults+override map into the typed struct.
func decodeMap(m map[string]any, cfg *Config) error {
	data, err := yaml.Marshal(m)
	if err != nil {
		return err
	}
	return yaml.Unmarshal(data, cfg)
}

// Validate checks value ranges; error messages name the offending YAML key.
func (c *Config) Validate() error {
	if c.Wakeword.Threshold <= 0 || c.Wakeword.Threshold > 1 {
		return fmt.Errorf("wakeword.threshold must be in (0,1], got %v", c.Wakeword.Threshold)
	}
	if c.Wakeword.CooldownSeconds < 0 {
		return fmt.Errorf("wakeword.cooldown_seconds must be >= 0, got %v", c.Wakeword.CooldownSeconds)
	}
	if c.SpeakerID.AcceptThreshold <= 0 || c.SpeakerID.AcceptThreshold > 1 {
		return fmt.Errorf("speaker_id.accept_threshold must be in (0,1], got %v", c.SpeakerID.AcceptThreshold)
	}
	// The whole pipeline (wakeword features, VAD, speaker ID,
	// STT) is pinned to 16 kHz and NOTHING resamples — the configured rate
	// goes to PortAudio as is. A 48 kHz microphone would therefore start
	// cleanly while every consumer treats 48 kHz samples as 16 kHz: the
	// wake word never fires, transcripts are garbage, no error is logged.
	// Reject the mismatch at load time instead.
	if c.Microphone.SampleRate != 16000 {
		return fmt.Errorf("microphone.sample_rate must be 16000, got %d (the pipeline does not resample)", c.Microphone.SampleRate)
	}
	// vad_threshold > 1 makes `prob >= threshold` never true: speech never
	// latches and every capture silently cancels at max_wait.
	if c.Endpointing.VadThreshold <= 0 || c.Endpointing.VadThreshold > 1 {
		return fmt.Errorf("endpointing.vad_threshold must be in (0,1], got %v", c.Endpointing.VadThreshold)
	}
	if !validMode(c.STT.Mode) {
		return fmt.Errorf("stt.mode must be one of %v, got %q", validSTTModes, c.STT.Mode)
	}
	// An empty send_mode is legal here — it resolves to "steer" downstream
	// (Task 7 wiring), keeping Load semantics unchanged for absent keys.
	if c.LLM.SendMode != "" && !validSendMode(c.LLM.SendMode) {
		return fmt.Errorf("llm.send_mode must be one of %v, got %q", validSendModes, c.LLM.SendMode)
	}
	if c.STT.ProbeTimeoutSeconds <= 0 {
		return fmt.Errorf("stt.probe_timeout_seconds must be > 0, got %v", c.STT.ProbeTimeoutSeconds)
	}
	if err := validPort("udp.port", c.UDP.Port); err != nil {
		return err
	}
	if err := validPort("api.port", c.API.Port); err != nil {
		return err
	}
	durations := []struct {
		name  string
		value float64
	}{
		{"endpointing.silence_threshold_seconds", c.Endpointing.SilenceThresholdSeconds},
		{"endpointing.max_utterance_seconds", c.Endpointing.MaxUtteranceSeconds},
		{"endpointing.max_wait_for_speech_seconds", c.Endpointing.MaxWaitForSpeechSeconds},
		{"endpointing.pre_roll_seconds", c.Endpointing.PreRollSeconds},
		{"endpointing.speculative_close_seconds", c.Endpointing.SpeculativeCloseSeconds},
		{"semantic.keyword_silence_seconds", c.Semantic.KeywordSilenceSeconds},
		{"orchestrator.device_idle_evict_seconds", c.Orchestrator.DeviceIdleEvictSeconds},
		{"llm.parked_final_max_age_seconds", c.LLM.ParkedFinalMaxAgeSeconds},
	}
	if c.Orchestrator.MaxDevices < 0 {
		return fmt.Errorf("orchestrator.max_devices must be >= 0 (0 = default 16), got %d", c.Orchestrator.MaxDevices)
	}
	for _, d := range durations {
		if d.value < 0 {
			return fmt.Errorf("%s must be >= 0, got %v", d.name, d.value)
		}
	}
	// A positive speculative close at/above the silence threshold would fire
	// on (or after) the authoritative-close chunk — pointless at best.
	if c.Endpointing.SpeculativeCloseSeconds > 0 &&
		c.Endpointing.SpeculativeCloseSeconds >= c.Endpointing.SilenceThresholdSeconds {
		return fmt.Errorf("endpointing.speculative_close_seconds (%v) must be < endpointing.silence_threshold_seconds (%v) when positive",
			c.Endpointing.SpeculativeCloseSeconds, c.Endpointing.SilenceThresholdSeconds)
	}
	// Silence threshold above the max utterance means the utterance can
	// never close on silence — a nonsense config that would silently
	// truncate every capture at the max-utterance cap.
	if c.Endpointing.SilenceThresholdSeconds > c.Endpointing.MaxUtteranceSeconds {
		return fmt.Errorf("endpointing.silence_threshold_seconds (%v) must be <= endpointing.max_utterance_seconds (%v), otherwise the utterance can never close on silence",
			c.Endpointing.SilenceThresholdSeconds, c.Endpointing.MaxUtteranceSeconds)
	}
	if c.Endpointing.MinSpeechMS < 0 {
		return fmt.Errorf("endpointing.min_speech_ms must be >= 0, got %d", c.Endpointing.MinSpeechMS)
	}
	if c.Endpointing.MaxAutoContinuations < 0 {
		return fmt.Errorf("endpointing.max_auto_continuations must be >= 0, got %d", c.Endpointing.MaxAutoContinuations)
	}
	if strings.TrimSpace(c.Diagnostics.Dir) == "" {
		return fmt.Errorf("diagnostics.dir must not be empty")
	}
	if c.TTS.Enabled && c.TTS.BaseURL == "" {
		return fmt.Errorf("tts.base_url is required when tts.enabled is true")
	}
	// The dialect must be one the client knows; a typo would otherwise
	// silently post the wrong request shape to the server.
	if c.TTS.Enabled && c.TTS.API != "" && c.TTS.API != "native" && c.TTS.API != "openai" {
		return fmt.Errorf("tts.api must be \"native\" or \"openai\" (empty = native), got %q", c.TTS.API)
	}
	// Model names the server's loaded model; an empty value means the
	// deployment was never pointed at a model — catch it at load time
	// (the native /v1/tts request itself does not carry the field).
	if c.TTS.Enabled && c.TTS.Model == "" {
		return fmt.Errorf("tts.model is required when tts.enabled is true (the server's loaded model, e.g. \"supertonic-3\")")
	}
	if c.TTS.TimeoutSeconds < 0 {
		return fmt.Errorf("tts.timeout_seconds must be >= 0, got %d", c.TTS.TimeoutSeconds)
	}
	if c.TTS.SynthTimeoutSeconds < 0 {
		return fmt.Errorf("tts.synth_timeout_seconds must be >= 0, got %d", c.TTS.SynthTimeoutSeconds)
	}
	if c.Telegram.Enabled {
		if c.Telegram.ChatID == "" {
			return fmt.Errorf("telegram.chat_id is required when telegram.enabled is true")
		}
		if c.Telegram.BotTokenEnv == "" {
			return fmt.Errorf("telegram.bot_token_env is required when telegram.enabled is true")
		}
	}
	return nil
}

func validPort(name string, port int) error {
	if port < 1 || port > 65535 {
		return fmt.Errorf("%s must be in 1-65535, got %d", name, port)
	}
	return nil
}

func validMode(mode string) bool {
	for _, m := range validSTTModes {
		if mode == m {
			return true
		}
	}
	return false
}

func validSendMode(mode string) bool {
	for _, m := range validSendModes {
		if mode == m {
			return true
		}
	}
	return false
}
