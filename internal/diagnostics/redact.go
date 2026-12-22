package diagnostics

import (
	"fmt"
	"regexp"

	"audioserver/internal/config"
	"gopkg.in/yaml.v3"
)

// secretKeyRe matches config key NAMES that could carry a secret. Config
// holds no secret values by design (the Hermes key is resolved from the
// env file at call time, the Telegram token from the env var BotTokenEnv
// names), so this is defense-in-depth: a future secret-bearing key can
// never leak into a diagnostics bundle.
var secretKeyRe = regexp.MustCompile(`(?i)(token|secret|password|credential|api[_-]?key|bot[_-]?token)`)

// RedactConfig marshals cfg to YAML with every string value under a
// secret-looking key replaced by "***redacted***" (maps and slices are
// walked recursively at any depth).
func RedactConfig(cfg *config.Config) ([]byte, error) {
	if cfg == nil {
		return nil, fmt.Errorf("diagnostics: config is required")
	}
	raw, err := yaml.Marshal(cfg)
	if err != nil {
		return nil, fmt.Errorf("diagnostics: marshal config: %w", err)
	}
	var tree any
	if err := yaml.Unmarshal(raw, &tree); err != nil {
		return nil, fmt.Errorf("diagnostics: re-parse config: %w", err)
	}
	redactValue(tree)
	out, err := yaml.Marshal(tree)
	if err != nil {
		return nil, fmt.Errorf("diagnostics: marshal redacted config: %w", err)
	}
	return out, nil
}

// redactValue replaces string values under secret-keyed map entries with
// the redaction marker and recurses through maps and slices.
func redactValue(v any) {
	switch t := v.(type) {
	case map[string]any:
		for k, val := range t {
			if secretKeyRe.MatchString(k) {
				if _, isString := val.(string); isString {
					t[k] = redactedMarker
				}
			}
			redactValue(val)
		}
	case []any:
		for _, item := range t {
			redactValue(item)
		}
	}
}

const redactedMarker = "***redacted***"
