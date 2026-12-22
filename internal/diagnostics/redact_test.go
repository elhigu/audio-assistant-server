package diagnostics

import (
	"reflect"
	"strings"
	"testing"

	"audioserver/internal/config"
	"gopkg.in/yaml.v3"
)

func TestRedactConfig_SecretKeysRedactedAtDepth(t *testing.T) {
	cfg := config.Defaults()
	cfg.Telegram.BotTokenEnv = "MY_BOT_TOKEN"
	cfg.LLM.Hermes.EnvFile = "/home/x/hermes.env" // not a secret key: intact

	out, err := RedactConfig(cfg)
	if err != nil {
		t.Fatalf("RedactConfig: %v", err)
	}
	var tree map[string]any
	if err := yaml.Unmarshal(out, &tree); err != nil {
		t.Fatalf("re-parse redacted yaml: %v", err)
	}
	tg, _ := tree["telegram"].(map[string]any)
	if got := tg["bot_token_env"]; got != redactedMarker {
		t.Errorf("telegram.bot_token_env = %v, want %q", got, redactedMarker)
	}
	if got := tree["wake_phrase"]; got != "Hey Jarvis" {
		t.Errorf("wake_phrase = %v, want intact", got)
	}
	llm, _ := tree["llm"].(map[string]any)
	hermes, _ := llm["hermes"].(map[string]any)
	if got := hermes["env_file"]; got != "/home/x/hermes.env" {
		t.Errorf("llm.hermes.env_file = %v, want intact (not a secret key)", got)
	}
	if strings.Contains(string(out), "MY_BOT_TOKEN") {
		t.Error("redacted output still contains the original value")
	}
}

func TestRedactConfig_NilConfig(t *testing.T) {
	if _, err := RedactConfig(nil); err == nil {
		t.Error("RedactConfig(nil) = nil error, want error")
	}
}

func TestRedactValue_NestedMapsAndSlices(t *testing.T) {
	v := map[string]any{
		"normal": "kept",
		"nested": map[string]any{
			"api_key":     "leaky",
			"password":    "leaky2",
			"api-key":     "leaky3", // hyphen variant
			"apiKeys":     "leaky4", // concatenated variant still matches
			"list":        []any{map[string]any{"secret": "deep"}, "plain"},
			"list_of_str": []any{"kept"},
		},
	}
	redactValue(v)
	nested := v["nested"].(map[string]any)
	for _, k := range []string{"api_key", "password", "api-key", "apiKeys"} {
		if got := nested[k]; got != redactedMarker {
			t.Errorf("nested[%q] = %v, want %q", k, got, redactedMarker)
		}
	}
	if got := nested["list_of_str"]; !reflect.DeepEqual(got, []any{"kept"}) {
		t.Errorf("list_of_str = %v, want intact", got)
	}
	list := nested["list"].([]any)
	if got := list[0].(map[string]any)["secret"]; got != redactedMarker {
		t.Errorf("list[0].secret = %v, want %q", got, redactedMarker)
	}
	if list[1] != "plain" {
		t.Errorf("list[1] = %v, want plain", list[1])
	}
	if v["normal"] != "kept" {
		t.Errorf("normal = %v, want kept", v["normal"])
	}
}
