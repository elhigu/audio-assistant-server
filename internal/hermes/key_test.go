package hermes

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// canary is a secret-like fixture value. Every fixture file embeds it and
// every error case asserts that it never appears in the returned error, so
// the resolver can never surface env-file content.
const canary = "CANARY-SECRET-123"

func TestResolveAPIKey(t *testing.T) {
	tests := []struct {
		name string

		// Fixture layout. fakeHome overrides the userHomeDir seam to a
		// temp directory and passes envFile as "~/hermes.env".
		fakeHome  bool
		fileName  string // fixture file name; defaults to "hermes.env"
		content   string // file content (written only when writeFile)
		writeFile bool
		mkdir     bool // create the file path as a directory (unreadable)

		// HERMES_API_KEY process env value for this case.
		hermesEnvKey string

		// Expectations.
		want         string
		wantErr      bool
		errNamesPath bool // the error must name the fixture file path
	}{
		{
			name:      "plain value",
			writeFile: true,
			content:   "OTHER=" + canary + "\nAPI_SERVER_KEY=plain-key-42\n",
			want:      "plain-key-42",
		},
		{
			name:      "double-quoted value",
			writeFile: true,
			content:   "API_SERVER_KEY=\"dq-key-42\"\nOTHER=" + canary + "\n",
			want:      "dq-key-42",
		},
		{
			name:      "single-quoted value",
			writeFile: true,
			content:   "API_SERVER_KEY='sq-key-42'\n",
			want:      "sq-key-42",
		},
		{
			name:      "mismatched quotes are kept verbatim",
			writeFile: true,
			content:   "API_SERVER_KEY=\"mismatch-42'\n",
			want:      "\"mismatch-42'",
		},
		{
			name:      "CRLF line endings",
			writeFile: true,
			content:   "API_SERVER_KEY=crlf-key-42\r\nOTHER=" + canary + "\r\n",
			want:      "crlf-key-42",
		},
		{
			name:      "CRLF with quoted value",
			writeFile: true,
			content:   "API_SERVER_KEY=\"crlf-quoted-42\"\r\n",
			want:      "crlf-quoted-42",
		},
		{
			name:      "comment line before the key",
			writeFile: true,
			content:   "# " + canary + "\n# another comment\nAPI_SERVER_KEY=after-comment-42\n",
			want:      "after-comment-42",
		},
		{
			name:      "indented comment line is skipped",
			writeFile: true,
			content:   "   # " + canary + "\nAPI_SERVER_KEY=indented-42\n",
			want:      "indented-42",
		},
		{
			name:      "blank and whitespace-only lines are skipped",
			writeFile: true,
			content:   "\n   \n\t\nAPI_SERVER_KEY=blank-skip-42\n",
			want:      "blank-skip-42",
		},
		{
			name:      "whitespace padding around key and value",
			writeFile: true,
			content:   "  API_SERVER_KEY  =  padded-key-42  \n",
			want:      "padded-key-42",
		},
		{
			name:      "value containing equals signs",
			writeFile: true,
			content:   "API_SERVER_KEY=eq=uals-key-42\n",
			want:      "eq=uals-key-42",
		},
		{
			name:      "first matching line wins",
			writeFile: true,
			content:   "API_SERVER_KEY=first-key-42\nAPI_SERVER_KEY=second-key-42\n",
			want:      "first-key-42",
		},
		{
			name:      "key comparison is case-sensitive",
			writeFile: true,
			content:   "api_server_key=wrong-key-42\nAPI_SERVER_KEY=right-key-42\n",
			want:      "right-key-42",
		},
		{
			name:         "only a lowercase key is treated as absent",
			writeFile:    true,
			content:      "api_server_key=" + canary + "\n",
			wantErr:      true,
			errNamesPath: true,
		},
		{
			name:         "key absent",
			writeFile:    true,
			content:      "OTHER=" + canary + "\nANOTHER=x\n",
			wantErr:      true,
			errNamesPath: true,
		},
		{
			name:         "key present but empty",
			writeFile:    true,
			content:      "API_SERVER_KEY=\nOTHER=" + canary + "\n",
			wantErr:      true,
			errNamesPath: true,
		},
		{
			name:         "key present but empty quoted",
			writeFile:    true,
			content:      "API_SERVER_KEY=\"\"\n",
			wantErr:      true,
			errNamesPath: true,
		},
		{
			name:         "file missing",
			wantErr:      true,
			errNamesPath: true,
		},
		{
			name:    "file is a directory (unreadable)",
			mkdir:   true,
			wantErr: true,
		},
		{
			name:      "tilde expansion uses the home seam",
			fakeHome:  true,
			writeFile: true,
			content:   "API_SERVER_KEY=tilde-key-42\n",
			want:      "tilde-key-42",
		},
		{
			name:         "HERMES_API_KEY env var wins over the file",
			writeFile:    true,
			hermesEnvKey: "env-override-42",
			content:      "API_SERVER_KEY=file-key-42\n",
			want:         "env-override-42",
		},
		{
			name:         "HERMES_API_KEY env var wins even when the file is missing",
			hermesEnvKey: "env-override-42",
			want:         "env-override-42",
		},
		{
			name:         "empty HERMES_API_KEY falls back to the file",
			hermesEnvKey: "",
			writeFile:    true,
			content:      "API_SERVER_KEY=fallback-key-42\n",
			want:         "fallback-key-42",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Pin HERMES_API_KEY so the host environment cannot leak into
			// any case; cases that want it set do so via the field.
			t.Setenv("HERMES_API_KEY", tt.hermesEnvKey)

			base := t.TempDir()
			dir := base
			if tt.fakeHome {
				dir = filepath.Join(base, "home")
				// A bogus real HOME proves the resolution goes through the
				// userHomeDir seam rather than os.UserHomeDir.
				t.Setenv("HOME", filepath.Join(base, "bogus-home"))
				old := userHomeDir
				userHomeDir = func() (string, error) { return dir, nil }
				t.Cleanup(func() { userHomeDir = old })
			}
			if err := os.MkdirAll(dir, 0o755); err != nil {
				t.Fatal(err)
			}

			fileName := tt.fileName
			if fileName == "" {
				fileName = "hermes.env"
			}
			full := filepath.Join(dir, fileName)

			envFile := full
			if tt.fakeHome {
				envFile = "~/" + fileName
			}

			switch {
			case tt.mkdir:
				if err := os.MkdirAll(full, 0o755); err != nil {
					t.Fatal(err)
				}
			case tt.writeFile:
				if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(full, []byte(tt.content), 0o600); err != nil {
					t.Fatal(err)
				}
			}

			got, err := ResolveAPIKey(envFile)

			if tt.wantErr {
				if err == nil {
					t.Fatalf("ResolveAPIKey(%q) = %q, want error", envFile, got)
				}
				if strings.Contains(err.Error(), canary) {
					t.Errorf("error string leaks file content (canary): %v", err)
				}
				if tt.errNamesPath && !strings.Contains(err.Error(), full) {
					t.Errorf("error %q does not name the env file path %q", err, full)
				}
				return
			}
			if err != nil {
				t.Fatalf("ResolveAPIKey(%q) unexpected error: %v", envFile, err)
			}
			if got != tt.want {
				t.Errorf("ResolveAPIKey(%q) = %q, want %q", envFile, got, tt.want)
			}
		})
	}
}
