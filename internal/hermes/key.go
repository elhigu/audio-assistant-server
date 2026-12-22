// Package hermes provides the client and secrets-safe key resolution for
// the Hermes home-automation agent (chat completions and runs/steer API).
package hermes

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// userHomeDir is the seam tests override to control home-directory expansion
// of a leading "~" in the env file path. Production uses os.UserHomeDir.
var userHomeDir = os.UserHomeDir

const (
	// apiKeyEnvVar is the process env var that, when non-empty, takes
	// precedence over the env file.
	apiKeyEnvVar = "HERMES_API_KEY"
	// envKeyName is the single key read from the env file. Only that one
	// line is ever parsed; the rest of the file holds other secrets and is
	// never buffered into memory.
	envKeyName = "API_SERVER_KEY"
)

// ResolveAPIKey returns the Hermes API key.
//
// Precedence: the HERMES_API_KEY process env var wins when non-empty;
// otherwise the API_SERVER_KEY entry is read from envFile (a leading "~/"
// is expanded via userHomeDir). The env file is scanned line by line and
// scanning stops at the first matching line, so nothing else in the file is
// read into memory.
//
// Error strings name only the path and the reason: they never contain the
// env file's content or the key value.
func ResolveAPIKey(envFile string) (string, error) {
	if key := os.Getenv(apiKeyEnvVar); key != "" {
		return key, nil
	}
	path, err := expandHome(envFile)
	if err != nil {
		return "", fmt.Errorf("hermes: %w", err)
	}
	key, found, err := scanEnvKey(path, envKeyName)
	if err != nil {
		return "", fmt.Errorf("hermes: %w", err)
	}
	if !found || key == "" {
		return "", fmt.Errorf("hermes: %s: %s not found or empty", path, envKeyName)
	}
	return key, nil
}

// expandHome replaces a leading "~" or "~/" in p with the home directory.
// Any other path is returned unchanged.
func expandHome(p string) (string, error) {
	if p != "~" && !strings.HasPrefix(p, "~/") {
		return p, nil
	}
	home, err := userHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	if home == "" {
		return "", errors.New("resolve home directory: home is empty")
	}
	if p == "~" {
		return home, nil
	}
	return filepath.Join(home, strings.TrimPrefix(p, "~/")), nil
}

// scanEnvKey streams the env file at path line by line and returns the value
// of the first exact `key=` match (case-sensitive). Blank lines, comment
// lines (first non-space char '#'), and lines without '=' are skipped; a
// trailing '\r' and surrounding whitespace are trimmed; one matching pair of
// surrounding quotes is stripped from the value; a value containing '=' is
// fine (the line splits on the FIRST '=' only). Only the matching line is
// retained — the rest of the file is never buffered.
//
// A missing or unreadable file is an error; an absent key returns
// found == false. Error strings never contain file content.
func scanEnvKey(path, key string) (string, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", false, fmt.Errorf("open env file: %w", err)
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r")
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		name, value, ok := strings.Cut(line, "=")
		if !ok || strings.TrimSpace(name) != key {
			continue
		}
		return unquote(strings.TrimSpace(value)), true, nil
	}
	if err := scanner.Err(); err != nil {
		return "", false, fmt.Errorf("read env file: %w", err)
	}
	return "", false, nil
}

// unquote strips exactly one matching pair of surrounding double or single
// quotes from v; anything else is returned unchanged.
func unquote(v string) string {
	if len(v) >= 2 {
		if q := v[0]; (q == '"' || q == '\'') && v[len(v)-1] == q {
			return v[1 : len(v)-1]
		}
	}
	return v
}
