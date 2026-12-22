// Package ortenv owns the process-global onnxruntime environment.
//
// onnxruntime_go permits exactly ONE InitializeEnvironment call per
// process: a second call fails with "The onnxruntime has already been
// initialized". Before this package existed, internal/vad, internal/wakeword
// and internal/voiceid each carried a PRIVATE sync.Once plus an
// IsInitialized() check-then-act guard. That is racy across packages: two
// packages first-initializing concurrently can both observe
// IsInitialized()==false, and the loser's InitializeEnvironment then fails
// permanently — its component (VAD / wakeword scorer / speaker embedder) is
// stuck in error state until process restart.
//
// Ensure() collapses all of them into ONE shared sync.Once, so the first
// initialization is a serialized, once-per-process event and every caller —
// concurrent or sequential, from any package — observes the same result. A
// FOREIGN environment (initialized by code outside this package before
// Ensure runs) is tolerated: the IsInitialized() check inside the Once body
// makes Ensure a no-op success (first initializer wins; later callers see
// the environment already there). Pinned end-to-end by
// internal/vad/silero_env_test.go.
//
// The environment is intentionally never destroyed (process lifetime, like
// the Python oracle's ort.InferenceSession usage).
package ortenv

import (
	"os"
	"path/filepath"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

// LibraryEnvVar names the environment variable that overrides the shared
// onnxruntime library search (e.g. /nix/store/.../lib/libonnxruntime.so).
// It replaces the per-package VAD_/WAKEWORD_/VOICEID_ONNXRUNTIME_LIBRARY
// overrides of the pre-hoist guards; nothing in the repo, scripts or docs
// ever set them.
const LibraryEnvVar = "ONNXRUNTIME_LIBRARY"

var (
	ensureOnce sync.Once
	ensureErr  error
)

// Ensure initializes the process-global onnxruntime environment exactly
// once and returns the shared result. Safe for concurrent use: the first
// caller performs the initialization (or observes a foreign environment),
// every other caller blocks until it completes and receives the same error
// (nil on success).
func Ensure() error {
	ensureOnce.Do(func() {
		if ort.IsInitialized() {
			// A foreign initializer already won the race; succeed without
			// touching the environment (onnxruntime_go errors on a second
			// InitializeEnvironment).
			return
		}
		ort.SetSharedLibraryPath(FindLibrary())
		ensureErr = ort.InitializeEnvironment()
	})
	return ensureErr
}

// FindLibrary locates the shared onnxruntime library for dlopen. An
// explicit LibraryEnvVar wins; otherwise the first LD_LIBRARY_PATH entry
// containing libonnxruntime.so (the nix devShell puts the onnxruntime lib
// directory there); otherwise the loader default.
func FindLibrary() string {
	if p := os.Getenv(LibraryEnvVar); p != "" {
		return p
	}
	for _, dir := range filepath.SplitList(os.Getenv("LD_LIBRARY_PATH")) {
		if dir == "" {
			continue
		}
		for _, name := range []string{"libonnxruntime.so", "libonnxruntime.so.1"} {
			candidate := filepath.Join(dir, name)
			if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
				return candidate
			}
		}
	}
	return "libonnxruntime.so"
}
