package ortenv

// Tests for the shared onnxruntime environment initializer (final-review
// I2). Before this package existed, internal/vad, internal/wakeword and
// internal/voiceid each carried a PRIVATE sync.Once + IsInitialized()
// check-then-act guard. onnxruntime_go permits exactly ONE
// InitializeEnvironment per process, so two packages first-initializing
// concurrently could both observe IsInitialized()==false and the loser's
// InitializeEnvironment failed permanently, leaving its component stuck in
// error state. The shared single sync.Once makes the first init a
// serialized, once-per-process event with one uniform result.
//
// Network hygiene: nothing here dials — ORT initialization is local.
// The foreign-environment tolerance (a pre-initialized ORT observed via
// IsInitialized inside the Once body) is pinned end-to-end by
// internal/vad/silero_env_test.go::TestNewSilero_AfterForeignEnvironmentInit,
// which initializes ORT externally and requires NewSilero → Ensure to
// succeed.

import (
	"errors"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// TestEnsure_ConcurrentFirstInit_UniformResult is THE I2 test: it is the
// first test in this package's binary, so Ensure()'s sync.Once is fresh and
// n goroutines race the first initialization. Every goroutine must receive
// the SAME result (the Once serializes them); on a shell with a usable
// onnxruntime that result is nil for all — "concurrent Ensure() from
// multiple goroutines → all succeed".
func TestEnsure_ConcurrentFirstInit_UniformResult(t *testing.T) {
	const n = 8
	var (
		wg      sync.WaitGroup
		start   = make(chan struct{})
		results = make([]error, n)
	)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			<-start
			results[i] = Ensure()
		}(i)
	}
	close(start)
	wg.Wait()

	first := results[0]
	for i, err := range results {
		if !errors.Is(err, first) {
			t.Fatalf("goroutine %d: Ensure() = %v, want the shared result (%v) — "+
				"concurrent first-init must be serialized by the single sync.Once",
				i, err, first)
		}
	}
	if first != nil {
		t.Skipf("onnxruntime environment unavailable in this shell: %v", first)
	}
}

// TestEnsure_RepeatedCalls_SharedResult: later calls return the same result
// without re-initializing (the environment is process-lifetime).
func TestEnsure_RepeatedCalls_SharedResult(t *testing.T) {
	first := Ensure()
	second := Ensure()
	if !errors.Is(second, first) {
		t.Fatalf("second Ensure() = %v, want the shared result %v", second, first)
	}
}

// TestFindLibrary_EnvOverride: an explicit LibraryEnvVar wins over the scan.
func TestFindLibrary_EnvOverride(t *testing.T) {
	t.Setenv("ONNXRUNTIME_LIBRARY", "/custom/path/libonnxruntime.so")
	if got := FindLibrary(); got != "/custom/path/libonnxruntime.so" {
		t.Errorf("FindLibrary() = %q, want the env override", got)
	}
}

// TestFindLibrary_LdLibraryPathScan: the first LD_LIBRARY_PATH entry
// containing libonnxruntime.so wins (the nix devShell layout).
func TestFindLibrary_LdLibraryPathScan(t *testing.T) {
	libDir := t.TempDir()
	otherDir := t.TempDir()
	lib := filepath.Join(libDir, "libonnxruntime.so")
	if err := os.WriteFile(lib, []byte("not really a library"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("ONNXRUNTIME_LIBRARY", "")
	t.Setenv("LD_LIBRARY_PATH", otherDir+string(os.PathListSeparator)+libDir)
	if got := FindLibrary(); got != lib {
		t.Errorf("FindLibrary() = %q, want %q", got, lib)
	}
}

// TestFindLibrary_LoaderDefault: no env, no scan hit → the loader default.
func TestFindLibrary_LoaderDefault(t *testing.T) {
	t.Setenv("ONNXRUNTIME_LIBRARY", "")
	t.Setenv("LD_LIBRARY_PATH", "")
	if got := FindLibrary(); got != "libonnxruntime.so" {
		t.Errorf("FindLibrary() = %q, want %q", got, "libonnxruntime.so")
	}
}
