package vad

// Controller carry #1: the ORT environment is process-global and
// onnxruntime_go permits exactly ONE InitializeEnvironment call per process.
// All ONNX packages (vad, wakeword, voiceid) now delegate to the shared
// internal/ortenv.Ensure(), which guards initialization with a single
// sync.Once and an ort.IsInitialized() check — so a VAD constructed after
// (or before) any other ONNX component in the same process cannot hit the
// double-init error "The onnxruntime has already been initialized".
//
// This test simulates the foreign initializer: it initializes the ORT
// environment externally, then requires NewSilero to succeed (ortenv.Ensure
// must no-op when the environment already exists).
//
// The file name sorts before silero_test.go, so go test runs this test first
// in a fresh process — the external init here is the only one that happens.

import (
	"testing"

	ort "github.com/yalue/onnxruntime_go"
)

func TestNewSilero_AfterForeignEnvironmentInit(t *testing.T) {
	if !ort.IsInitialized() {
		ort.SetSharedLibraryPath(findOnnxRuntimeLibrary())
		if err := ort.InitializeEnvironment(); err != nil {
			t.Skipf("onnxruntime environment unavailable in this shell: %v", err)
		}
	}
	modelPath := requireSileroModel(t)

	v, err := NewSilero(modelPath)
	if err != nil {
		t.Fatalf("NewSilero after foreign env init: %v (want success: "+
			"ensureEnvironment must no-op when the ORT environment is "+
			"already initialized)", err)
	}
	if v == nil {
		t.Fatal("NewSilero returned (nil, nil)")
	}
	if err := v.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}
