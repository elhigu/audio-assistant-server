//go:build hardware && portaudio && cgo

// Hardware-gated tests for the real PortAudio microphone input — the Go
// counterpart of the Python oracle's tests/hardware/test_microphone_visibility.py
// and tests/hardware/test_microphone_ingress.py.
//
// Build tags: `hardware && portaudio && cgo`. The hardware tag alone is
// NOT enough — NewPortAudioMic lives in mic_portaudio.go behind
// `portaudio && cgo`, so a hardware-only file would not compile. Run with:
//
//	RUN_HARDWARE_TESTS=1 nix develop -c go test -tags "hardware portaudio" ./internal/audio/ -v
//
// Runtime gate (parity with the oracle's skipif): every test here skips
// unless RUN_HARDWARE_TESTS=1. When the variable IS set the tests are
// STRICT — a missing or broken microphone fails them; that is the point
// of hardware mode. The default suite (`go test -race ./...` via
// scripts/test.sh) never sees this file.
//
// Device note (Task 17 diagnostics + review-fix round 1 probe): this box
// exposes ALC245 analog (hw:1,0) and the acp-pdm-mach PDM digital mic
// (hw:2,0, only reachable through pipewire), plus HDMI/pipewire
// pseudo-devices; PortAudio's default input is the pipewire-routed
// "default" device. Ruling 3 asks for explicit device pinning, but the
// raw ALSA mics CANNOT serve the pipeline's 16 kHz: a throwaway probe
// (gordonklaus/portaudio, callback mode, 2026-12-11) showed
//   hw:1,0 ALC245   -> Pa_OpenStream @16000 fails "Invalid sample rate"
//                      (opens only at 48000/44100; capture there is silent)
//   hw:2,0 acp-pdm -> Pa_OpenStream @16000 fails "Invalid sample rate"
//                      (opens only at 48000)
//   pipewire/default -> opens @16000, real audio at the 31.25 ms block pace
// so pinning a raw mic index is impossible without a resampler, which is
// out of scope. These tests capture from the SYSTEM DEFAULT input
// (NewPortAudioMic(nil, ...)), mirroring the oracle adapter's default
// config; logDefaultInput below records WHICH device that resolved to so
// a future pipewire source-selection change is diagnosable from test
// output alone.

package audio

import (
	"context"
	"os"
	"testing"
	"time"

	pa "github.com/gordonklaus/portaudio"
)

const hardwareSkipReason = "hardware tests require RUN_HARDWARE_TESTS=1"

// requireHardware skips the test unless RUN_HARDWARE_TESTS=1 (the oracle's
// pytest.mark.skipif gate). When set, tests run STRICT: no skips, failures
// are real hardware failures.
func requireHardware(t *testing.T) {
	t.Helper()
	if os.Getenv("RUN_HARDWARE_TESTS") != "1" {
		t.Skip(hardwareSkipReason)
	}
}

// logDefaultInput records the input device NewPortAudioMic(nil, ...) resolves
// to (PortAudio's default — the same lookup the mic performs). The hardware
// tests deliberately capture through the system default rather than a pinned
// index (see the device note above for why pinning is impossible at 16 kHz),
// which makes results depend on the desktop sound system's current source
// selection. Logging the resolved device keeps a future pipewire
// source-selection change diagnosable from test output alone. Under the
// STRICT gate, a missing default input is a real failure, not a skip.
func logDefaultInput(t *testing.T) {
	t.Helper()
	if err := pa.Initialize(); err != nil {
		t.Errorf("portaudio initialize failed while probing the default input: %v", err)
		return
	}
	dev, err := pa.DefaultInputDevice()
	if err != nil {
		t.Errorf("RUN_HARDWARE_TESTS=1 but no default input device: %v", err)
		return
	}
	hostAPI := "<unknown>"
	if dev.HostApi != nil {
		hostAPI = dev.HostApi.Name
	}
	t.Logf("resolved default input: index=%d name=%q hostAPI=%s defaultSampleRate=%.0f",
		dev.Index, dev.Name, hostAPI, dev.DefaultSampleRate)
}

// TestHardware_InputDevicesEnumerated mirrors
// test_input_devices_are_enumerated: with hardware present, PortAudio's
// enumeration lists at least one input device, and every entry carries a
// well-formed index and name. HDMI playback cards and pipewire pseudo-devices
// are tolerated (they simply appear or not in the list); only INPUT devices
// (MaxInputChannels > 0) are required to exist.
func TestHardware_InputDevicesEnumerated(t *testing.T) {
	requireHardware(t)

	if err := pa.Initialize(); err != nil {
		t.Fatalf("portaudio initialize failed: %v", err)
	}
	devs, err := pa.Devices()
	if err != nil {
		t.Fatalf("portaudio device query failed: %v", err)
	}

	inputCount := 0
	for i, dev := range devs {
		// Every enumerated device has a usable index (its slice position)
		// and a non-empty name — the parity of the oracle's
		// "index" in device / "name" in device assertions.
		if i < 0 || i >= len(devs) {
			t.Fatalf("device %d out of range over %d devices", i, len(devs))
		}
		if dev.Name == "" {
			t.Errorf("device %d has an empty name", i)
		}
		if dev.MaxInputChannels > 0 {
			inputCount++
			t.Logf("input device %d: %q (maxIn=%d)", i, dev.Name, dev.MaxInputChannels)
		}
	}

	if inputCount == 0 {
		t.Fatal("RUN_HARDWARE_TESTS=1 but no input devices visible")
	}

	logDefaultInput(t)
}

// TestHardware_MicFramesArrive mirrors test_microphone_frames_arrive_from_real_hardware:
// a real microphone stream delivers normalized frames with non-empty PCM
// within 5 seconds, and Close() ends the stream cleanly (the frames channel
// closes — the Go stand-in for the oracle's is_running going False).
func TestHardware_MicFramesArrive(t *testing.T) {
	requireHardware(t)

	logDefaultInput(t)

	mic, err := NewPortAudioMic(nil, micSampleRate)
	if err != nil {
		t.Fatalf("real microphone construction failed: %v", err)
	}

	ctx := context.Background()
	if err := mic.Start(ctx); err != nil {
		t.Fatalf("real microphone stream failed to start: %v", err)
	}
	t.Cleanup(func() { _ = mic.Close() })

	deadline := time.After(5 * time.Second)
	var first Frame
	got := false
	for !got {
		select {
		case f, ok := <-mic.Frames():
			if !ok {
				t.Fatal("frames channel closed before any frame arrived")
			}
			if len(f.PCM16) > 0 {
				first = f
				got = true
			}
		case <-deadline:
			t.Fatal("no microphone frames arrived within 5 seconds")
		}
	}

	// Normalization invariants (Python: frame.source_kind == "microphone").
	if first.SourceKind != MicSourceKind {
		t.Errorf("source_kind = %q, want %q", first.SourceKind, MicSourceKind)
	}
	if first.SampleRate != micSampleRate {
		t.Errorf("sample rate = %d, want %d", first.SampleRate, micSampleRate)
	}
	if first.Channels != micChannels {
		t.Errorf("channels = %d, want %d", first.Channels, micChannels)
	}

	// Close ends the stream: the pump goroutine exits and closes the frames
	// channel (bounded by micStopJoinTimeout inside Close, plus slack for
	// the join wait).
	if err := mic.Close(); err != nil {
		t.Fatalf("microphone close failed: %v", err)
	}
	closed := make(chan struct{})
	go func() {
		for range mic.Frames() {
		}
		close(closed)
	}()
	select {
	case <-closed:
	case <-time.After(micStopJoinTimeout + 3*time.Second):
		t.Fatal("frames channel did not close after Close() — stream still running")
	}
}

// TestHardware_MicStreamRunningState mirrors
// test_microphone_stream_reports_running_state: the stream starts and
// reports running, and stopping twice is idempotent (the oracle's
// adapter.stop() called twice). The file is in package audio, so the
// PortAudioMic.started flag under its mutex is the direct is_running
// equivalent.
func TestHardware_MicStreamRunningState(t *testing.T) {
	requireHardware(t)

	logDefaultInput(t)

	mic, err := NewPortAudioMic(nil, micSampleRate)
	if err != nil {
		t.Fatalf("real microphone construction failed: %v", err)
	}
	paMic, ok := mic.(*PortAudioMic)
	if !ok {
		t.Fatalf("NewPortAudioMic returned %T, want *PortAudioMic", mic)
	}

	ctx := context.Background()
	if err := paMic.Start(ctx); err != nil {
		t.Fatalf("microphone stream failed to start: %v", err)
	}

	paMic.mu.Lock()
	running := paMic.started
	paMic.mu.Unlock()
	if !running {
		t.Fatal("microphone stream failed to start")
	}

	// Drain anything buffered so the pump is not blocked on a full
	// channel during the stop path.
	drained := make(chan struct{})
	go func() {
		for range paMic.Frames() {
		}
		close(drained)
	}()

	if err := paMic.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}
	if err := paMic.Close(); err != nil {
		t.Fatalf("second Close (idempotent) failed: %v", err)
	}
	<-drained

	paMic.mu.Lock()
	stillRunning := paMic.started
	paMic.mu.Unlock()
	if stillRunning {
		t.Fatal("microphone still reports running after Close")
	}
}
