package orchestrator

// Approved deviation #2: DeviceStatus.AudioLevelDBFS is computed from the
// frame's PCM (RMS of int16 samples → 20*log10(rms/32768)), and stays null
// when the frame carries no audio (empty payload or digital silence) — a
// non-finite float64 would break json.Marshal on /api/devices.

import (
	"bytes"
	"encoding/binary"
	"log/slog"
	"math"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/wakeword"
)

// constPCM builds n samples of the given int16 amplitude, little-endian.
func constPCM(n int, amplitude int16) []byte {
	pcm := make([]byte, 2*n)
	for i := range n {
		binary.LittleEndian.PutUint16(pcm[2*i:], uint16(amplitude))
	}
	return pcm
}

func TestDeviceStatusAudioLevelDBFS(t *testing.T) {
	// Keep the failure-path logging (none expected here) off the console.
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	tr := &fakeTranscriber{log: &callLog{}}
	h := build(t, &fakeWW{script: func(int, string) (wakeword.Result, error) {
		return wakeword.Result{Score: 0}, nil
	}}, &vadTracker{}, tr, nil, []float32{0})

	t0 := time.Date(2026, 12, 11, 12, 0, 0, 0, time.UTC)

	// Frame 1: constant amplitude 16384 → RMS 16384 →
	// 20*log10(16384/32768) = -6.0206 dBFS.
	h.orch.OnFrame(audio.Frame{
		DeviceID: "cam_lvl", Timestamp: t0,
		PCM16:      constPCM(testFrameSize/2, 16384),
		SampleRate: 16000, Channels: 1, SourceKind: "udp",
	})
	d := waitDeviceLastSeen(t, h.store, "cam_lvl", t0)
	if d.AudioLevelDBFS == nil {
		t.Fatal("AudioLevelDBFS = nil for a constant-amplitude frame; want ≈ -6.02 dBFS")
	}
	if want := 20 * math.Log10(16384.0/32768.0); math.Abs(*d.AudioLevelDBFS-want) > 1e-6 {
		t.Errorf("AudioLevelDBFS = %v, want %v", *d.AudioLevelDBFS, want)
	}

	// Frame 2: digital silence → null (never ±Inf / NaN).
	t1 := t0.Add(testStep)
	h.orch.OnFrame(audio.Frame{
		DeviceID: "cam_lvl", Timestamp: t1,
		PCM16:      make([]byte, testFrameSize),
		SampleRate: 16000, Channels: 1, SourceKind: "udp",
	})
	d = waitDeviceLastSeen(t, h.store, "cam_lvl", t1)
	if d.AudioLevelDBFS != nil {
		t.Errorf("AudioLevelDBFS = %v for silence, want nil", *d.AudioLevelDBFS)
	}
}
