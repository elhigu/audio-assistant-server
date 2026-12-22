package stt

// Byte-parity tests for PCM16ToWAV against the Python oracle's `wave`
// module output (src/audio_server/services/whisper_service.py::pcm16_to_wav).
//
// The goldens in testdata/ were produced by the oracle itself
// (PYTHONPATH=src python -c "...pcm16_to_wav(pcm, rate, channels)") for the
// three shapes that matter: the production mono 16 kHz path, a stereo variant
// (pins byteRate/blockAlign scaling), and the empty-PCM edge (canonical
// 44-byte header, zero data size). PCM16ToWAV must reproduce those bytes
// exactly, and also satisfy the field-level RIFF layout asserted below.

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

// oraclePCM is the 320-byte fixture the oracle integration tests use
// (b"\x00\x01" * 160) and the goldens were generated from.
func oraclePCM() []byte { return bytes.Repeat([]byte{0x00, 0x01}, 160) }

func readGolden(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("read golden %s: %v", name, err)
	}
	return b
}

// TestPCM16ToWAV_OracleByteParity is the load-bearing proof: the Go writer's
// output is byte-identical to the Python `wave` module for every shape.
func TestPCM16ToWAV_OracleByteParity(t *testing.T) {
	pcm := oraclePCM()
	cases := []struct {
		name       string
		pcm        []byte
		sampleRate int
		channels   int
		goldenFile string
	}{
		{"mono_16k", pcm, 16000, 1, "oracle_wav_mono_16k.wav"},
		{"stereo_16k", pcm, 16000, 2, "oracle_wav_stereo_16k.wav"},
		{"empty_mono_16k", []byte{}, 16000, 1, "oracle_wav_empty.wav"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := PCM16ToWAV(c.pcm, c.sampleRate, c.channels)
			want := readGolden(t, c.goldenFile)
			if !bytes.Equal(got, want) {
				t.Errorf("PCM16ToWAV(%d bytes, %d, %d) is not byte-identical to oracle golden %s\n got: %x\nwant: %x",
					len(c.pcm), c.sampleRate, c.channels, c.goldenFile, got, want)
			}
		})
	}
}

// TestPCM16ToWAV_HeaderFields pins the canonical 44-byte RIFF/WAVE layout
// field-by-field (the oracle's `wave` module output structure), independent of
// the goldens, so a regression that happens to match a stale golden is caught.
func TestPCM16ToWAV_HeaderFields(t *testing.T) {
	pcm := []byte{1, 2, 3, 4, 5, 6, 7, 8} // 8 bytes of payload
	sampleRate, channels := 16000, 1
	got := PCM16ToWAV(pcm, sampleRate, channels)

	if len(got) != 44+len(pcm) {
		t.Fatalf("len = %d, want %d (44-byte header + payload)", len(got), 44+len(pcm))
	}
	u32 := func(off int) uint32 { return binary.LittleEndian.Uint32(got[off : off+4]) }
	u16 := func(off int) uint16 { return binary.LittleEndian.Uint16(got[off : off+2]) }
	str := func(off int) string { return string(got[off : off+4]) }

	if s := str(0); s != "RIFF" {
		t.Errorf("bytes[0:4] = %q, want RIFF", s)
	}
	if n := u32(4); n != uint32(36+len(pcm)) {
		t.Errorf("RIFF chunkSize = %d, want %d (36 + data)", n, 36+len(pcm))
	}
	if s := str(8); s != "WAVE" {
		t.Errorf("bytes[8:12] = %q, want WAVE", s)
	}
	if s := str(12); s != "fmt " {
		t.Errorf("bytes[12:16] = %q, want 'fmt ' (with trailing space)", s)
	}
	if n := u32(16); n != 16 {
		t.Errorf("fmt subchunk1Size = %d, want 16", n)
	}
	if n := u16(20); n != 1 {
		t.Errorf("audioFormat = %d, want 1 (PCM)", n)
	}
	if n := u16(22); n != uint16(channels) {
		t.Errorf("numChannels = %d, want %d", n, channels)
	}
	if n := u32(24); n != uint32(sampleRate) {
		t.Errorf("sampleRate = %d, want %d", n, sampleRate)
	}
	if n := u32(28); n != uint32(sampleRate*channels*2) {
		t.Errorf("byteRate = %d, want %d (rate*channels*2)", n, sampleRate*channels*2)
	}
	if n := u16(32); n != uint16(channels*2) {
		t.Errorf("blockAlign = %d, want %d (channels*2)", n, channels*2)
	}
	if n := u16(34); n != 16 {
		t.Errorf("bitsPerSample = %d, want 16", n)
	}
	if s := str(36); s != "data" {
		t.Errorf("bytes[36:40] = %q, want data", s)
	}
	if n := u32(40); n != uint32(len(pcm)) {
		t.Errorf("data chunk size = %d, want %d (== len(pcm))", n, len(pcm))
	}
	if tail := got[44:]; !bytes.Equal(tail, pcm) {
		t.Errorf("payload tail = %x, want %x (PCM bytes verbatim)", tail, pcm)
	}
}

// TestPCM16ToWAV_StereoScaling pins that byteRate and blockAlign scale with
// the channel count (the production path is mono, but the oracle supports N).
func TestPCM16ToWAV_StereoScaling(t *testing.T) {
	got := PCM16ToWAV([]byte{0, 0}, 16000, 2)
	if n := binary.LittleEndian.Uint32(got[28:32]); n != 64000 {
		t.Errorf("stereo byteRate = %d, want 64000 (16000*2*2)", n)
	}
	if n := binary.LittleEndian.Uint16(got[32:34]); n != 4 {
		t.Errorf("stereo blockAlign = %d, want 4 (2 channels * 2 bytes)", n)
	}
	if n := binary.LittleEndian.Uint16(got[22:24]); n != 2 {
		t.Errorf("stereo numChannels = %d, want 2", n)
	}
}
