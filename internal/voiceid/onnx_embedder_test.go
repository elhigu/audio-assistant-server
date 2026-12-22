package voiceid

// Parity smoke test for the stretch ONNX embedder (Task 10 Step 4). Skipped
// when models/speaker/resemblyzer.onnx has not been exported (run
// scripts/export_speaker_model.py inside nix develop). The gates mirror the
// oracle e2e suite tests/e2e/test_voice_id_fixtures.py: enrolled holdouts
// match their speaker at the default 0.80 threshold, unknown holdouts produce
// no confident match. Behaviour parity is the target, not identical scores
// (the ONNX STFT goes through torch's FFT rather than numpy's).

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

const (
	// onnxModelRelPath is the export produced by scripts/export_speaker_model.py.
	onnxModelRelPath = "../../models/speaker/resemblyzer.onnx"

	// Fixture directories under the canonical manifest root.
	speakerEnrollmentRelPath = "../../test_assets/audio/speakers/enrollment"
	speakerHoldoutRelPath    = "../../test_assets/audio/speakers/holdout"

	// Every fixture in test_assets/audio carries the canonical 44-byte WAV
	// header (pinned by tests/test_audio_fixture_format.py).
	wavHeaderLen = 44
)

// skipWithoutModel skips the test when the ONNX export has not been staged.
func skipWithoutModel(t *testing.T) *ONNXEmbedder {
	t.Helper()
	if _, err := os.Stat(onnxModelRelPath); err != nil {
		t.Skipf("speaker model not exported (%v); run scripts/export_speaker_model.py", err)
	}
	emb := NewONNXEmbedder(onnxModelRelPath)
	t.Cleanup(func() { _ = emb.Close() })
	return emb
}

// loadSpeakerFixturePCM reads a fixture WAV and returns its raw PCM16LE
// payload, stripping the canonical 44-byte header.
func loadSpeakerFixturePCM(t *testing.T, dir, name string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	if len(raw) <= wavHeaderLen {
		t.Fatalf("fixture %s is %d bytes, want more than the %d-byte header", name, len(raw), wavHeaderLen)
	}
	pcm := raw[wavHeaderLen:]
	if len(pcm)%2 != 0 {
		t.Fatalf("fixture %s has odd-length PCM payload (%d bytes)", name, len(pcm))
	}
	if len(pcm) == 0 {
		t.Fatalf("fixture %s has an empty PCM payload", name)
	}
	return pcm
}

func TestONNXEmbedder_ProducesNormalizedEmbeddings(t *testing.T) {
	emb := skipWithoutModel(t)

	if _, err := emb.Embed(nil); err == nil || err.Error() != errEmptySample.Error() {
		t.Errorf("Embed(empty) error = %v, want %q", err, "cannot embed an empty audio sample")
	}

	pcm := loadSpeakerFixturePCM(t, speakerEnrollmentRelPath, "speaker_a_enroll_01.wav")
	embedding, err := emb.Embed(pcm)
	if err != nil {
		t.Fatalf("Embed(speaker_a_enroll_01): %v", err)
	}
	if len(embedding) != speakerEmbeddingSize {
		t.Fatalf("embedding length = %d, want %d", len(embedding), speakerEmbeddingSize)
	}
	var norm float64
	for _, v := range embedding {
		norm += float64(v) * float64(v)
	}
	norm = math.Sqrt(norm)
	if math.Abs(norm-1.0) > 1e-3 {
		t.Errorf("embedding L2 norm = %v, want ~1.0 (resemblyzer L2-normalizes)", norm)
	}
}

func TestONNXEmbedder_FixtureParity(t *testing.T) {
	emb := skipWithoutModel(t)

	svc := New(emb.EmbedFunc(), 0.80)
	for _, speaker := range []string{"speaker_a", "speaker_b"} {
		name := speaker
		if !svc.Enroll(speaker, &name) {
			t.Fatalf("Enroll(%s) = false, want true", speaker)
		}
		for i := 1; i <= 3; i++ {
			pcm := loadSpeakerFixturePCM(t, speakerEnrollmentRelPath,
				fmt.Sprintf("%s_enroll_0%d.wav", speaker, i))
			if ok, err := svc.AddSample(speaker, pcm); !ok || err != nil {
				t.Fatalf("AddSample(%s, enroll_0%d) = (%v, %v)", speaker, i, ok, err)
			}
		}
	}

	// Enrolled holdouts match their speaker at the default 0.80 threshold.
	for _, speaker := range []string{"speaker_a", "speaker_b"} {
		pcm := loadSpeakerFixturePCM(t, speakerHoldoutRelPath, speaker+"_holdout_01.wav")
		id, score, err := svc.Identify(pcm, nil)
		if err != nil {
			t.Fatalf("Identify(%s_holdout_01): %v", speaker, err)
		}
		if id == nil || *id != speaker {
			t.Errorf("%s_holdout_01: matched %v (score %.3f), want %s",
				speaker, deref(id), score, speaker)
			continue
		}
		if score < 0.80 {
			t.Errorf("%s_holdout_01: score %.3f below the 0.80 accept threshold", speaker, score)
		}
	}

	// Unknown holdouts produce no confident enrolled match.
	for _, unknown := range []string{"unknown_a", "unknown_b"} {
		pcm := loadSpeakerFixturePCM(t, speakerHoldoutRelPath, unknown+"_holdout_01.wav")
		id, score, err := svc.Identify(pcm, nil)
		if err != nil {
			t.Fatalf("Identify(%s_holdout_01): %v", unknown, err)
		}
		if id != nil {
			t.Errorf("%s_holdout_01: unknown voice matched %s (%.3f)", unknown, *id, score)
		}
		if score >= 0.80 {
			t.Errorf("%s_holdout_01: unknown score %.3f reached the accept threshold", unknown, score)
		}
	}
}

func TestONNXEmbedder_ConcurrentEmbeds(t *testing.T) {
	// The embedder is shared by concurrent Identify calls; per-call tensors
	// must keep this race-free under -race.
	emb := skipWithoutModel(t)
	pcm := loadSpeakerFixturePCM(t, speakerEnrollmentRelPath, "speaker_a_enroll_01.wav")

	errs := make(chan error, 16)
	for i := 0; i < 16; i++ {
		go func() {
			embedding, err := emb.Embed(pcm)
			if err == nil && len(embedding) != speakerEmbeddingSize {
				err = fmt.Errorf("embedding length = %d, want %d", len(embedding), speakerEmbeddingSize)
			}
			errs <- err
		}()
	}
	for i := 0; i < 16; i++ {
		if err := <-errs; err != nil {
			t.Fatalf("concurrent Embed: %v", err)
		}
	}
}
