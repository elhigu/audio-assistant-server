package voiceid

// Tests mirror tests/unit/test_voice_id.py scenario-for-scenario with the
// deterministic injected-embedder pattern: a byte-keyed TABLE maps each PCM
// payload to a pinned 3-D "voice" vector, so matching logic is exercised
// without the real embedding backend (that is the stretch ONNX embedder's
// parity smoke test). Pinned semantics beyond the oracle mirror:
//
//   - cosine computed in float32, zero-norm -> 0.0, negative best scores
//     floored to 0.0 on the unknown-speaker path;
//   - best match via strict ">" over enrollment order (first enrolled wins
//     ties), so List/identify results are deterministic despite the map;
//   - zero enrollments short-circuits Identify to (nil, 0.0, nil) WITHOUT
//     calling the embedder;
//   - AddSample with empty PCM fails with "cannot embed an empty audio sample";
//   - a nil embedder is the "not wired" state: Enroll/List still work,
//     embedding calls fail with ErrEmbedderNotConfigured (the API surfaces a
//     mid-enroll one as 500 + rollback; its 503 is the nil-service check).
//
// Review Focus #5 is pinned by TestService_ConcurrentEnrollIdentify_NoRace
// below: enrolment mutation racing identification on the same store must be
// free of data races and deadlocks under -race.

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

// Pinned voices: a and a2 are near-identical directions, b is orthogonal,
// unknown is orthogonal to both, neg is anti-parallel to a1 (negative cosine).
var (
	voiceA1      = []float32{1.0, 0.0, 0.0}
	voiceA2      = []float32{0.9, 0.1, 0.0}
	voiceHoldA   = []float32{0.8, 0.2, 0.0} // near mean(a1,a2) direction, cos ~0.98
	voiceB1      = []float32{0.0, 1.0, 0.0}
	voiceHoldB   = []float32{0.0, 0.95, 0.05}
	voiceUnknown = []float32{0.0, 0.0, 1.0}
	voiceNeg     = []float32{-1.0, 0.0, 0.0}
)

// table is the deterministic embedder table (mirrors the oracle's TABLE).
var table = map[string][]float32{
	"a1":      voiceA1,
	"a2":      voiceA2,
	"hold_a":  voiceHoldA,
	"b1":      voiceB1,
	"hold_b":  voiceHoldB,
	"unknown": voiceUnknown,
	"neg":     voiceNeg,
}

// tableEmbedder returns an Embedder that maps PCM bytes to the pinned voice
// vector via the TABLE. When calls is non-nil every invocation is counted
// (used to pin the "no embedder call on empty store" semantics).
func tableEmbedder(calls *atomic.Int64) Embedder {
	return func(pcm []byte) ([]float32, error) {
		if calls != nil {
			calls.Add(1)
		}
		emb, ok := table[string(pcm)]
		if !ok {
			return nil, fmt.Errorf("no table entry for pcm %q", string(pcm))
		}
		out := make([]float32, len(emb))
		copy(out, emb)
		return out, nil
	}
}

func makeService(t *testing.T, threshold float64) *Service {
	t.Helper()
	return New(tableEmbedder(nil), threshold)
}

// --- TestEnrollment (mirrors the oracle's TestEnrollment) ---

func TestEnrollmentStoresMultipleSamples(t *testing.T) {
	svc := makeService(t, 0.80)
	name := "Speaker A"
	if !svc.Enroll("a", &name) {
		t.Fatal("Enroll(a) = false, want true")
	}
	if ok, err := svc.AddSample("a", []byte("a1")); !ok || err != nil {
		t.Fatalf("AddSample(a1) = (%v, %v), want (true, nil)", ok, err)
	}
	if ok, err := svc.AddSample("a", []byte("a2")); !ok || err != nil {
		t.Fatalf("AddSample(a2) = (%v, %v), want (true, nil)", ok, err)
	}
	inventory := svc.List()
	if len(inventory) != 1 {
		t.Fatalf("List() has %d entries, want 1", len(inventory))
	}
	if inventory[0].ID != "a" {
		t.Errorf("List()[0].ID = %q, want %q", inventory[0].ID, "a")
	}
	if inventory[0].Name == nil || *inventory[0].Name != "Speaker A" {
		t.Errorf("List()[0].Name = %v, want \"Speaker A\"", inventory[0].Name)
	}
	if inventory[0].SampleCount != 2 {
		t.Errorf("List()[0].SampleCount = %d, want 2", inventory[0].SampleCount)
	}
	if inventory[0].CreatedAt.IsZero() {
		t.Error("List()[0].CreatedAt is zero, want enrollment time")
	}
}

func TestDuplicateEnrollmentRejected(t *testing.T) {
	svc := makeService(t, 0.80)
	if !svc.Enroll("a", nil) {
		t.Fatal("first Enroll(a) = false, want true")
	}
	if svc.Enroll("a", nil) {
		t.Error("duplicate Enroll(a) = true, want false")
	}
}

func TestSampleForUnknownSpeakerRejected(t *testing.T) {
	svc := makeService(t, 0.80)
	ok, err := svc.AddSample("nobody", []byte("a1"))
	if ok || err != nil {
		t.Fatalf("AddSample(nobody) = (%v, %v), want (false, nil)", ok, err)
	}
}

func TestRemoveSpeaker(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	if !svc.Remove("a") {
		t.Error("Remove(a) = false, want true")
	}
	for _, info := range svc.List() {
		if info.ID == "a" {
			t.Error("List() still contains removed speaker a")
		}
	}
	if svc.Remove("a") {
		t.Error("second Remove(a) = true, want false (idempotent)")
	}
}

// --- TestIdentification (mirrors the oracle's TestIdentification) ---

func TestIdentifyMatchesEnrolledVoice(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	svc.AddSample("a", []byte("a1"))
	svc.AddSample("a", []byte("a2"))
	id, score, err := svc.Identify([]byte("hold_a"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id == nil || *id != "a" {
		t.Fatalf("Identify id = %v, want \"a\"", id)
	}
	if score < 0.80 {
		t.Errorf("Identify score = %v, want >= 0.80", score)
	}
}

func TestIdentifyRejectsUnknownVoice(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	svc.AddSample("a", []byte("a1"))
	svc.Enroll("b", nil)
	svc.AddSample("b", []byte("b1"))
	id, score, err := svc.Identify([]byte("unknown"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id != nil {
		t.Errorf("Identify id = %v, want nil", *id)
	}
	if score >= 0.80 || score < 0.0 {
		t.Errorf("Identify score = %v, want in [0, 0.80)", score)
	}
}

func TestIdentifyFloorsNegativeScoreToZero(t *testing.T) {
	// The only enrolled voice is anti-parallel to the probe: best cosine is
	// -1.0 and the unknown path must floor it to 0.0.
	svc := makeService(t, 0.80)
	svc.Enroll("neg", nil)
	if ok, err := svc.AddSample("neg", []byte("neg")); !ok || err != nil {
		t.Fatalf("AddSample(neg) = (%v, %v), want (true, nil)", ok, err)
	}
	id, score, err := svc.Identify([]byte("a1"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id != nil {
		t.Errorf("Identify id = %v, want nil", *id)
	}
	if score != 0.0 {
		t.Errorf("Identify score = %v, want 0.0 (floored from negative)", score)
	}
}

func TestIdentifyWithNoSpeakersSkipsEmbedder(t *testing.T) {
	var calls atomic.Int64
	svc := New(tableEmbedder(&calls), 0.80)
	id, score, err := svc.Identify([]byte("a1"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id != nil {
		t.Errorf("Identify id = %v, want nil", *id)
	}
	if score != 0.0 {
		t.Errorf("Identify score = %v, want 0.0", score)
	}
	if calls.Load() != 0 {
		t.Errorf("embedder called %d times, want 0", calls.Load())
	}
}

func TestThresholdOverrideRespected(t *testing.T) {
	// An explicit threshold above the similarity rejects the match.
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	svc.AddSample("a", []byte("a1"))
	svc.AddSample("a", []byte("a2"))
	_, below, err := svc.Identify([]byte("hold_a"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	// cos(mean(a1,a2), hold_a) is high but not exactly 1.0.
	if below <= 0.0 || below >= 1.0 {
		t.Fatalf("default-threshold score = %v, want in (0, 1)", below)
	}
	one := 1.0
	id, _, err := svc.Identify([]byte("hold_a"), &one)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id != nil && below < 1.0 {
		t.Errorf("threshold override 1.0 accepted a %.4f match", below)
	}
}

func TestAcceptThresholdFromConfigUsedByDefault(t *testing.T) {
	svc := makeService(t, 0.99999)
	svc.Enroll("a", nil)
	svc.AddSample("a", []byte("a1"))
	svc.AddSample("a", []byte("a2"))
	id, score, err := svc.Identify([]byte("hold_a"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id != nil {
		t.Errorf("Identify id = %v, want nil (below raised threshold)", *id)
	}
	if score <= 0.0 {
		t.Errorf("Identify score = %v, want > 0.0", score)
	}
}

// --- TestInventorySerialization (mirrors the oracle) ---

func TestListSpeakersIsJSONSerializable(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", strPtr("Speaker A"))
	svc.AddSample("a", []byte("a1"))
	svc.Enroll("b", nil)
	inventory := svc.List()
	if len(inventory) != 2 {
		t.Fatalf("List() has %d entries, want 2", len(inventory))
	}
	ids := map[string]bool{}
	for _, entry := range inventory {
		ids[entry.ID] = true
	}
	if !ids["a"] || !ids["b"] {
		t.Errorf("List() ids = %v, want {a b}", ids)
	}
	// Must serialize cleanly for the API layer (Task 12), with the oracle's
	// wire keys and created_at as a string.
	payload, err := json.Marshal(inventory)
	if err != nil {
		t.Fatalf("json.Marshal(inventory): %v", err)
	}
	var decoded []map[string]any
	if err := json.Unmarshal(payload, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	for _, entry := range decoded {
		for _, key := range []string{"speaker_id", "name", "sample_count", "created_at"} {
			if _, ok := entry[key]; !ok {
				t.Errorf("inventory entry missing key %q: %v", key, entry)
			}
		}
		if _, ok := entry["created_at"].(string); !ok {
			t.Errorf("created_at = %v, want string", entry["created_at"])
		}
	}
}

func TestListPreservesEnrollmentOrder(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("b", nil)
	svc.Enroll("a", nil)
	svc.Enroll("c", nil)
	inventory := svc.List()
	got := []string{}
	for _, entry := range inventory {
		got = append(got, entry.ID)
	}
	if strings.Join(got, ",") != "b,a,c" {
		t.Errorf("List() order = %v, want [b a c] (insertion order)", got)
	}
}

func TestIdentifyTieGoesToFirstEnrolled(t *testing.T) {
	// Two speakers with the identical embedding: strict ">" keeps the first
	// enrolled speaker as the best match.
	svc := makeService(t, 0.80)
	svc.Enroll("first", nil)
	svc.AddSample("first", []byte("a1"))
	svc.Enroll("second", nil)
	svc.AddSample("second", []byte("a1"))
	id, _, err := svc.Identify([]byte("a1"), nil)
	if err != nil {
		t.Fatalf("Identify error: %v", err)
	}
	if id == nil || *id != "first" {
		t.Errorf("Identify id = %v, want \"first\"", deref(id))
	}
}

// --- error paths ---

func TestAddSampleEmptyPCMErrors(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	ok, err := svc.AddSample("a", []byte{})
	if ok {
		t.Error("AddSample(empty) = true, want false")
	}
	if err == nil || err.Error() != "cannot embed an empty audio sample" {
		t.Errorf("AddSample(empty) error = %v, want \"cannot embed an empty audio sample\"", err)
	}
	// Unknown speaker keeps the oracle's ordering: membership check first.
	ok, err = svc.AddSample("nobody", []byte{})
	if ok || err != nil {
		t.Errorf("AddSample(nobody, empty) = (%v, %v), want (false, nil)", ok, err)
	}
	// Identify with samples present surfaces the same empty-PCM error.
	id, score, err := svc.Identify([]byte{}, nil)
	if id != nil || score != 0.0 {
		t.Errorf("Identify(empty) = (%v, %v), want (nil, 0.0)", deref(id), score)
	}
	if err == nil || err.Error() != "cannot embed an empty audio sample" {
		t.Errorf("Identify(empty) error = %v, want empty-sample error", err)
	}
}

func TestEmbedderErrorPropagates(t *testing.T) {
	svc := makeService(t, 0.80)
	svc.Enroll("a", nil)
	ok, err := svc.AddSample("a", []byte("not-in-table"))
	if ok || err == nil {
		t.Errorf("AddSample(unknown pcm) = (%v, %v), want (false, error)", ok, err)
	}
	id, score, err := svc.Identify([]byte("not-in-table"), nil)
	if id != nil || score != 0.0 || err == nil {
		t.Errorf("Identify(unknown pcm) = (%v, %v, %v), want (nil, 0.0, error)", deref(id), score, err)
	}
}

func TestNilEmbedderIsNotWiredState(t *testing.T) {
	svc := New(nil, 0.80)
	// Enrolment and inventory need no embedder.
	if !svc.Enroll("a", nil) {
		t.Fatal("Enroll with nil embedder = false, want true")
	}
	if len(svc.List()) != 1 {
		t.Fatalf("List with nil embedder = %d entries, want 1", len(svc.List()))
	}
	// Zero enrollments still short-circuits without the embedder.
	id, score, err := New(nil, 0.80).Identify([]byte("a1"), nil)
	if id != nil || score != 0.0 || err != nil {
		t.Errorf("Identify on empty store with nil embedder = (%v, %v, %v), want (nil, 0.0, nil)", deref(id), score, err)
	}
	// Embedding paths surface the not-configured error (the API maps a
	// mid-enroll one to 500 + rollback, not 503).
	ok, err := svc.AddSample("a", []byte("a1"))
	if ok || err != ErrEmbedderNotConfigured {
		t.Errorf("AddSample with nil embedder = (%v, %v), want (false, ErrEmbedderNotConfigured)", ok, err)
	}
	id, score, err = svc.Identify([]byte("a1"), nil)
	if id != nil || score != 0.0 || err != ErrEmbedderNotConfigured {
		t.Errorf("Identify with nil embedder = (%v, %v, %v), want (nil, 0.0, ErrEmbedderNotConfigured)", deref(id), score, err)
	}
}

func TestNewRejectsInvalidThreshold(t *testing.T) {
	for _, bad := range []float64{0.0, -0.5, 1.01, math.NaN()} {
		func() {
			defer func() {
				if r := recover(); r == nil {
					t.Errorf("New(embedder, %v) did not panic, want panic (threshold must be in (0,1])", bad)
				}
			}()
			New(tableEmbedder(nil), bad)
		}()
	}
	// The boundary 1.0 is valid (config allows (0,1]).
	if svc := New(tableEmbedder(nil), 1.0); svc.AcceptThreshold() != 1.0 {
		t.Errorf("AcceptThreshold() = %v, want 1.0", svc.AcceptThreshold())
	}
}

// --- CosineSimilarity edge cases ---

func TestCosineSimilarityEdges(t *testing.T) {
	tests := []struct {
		name string
		a, b []float32
		want float64
	}{
		{"identical unit vectors", voiceA1, voiceA1, 1.0},
		{"orthogonal", voiceA1, voiceB1, 0.0},
		{"anti-parallel", voiceA1, voiceNeg, -1.0},
		{"zero norm a", []float32{0, 0, 0}, voiceA1, 0.0},
		{"zero norm b", voiceA1, []float32{0, 0, 0}, 0.0},
		{"empty", nil, nil, 0.0},
		{"length mismatch", voiceA1, []float32{1, 0}, 0.0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := CosineSimilarity(tc.a, tc.b)
			if math.Abs(got-tc.want) > 1e-6 {
				t.Errorf("CosineSimilarity(%v, %v) = %v, want %v", tc.a, tc.b, got, tc.want)
			}
		})
	}
}

// --- Review Focus #5 ---

// TestService_ConcurrentEnrollIdentify_NoRace runs 8 goroutines
// enrolling/adding/removing speakers while 8 goroutines identify against the
// same store. Under -race this fails if any map, profile, or embedding slice
// is read or written without the service mutex; without the lock it is also
// the deadlock/lost-update surface (enrolment order vs. profile visibility).
func TestService_ConcurrentEnrollIdentify_NoRace(t *testing.T) {
	svc := New(tableEmbedder(nil), 0.80)
	// Pre-enrol a baseline so identify always has mean embeddings to score.
	svc.Enroll("seed", nil)
	svc.AddSample("seed", []byte("hold_a"))

	const workers = 8
	const mutateIters = 50
	const identifyIters = 200

	var wg sync.WaitGroup
	var identifyErrs atomic.Int64
	var mutated atomic.Int64

	// 8 mutate goroutines: enrol, add samples, remove, list.
	for g := 0; g < workers; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < mutateIters; i++ {
				id := fmt.Sprintf("spk-%d", (g*mutateIters+i)%12)
				if svc.Enroll(id, nil) {
					mutated.Add(1)
				}
				// (false, nil) is legitimate here: another goroutine may have
				// removed the speaker between Enroll and AddSample. Only an
				// error would signal a broken store.
				if _, err := svc.AddSample(id, []byte("a1")); err != nil {
					t.Errorf("concurrent AddSample(%s) error: %v", id, err)
					return
				}
				if i%7 == 0 {
					svc.Remove(fmt.Sprintf("spk-%d", i%12))
				}
				_ = svc.List()
			}
		}(g)
	}

	// 8 identify goroutines against the concurrently-mutating store.
	for g := 0; g < workers; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < identifyIters; i++ {
				if _, _, err := svc.Identify([]byte("hold_a"), nil); err != nil {
					identifyErrs.Add(1)
				}
			}
		}()
	}

	wg.Wait()

	if identifyErrs.Load() != 0 {
		t.Errorf("%d concurrent Identify calls returned errors", identifyErrs.Load())
	}
	if mutated.Load() == 0 {
		t.Error("no concurrent enrollments succeeded; the race test never mutated the store")
	}
	// Store invariant after the storm: order slice and map agree exactly.
	svc.mu.Lock()
	defer svc.mu.Unlock()
	if len(svc.order) != len(svc.profiles) {
		t.Errorf("post-race store inconsistent: order=%d, profiles=%d", len(svc.order), len(svc.profiles))
	}
	for _, id := range svc.order {
		if _, ok := svc.profiles[id]; !ok {
			t.Errorf("post-race order references missing profile %q", id)
		}
	}
}

func strPtr(s string) *string { return &s }

func deref(s *string) any {
	if s == nil {
		return nil
	}
	return *s
}
