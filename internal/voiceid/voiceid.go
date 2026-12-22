// Package voiceid implements speaker enrollment and identification, the Go
// port of src/audio_server/services/voice_id.py.
//
// Design mirrors the oracle:
//
//   - one embedding vector per enrollment clip, produced by an injected
//     Embedder callable (pcm16 bytes -> float32 vector). A nil embedder is
//     the "not wired" state: enrollment and inventory still work, embedding
//     calls fail with ErrEmbedderNotConfigured. At the API, a mid-enroll
//     ErrEmbedderNotConfigured is a sample failure: 500 + profile rollback
//     (the oracle's enroll-failure contract). The 503 "speaker enrollment
//     unavailable" comes from the router's nil-VoiceID check (service not
//     wired at all), NOT from this error;
//   - per speaker, enrollment embeddings are averaged (mean embedding) on
//     each identification;
//   - identification scores a clip by cosine similarity against each mean
//     and accepts at accept_threshold (config validates speaker_id.
//     accept_threshold is in (0, 1], default 0.80);
//   - storage is in-memory, guarded by a single mutex so enrolment
//     mutation racing identification is race-free (Review Focus #5).
//
// Determinism beyond the Python original: profiles keep insertion order, so
// the strict ">" best-match scan (first enrolled wins ties) and List()
// ordering are reproducible despite Go's randomized map iteration.
package voiceid

import (
	"errors"
	"fmt"
	"math"
	"sync"
	"time"
)

// Embedder maps a PCM16LE audio payload to a speaker embedding vector.
// It is the injection seam: tests use a deterministic table, production
// (stretch) wires the ONNX resemblyzer export. A nil Embedder means "not
// wired" — embedding calls then fail with ErrEmbedderNotConfigured.
type Embedder func(pcm []byte) ([]float32, error)

// ErrEmbedderNotConfigured is returned by embedding paths when the service
// was constructed with a nil Embedder. The API layer surfaces it during
// enrollment as a 500 with profile rollback (internal/api enrollHandler:
// any mid-enroll AddSample failure rolls back); the enroll 503 is a
// separate, earlier check for a nil VoiceID service.
var ErrEmbedderNotConfigured = errors.New("voice id embedder not configured")

// errEmptySample mirrors the oracle embedder's ValueError for empty input.
var errEmptySample = errors.New("cannot embed an empty audio sample")

// Profile is an enrolled speaker and their embedding vectors.
type Profile struct {
	ID         string
	Name       *string
	CreatedAt  time.Time
	Embeddings [][]float32
}

// SpeakerInfo is the API-friendly, JSON-serializable inventory entry.
// Wire keys match the oracle's list_speakers() output (Task 12 contract).
type SpeakerInfo struct {
	ID          string    `json:"speaker_id"`
	Name        *string   `json:"name"`
	SampleCount int       `json:"sample_count"`
	CreatedAt   time.Time `json:"created_at"`
}

// Service enrolls speakers and identifies clips by embedding similarity.
// All methods are safe for concurrent use (Review Focus #5).
type Service struct {
	mu              sync.Mutex
	embedder        Embedder
	acceptThreshold float64

	// order records enrollment order so the strict ">" best-match scan and
	// List() are deterministic (ties go to the first enrolled speaker).
	order    []string
	profiles map[string]*Profile
}

// New builds a Service. acceptThreshold must be in (0, 1] — the config
// layer validates speaker_id.accept_threshold at load time, so an invalid
// value here is a programming error and panics (the oracle raises
// ValueError; New cannot return an error per the pinned signature).
// A nil embedder is allowed and marks the "not wired" state (embedding
// calls fail with ErrEmbedderNotConfigured; the API's enroll 503 is the
// router's separate nil-VoiceID check).
func New(embedder Embedder, acceptThreshold float64) *Service {
	if !(acceptThreshold > 0.0 && acceptThreshold <= 1.0) {
		panic(fmt.Sprintf("accept_threshold must be in (0, 1], got %v", acceptThreshold))
	}
	return &Service{
		embedder:        embedder,
		acceptThreshold: acceptThreshold,
		profiles:        make(map[string]*Profile),
	}
}

// AcceptThreshold returns the configured acceptance threshold.
func (s *Service) AcceptThreshold() float64 { return s.acceptThreshold }

// Enroll creates a speaker profile. It returns false if the speaker exists.
func (s *Service) Enroll(id string, name *string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.profiles[id]; exists {
		return false
	}
	s.profiles[id] = &Profile{ID: id, Name: name, CreatedAt: time.Now()}
	s.order = append(s.order, id)
	return true
}

// AddSample embeds one enrollment clip for a speaker. It returns false when
// the speaker is unknown (membership is checked first, mirroring the
// oracle). An empty PCM payload fails with "cannot embed an empty audio
// sample"; embedder failures propagate.
func (s *Service) AddSample(id string, pcm []byte) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	profile, exists := s.profiles[id]
	if !exists {
		return false, nil
	}
	if s.embedder == nil {
		return false, ErrEmbedderNotConfigured
	}
	if len(pcm) == 0 {
		return false, errEmptySample
	}
	embedding, err := s.embedder(pcm)
	if err != nil {
		return false, err
	}
	profile.Embeddings = append(profile.Embeddings, embedding)
	return true, nil
}

// Identify matches a clip against enrolled mean embeddings.
//
// Zero enrollments short-circuit to (nil, 0.0, nil) WITHOUT calling the
// embedder. Otherwise the clip is embedded and scored by cosine similarity
// against every profile mean in enrollment order; the best match uses strict
// ">" (first enrolled wins ties). A best score >= the effective threshold
// (acceptThreshold unless thresholdOverride is set) returns the speaker id;
// otherwise (nil, max(bestScore, 0.0), nil) — negative scores floor to 0.
func (s *Service) Identify(pcm []byte, thresholdOverride *float64) (*string, float64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.order) == 0 {
		return nil, 0.0, nil
	}
	if s.embedder == nil {
		return nil, 0.0, ErrEmbedderNotConfigured
	}
	if len(pcm) == 0 {
		return nil, 0.0, errEmptySample
	}
	embedding, err := s.embedder(pcm)
	if err != nil {
		return nil, 0.0, err
	}

	effectiveThreshold := s.acceptThreshold
	if thresholdOverride != nil {
		effectiveThreshold = *thresholdOverride
	}

	bestID := ""
	bestScore := -1.0
	found := false
	for _, id := range s.order {
		mean, ok := meanEmbedding(s.profiles[id].Embeddings)
		if !ok {
			// Profile without samples (or ragged embeddings) cannot match.
			continue
		}
		score := CosineSimilarity(embedding, mean)
		if score > bestScore {
			bestID, bestScore, found = id, score, true
		}
	}

	if found && bestScore >= effectiveThreshold {
		id := bestID
		return &id, bestScore, nil
	}
	if bestScore < 0.0 {
		bestScore = 0.0
	}
	return nil, bestScore, nil
}

// List returns the API-friendly inventory in enrollment order.
func (s *Service) List() []SpeakerInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]SpeakerInfo, 0, len(s.order))
	for _, id := range s.order {
		p := s.profiles[id]
		out = append(out, SpeakerInfo{
			ID:          p.ID,
			Name:        p.Name,
			SampleCount: len(p.Embeddings),
			CreatedAt:   p.CreatedAt,
		})
	}
	return out
}

// Remove deletes a speaker profile. It returns false when the speaker is
// unknown (idempotent-false, mirroring the oracle's pop-with-default).
func (s *Service) Remove(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.profiles[id]; !exists {
		return false
	}
	delete(s.profiles, id)
	for i, v := range s.order {
		if v == id {
			s.order = append(s.order[:i], s.order[i+1:]...)
			break
		}
	}
	return true
}

// CosineSimilarity computes the float32 cosine of two embedding vectors and
// widens the result to float64, mirroring the oracle's numpy float32 math:
// zero-length or length-mismatched vectors score 0.0, and any zero norm
// scores 0.0 (the oracle raises on ragged input; Go cannot, and mismatched
// dimensions are treated as non-matching).
func CosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0.0
	}
	var dot, sumA, sumB float32
	for i := range a {
		dot += a[i] * b[i]
		sumA += a[i] * a[i]
		sumB += b[i] * b[i]
	}
	if sumA == 0.0 || sumB == 0.0 {
		return 0.0
	}
	normA := float32(math.Sqrt(float64(sumA)))
	normB := float32(math.Sqrt(float64(sumB)))
	denom := normA * normB
	if denom == 0.0 {
		return 0.0
	}
	return float64(dot / denom)
}

// meanEmbedding averages the enrollment embeddings (float32 mean, matching
// the oracle's np.mean over a float32 stack). ok is false when there are no
// embeddings or they have ragged dimensions.
func meanEmbedding(embeddings [][]float32) (mean []float32, ok bool) {
	if len(embeddings) == 0 {
		return nil, false
	}
	n := len(embeddings[0])
	mean = make([]float32, n)
	for _, emb := range embeddings {
		if len(emb) != n {
			return nil, false
		}
		for i, v := range emb {
			mean[i] += v
		}
	}
	scale := float32(1.0) / float32(len(embeddings))
	for i := range mean {
		mean[i] *= scale
	}
	return mean, true
}
