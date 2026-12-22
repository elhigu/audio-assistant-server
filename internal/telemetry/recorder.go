// Package telemetry records per-exchange latency/counter data for the
// Hermes voice streaming sender and serves it as API snapshots.
package telemetry

import (
	"sync"
	"time"
)

// RecordCap is the maximum number of finished records kept in the ring.
const RecordCap = 200

// Record is one exchange's telemetry. Outcome is "" while in flight, then
// the terminal outcome handed to Finish — the six-outcome vocabulary the
// llmrelay streamer produces: "completed" (the exchange's delivery
// finished — a terminal reply was delivered, OR delivery ended without a
// surfaced reply: the finalize poll's give-up paths return "completed"
// too — poll budget expired with the last status still non-terminal, or
// the poll was cancelled by shutdown), "failed" (terminal upstream
// error, a delivery suppressed to avoid blind-retrying a
// possibly-started run, finalize polls STILL erroring when the budget
// expired — the run's fate is unknown and its reply may never have
// surfaced — or a close parked behind a conflicting run that expired
// undelivered, outliving llm.parked_final_max_age_seconds),
// "abandoned" (exchange retired by a retrigger,
// sealed-backlog overflow, or a finalize poll reporting the run
// cancelled/interrupted), "filtered" (empty/fallback transcript closed
// it), "superseded" (a close parked behind a conflicting run was dropped
// because a newer close for the same device arrived before delivery), or
// "shutdown" (the shutdown sweep finished a still-open exchange, parked
// closes included). FirstOutputMS and TotalLatencyMS are -1 when the
// reply never arrived.
type Record struct {
	Mode             string    `json:"mode"`
	Device           string    `json:"device"`
	StartedAt        time.Time `json:"started_at"`
	FirstLockedMS    int64     `json:"first_locked_ms"`  // first locked word − started_at
	FirstSendMS      int64     `json:"first_send_ms"`    // first upstream send − started_at
	FirstOutputMS    int64     `json:"first_output_ms"`  // first terminal agent reply − started_at; -1 when never
	TotalLatencyMS   int64     `json:"total_latency_ms"` // finalized (speech_detected) → terminal reply; -1 when never
	Runs             int       `json:"runs"`
	Steers           int       `json:"steers"`
	Corrections      int       `json:"corrections"` // rollback count
	Sends            int       `json:"sends"`       // requests issued
	ApproxInputChars int       `json:"approx_input_chars"`
	Drops            int       `json:"drops"`
	Outcome          string    `json:"outcome"`

	// Unexported first-time bookkeeping; invisible to encoding/json.
	locked      bool
	sent        bool
	output      bool
	finalized   bool
	finalizedAt time.Time
	done        bool
}

// ModeAggregate summarizes the ring contents for one send-mode.
type ModeAggregate struct {
	Count                int     `json:"count"`
	MeanTotalLatencyMS   float64 `json:"mean_total_latency_ms"` // over records with TotalLatencyMS >= 0
	MeanFirstOutputMS    float64 `json:"mean_first_output_ms"`  // over records with FirstOutputMS >= 0
	MeanSteers           float64 `json:"mean_steers"`
	MeanApproxInputChars float64 `json:"mean_approx_input_chars"`
}

// Snapshot is the API-visible view: finished records newest-first plus
// per-mode aggregates computed from the ring at snapshot time.
type Snapshot struct {
	Records    []Record                 `json:"records"`    // newest first, at most RecordCap
	Aggregates map[string]ModeAggregate `json:"aggregates"` // keyed by mode; only modes seen
}

// Recorder is a concurrency-safe per-exchange telemetry recorder.
// A nil *Recorder is valid and disables telemetry (all methods no-op).
type Recorder struct {
	mu      sync.Mutex
	records []Record // finished records, oldest first, capped at RecordCap
	// speak- counters (outside Record/Snapshot — its JSON is pinned);
	// see IncrSpeak / MarkSynthLatency / SpeakCounters.
	speak          SpeakCounters
	speakSynths    int64
	speakLatencyMS float64
}

// NewRecorder returns an empty recorder.
func NewRecorder() *Recorder { return &Recorder{} }

// Begin opens the in-flight record for one exchange. The record joins
// the ring only when Finish is called.
func (r *Recorder) Begin(mode, device string, startedAt time.Time) *Record {
	if r == nil {
		return nil
	}
	return &Record{
		Mode:           mode,
		Device:         device,
		StartedAt:      startedAt,
		FirstOutputMS:  -1,
		TotalLatencyMS: -1,
	}
}

// MarkFirstLocked stamps the first locked word. Repeated calls are no-ops.
// Guard flags are only read while holding r.mu, so concurrent calls on the
// same record are race-free.
func (r *Recorder) MarkFirstLocked(rec *Record, at time.Time) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rec.locked {
		return
	}
	rec.locked = true
	rec.FirstLockedMS = at.Sub(rec.StartedAt).Milliseconds()
}

// MarkFirstSend stamps the first upstream send and its payload size.
// Repeated calls are no-ops.
func (r *Recorder) MarkFirstSend(rec *Record, at time.Time, chars int) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rec.sent {
		return
	}
	rec.sent = true
	rec.FirstSendMS = at.Sub(rec.StartedAt).Milliseconds()
	rec.ApproxInputChars = chars
}

// MarkOutput stamps the first terminal agent reply and, when the
// exchange was finalized, the total latency (finalized → reply).
func (r *Recorder) MarkOutput(rec *Record, at time.Time) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rec.output {
		return
	}
	rec.output = true
	rec.FirstOutputMS = at.Sub(rec.StartedAt).Milliseconds()
	if rec.finalized {
		rec.TotalLatencyMS = at.Sub(rec.finalizedAt).Milliseconds()
	}
}

// MarkFinalized stamps the TotalLatencyMS base (speech_detected).
// Only the first call takes effect.
func (r *Recorder) MarkFinalized(rec *Record, at time.Time) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rec.finalized {
		return
	}
	rec.finalized = true
	rec.finalizedAt = at
}

// Incr bumps a counter field: "runs" | "steers" | "corrections" |
// "sends" | "drops". Unknown fields are a no-op.
func (r *Recorder) Incr(rec *Record, field string) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	switch field {
	case "runs":
		rec.Runs++
	case "steers":
		rec.Steers++
	case "corrections":
		rec.Corrections++
	case "sends":
		rec.Sends++
	case "drops":
		rec.Drops++
	}
}

// Finish appends the record to the ring (newest last) with the given
// outcome and evicts the oldest when the cap is exceeded. Idempotent:
// only the first Finish per record has an effect.
func (r *Recorder) Finish(rec *Record, outcome string) {
	if r == nil || rec == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if rec.done {
		return
	}
	rec.done = true
	rec.Outcome = outcome
	r.records = append(r.records, *rec)
	if len(r.records) > RecordCap {
		r.records = r.records[len(r.records)-RecordCap:]
	}
}

// Snapshot returns a copy of the ring, newest first, plus per-mode
// aggregates computed from the ring contents.
func (r *Recorder) Snapshot() Snapshot {
	out := Snapshot{Records: []Record{}, Aggregates: map[string]ModeAggregate{}}
	if r == nil {
		return out
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	n := len(r.records)
	recs := make([]Record, n)
	for i, rec := range r.records {
		recs[n-1-i] = rec // newest first; struct copy isolates the caller
	}
	out.Records = recs

	type acc struct {
		count       int
		totalMS     float64
		totalCnt    int
		firstOutMS  float64
		firstOutCnt int
		steers      float64
		chars       float64
	}
	byMode := map[string]*acc{}
	for _, rec := range r.records {
		a := byMode[rec.Mode]
		if a == nil {
			a = &acc{}
			byMode[rec.Mode] = a
		}
		a.count++
		if rec.TotalLatencyMS >= 0 {
			a.totalMS += float64(rec.TotalLatencyMS)
			a.totalCnt++
		}
		a.steers += float64(rec.Steers)
		a.chars += float64(rec.ApproxInputChars)
		if rec.FirstOutputMS >= 0 {
			a.firstOutMS += float64(rec.FirstOutputMS)
			a.firstOutCnt++
		}
	}
	for mode, a := range byMode {
		agg := ModeAggregate{
			Count:                a.count,
			MeanSteers:           a.steers / float64(a.count),
			MeanApproxInputChars: a.chars / float64(a.count),
		}
		if a.totalCnt > 0 {
			agg.MeanTotalLatencyMS = a.totalMS / float64(a.totalCnt)
		}
		if a.firstOutCnt > 0 {
			agg.MeanFirstOutputMS = a.firstOutMS / float64(a.firstOutCnt)
		}
		out.Aggregates[mode] = agg
	}
	return out
}

// SpeakCounters are the speak-back (TTS) telemetry counters, deliberately
// OUTSIDE Snapshot/Record (its JSON is pinned). Exposed through
// Recorder.SpeakCounters() for the speak-back wiring; a nil *Recorder is
// valid and disables them.
type SpeakCounters struct {
	Spoken             int     `json:"spoken"`
	SkippedNoBlock     int     `json:"skipped_no_block"`
	SkippedSuperseded  int     `json:"skipped_superseded"`
	SkippedSynthError  int     `json:"skipped_synth_error"`
	MeanSynthLatencyMS float64 `json:"mean_synth_latency_ms"`
}

// IncrSpeak bumps a speak counter: "spoken" | "skipped_no_block" |
// "skipped_superseded" | "skipped_synth_error". Unknown fields are a
// no-op.
func (r *Recorder) IncrSpeak(field string) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	switch field {
	case "spoken":
		r.speak.Spoken++
	case "skipped_no_block":
		r.speak.SkippedNoBlock++
	case "skipped_superseded":
		r.speak.SkippedSuperseded++
	case "skipped_synth_error":
		r.speak.SkippedSynthError++
	}
}

// MarkSynthLatency folds one successful synthesis latency into the running
// mean.
func (r *Recorder) MarkSynthLatency(d time.Duration) {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.speakSynths++
	r.speakLatencyMS += float64(d.Milliseconds())
}

// SpeakCounters returns a copy of the speak-back counters.
func (r *Recorder) SpeakCounters() SpeakCounters {
	if r == nil {
		return SpeakCounters{}
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	out := r.speak
	if r.speakSynths > 0 {
		out.MeanSynthLatencyMS = r.speakLatencyMS / float64(r.speakSynths)
	}
	return out
}
