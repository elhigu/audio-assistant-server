// Package speakback is the speak-back (TTS) orchestration: an agent_reply
// event → sayfence.Parse → StripWakePhrase → CHUNKED synthesize → playback
// enqueue (sentence chunks, one at a time: chunk 0 plays while chunk 1
// synthesizes — first audio no longer waits for the whole reply; chunk 0
// synthesizes at the latency-focused Steps, the later chunks at the
// higher-quality StepsRest, falling back to Steps when unset), publishing
// tts_spoken / tts_skipped events and telemetry counters. The
// anti-goal is absolute: an agent reply WITHOUT a well-formed non-empty
// [SAY] block is never spoken — it produces exactly one tts_skipped event.
//
// Concurrency: the bus handler (publisher goroutine) never blocks — it
// hands the event to a depth-8 worker channel (drop + Warn when full, the
// streamer's discipline). One worker goroutine synthesizes and enqueues;
// the playback queue's callbacks (OnStarted/OnSuperseded/OnFailed/OnPlayed) arrive on
// its worker and complete the item's event. Events are record-then-publish
// through the EventRecorder seam (nil-safe, like llmrelay's).
//
// Disabled (Enabled false) is an absolute no-op: Start does not subscribe
// and every entry point returns immediately.
package speakback

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/playback"
	"audioserver/internal/sayfence"
	"audioserver/internal/telemetry"
)

// queueDepth bounds the pending agent_reply events; a full queue drops
// (drop+Warn — synthesis loss is never worth blocking the bus).
const queueDepth = 8

// Synthesizer is the TTS seam (the *tts.Client's Synthesize method value):
// steps is the flow-matching step count for THIS chunk (<= 0 → the client's
// own default, omitted from the request).
type Synthesizer func(ctx context.Context, text string, steps int) ([]byte, int, error)

// EventRecorder is the recording seam for the tts_* events (the events
// Store satisfies it structurally); nil keeps bus-only publishing.
type EventRecorder interface {
	AddEvent(e events.Event)
}

// Config wires a Service. Synthesize may be nil only when Enabled is false.
type Config struct {
	Enabled    bool
	WakePhrase string
	Synthesize Synthesizer
	// Steps is the flow-matching step count for chunk 0 (the
	// latency-critical one); StepsRest the count for the chunks after
	// it (higher quality — they synthesize while earlier audio plays).
	// StepsRest 0/absent falls back to Steps; 0 passes the client's own
	// default through (request field omitted).
	Steps     int
	StepsRest int
	// SynthTimeout bounds ONE Synthesize call when > 0 — a cap tighter
	// than the tts client's own (clamped-up-to-120 s) timeout, so a hung
	// server fails the chunk early instead of stalling the worker. 0
	// (the default) leaves the client's timeout in charge; Stop's
	// cancellation applies either way.
	SynthTimeout  time.Duration
	Devices       map[string]config.DeviceConfig
	Recorder      *telemetry.Recorder
	Bus           *events.Bus
	EventRecorder EventRecorder
}

// pendingItem is the event context a queued playback carries until its
// terminal outcome (played / superseded / failed). A multi-chunk utterance
// emits its tts_* events ONCE, from the FINAL chunk's item only: the
// non-final chunks are internal (silent outcomes), and fullText/totalBytes
// carry the whole utterance's text and byte count for that one event.
type pendingItem struct {
	id        string
	device    string
	label     string
	text      string // the chunk's own text
	bytes     int    // the chunk's own byte count
	enqueued  time.Time
	final     bool
	fullText  string // whole utterance (final item only)
	totalByte int    // whole utterance (final item only)
	// uss is the utterance's shared playback_started state (nil only for
	// items not built by handle()); every chunk of one utterance carries
	// the SAME pointer, released with its last pendingItem.
	uss *utterStart
}

// utterStart is the per-utterance state behind the ONE playback_started
// event: t0 is the agent_reply event's publish timestamp (handle() start
// for a zero-Timestamp event), tEnq the FIRST chunk's
// Enqueue, started guards the single emit. The timestamps are written by
// the speakback worker BEFORE the first Enqueue (happens-before every
// OnStarted read); started is an atomic compare-and-swap so the guard
// holds exactly once per utterance no matter which chunk's device handoff
// fires OnStarted first.
type utterStart struct {
	t0      time.Time
	tEnq    time.Time
	started atomic.Bool
}

// Service orchestrates the speak-back flow.
type Service struct {
	cfg  Config
	q    *playback.Queue
	in   chan events.Event
	stop chan struct{}
	done chan struct{}

	// synthCtx is the cancellation seam for in-flight Synthesize calls:
	// a hung TTS server must not hold Stop (and the join below it) for
	// the client's whole clamped timeout. synthCancel fires in Stop.
	synthCtx    context.Context
	synthCancel context.CancelFunc

	mu      sync.Mutex
	pending map[string]pendingItem
	nextID  int
	started bool

	// Telegram mirror (see telegram.go): per-device pending spoken text,
	// flushed once per exchange (wakeword_detected / shutdown).
	tg        TelegramSender
	tgEnabled bool
	tgMu      sync.Mutex
	tgPending map[string]string

	// genMu guards gens (per-device supersede generation, bumped in
	// onBus on every agent_reply): handle() re-reads it before each
	// chunk's synthesis and abandons the remainder when it advanced —
	// a newer reply supersedes mid-utterance.
	genMu sync.Mutex
	gens  map[string]*atomic.Uint64

	// speaking counts utterances whose audio is enqueued and not yet
	// terminal (the FIRST chunk's Enqueue → the final chunk's terminal
	// callback, or an abandon/skip after it): the gate holds the mic
	// closed across the synthesis GAPS between chunks, which the queue's
	// Active() alone cannot see. NOT from handle() start — a slow or hung
	// first synthesis has no audio to protect yet, and muting every
	// device for the whole call would deafen the wake word.
	speaking atomic.Int64
}

// maxChunks caps the per-utterance chunk count; leftovers merge into the
// last chunk (a pathological one-sentence reply stays ONE chunk —
// behavior identical to the pre-chunking path).
const maxChunks = 8

// sentenceEndRune is a chunk boundary kept with its sentence (Finnish and
// English sentence enders plus the em-dash pause).
func sentenceEndRune(r rune) bool {
	switch r {
	case '.', '!', '?', '…', '—':
		return true
	}
	return false
}

// sentenceAbbrevs are tokens whose trailing dot never ends a sentence:
// Finnish abbreviations ("n." for noin, "esim." for esimerkiksi, …) and
// common Latin honorifics/short forms. The check lowercases, so any
// capitalisation matches.
var sentenceAbbrevs = map[string]bool{
	"esim.": true, "n.": true, "mm.": true, "ns.": true, "jne.": true,
	"dr.": true, "mr.": true, "mrs.": true, "e.g.": true, "i.e.": true,
}

// sentenceBoundary reports whether the ender run ending at runes[i] closes
// a sentence chunk: only when the run is followed by end of text or
// whitespace — never inside numbers, dates or domain names ("21.5",
// "12.30", "17.12.2026", "example.com" would otherwise be synthesized as
// separate fragments) — never between two digits (a "5. 12" span reads as
// one number, not two sentences), never after a digit before a lowercase
// word (a Finnish long date writes "17. joulukuuta"), and never on a
// known abbreviation ("n.", "Dr.").
func sentenceBoundary(runes []rune, i int) bool {
	if i+1 >= len(runes) {
		return true // end of text always closes
	}
	if !unicode.IsSpace(runes[i+1]) {
		return false // mid-token: "21.5", "example.com"
	}
	// The token the ender run sits in ("n.", "e.g.", "kerroksessa.") — an
	// abbreviation token never closes a sentence. Leading punctuation (a
	// bracket or quote: "(esim.", "\"n.") is not part of the abbreviation,
	// so the lookup skips it.
	t := i
	for t >= 0 && !unicode.IsSpace(runes[t]) {
		t--
	}
	tok := runes[t+1 : i+1]
	for len(tok) > 0 && unicode.IsPunct(tok[0]) {
		tok = tok[1:]
	}
	if sentenceAbbrevs[strings.ToLower(string(tok))] {
		return false
	}
	// Walk back over the ender run to the rune before it, and forward over
	// whitespace to the next content rune.
	j := i
	for j > 0 && sentenceEndRune(runes[j-1]) {
		j--
	}
	prevDigit := j > 0 && unicode.IsDigit(runes[j-1])
	k := i + 1
	for k < len(runes) && unicode.IsSpace(runes[k]) {
		k++
	}
	if prevDigit && k < len(runes) && unicode.IsDigit(runes[k]) {
		return false // one number span: "5. 12"
	}
	if prevDigit && k < len(runes) && unicode.IsLower(runes[k]) {
		return false // Finnish long date: "17. joulukuuta"
	}
	return true
}

// nonSpaceLen counts the non-space runes of s.
func nonSpaceLen(s string) int {
	n := 0
	for _, r := range s {
		if r != ' ' && r != '\t' && r != '\n' && r != '\r' {
			n++
		}
	}
	return n
}

// splitSentences splits text into sentence chunks for chunked synthesis:
// boundaries at . ! ? … — (the delimiter stays with its sentence) ONLY
// where the ender run is followed by whitespace or end of text, never
// between two digits, never after a digit before a lowercase word (a
// Finnish long date "17. joulukuuta"), and never on a known abbreviation
// ("n.", "Dr.") — numbers ("21.5", "12.30"), Finnish dotted dates
// ("17.12.2026") and domain names ("example.com") stay in ONE chunk.
// Fragments shorter than 3 non-space runes merge into a neighbor (no text
// is ever dropped), and the chunk count is capped at maxChunks with the
// overflow merged into the last chunk. Concatenating the chunks with single
// spaces reproduces the (trimmed) input for normal punctuation. Empty text
// yields no chunks — the caller's no-say path stays untouched.
func splitSentences(text string) []string {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	var raw []string
	var cur strings.Builder
	runes := []rune(text)
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		cur.WriteRune(r)
		if sentenceEndRune(r) {
			// Consecutive enders (".—") stay in the SAME chunk.
			for i+1 < len(runes) && sentenceEndRune(runes[i+1]) {
				i++
				cur.WriteRune(runes[i])
			}
			// A mid-token ender ("21.5", "example.com") or a digit-
			// flanked one ("5. 12") does NOT close a chunk.
			if !sentenceBoundary(runes, i) {
				continue
			}
			if c := strings.TrimSpace(cur.String()); c != "" {
				raw = append(raw, c)
			}
			cur.Reset()
		}
	}
	if c := strings.TrimSpace(cur.String()); c != "" {
		raw = append(raw, c)
	}
	// Merge short fragments into a neighbor (previous preferred).
	var merged []string
	for _, c := range raw {
		if len(merged) > 0 && nonSpaceLen(c) < 3 {
			merged[len(merged)-1] += " " + c
			continue
		}
		merged = append(merged, c)
	}
	if len(merged) > 1 && nonSpaceLen(merged[0]) < 3 {
		merged[1] = merged[0] + " " + merged[1]
		merged = merged[1:]
	}
	// Cap: everything from maxChunks-1 on merges into that last chunk.
	if len(merged) > maxChunks {
		merged = append(merged[:maxChunks-1], strings.Join(merged[maxChunks-1:], " "))
	}
	return merged
}

// generation returns the device's supersede generation pointer (created on
// first use).
func (s *Service) generation(deviceID string) *atomic.Uint64 {
	s.genMu.Lock()
	defer s.genMu.Unlock()
	if s.gens == nil {
		s.gens = map[string]*atomic.Uint64{}
	}
	g, ok := s.gens[deviceID]
	if !ok {
		g = &atomic.Uint64{}
		s.gens[deviceID] = g
	}
	return g
}

// Speaking reports whether an utterance's audio is enqueued and not yet
// terminal (first enqueue → the final chunk's terminal callback): the
// half-duplex gate holds the mic closed across the inter-chunk synthesis
// gaps the queue cannot see. It is FALSE while the first chunk is still
// synthesizing — no audio exists to protect, and the wake word stays live.
func (s *Service) Speaking() bool { return s.speaking.Load() > 0 }

// New builds the Service (no goroutines yet; Start subscribes and runs).
func New(cfg Config) *Service {
	s := &Service{
		cfg:     cfg,
		in:      make(chan events.Event, queueDepth),
		stop:    make(chan struct{}),
		done:    make(chan struct{}),
		pending: map[string]pendingItem{},
	}
	s.synthCtx, s.synthCancel = context.WithCancel(context.Background())
	return s
}

// SetQueue attaches the playback queue. The server wires it BEFORE Start
// (the queue's callbacks cannot fire before an Enqueue, which needs the
// queue anyway).
func (s *Service) SetQueue(q *playback.Queue) { s.q = q }

// Start subscribes to the bus and starts the worker. No-op when disabled
// or already started.
func (s *Service) Start() {
	if !s.cfg.Enabled || s.started || s.cfg.Synthesize == nil || s.q == nil {
		return
	}
	s.started = true
	s.cfg.Bus.Subscribe(s.onBus)
	go s.run()
}

// Stop shuts the worker down (join bounded by the queue's own Stop — the
// caller stops the queue around it). Idempotent.
func (s *Service) Stop(ctx context.Context) error {
	if !s.started {
		return nil
	}
	close(s.stop)
	// Abort any in-flight Synthesize: the worker cannot reach its stop
	// channel while the call is blocked, and the client's own timeout can
	// run up to 120 s (clamped up).
	s.synthCancel()
	select {
	case <-s.done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// onBus is the bus handler: agent_reply (and, when the Telegram mirror is
// attached, wakeword_detected as the exchange-close signal) events only,
// never blocking.
func (s *Service) onBus(e events.Event) {
	if !s.started {
		return
	}
	switch e.EventType {
	case "agent_reply":
		// Bump the device's supersede generation BEFORE the event is
		// queued: a handle() still synthesizing an older utterance sees
		// the advance before its next chunk and abandons the remainder.
		s.generation(e.DeviceID).Add(1)
	case "wakeword_detected":
		if !s.tgEnabled {
			return
		}
	default:
		return
	}
	select {
	case s.in <- e:
	default:
		slog.Warn("speakback: reply queue full; dropping agent reply",
			"device", e.DeviceID)
	}
}

func (s *Service) run() {
	defer close(s.done)
	defer s.flushAllTelegram()
	for {
		select {
		case e := <-s.in:
			s.handle(e)
		case <-s.stop:
			return
		}
	}
}

// handle is one queued event: a wakeword_detected closes the device's
// Telegram exchange (flush its pending text); an agent reply runs the
// fence → strip → CHUNKED synthesize → enqueue flow. The text is split
// into sentence chunks and each chunk is synthesized then enqueued as it
// is ready, so chunk 0 plays while chunk 1 synthesizes; the utterance's
// tts_* events fire ONCE, from the final chunk's outcome. The first chunk
// reaching the output device additionally emits ONE playback_started
// event (latency metadata: intake→device, enqueue→device) — the blind
// window between agent_reply and audible speech, readable off the event
// line.
func (s *Service) handle(e events.Event) {
	if e.EventType == "wakeword_detected" {
		s.flushTelegram(e.DeviceID)
		return
	}
	// The utterance's playback_started state: t0 is the first_audio_ms
	// baseline — the agent_reply event's OWN publish timestamp, so the
	// latency reads true even when this utterance waited behind a longer
	// one in the serial worker queue (a zero-Timestamp event falls back
	// to handle() start). Every chunk's pendingItem shares it.
	t0 := e.Timestamp
	if t0.IsZero() {
		t0 = time.Now()
	}
	uss := &utterStart{t0: t0}
	var reply string
	if e.Transcription != nil {
		reply = *e.Transcription
	}
	blocks, ok := sayfence.Parse(reply)
	if !ok {
		// D4: the skip carries a bounded preview of the reply, so the
		// event (and the TUI row) answers "what did the agent actually
		// say" without a log dive — a [LOG]-line reply is now visible
		// as exactly that.
		s.skippedReply(e.DeviceID, "no-say-block", reply)
		return
	}
	text := strings.Join(sayfence.StripWakePhrase(blocks, s.cfg.WakePhrase), " ")
	if text == "" {
		s.skipped(e.DeviceID, "empty-after-wake-strip")
		return
	}
	s.recordTelegramText(e.DeviceID, text)

	// gateHeld: this utterance's hold on the half-duplex gate. It closes
	// at the FIRST enqueue — audio available for playback — and stays
	// held across the synthesis gaps BETWEEN chunks (the queue's Active()
	// alone cannot see them). A slow or hung FIRST synthesis must not
	// deafen every device: no audio exists yet, so the gate is open.
	gateHeld := false
	gen := s.generation(e.DeviceID)
	got := gen.Load()
	chunks := splitSentences(text)
	label := Label(s.cfg.Devices, e.DeviceID)

	s.mu.Lock()
	s.nextID++
	base := s.nextID
	s.mu.Unlock()

	// The utterance's supersede CLASS: its chunks share the device key
	// (a newer reply's first enqueue drops this utterance's ENTIRE
	// queued backlog at once — the pre-chunking behavior) but never drop
	// EACH OTHER (the serial queue legitimately holds several chunks of
	// one utterance while an earlier chunk plays — synthesis routinely
	// outpaces playback).
	class := fmt.Sprintf("tts-%d", base)

	totalBytes := 0
	for k, chunk := range chunks {
		// Superseded mid-utterance: a newer agent_reply bumped the
		// generation (onBus) — abandon the remainder. The already-queued
		// chunks are QUEUED (not started) and the newer reply's first
		// enqueue drops them (every chunk carries the device supersede
		// key; dropped NON-FINAL items are silent in OnSuperseded); this
		// ONE tts_skipped{superseded} covers the abandoned remainder —
		// an abandoned utterance never enqueues its final chunk, so the
		// enqueue-drop path cannot emit a second event. No double-emit.
		if gen.Load() != got {
			// Only an utterance that already enqueued audio holds a gate
			// slot (an abandon before the first enqueue never took one).
			if gateHeld {
				s.speaking.Add(-1)
			}
			s.cfg.Recorder.IncrSpeak("skipped_superseded")
			s.skippedAt(e.DeviceID, label, "superseded")
			return
		}
		steps := s.cfg.Steps
		if k > 0 && s.cfg.StepsRest > 0 {
			// Later chunks synthesize at the higher-quality step count
			// while the earlier audio plays; StepsRest unset (0) falls
			// back to Steps.
			steps = s.cfg.StepsRest
		}
		start := time.Now()
		// Synthesis runs on the service's cancellable context (Stop
		// aborts a hung call); a configured SynthTimeout tightens it
		// further per chunk when set. The per-chunk timer is released
		// right after the call — deferring inside the loop would keep
		// every chunk's timer alive until handle() returns.
		synthCtx := s.synthCtx
		var cancel context.CancelFunc
		if to := s.cfg.SynthTimeout; to > 0 {
			synthCtx, cancel = context.WithTimeout(s.synthCtx, to)
		}
		pcm, rate, err := s.cfg.Synthesize(synthCtx, chunk, steps)
		if cancel != nil {
			cancel()
		}
		if err != nil {
			if errors.Is(err, context.Canceled) && s.synthCtx.Err() != nil {
				// Stop cancelled this call: a shutdown, not a synthesis
				// failure — record nothing, publish nothing. The gate
				// slot (if this utterance already enqueued audio) is
				// released: every path that takes the gate releases it,
				// shutdown included.
				if gateHeld {
					s.speaking.Add(-1)
				}
				return
			}
			if gateHeld {
				s.speaking.Add(-1)
			}
			s.cfg.Recorder.IncrSpeak("skipped_synth_error")
			s.skippedAt(e.DeviceID, label, "synth-error")
			return
		}
		if k == 0 {
			// First-chunk latency — the user-perceived delay from reply
			// to first audio (the field keeps its name; the semantic is
			// per-utterance first chunk, not whole-text).
			s.cfg.Recorder.MarkSynthLatency(time.Since(start))
		}

		// The engine answers at its native rate — Supertonic 3 emits 44.1 kHz
		// WAV, which IS playback.SpeakerRate, so the resample below is IDENTITY
		// on the primary path (no linear-interpolation decimation of the
		// engine's audio: the old 24 kHz target aliased everything above
		// 12 kHz, metallic speech). A raw-PCM fallback body (DefaultSampleRate,
		// 24 kHz) UPSAMPLES, where linear interpolation is artifact-tolerant.
		pcm = playback.ResamplePCM16(pcm, rate, playback.SpeakerRate)
		totalBytes += len(pcm)

		final := k == len(chunks)-1
		item := pendingItem{
			id:        fmt.Sprintf("tts-%d-%d", base, k),
			device:    e.DeviceID,
			label:     label,
			text:      chunk,
			bytes:     len(pcm),
			enqueued:  time.Now(),
			final:     final,
			fullText:  text,
			totalByte: totalBytes,
			uss:       uss,
		}
		s.mu.Lock()
		s.pending[item.id] = item
		s.mu.Unlock()
		// EVERY chunk carries the per-device supersede key AND the
		// utterance's class: a newer reply's first enqueue drops this
		// utterance's ENTIRE queued backlog at once (stale non-final
		// chunks never head-of-line-block the newer reply's audio),
		// while this utterance's own enqueues never drop each other
		// (same class). Accounting stays one-event-per-utterance:
		// dropped NON-FINAL chunks are silent (OnSuperseded's final-only
		// rule), so the ONE tts_skipped{superseded} comes from the
		// abandon path (final never enqueued) or the final chunk's own
		// supersede (final enqueued) — never both.
		if k == 0 {
			// The queue_ms baseline: the FIRST chunk's Enqueue moment.
			uss.tEnq = time.Now()
		}
		if !gateHeld {
			// The gate closes HERE — at the first enqueued audio — and
			// holds across the gaps until the utterance's terminal.
			gateHeld = true
			s.speaking.Add(1)
		}
		s.q.Enqueue(playback.Item{
			ID:             item.id,
			DeviceID:       item.device,
			Text:           item.text,
			PCM:            pcm,
			Rate:           playback.SpeakerRate,
			SupersedeKey:   e.DeviceID,
			SupersedeClass: class,
		})
	}
}

// OnStarted is the playback queue's device-handoff callback (fired
// immediately before Play): the FIRST item of an utterance to reach the
// device publishes ONE playback_started event — the latency line from
// the agent_reply's publish timestamp to first audio at the speaker
// (first_audio_ms = t0→start, queue_ms = first Enqueue→start). Later chunks of the same
// utterance stay silent; an utterance superseded before any Play emits
// nothing (its audio never started). The event keeps the tts_* one-event
// discipline: exactly one row per utterance on the timeline.
func (s *Service) OnStarted(id string) {
	if !s.started {
		return
	}
	s.mu.Lock()
	p, ok := s.pending[id]
	s.mu.Unlock()
	if !ok || p.uss == nil || !p.uss.started.CompareAndSwap(false, true) {
		return
	}
	now := time.Now()
	s.publish(events.Event{
		EventType: "playback_started",
		Timestamp: now,
		DeviceID:  p.device,
		Metadata: map[string]any{
			"device_label":   p.label,
			"item_id":        id,
			"first_audio_ms": int(now.Sub(p.uss.t0).Milliseconds()),
			"queue_ms":       int(now.Sub(p.uss.tEnq).Milliseconds()),
		},
	})
}

// OnSuperseded is the playback queue's supersede callback. A newer reply's
// first enqueue reports the old utterance's ENTIRE queued backlog in one
// call; only the FINAL item emits tts_skipped{reason:superseded} + its
// counter (the non-final chunks are internal — silent), so each superseded
// utterance emits exactly ONE event — except when the abandon path already
// emitted one, in which case that utterance's backlog is all non-final and
// this call stays silent (no double-emit).
func (s *Service) OnSuperseded(ids []string) {
	if !s.started {
		return
	}
	for _, id := range ids {
		if p, ok := s.take(id); ok && p.final {
			s.speaking.Add(-1)
			s.cfg.Recorder.IncrSpeak("skipped_superseded")
			s.skippedEvent(p, "superseded")
		}
	}
}

// OnFailed is the playback queue's failure callback: tts_skipped with the
// play error surfaced (metadata "error"; the device label rides along) —
// reported once per utterance, from the final chunk only.
func (s *Service) OnFailed(id string, err error) {
	if !s.started {
		return
	}
	if p, ok := s.take(id); ok && p.final {
		s.speaking.Add(-1)
		s.publish(events.Event{
			EventType:     "tts_skipped",
			Timestamp:     time.Now(),
			DeviceID:      p.device,
			Transcription: nil,
			Metadata: map[string]any{
				"reason":       "play-error",
				"device_label": p.label,
				"error":        err.Error(),
			},
		})
	}
}

// OnPlayed is the playback queue's completion callback: the final chunk's
// completion emits tts_spoken ONCE with the FULL utterance text, device
// label and total byte count; the "spoken" counter bumps. Non-final
// chunks just release the gate slot.
func (s *Service) OnPlayed(id string) {
	if !s.started {
		return
	}
	if p, ok := s.take(id); ok {
		if !p.final {
			return
		}
		s.speaking.Add(-1)
		s.cfg.Recorder.IncrSpeak("spoken")
		text := p.fullText
		s.publish(events.Event{
			EventType:     "tts_spoken",
			Timestamp:     time.Now(),
			DeviceID:      p.device,
			Transcription: &text,
			Metadata: map[string]any{
				"device_label": p.label,
				"bytes":        p.totalByte,
			},
		})
	}
}

// skipped publishes one tts_skipped event (pre-enqueue outcomes carry no
// pending item).
func (s *Service) skipped(deviceID, reason string) {
	s.publishSkip(deviceID, Label(s.cfg.Devices, deviceID), reason, "")
}

// skippedReply is skipped plus a bounded one-line preview of the skipped
// reply (D4): event METADATA, never an error string — the body-free error
// rule is untouched.
func (s *Service) skippedReply(deviceID, reason, reply string) {
	s.publishSkip(deviceID, Label(s.cfg.Devices, deviceID), reason, previewOfReply(reply))
}

func (s *Service) skippedAt(deviceID, label, reason string) {
	s.publishSkip(deviceID, label, reason, "")
}

// publishSkip emits one tts_skipped event; a non-empty preview rides the
// metadata alongside the reason.
func (s *Service) publishSkip(deviceID, label, reason, preview string) {
	switch reason {
	case "no-say-block", "empty-after-wake-strip":
		s.cfg.Recorder.IncrSpeak("skipped_no_block")
	}
	md := map[string]any{
		"reason":       reason,
		"device_label": label,
	}
	if preview != "" {
		md["preview"] = preview
	}
	s.publish(events.Event{
		EventType: "tts_skipped",
		Timestamp: time.Now(),
		DeviceID:  deviceID,
		Metadata:  md,
	})
}

// previewRunes bounds the tts_skipped preview to this many runes.
const previewRunes = 80

// previewOfReply renders reply as ONE line of at most previewRunes runes
// (whitespace collapsed; an ellipsis marks truncation) for tts_skipped
// metadata.
func previewOfReply(reply string) string {
	line := strings.Join(strings.Fields(reply), " ")
	if runes := []rune(line); len(runes) > previewRunes {
		return string(runes[:previewRunes]) + "…"
	}
	return line
}

func (s *Service) skippedEvent(p pendingItem, reason string) {
	s.skippedAt(p.device, p.label, reason)
}

// publish records then publishes (the evrec discipline: a synchronous bus
// handler already sees the event in the store; nil recorder = bus-only).
func (s *Service) publish(e events.Event) {
	if s.cfg.EventRecorder != nil {
		s.cfg.EventRecorder.AddEvent(e)
	}
	s.cfg.Bus.Publish(e)
}

// take removes and returns a pending item.
func (s *Service) take(id string) (pendingItem, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[id]
	delete(s.pending, id)
	return p, ok
}

// Label renders a device's display label from the devices: metadata map:
// "name · location" when both are set, the name alone when only it is,
// and the raw id for unknown or label-less entries (never a crash).
func Label(devices map[string]config.DeviceConfig, deviceID string) string {
	d, ok := devices[deviceID]
	if !ok || d.Name == "" {
		return deviceID
	}
	if d.Location != "" {
		return d.Name + " · " + d.Location
	}
	return d.Name
}
