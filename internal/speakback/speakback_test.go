package speakback

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode"
	"unicode/utf8"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/playback"
	"audioserver/internal/telemetry"
	"audioserver/internal/tts"
)

// fakeSpeaker is the hardware-free Speaker double (playback never sees
// portaudio in tests).
type fakeSpeaker struct {
	mu          sync.Mutex
	played      [][]byte
	playedRates []int
	blockCh     chan struct{}
	started     chan struct{} // closed on the first Play entry
	startOnce   sync.Once
}

func (f *fakeSpeaker) Open() error { return nil }
func (f *fakeSpeaker) Close()      {}

func (f *fakeSpeaker) Play(ctx context.Context, pcm []byte, rate int) error {
	if f.started != nil {
		f.startOnce.Do(func() { close(f.started) })
	}
	if f.blockCh != nil {
		select {
		case <-f.blockCh:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	f.mu.Lock()
	f.played = append(f.played, pcm)
	f.playedRates = append(f.playedRates, rate)
	f.mu.Unlock()
	return nil
}

func (f *fakeSpeaker) firstRate() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.playedRates) == 0 {
		return 0
	}
	return f.playedRates[0]
}

func (f *fakeSpeaker) got() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.played)
}

// rec records published events (the eventRecorder pattern).
type rec struct {
	mu     sync.Mutex
	events []events.Event
}

func (r *rec) AddEvent(e events.Event) {
	r.mu.Lock()
	r.events = append(r.events, e)
	r.mu.Unlock()
}

func (r *rec) ofType(typ string) []events.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []events.Event
	for _, e := range r.events {
		if e.EventType == typ {
			out = append(out, e)
		}
	}
	return out
}

func (r *rec) waitFor(t *testing.T, typ string) events.Event {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		if got := r.ofType(typ); len(got) > 0 {
			return got[0]
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %q (have %d events)", typ, len(r.events))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

type harness struct {
	svc  *Service
	bus  *events.Bus
	rec  *rec
	sp   *fakeSpeaker
	trk  *telemetry.Recorder
	syns *synthSpy
}

// synthSpy records synthesis calls and answers with pinned PCM. rate == 0
// resolves to 24000 (the raw-PCM fallback rate — an UPSAMPLE to the
// speaker's 44100) and pcm == nil to "0123" (the existing pins); a test may
// override both to simulate the native engine rate (Supertonic: 44100, an
// IDENTITY resample at playback.SpeakerRate).
type synthSpy struct {
	mu      sync.Mutex
	calls   int
	texts   []string // the synthesized text, in call order
	steps   []int    // the per-chunk steps argument, in call order
	latency time.Duration
	err     error
	rate    int
	pcm     []byte
	// hook runs at the START of each synthesis call (call is 1-based);
	// tests use it to block inside a chunk's synthesis (generation-abort
	// and inter-chunk-gap scenarios).
	hook func(call int)
}

func (s *synthSpy) synthesize(ctx context.Context, text string, steps int) ([]byte, int, error) {
	s.mu.Lock()
	s.calls++
	s.texts = append(s.texts, text)
	s.steps = append(s.steps, steps)
	n := s.calls
	rate, pcm := s.rate, s.pcm
	s.mu.Unlock()
	if s.hook != nil {
		s.hook(n)
	}
	if s.err != nil {
		return nil, 0, s.err
	}
	if rate == 0 {
		rate = 24000
	}
	if pcm == nil {
		pcm = []byte("0123")
	}
	return pcm, rate, nil
}

func (s *synthSpy) gotTexts() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.texts...)
}

func (s *synthSpy) gotSteps() []int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]int(nil), s.steps...)
}

func newHarness(t *testing.T, enabled bool) *harness {
	return newHarnessOpt(t, enabled, func(*Service) {})
}

// newHarnessOpt builds the harness; setup runs on the Service BEFORE
// Start (the bus handler reads wiring set there without synchronization).
func newHarnessOpt(t *testing.T, enabled bool, setup func(*Service)) *harness {
	t.Helper()
	h := &harness{bus: events.NewBus(), rec: &rec{}, sp: &fakeSpeaker{}, trk: telemetry.NewRecorder(), syns: &synthSpy{}}
	sp := h.sp
	q := playback.NewQueue(sp,
		playback.WithOnStarted(func(id string) { h.svc.OnStarted(id) }),
		playback.WithOnSuperseded(func(ids []string) { h.svc.OnSuperseded(ids) }),
		playback.WithOnFailed(func(id string, err error) { h.svc.OnFailed(id, err) }),
		playback.WithOnPlayed(func(id string) { h.svc.OnPlayed(id) }),
	)
	svc := New(Config{
		Enabled:    enabled,
		WakePhrase: "Hey Jarvis",
		Synthesize: h.syns.synthesize,
		Devices: map[string]config.DeviceConfig{
			"mic-1": {Name: "Kitchen sat", Location: "kitchen"},
		},
		Recorder:      h.trk,
		Bus:           h.bus,
		EventRecorder: h.rec,
	})
	svc.SetQueue(q)
	setup(svc)
	svc.Start()
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = svc.Stop(ctx)
		_ = q.Stop(ctx)
	})
	h.svc = svc
	return h
}

func (h *harness) agentReply(deviceID, reply string) {
	h.bus.Publish(events.Event{
		EventType:     "agent_reply",
		Timestamp:     time.Now(),
		DeviceID:      deviceID,
		Transcription: &reply,
	})
}

func TestFlow_HappyPathSpokenWithLabel(t *testing.T) {
	h := newHarness(t, true)
	h.agentReply("mic-1", "Sure![SAY]Hey Jarvis, the lights are on[/SAY] all set")
	e := h.rec.waitFor(t, "tts_spoken")
	if e.Transcription == nil || *e.Transcription != "the lights are on" {
		t.Errorf("tts_spoken text = %v, want the wake phrase stripped", e.Transcription)
	}
	if e.DeviceID != "mic-1" {
		t.Errorf("device = %q, want mic-1", e.DeviceID)
	}
	if got := e.Metadata["device_label"]; got != "Kitchen sat · kitchen" {
		t.Errorf("device_label = %v, want %q", got, "Kitchen sat · kitchen")
	}
	// Default synth = raw-PCM fallback: 2 samples @ 24 kHz, UPSAMPLED to
	// 44.1 kHz at enqueue → (2*44100)/24000 = 3 samples = 6 bytes.
	if got := e.Metadata["bytes"]; got != 6 {
		t.Errorf("bytes = %v, want 6", got)
	}
	waitFor(t, func() bool { return h.sp.got() == 1 })
	if c := h.trk.SpeakCounters(); c.Spoken != 1 {
		t.Errorf("spoken counter = %d, want 1", c.Spoken)
	}
}

func TestFlow_UnknownDeviceRawLabel(t *testing.T) {
	h := newHarness(t, true)
	h.agentReply("udp-9", "[SAY]hello[/SAY]")
	e := h.rec.waitFor(t, "tts_spoken")
	if got := e.Metadata["device_label"]; got != "udp-9" {
		t.Errorf("device_label = %v, want the raw id", got)
	}
}

func TestFlow_ResamplesToSpeakerRate(t *testing.T) {
	// The engine's rate is resampled to playback.SpeakerRate (44100 —
	// Supertonic 3's NATIVE rate) BEFORE enqueue: the speaker only ever
	// sees SpeakerRate audio at the matching sample count. The native-rate
	// case is IDENTITY (no linear-interpolation decimation of the
	// engine's audio); the raw-fallback 24 kHz body UPSAMPLES.
	for _, tc := range []struct {
		name     string
		inRate   int
		wantByte int // expected played bytes for 441 input samples
	}{
		{"native44100Identity", 44100, 441 * 2},
		{"fallback24000Upsamples", 24000, (441 * 44100) / 24000 * 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pcm := make([]byte, 2*441) // 441 samples
			for i := range 441 {
				binary.LittleEndian.PutUint16(pcm[i*2:], uint16(int16(i%64)))
			}
			h := newHarness(t, true)
			h.syns.rate = tc.inRate
			h.syns.pcm = pcm
			h.agentReply("mic-1", "[SAY]hello[/SAY]")
			waitFor(t, func() bool { return h.sp.got() == 1 })
			if got := h.sp.firstRate(); got != playback.SpeakerRate {
				t.Errorf("playback rate = %d, want %d (resampled at enqueue)", got, playback.SpeakerRate)
			}
			h.sp.mu.Lock()
			n := len(h.sp.played[0])
			h.sp.mu.Unlock()
			if n != tc.wantByte {
				t.Errorf("played %d bytes, want %d (%d Hz → %d Hz of 441 samples)",
					n, tc.wantByte, tc.inRate, playback.SpeakerRate)
			}
		})
	}
}

func TestFlow_NoBlockSkipped(t *testing.T) {
	h := newHarness(t, true)
	h.agentReply("mic-1", "no fence here at all")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "no-say-block" {
		t.Errorf("reason = %v, want no-say-block", got)
	}
	time.Sleep(50 * time.Millisecond)
	if h.syns.mu.Lock(); h.syns.calls != 0 {
		h.syns.mu.Unlock()
		t.Error("synthesis ran for a reply with no [SAY] block")
	} else {
		h.syns.mu.Unlock()
	}
	if h.sp.got() != 0 {
		t.Error("speaker played for a no-block reply")
	}
}

// The 2026-12-16 live failure shape: the agent answered with a LOG line
// instead of a [SAY] block. Exactly ONE tts_skipped{no-say-block} fires,
// zero synthesis, and the event carries a bounded one-line PREVIEW of the
// reply (D4) so the TUI row answers "what did the agent actually say".
func TestFlow_LogLineReplySkippedWithPreview(t *testing.T) {
	h := newHarness(t, true)
	const reply = "[LOG] Fragmentti: LLM-vastaus tuli tosi hyvin"
	h.agentReply("mic-1", reply)
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "no-say-block" {
		t.Errorf("reason = %v, want no-say-block", got)
	}
	if got := e.Metadata["preview"]; got != reply {
		t.Errorf("preview = %v, want the bounded reply preview %q", got, reply)
	}
	time.Sleep(50 * time.Millisecond)
	if n := len(h.rec.ofType("tts_skipped")); n != 1 {
		t.Errorf("%d tts_skipped events, want exactly 1", n)
	}
	if h.syns.mu.Lock(); h.syns.calls != 0 {
		h.syns.mu.Unlock()
		t.Error("synthesis ran for a log-line reply")
	} else {
		h.syns.mu.Unlock()
	}
	if h.sp.got() != 0 {
		t.Error("speaker played for a log-line reply")
	}
}

// The preview is bounded: a long reply collapses to one line of at most
// previewRunes runes plus an ellipsis.
func TestFlow_SkipPreviewBounded(t *testing.T) {
	h := newHarness(t, true)
	long := strings.Repeat("word ", 60) // 300 runes of text
	h.agentReply("mic-1", "  "+strings.ReplaceAll(long, " ", "\n")+"  ")
	e := h.rec.waitFor(t, "tts_skipped")
	got, _ := e.Metadata["preview"].(string)
	if runes := []rune(got); len(runes) != previewRunes+1 { // +1 = the ellipsis
		t.Errorf("preview = %q (%d runes), want %d runes (cap + ellipsis)", got, len(runes), previewRunes+1)
	}
	if strings.Contains(got, "\n") {
		t.Errorf("preview = %q, want ONE line", got)
	}
}

func TestFlow_EmptyAfterWakeStrip(t *testing.T) {
	h := newHarness(t, true)
	h.agentReply("mic-1", "[SAY]Hey Jarvis[/SAY]")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "empty-after-wake-strip" {
		t.Errorf("reason = %v, want empty-after-wake-strip", got)
	}
}

func TestFlow_SynthErrorSkipped(t *testing.T) {
	h := newHarness(t, true)
	h.syns.err = errors.New("tts down")
	h.agentReply("mic-1", "[SAY]hello[/SAY]")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "synth-error" {
		t.Errorf("reason = %v, want synth-error", got)
	}
	if c := h.trk.SpeakCounters(); c.SkippedSynthError != 1 {
		t.Errorf("skipped_synth_error = %d, want 1", c.SkippedSynthError)
	}
}

func TestFlow_SupersededSkipped(t *testing.T) {
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	// A plays (blocked — the started signal pins that the queue committed
	// to it); B queues; C supersedes B. Without the started wait, B and C
	// could enqueue before the worker picked A up, and the supersede would
	// legitimately drop BOTH queued items.
	h.agentReply("mic-1", "[SAY]first[/SAY]")
	<-h.sp.started
	h.agentReply("mic-1", "[SAY]second[/SAY]")
	h.agentReply("mic-1", "[SAY]third[/SAY]")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "superseded" {
		t.Errorf("reason = %v, want superseded", got)
	}
	if c := h.trk.SpeakCounters(); c.SkippedSuperseded != 1 {
		t.Errorf("skipped_superseded = %d, want 1", c.SkippedSuperseded)
	}
	close(h.sp.blockCh)
	// A and C play (B was dropped); let the survivor finish before cleanup's
	// Stop drains (a Stop drop would report a second superseded).
	waitFor(t, func() bool { return h.sp.got() == 2 })
}

func TestFlow_DisabledZeroSideEffects(t *testing.T) {
	h := newHarness(t, false)
	h.agentReply("mic-1", "[SAY]hello[/SAY]")
	time.Sleep(50 * time.Millisecond)
	if n := len(h.rec.ofType("tts_spoken")) + len(h.rec.ofType("tts_skipped")); n != 0 {
		t.Errorf("disabled service published %d tts events, want 0", n)
	}
	h.syns.mu.Lock()
	calls := h.syns.calls
	h.syns.mu.Unlock()
	if calls != 0 {
		t.Errorf("disabled service synthesized %d times, want 0", calls)
	}
	if h.sp.got() != 0 {
		t.Error("disabled service played audio")
	}
}

func TestLabel_DeviceMeta(t *testing.T) {
	devices := map[string]config.DeviceConfig{
		"a": {Name: "Kitchen sat", Location: "kitchen"},
		"b": {Name: "Hallway"},
		"c": {},
	}
	if got := Label(devices, "a"); got != "Kitchen sat · kitchen" {
		t.Errorf("label(a) = %q", got)
	}
	if got := Label(devices, "b"); got != "Hallway" {
		t.Errorf("label(b) = %q", got)
	}
	if got := Label(devices, "c"); got != "c" {
		t.Errorf("label(c) = %q, want the raw id", got)
	}
	if got := Label(devices, "nope"); got != "nope" {
		t.Errorf("label(nope) = %q, want the raw id", got)
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatal("condition not met within 2s")
}

// ------------------------------------------------------------ chunked synth

func TestSplitSentences(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want []string
	}{
		{"empty", "", nil},
		{"single sentence no ender", "hello there", []string{"hello there"}},
		{"finnish enders", "Terve. Mitä kuuluu? Hyvää! Kiitos… Nähdään.— Moikka.",
			[]string{"Terve.", "Mitä kuuluu?", "Hyvää!", "Kiitos…", "Nähdään.—", "Moikka."}},
		{"short fragment merges into next", "A. The light is on.",
			[]string{"A. The light is on."}},
		{"short fragment merges into previous", "The light is on. A. Done here now.",
			[]string{"The light is on. A.", "Done here now."}},
		{"cap merges overflow into last", "One two three. Four five six. Seven eight nine. Ten eleven twelve. Thirteen fourteen fifteen. Sixteen seventeen eighteen. Nineteen twenty twenty-one. Twenty-two twenty-three twenty-four.",
			[]string{
				"One two three.", "Four five six.", "Seven eight nine.",
				"Ten eleven twelve.", "Thirteen fourteen fifteen.", "Sixteen seventeen eighteen.",
				"Nineteen twenty twenty-one.",
				"Twenty-two twenty-three twenty-four.",
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := splitSentences(tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("splitSentences(%q) = %q, want %q", tc.in, got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("chunk %d = %q, want %q", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// Finding 6 (review): spoken replies were cut inside numbers, dates and
// domain names — splitSentences broke on every "." / "!" / "?" without
// requiring whitespace or end of text after it, and each fragment was
// synthesized separately. The review's examples, pinned: a boundary needs
// whitespace or end of text after the ender, and never falls between two
// digits.
func TestSplitSentences_NumberDateDomainIntact(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want []string
	}{
		{"decimals stay whole", "The temperature is 21.5 degrees. The time is 12.30.",
			[]string{"The temperature is 21.5 degrees.", "The time is 12.30."}},
		{"finnish dotted date", "Tapaaminen on 17.12.2026 klo 9.15.",
			[]string{"Tapaaminen on 17.12.2026 klo 9.15."}},
		{"domain name", "Please visit example.com for details.",
			[]string{"Please visit example.com for details."}},
		{"dotted version", "Install pkg 1.2.3 now.",
			[]string{"Install pkg 1.2.3 now."}},
		{"digit-space-digit never splits", "The score read 5. 12 late.",
			[]string{"The score read 5. 12 late."}},
		{"a real sentence after a number still splits", "It cost 21.5 euros. Then I left.",
			[]string{"It cost 21.5 euros.", "Then I left."}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := splitSentences(tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("splitSentences(%q) = %q, want %q", tc.in, got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("chunk %d = %q, want %q", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// Finnish long dates write the day as "17. joulukuuta" — a digit-dot-
// space-lowercase-word span that is ONE word, and abbreviations ("n.",
// "esim.", "Dr.") never end a sentence. The digit rule alone protected
// only digit-dot-space-digit and cut these mid-word.
func TestSplitSentences_OrdinalsAndAbbreviationsIntact(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want []string
	}{
		{"finnish long date", "Kokous on 17. joulukuuta 2026.",
			[]string{"Kokous on 17. joulukuuta 2026."}},
		{"ordinal", "Asun 3. kerroksessa.",
			[]string{"Asun 3. kerroksessa."}},
		{"approximation abbreviation", "Lämpötila on n. 5 astetta.",
			[]string{"Lämpötila on n. 5 astetta."}},
		{"esim abbreviation", "Bussi meni rikki, esim. linja 55.",
			[]string{"Bussi meni rikki, esim. linja 55."}},
		{"honorific abbreviation", "Dr. Mustonen tuli.",
			[]string{"Dr. Mustonen tuli."}},
		{"latin abbreviations", "Tuli myöhässä, e.g. bussi.",
			[]string{"Tuli myöhässä, e.g. bussi."}},
		{"parenthesized abbreviation", "Luvut (esim. näin) luetaan.",
			[]string{"Luvut (esim. näin) luetaan."}},
		{"quoted approximation abbreviation", "Lämpötila on \"n. 5\" astetta.",
			[]string{"Lämpötila on \"n. 5\" astetta."}},
		{"a real sentence after an ordinal still splits", "Asun 3. kerroksessa. Se on valoisa.",
			[]string{"Asun 3. kerroksessa.", "Se on valoisa."}},
		{"a capitalized word after a number still splits", "Se tuli 17. Maanantaina.",
			[]string{"Se tuli 17.", "Maanantaina."}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := splitSentences(tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("splitSentences(%q) = %q, want %q", tc.in, got, tc.want)
			}
			for i := range got {
				if got[i] != tc.want[i] {
					t.Errorf("chunk %d = %q, want %q", i, got[i], tc.want[i])
				}
			}
		})
	}
}

// nonSpaceRunes strips the whitespace runes strings.TrimSpace treats as
// skippable (unicode.IsSpace — the same notion chunk edges are trimmed
// with) from s — the rune-level identity a split must preserve.
func nonSpaceRunes(s string) string {
	var b strings.Builder
	for _, r := range s {
		if unicode.IsSpace(r) {
			continue
		}
		b.WriteRune(r)
	}
	return b.String()
}

// wellFormedSingleSpaced reports whether s is valid UTF-8 (replies ride
// JSON, which guarantees it — invalid bytes decode to U+FFFD and can never
// round-trip byte-for-byte), trimmed, and single-spaced — the domain where
// splitSentences' documented round-trip property ("concatenating the
// chunks with single spaces reproduces the trimmed input") is promised.
func wellFormedSingleSpaced(s string) bool {
	if !utf8.ValidString(s) {
		return false
	}
	if strings.TrimSpace(s) != s {
		return false
	}
	if strings.Contains(s, "  ") {
		return false
	}
	for _, r := range s {
		if unicode.IsSpace(r) && r != ' ' {
			return false
		}
	}
	return true
}

// FuzzSplitSentencesRoundTrip pins the documented round-trip property and
// the finding-6 boundary rule for ALL inputs: no text is ever dropped or
// reordered, every non-final chunk ends on an ender, no boundary separates
// two digits (the number/date-cutting bug), and well-formed single-spaced
// inputs come back verbatim from a single-space join.
func FuzzSplitSentencesRoundTrip(f *testing.F) {
	for _, s := range []string{
		"",
		"The temperature is 21.5 degrees. The time is 12.30.",
		"Tapaaminen on 17.12.2026 klo 9.15.",
		"Please visit example.com for details.",
		"Terve. Mitä kuuluu? Hyvää! Kiitos… Nähdään.— Moikka.",
		"A. The light is on.",
		"The score read 5. 12 late.",
		"Hello.— World.",
		"end.",
		"…",
		"Kokous on 17. joulukuuta 2026.",
		"Asun 3. kerroksessa.",
		"Lämpötila on n. 5 astetta.",
		"Bussi meni rikki, esim. linja 55.",
		"Dr. Mustonen tuli.",
	} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, in string) {
		chunks := splitSentences(in)
		joined := strings.Join(chunks, " ")
		// No text is ever dropped or reordered.
		if got, want := nonSpaceRunes(joined), nonSpaceRunes(strings.TrimSpace(in)); got != want {
			t.Fatalf("splitSentences(%q) = %q: non-space runes %q, want %q", in, chunks, got, want)
		}
		for _, c := range chunks {
			if strings.TrimSpace(c) == "" {
				t.Fatalf("splitSentences(%q) = %q: blank chunk", in, chunks)
			}
		}
		// Boundaries are real sentence ends: every non-final chunk ends on
		// an ender, and no boundary separates two digits ("…21." + "5…").
		for i := 0; i+1 < len(chunks); i++ {
			ra := []rune(chunks[i])
			if !sentenceEndRune(ra[len(ra)-1]) {
				t.Fatalf("splitSentences(%q) = %q: chunk %q does not end on an ender", in, chunks, chunks[i])
			}
			j := len(ra) - 1
			for j > 0 && sentenceEndRune(ra[j-1]) {
				j--
			}
			if j > 0 && unicode.IsDigit(ra[j-1]) && unicode.IsDigit([]rune(chunks[i+1])[0]) {
				t.Fatalf("splitSentences(%q) = %q: boundary between digits %q | %q", in, chunks, chunks[i], chunks[i+1])
			}
			// Nor one between a digit and a following lowercase word (a
			// Finnish long date writes "17. joulukuuta" as ONE word).
			if j > 0 && unicode.IsDigit(ra[j-1]) && unicode.IsLower([]rune(chunks[i+1])[0]) {
				t.Fatalf("splitSentences(%q) = %q: boundary between digit and lowercase word %q | %q", in, chunks, chunks[i], chunks[i+1])
			}
		}
		// Well-formed inputs round-trip verbatim.
		if wellFormedSingleSpaced(in) && joined != in {
			t.Fatalf("splitSentences(%q) joined = %q, want the input back", in, joined)
		}
	})
}

func TestFlow_ChunkedSynthOrderAndOverlap(t *testing.T) {
	// Chunk 0 is enqueued (and playing) while chunk 1 synthesizes: the
	// synth spy's second call refuses to proceed until the speaker entered
	// Play for the first chunk.
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	h.syns.hook = func(call int) {
		if call == 2 {
			select {
			case <-h.sp.started:
			case <-time.After(2 * time.Second):
				t.Error("chunk 1 synthesized before chunk 0 reached playback")
			}
		}
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two. Charlie three.[/SAY]")
	want := []string{"Alpha one.", "Bravo two.", "Charlie three."}
	waitFor(t, func() bool {
		got := h.syns.gotTexts()
		return len(got) == len(want) && got[0] == want[0] && got[1] == want[1] && got[2] == want[2]
	})
	// tts_spoken fires ONCE with the FULL text on the last chunk's OnPlayed.
	close(h.sp.blockCh)
	e := h.rec.waitFor(t, "tts_spoken")
	if e.Transcription == nil || *e.Transcription != "Alpha one. Bravo two. Charlie three." {
		t.Errorf("tts_spoken text = %v, want the full utterance", e.Transcription)
	}
	waitFor(t, func() bool { return h.sp.got() == 3 })
	if n := len(h.rec.ofType("tts_spoken")); n != 1 {
		t.Errorf("tts_spoken count = %d, want 1", n)
	}
	if c := h.trk.SpeakCounters(); c.Spoken != 1 {
		t.Errorf("spoken counter = %d, want 1", c.Spoken)
	}
	// 3 chunks × 2 samples @ 24 kHz upsampled to 44.1 kHz = 3 samples each.
	if got := e.Metadata["bytes"]; got != 18 {
		t.Errorf("bytes = %v, want 18 (total across chunks)", got)
	}
}

func TestFlow_FirstChunkLatencyOnly(t *testing.T) {
	// MarkSynthLatency keeps its name but measures the FIRST chunk's
	// latency: only call 1 is slow, the mean over the (single) recorded
	// sample reflects it even with several chunks in flight.
	h := newHarness(t, true)
	h.syns.hook = func(call int) {
		if call == 1 {
			time.Sleep(15 * time.Millisecond)
		}
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two.[/SAY]")
	e := h.rec.waitFor(t, "tts_spoken")
	_ = e
	waitFor(t, func() bool { return h.sp.got() == 2 })
	if got := h.trk.SpeakCounters().MeanSynthLatencyMS; got < 14 {
		t.Errorf("mean synth latency = %.1f ms, want the first-chunk latency (>= 14)", got)
	}
}

func TestFlow_ChunkStepsSelection(t *testing.T) {
	// Chunk 0 synthesizes at the latency-focused step count (Steps); the
	// later chunks at the higher-quality count (StepsRest) — playback of
	// the earlier audio absorbs their slower synthesis. StepsRest unset
	// (0) falls back to Steps for every chunk.
	for _, tc := range []struct {
		name      string
		steps     int
		stepsRest int
		want      []int
	}{
		{"first_at_steps_rest_higher", 4, 8, []int{4, 8, 8}},
		{"steps_rest_unset_falls_back", 4, 0, []int{4, 4, 4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarnessOpt(t, true, func(s *Service) {
				s.cfg.Steps = tc.steps
				s.cfg.StepsRest = tc.stepsRest
			})
			h.agentReply("mic-1", "[SAY]Alpha one. Bravo two. Charlie three.[/SAY]")
			h.rec.waitFor(t, "tts_spoken")
			waitFor(t, func() bool { return len(h.syns.gotSteps()) == 3 })
			got := h.syns.gotSteps()
			for i := range tc.want {
				if got[i] != tc.want[i] {
					t.Errorf("chunk %d steps = %d, want %d", i, got[i], tc.want[i])
				}
			}
		})
	}
}

func TestFlow_ChunkStepsWireValues(t *testing.T) {
	// Wire-level pin through the REAL tts client: the first chunk's
	// /v1/tts request carries steps=4 (the latency-focused config
	// steps), the later chunks steps=8 (StepsRest). A non-RIFF answer
	// exercises the raw-PCM fallback (no WAV fixture needed here).
	var (
		mu     sync.Mutex
		bodies []map[string]any
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte{1, 2, 3, 4})
	}))
	defer srv.Close()
	client := tts.New(tts.Config{BaseURL: srv.URL, Voice: "F1"})
	h := newHarnessOpt(t, true, func(s *Service) {
		s.cfg.Synthesize = client.Synthesize
		s.cfg.Steps = 4
		s.cfg.StepsRest = 8
	})
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two. Charlie three.[/SAY]")
	h.rec.waitFor(t, "tts_spoken")
	waitFor(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return len(bodies) == 3
	})
	mu.Lock()
	defer mu.Unlock()
	want := []float64{4, 8, 8}
	for i, wv := range want {
		if v, ok := bodies[i]["steps"]; !ok || v != wv {
			t.Errorf("chunk %d wire steps = %v (present=%t), want %v", i, v, ok, wv)
		}
	}
}

func TestFlow_GenAbortMidUtterance(t *testing.T) {
	// A second agent_reply landing DURING chunk 1's synthesis bumps the
	// device generation: handle() abandons the remaining chunks (one
	// tts_skipped{superseded}, no further synthesis). The already-playing
	// chunk 0 COMPLETES; the QUEUED stale chunk 1 is dropped by the newer
	// reply's first enqueue (silent — non-final) and never reaches the
	// speaker. The newer reply speaks normally. No double-emit.
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	fired := false
	h.syns.hook = func(call int) {
		if call == 2 && !fired {
			fired = true
			// Chunk 0 is PLAYING (blocking) by now, so only the queued
			// chunk 1 is droppable when B's first chunk enqueues.
			select {
			case <-h.sp.started:
			case <-time.After(2 * time.Second):
				t.Error("chunk 0 never reached playback before the newer reply landed")
			}
			h.agentReply("mic-1", "[SAY]Beta reply.[/SAY]")
		}
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two. Charlie three.[/SAY]")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "superseded" {
		t.Errorf("reason = %v, want superseded", got)
	}
	if c := h.trk.SpeakCounters(); c.SkippedSuperseded != 1 {
		t.Errorf("skipped_superseded = %d, want 1", c.SkippedSuperseded)
	}
	close(h.sp.blockCh)
	// Only A's chunks 0–1 and B's chunk 0 were synthesized — "Charlie
	// three." (the abandoned remainder) never reached the synthesizer.
	waitFor(t, func() bool { return len(h.syns.gotTexts()) == 3 })
	if got := h.syns.gotTexts(); got[2] != "Beta reply." {
		t.Errorf("synth texts = %v, want [Alpha one. Bravo two. Beta reply.]", got)
	}
	sp := h.rec.waitFor(t, "tts_spoken")
	if sp.Transcription == nil || *sp.Transcription != "Beta reply." {
		t.Errorf("tts_spoken text = %v, want the newer reply's full text", sp.Transcription)
	}
	// Exactly TWO chunks reached the speaker: A's chunk 0 (already
	// playing, completed) + B's chunk 0. The queued stale chunk 1 was
	// dropped at B's enqueue — pre-fix it carried an empty supersede
	// key, survived, and played as dead audio between the two replies.
	if n := h.sp.got(); n != 2 {
		t.Errorf("played chunks = %d, want 2 (queued stale chunk dropped, not played)", n)
	}
	time.Sleep(50 * time.Millisecond)
	if n := len(h.rec.ofType("tts_skipped")); n != 1 {
		t.Errorf("tts_skipped count = %d, want 1 (no double-emit)", n)
	}
	if h.svc.Speaking() {
		t.Error("Speaking() true after the utterance completed")
	}
}

func TestFlow_SupersededStaleChunksDroppedAtNewEnqueue(t *testing.T) {
	// Regression (chunked synthesis): a superseded utterance's QUEUED
	// NON-FINAL chunks must be dropped by the new reply's FIRST enqueue,
	// never played ahead of it. A completes synthesis (A0 playing-blocked,
	// A1+A2 queued, A2 final); B's first chunk's enqueue drops A's whole
	// backlog: exactly ONE tts_skipped{superseded} (from A's final), A0
	// (already playing) completes, and B's audio follows it directly —
	// pre-fix A1 (empty key) head-of-line-blocked ~one chunk of dead
	// audio and the speaker saw 3 chunks, not 2.
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two. Charlie three.[/SAY]")
	<-h.sp.started
	waitFor(t, func() bool {
		got := h.syns.gotTexts()
		return len(got) == 3 && got[2] == "Charlie three."
	})
	// A's final chunk just enqueued (single worker goroutine: every
	// enqueue of A precedes B's handling); land B now.
	h.agentReply("mic-1", "[SAY]Beta reply.[/SAY]")
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "superseded" {
		t.Errorf("reason = %v, want superseded", got)
	}
	if c := h.trk.SpeakCounters(); c.SkippedSuperseded != 1 {
		t.Errorf("skipped_superseded = %d, want 1", c.SkippedSuperseded)
	}
	close(h.sp.blockCh)
	sp := h.rec.waitFor(t, "tts_spoken")
	if sp.Transcription == nil || *sp.Transcription != "Beta reply." {
		t.Errorf("tts_spoken text = %v, want the newer reply's full text", sp.Transcription)
	}
	// At B's tts_spoken exactly TWO chunks have reached the speaker:
	// A0 (already playing, completed) + B0. A1 (stale, non-final) was
	// dropped at B's enqueue; pre-fix it played second (3 total).
	if n := h.sp.got(); n != 2 {
		t.Errorf("played chunks = %d, want 2 (stale non-final chunk dropped, not played)", n)
	}
	waitFor(t, func() bool { return h.sp.got() == 2 })
	if c := h.trk.SpeakCounters(); c.Spoken != 1 || c.SkippedSuperseded != 1 {
		t.Errorf("counters = spoken %d / superseded %d, want 1 / 1", c.Spoken, c.SkippedSuperseded)
	}
	time.Sleep(50 * time.Millisecond)
	if n := len(h.rec.ofType("tts_skipped")); n != 1 {
		t.Errorf("tts_skipped count = %d, want 1 (one per superseded utterance)", n)
	}
}

func TestFlow_SpeakingLifecycle(t *testing.T) {
	// Speaking() is true from the first enqueued audio until the final
	// chunk's OnPlayed — across the whole PLAYING utterance (finding 11
	// moved the gate off handle() start: the pre-enqueue synthesis window
	// keeps the wake word live; this test's sync points are all post-
	// enqueue, so its assertions are unchanged).
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	if h.svc.Speaking() {
		t.Error("Speaking() true on a fresh service")
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two.[/SAY]")
	<-h.sp.started
	if !h.svc.Speaking() {
		t.Error("Speaking() false while an utterance is in flight")
	}
	close(h.sp.blockCh)
	h.rec.waitFor(t, "tts_spoken")
	waitFor(t, func() bool { return !h.svc.Speaking() })
}

// Finding 11 (review): "speaking" was incremented at handle() start, so
// a TTS server hanging on the FIRST sentence deafened every device for up
// to the client's clamped timeout (120 s) before any audio existed. The
// gate must close only from the first enqueued audio — and stay held
// across the inter-chunk gaps once playback begins.
func TestFlow_GateOpensOnlyAtFirstEnqueue(t *testing.T) {
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	inSynth := make(chan struct{})
	release := make(chan struct{})
	h.syns.hook = func(call int) {
		if call == 1 {
			close(inSynth)
			<-release
		}
	}
	if h.svc.Speaking() {
		t.Fatal("Speaking() true on a fresh service")
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two.[/SAY]")
	<-inSynth // the worker is INSIDE the first Synthesize call
	// The gate must be OPEN while the first chunk synthesizes: no audio
	// exists yet, so no device should be muted (self-echo needs audible
	// speech, and the queue's Active() already covers enqueued audio).
	if h.svc.Speaking() {
		t.Error("Speaking() true during first-chunk synthesis — the gate must close only once audio is enqueued")
	}
	close(release)
	<-h.sp.started // chunk 0 enqueued AND playing → the gate is held
	if !h.svc.Speaking() {
		t.Error("Speaking() false after the first enqueue — the gate must hold from the first enqueued audio (and across the inter-chunk gaps)")
	}
	close(h.sp.blockCh)
	h.rec.waitFor(t, "tts_spoken")
	waitFor(t, func() bool { return !h.svc.Speaking() })
	// No counter drift: the utterance released its slot exactly once.
	if n := h.svc.speaking.Load(); n != 0 {
		t.Errorf("speaking counter = %d after a completed utterance, want 0", n)
	}
	// A second utterance still accounts 0 → 1 → 0 (a stray decrement
	// would surface here as a gate that never closes).
	h.agentReply("mic-1", "[SAY]Charlie three. Delta four.[/SAY]")
	waitFor(t, func() bool { return len(h.rec.ofType("tts_spoken")) == 2 })
	waitFor(t, func() bool { return !h.svc.Speaking() })
	if n := h.svc.speaking.Load(); n != 0 {
		t.Errorf("speaking counter = %d after two completed utterances, want 0", n)
	}
}

// A TTS server that hangs on the first sentence must not hold shutdown
// for the client's whole (clamped-up-to-120 s) timeout: the Synthesize
// call runs on a context Stop cancels, so the worker aborts and joins.
func TestFlow_StopCancelsInFlightSynthesis(t *testing.T) {
	inSynth := make(chan struct{})
	bus := events.NewBus()
	r := &rec{}
	var svc *Service
	q := playback.NewQueue(&fakeSpeaker{},
		playback.WithOnStarted(func(id string) { svc.OnStarted(id) }),
		playback.WithOnSuperseded(func(ids []string) { svc.OnSuperseded(ids) }),
		playback.WithOnFailed(func(id string, err error) { svc.OnFailed(id, err) }),
		playback.WithOnPlayed(func(id string) { svc.OnPlayed(id) }),
	)
	svc = New(Config{
		Enabled:    true,
		WakePhrase: "Hey Jarvis",
		// A hung TTS server: only context cancellation frees it.
		Synthesize: func(ctx context.Context, text string, steps int) ([]byte, int, error) {
			close(inSynth)
			<-ctx.Done()
			return nil, 0, ctx.Err()
		},
		Recorder:      telemetry.NewRecorder(),
		Bus:           bus,
		EventRecorder: r,
	})
	svc.SetQueue(q)
	svc.Start()
	reply := "[SAY]Alpha one.[/SAY]"
	bus.Publish(events.Event{EventType: "agent_reply", DeviceID: "mic-1", Transcription: &reply})
	<-inSynth
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	start := time.Now()
	if err := svc.Stop(ctx); err != nil {
		t.Errorf("Stop after %v returned %v — an in-flight synthesis is not cancellable on shutdown",
			time.Since(start), err)
	}
	qctx, qcancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer qcancel()
	_ = q.Stop(qctx)
}

// A Stop that cancels an in-flight MID-utterance synthesis must release
// the utterance's half-duplex gate slot like every other exit path: the
// first chunk already enqueued (the gate is held), and the cancellation
// return must balance the counter — a bare return leaves the slot held
// for the process lifetime, deafening every device.
func TestFlow_StopCancelReleasesHeldGate(t *testing.T) {
	inSecond := make(chan struct{})
	bus := events.NewBus()
	r := &rec{}
	var svc *Service
	q := playback.NewQueue(&fakeSpeaker{},
		playback.WithOnStarted(func(id string) { svc.OnStarted(id) }),
		playback.WithOnSuperseded(func(ids []string) { svc.OnSuperseded(ids) }),
		playback.WithOnFailed(func(id string, err error) { svc.OnFailed(id, err) }),
		playback.WithOnPlayed(func(id string) { svc.OnPlayed(id) }),
	)
	svc = New(Config{
		Enabled:    true,
		WakePhrase: "Hey Jarvis",
		// The first sentence synthesizes at once; the second hangs —
		// only Stop's cancellation frees it.
		Synthesize: func(ctx context.Context, text string, steps int) ([]byte, int, error) {
			if strings.Contains(text, "Bravo") {
				close(inSecond)
				<-ctx.Done()
				return nil, 0, ctx.Err()
			}
			return []byte("pcm"), playback.SpeakerRate, nil
		},
		Recorder:      telemetry.NewRecorder(),
		Bus:           bus,
		EventRecorder: r,
	})
	svc.SetQueue(q)
	svc.Start()
	reply := "[SAY]Alpha one. Bravo two.[/SAY]"
	bus.Publish(events.Event{EventType: "agent_reply", DeviceID: "mic-1", Transcription: &reply})
	<-inSecond // chunk 0 enqueued → the gate is held; chunk 1 hangs in Synthesize
	if !svc.Speaking() {
		t.Fatal("gate not held while enqueued audio is in flight")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	if err := svc.Stop(ctx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	// The cancellation exit released the slot: the counter is balanced.
	if n := svc.speaking.Load(); n != 0 {
		t.Errorf("speaking counter = %d after a Stop-canceled utterance, want 0", n)
	}
	qctx, qcancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer qcancel()
	_ = q.Stop(qctx)
}

// ------------------------------------------------------------ playback_started

// The latency line: the utterance's FIRST device handoff publishes ONE
// playback_started (first_audio_ms = intake→start, queue_ms = first
// Enqueue→start, item_id, device label); the second chunk's handoff stays
// silent and tts_spoken keeps its once-per-utterance behavior.
func TestFlow_PlaybackStartedOncePerUtterance(t *testing.T) {
	h := newHarness(t, true)
	h.syns.hook = func(call int) {
		if call == 1 {
			time.Sleep(15 * time.Millisecond) // make first_audio_ms measurable
		}
	}
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two.[/SAY]")
	e := h.rec.waitFor(t, "playback_started")
	if e.DeviceID != "mic-1" {
		t.Errorf("device = %q, want mic-1", e.DeviceID)
	}
	first, _ := e.Metadata["first_audio_ms"].(int)
	queue, _ := e.Metadata["queue_ms"].(int)
	if first < 14 {
		t.Errorf("first_audio_ms = %d, want >= 14 (15 ms synth on chunk 0)", first)
	}
	if queue < 0 || queue > first {
		t.Errorf("queue_ms = %d, want 0 <= queue_ms <= first_audio_ms (%d)", queue, first)
	}
	if got := e.Metadata["item_id"]; got != "tts-1-0" {
		t.Errorf("item_id = %v, want the first chunk's id tts-1-0", got)
	}
	if got := e.Metadata["device_label"]; got != "Kitchen sat · kitchen" {
		t.Errorf("device_label = %v, want the device label", got)
	}
	h.rec.waitFor(t, "tts_spoken")
	waitFor(t, func() bool { return h.sp.got() == 2 })
	time.Sleep(50 * time.Millisecond)
	if n := len(h.rec.ofType("playback_started")); n != 1 {
		t.Errorf("playback_started count = %d, want 1 (second chunk silent)", n)
	}
	if n := len(h.rec.ofType("tts_spoken")); n != 1 {
		t.Errorf("tts_spoken count = %d, want 1", n)
	}
}

// An utterance superseded BEFORE any of its chunks reaches the speaker
// emits no playback_started — the handoff callback only fires for played
// items. P blocks the queue worker in Play; A's chunks queue behind it;
// B's first enqueue drops A's whole backlog. Only P's and B's handoffs
// ever publish a start line.
func TestFlow_PlaybackStartedNotFiredForSupersededBeforePlay(t *testing.T) {
	h := newHarness(t, true)
	h.sp.blockCh = make(chan struct{})
	h.sp.started = make(chan struct{})
	release := make(chan struct{})
	entered := make(chan struct{})
	h.syns.hook = func(call int) {
		if call == 3 { // A1's synthesis: A0 is already queued behind blocked P0
			close(entered)
			<-release
		}
	}
	h.agentReply("mic-1", "[SAY]Blocker.[/SAY]") // P: base 1
	<-h.sp.started
	h.agentReply("mic-1", "[SAY]Alpha one. Bravo two.[/SAY]") // A: base 2
	<-entered                                                 // A0 queued (the worker is blocked in P0's Play)
	h.agentReply("mic-1", "[SAY]Beta reply.[/SAY]")           // B: base 3; bumps the gen synchronously
	close(release)                                            // A completes (A1 enqueued)
	// B0's enqueue drops A's whole backlog while the queue worker is still
	// blocked in P0's Play — A0/A1 are provably QUEUED at that moment, so
	// the superseded skip is deterministic. Release the speaker only AFTER
	// it landed (releasing earlier lets the worker pop A0 before B0
	// enqueues, and the dropped-never-plays guarantee would be a race).
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "superseded" {
		t.Errorf("reason = %v, want superseded", got)
	}
	close(h.sp.blockCh)
	h.rec.waitFor(t, "tts_spoken")
	waitFor(t, func() bool { return len(h.rec.ofType("playback_started")) == 2 })
	time.Sleep(50 * time.Millisecond)
	ids := map[string]bool{}
	for _, ev := range h.rec.ofType("playback_started") {
		if id, _ := ev.Metadata["item_id"].(string); id != "" {
			ids[id] = true
		}
	}
	if len(ids) != 2 || !ids["tts-1-0"] || !ids["tts-3-0"] {
		t.Errorf("playback_started item ids = %v, want {tts-1-0 tts-3-0} (A's tts-2-* never started)", ids)
	}
	if n := len(h.rec.ofType("tts_skipped")); n != 1 {
		t.Errorf("tts_skipped count = %d, want 1 (no double-emit)", n)
	}
}

// first_audio_ms is measured from the agent_reply event's OWN publish
// timestamp, not from handle() start: an utterance that waited behind a
// backlog in the serial worker queue must report that backlog as latency
// (the honest "reply published → audible" number the TUI row exists for).
// queue_ms stays backlog-free (first Enqueue→start only).
func TestFlow_PlaybackStartedBaselineIsEventTimestamp(t *testing.T) {
	h := newHarness(t, true)
	reply := "[SAY]Alpha one. Bravo two.[/SAY]"
	h.bus.Publish(events.Event{
		EventType:     "agent_reply",
		Timestamp:     time.Now().Add(-2 * time.Second), // 2 s of worker backlog
		DeviceID:      "mic-1",
		Transcription: &reply,
	})
	e := h.rec.waitFor(t, "playback_started")
	first, _ := e.Metadata["first_audio_ms"].(int)
	queue, _ := e.Metadata["queue_ms"].(int)
	if first < 1900 {
		t.Errorf("first_audio_ms = %d, want >= 1900 (2 s backlog included; baseline is the event Timestamp)", first)
	}
	if queue < 0 || queue >= 1900 {
		t.Errorf("queue_ms = %d, want 0 <= queue_ms < 1900 (first Enqueue→start, backlog-free)", queue)
	}
}

// A zero-Timestamp agent_reply (no production publisher does this — both
// the bus stampers and the test harness stamp time.Now()) falls back to
// handle() start, so first_audio_ms stays a small local number.
func TestFlow_PlaybackStartedZeroTimestampFallsBackToHandleStart(t *testing.T) {
	h := newHarness(t, true)
	reply := "[SAY]Alpha one. Bravo two.[/SAY]"
	h.bus.Publish(events.Event{
		EventType:     "agent_reply",
		DeviceID:      "mic-1",
		Transcription: &reply,
	})
	e := h.rec.waitFor(t, "playback_started")
	first, _ := e.Metadata["first_audio_ms"].(int)
	queue, _ := e.Metadata["queue_ms"].(int)
	if first < 0 || first > 1900 {
		t.Errorf("first_audio_ms = %d, want 0 <= first_audio_ms <= 1900 (handle-start fallback)", first)
	}
	if queue < 0 || queue > first {
		t.Errorf("queue_ms = %d, want 0 <= queue_ms <= first_audio_ms (%d)", queue, first)
	}
}

// Stop's cancellation of an in-flight synthesis is a SHUTDOWN, not a
// synthesis failure — the utterance must not emit tts_skipped{synth-error}
// or bump the skipped_synth_error counter for it.
func TestFlow_StopCancellationNotRecordedAsSynthError(t *testing.T) {
	inSynth := make(chan struct{})
	bus := events.NewBus()
	r := &rec{}
	trk := telemetry.NewRecorder()
	var svc *Service
	q := playback.NewQueue(&fakeSpeaker{},
		playback.WithOnStarted(func(id string) { svc.OnStarted(id) }),
		playback.WithOnSuperseded(func(ids []string) { svc.OnSuperseded(ids) }),
		playback.WithOnFailed(func(id string, err error) { svc.OnFailed(id, err) }),
		playback.WithOnPlayed(func(id string) { svc.OnPlayed(id) }),
	)
	svc = New(Config{
		Enabled:    true,
		WakePhrase: "Hey Jarvis",
		// A hung TTS server: only context cancellation frees it.
		Synthesize: func(ctx context.Context, text string, steps int) ([]byte, int, error) {
			close(inSynth)
			<-ctx.Done()
			return nil, 0, ctx.Err()
		},
		Recorder:      trk,
		Bus:           bus,
		EventRecorder: r,
	})
	svc.SetQueue(q)
	svc.Start()
	reply := "[SAY]Alpha one.[/SAY]"
	bus.Publish(events.Event{EventType: "agent_reply", DeviceID: "mic-1", Transcription: &reply})
	<-inSynth
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := svc.Stop(ctx); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	qctx, qcancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer qcancel()
	_ = q.Stop(qctx)
	if got := r.ofType("tts_skipped"); len(got) != 0 {
		t.Errorf("Stop cancellation published %d tts_skipped events, want 0 — a shutdown-cancelled synthesis is not a synth error", len(got))
	}
	if c := trk.SpeakCounters(); c.SkippedSynthError != 0 {
		t.Errorf("skipped_synth_error = %d after Stop, want 0", c.SkippedSynthError)
	}
}

// With a per-chunk SynthTimeout, a TTS server that hangs on a LATER chunk
// fails that chunk early (synth-error) instead of holding the half-duplex
// gate for the client's whole clamped timeout — and the error path
// releases the gate slot the first enqueue took.
func TestFlow_SynthTimeoutFailsHungChunkEarly(t *testing.T) {
	bus := events.NewBus()
	r := &rec{}
	trk := telemetry.NewRecorder()
	var svc *Service
	q := playback.NewQueue(&fakeSpeaker{},
		playback.WithOnStarted(func(id string) { svc.OnStarted(id) }),
		playback.WithOnSuperseded(func(ids []string) { svc.OnSuperseded(ids) }),
		playback.WithOnFailed(func(id string, err error) { svc.OnFailed(id, err) }),
		playback.WithOnPlayed(func(id string) { svc.OnPlayed(id) }),
	)
	svc = New(Config{
		Enabled:      true,
		WakePhrase:   "Hey Jarvis",
		SynthTimeout: 30 * time.Millisecond,
		Synthesize: func(ctx context.Context, text string, steps int) ([]byte, int, error) {
			if strings.Contains(text, "hangs") {
				<-ctx.Done()
				return nil, 0, ctx.Err()
			}
			return []byte("0123"), 24000, nil
		},
		Recorder:      trk,
		Bus:           bus,
		EventRecorder: r,
	})
	svc.SetQueue(q)
	svc.Start()
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = svc.Stop(ctx)
		_ = q.Stop(ctx)
	})
	reply := "[SAY]The first plays. The second hangs.[/SAY]"
	bus.Publish(events.Event{EventType: "agent_reply", DeviceID: "mic-1", Transcription: &reply})
	e := r.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "synth-error" {
		t.Errorf("reason = %v, want synth-error (the hung chunk's timeout)", got)
	}
	// The gate slot the FIRST enqueue took is released: the failed
	// utterance does not mute the devices.
	waitFor(t, func() bool { return !svc.Speaking() })
}
