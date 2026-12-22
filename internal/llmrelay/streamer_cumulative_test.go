package llmrelay

// Cumulative-mode RUNS-path tests against a hermetic httptest fake gateway
// driven through the REAL hermes client: the session lives in the client
// (every StartRun carries session_id), so this is the only honest way to pin
// "one Hermes session for the whole utterance". The gateway records an
// ordered event log (run POSTs with their inputs AND session_ids, status
// polls, stops), enforces the gateway's one-active-run rule (409 on a
// run-creating POST while any run is non-terminal — the documented
// conflict), scripts per-run terminal statuses (a run stays "running" until
// the test completes it), and fails the test on ANY chat-completions call
// (cumulative must never use the stateless Path A). No test touches the
// LAN.

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/telemetry"
)

const cumTestSession = "sess-cum-test"

// gwRun is one ACCEPTED run-creating POST.
type gwRun struct {
	id      string
	input   string
	session string
}

// cumGateway is the fake Hermes gateway (see the file header).
type cumGateway struct {
	mu       sync.Mutex
	events   []string          // ordered log: start/run409/run500:<input>, get/getdone/stop:<id>, chat
	runs     []gwRun           // accepted run-creating POSTs, in order
	status   map[string]string // run id → scripted status ("" / absent = running)
	output   map[string]string // run id → output served once completed
	failNext int               // >0: the next run-creating POST answers 500 (ambiguous)
	seq      int
}

func newCumGateway() *cumGateway {
	return &cumGateway{status: map[string]string{}, output: map[string]string{}}
}

func (g *cumGateway) logEvent(e string) {
	g.mu.Lock()
	g.events = append(g.events, e)
	g.mu.Unlock()
}

func (g *cumGateway) setFailNext(n int) {
	g.mu.Lock()
	g.failNext = n
	g.mu.Unlock()
}

// complete marks a run terminal-completed with the given output.
func (g *cumGateway) complete(id, output string) {
	g.mu.Lock()
	g.status[id] = "completed"
	g.output[id] = output
	g.mu.Unlock()
}

// activeRunLocked returns the id of the first non-terminal run (the gateway's
// one-active-run rule: a run-creating POST while one is active is rejected
// with 409). Caller holds g.mu.
func (g *cumGateway) activeRunLocked() string {
	for _, run := range g.runs {
		switch g.status[run.id] {
		case "completed", "failed", "cancelled", "interrupted":
		default:
			return run.id
		}
	}
	return ""
}

// snapshot returns copies of the ordered event log and the accepted runs.
func (g *cumGateway) snapshot() ([]string, []gwRun) {
	g.mu.Lock()
	defer g.mu.Unlock()
	return append([]string(nil), g.events...), append([]gwRun(nil), g.runs...)
}

// waitRuns blocks until n run-creating POSTs were ACCEPTED and returns them.
func (g *cumGateway) waitRuns(t *testing.T, n int) []gwRun {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		_, runs := g.snapshot()
		if len(runs) >= n {
			return runs
		}
		if time.Now().After(deadline) {
			evs, _ := g.snapshot()
			t.Fatalf("only %d accepted run(s), want %d (events: %v)", len(runs), n, evs)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// waitEvent blocks until an event with the given prefix is logged and
// returns its index in the ordered log.
func (g *cumGateway) waitEvent(t *testing.T, prefix string) int {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		evs, _ := g.snapshot()
		for i, e := range evs {
			if strings.HasPrefix(e, prefix) {
				return i
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("no %q event logged (events: %v)", prefix, evs)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// countEvents counts logged events with the given prefix.
func (g *cumGateway) countEvents(prefix string) int {
	evs, _ := g.snapshot()
	n := 0
	for _, e := range evs {
		if strings.HasPrefix(e, prefix) {
			n++
		}
	}
	return n
}

func (g *cumGateway) handler(t *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/v1/runs":
			var body struct {
				Input     string `json:"input"`
				SessionID string `json:"session_id"`
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				t.Errorf("decode run POST: %v", err)
				http.Error(w, "bad request", http.StatusBadRequest)
				return
			}
			g.mu.Lock()
			fail := g.failNext
			if fail > 0 {
				g.failNext--
			}
			active := g.activeRunLocked()
			g.mu.Unlock()
			switch {
			case fail > 0:
				// Scripted ambiguous failure: the response is lost-after-send
				// territory (500 → ErrRunPossiblyStarted).
				g.logEvent("run500:" + body.Input)
				http.Error(w, `{"error":"internal"}`, http.StatusInternalServerError)
			case active != "":
				g.logEvent("run409:" + body.Input)
				http.Error(w, `{"code":"run_active"}`, http.StatusConflict)
			default:
				g.mu.Lock()
				g.seq++
				id := fmt.Sprintf("run-%d", g.seq)
				g.runs = append(g.runs, gwRun{id: id, input: body.Input, session: body.SessionID})
				g.mu.Unlock()
				g.logEvent("start:" + id + ":" + body.Input)
				w.WriteHeader(http.StatusAccepted)
				_ = json.NewEncoder(w).Encode(map[string]string{"run_id": id})
			}
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/v1/runs/"):
			id := strings.TrimPrefix(r.URL.Path, "/v1/runs/")
			g.mu.Lock()
			st := g.status[id]
			if st == "" {
				st = "running"
			}
			out := g.output[id]
			g.mu.Unlock()
			g.logEvent("get:" + id)
			if st == "completed" {
				g.logEvent("getdone:" + id)
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{"status": st, "output": out})
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/stop"):
			id := strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/v1/runs/"), "/stop")
			g.logEvent("stop:" + id)
			g.mu.Lock()
			g.status[id] = "cancelled"
			g.mu.Unlock()
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions":
			g.logEvent("chat")
			t.Error("cumulative mode must never use the stateless chat path")
			http.Error(w, "chat disabled", http.StatusInternalServerError)
		default:
			t.Errorf("unexpected gateway call %s %s", r.Method, r.URL.Path)
			http.Error(w, "unexpected", http.StatusBadRequest)
		}
	}
}

// shrinkPollBudgets shrinks the finalize poll interval (and optionally the
// total budget) so the give-up paths are testable without minutes of
// waiting; restored on cleanup.
func shrinkPollBudgets(t *testing.T, timeout time.Duration) {
	t.Helper()
	oldI, oldT := streamFinalPollInterval, streamFinalPollTimeout
	streamFinalPollInterval = 5 * time.Millisecond
	streamFinalPollTimeout = timeout
	t.Cleanup(func() { streamFinalPollInterval, streamFinalPollTimeout = oldI, oldT })
}

// newCumulativeGatewayStreamer wires the streamer to the fake gateway
// through the REAL hermes client (the session_id travels in the client's
// run-creating POSTs — the property under test).
func newCumulativeGatewayStreamer(t *testing.T, g *cumGateway, rec *telemetry.Recorder, bus *events.Bus) *PieceStreamer {
	t.Helper()
	srv := httptest.NewServer(g.handler(t))
	t.Cleanup(srv.Close)
	cli := hermes.New(hermes.Config{
		BaseURL:   srv.URL + "/v1",
		Model:     "hermes-agent",
		SessionID: cumTestSession,
		APIKey:    "test-key",
		Timeout:   10 * time.Second,
	})
	cfg := enabledCfg(srv.URL)
	cfg.SendMode = string(ModeCumulative)
	cfg.Hermes.SessionID = cumTestSession
	s := NewPieceStreamerUpstream(cfg, bus, cli, rec)
	s.Start()
	t.Cleanup(s.Stop)
	return s
}

// The whole utterance — every prefix run and the [FINAL] close — lands on
// ONE session_id, serialized: each run-creating POST only happens after the
// previous run's terminal poll. Each run's output surfaces as one
// agent_reply; the telemetry record counts every send and run.
func TestCumulativeGateway_OneSessionSerializedRuns(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Prefix 1: locks [x.] → the session-opening run (preamble folded).
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	runs := g.waitRuns(t, 1)
	if runs[0].input != cumulativePreamble+"\n\nx." || runs[0].session != cumTestSession {
		t.Fatalf("run 1 = %+v, want the session-opening input on session %q", runs[0], cumTestSession)
	}

	// The worker polls run-1 (still "running") and waits INSIDE the
	// delivery — prefix 2 is NOT posted concurrently.
	g.waitEvent(t, "get:run-1")
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.") // locks [x. b c d] while run-1 runs
	if _, runs := g.snapshot(); len(runs) != 1 {
		t.Fatalf("prefix 2 posted while run-1 is active (%d runs) — not serialized", len(runs))
	}

	// Terminal run-1 → the terminal poll completes → prefix 2 posts.
	g.complete("run-1", "ack-1")
	runs = g.waitRuns(t, 2)
	if runs[1].input != "x. b c d" || runs[1].session != cumTestSession {
		t.Errorf("run 2 = %+v, want the full prefix (no preamble) on session %q", runs[1], cumTestSession)
	}
	// Order pin: run-2's POST only happens AFTER run-1's terminal poll.
	if g.waitEvent(t, "start:run-2") < g.waitEvent(t, "getdone:run-1") {
		t.Error("prefix 2 posted before run-1's terminal poll completed")
	}
	// Both piece outputs must surface BEFORE the close is published: the
	// close seals the exchange, and a piece run still in flight at seal
	// time is stopped as an orphan (its text is superseded by the
	// authoritative close run) — publishing the close earlier races the
	// reply sequence.
	g.complete("run-2", "ack-2")
	for _, want := range []string{"ack-1", "ack-2"} {
		e := waitReply(t, replies)
		if e.Transcription == nil || *e.Transcription != want {
			t.Fatalf("reply = %v, want %q", e.Transcription, want)
		}
	}

	// The [FINAL] close is the LAST run on the SAME session.
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j."))
	runs = g.waitRuns(t, 3)
	if runs[2].input != FinalInput("x. b c d e f. g. h. i. j.") || runs[2].session != cumTestSession {
		t.Errorf("run 3 = %+v, want the [FINAL] close on session %q", runs[2], cumTestSession)
	}
	g.complete("run-3", "ack-3")
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "ack-3" {
		t.Errorf("reply = %v, want %q", e.Transcription, "ack-3")
	}
	assertNoReplies(t, replies, "one reply per run")

	// ONE llm_send per run-creating delivery (kinds cumulative, cumulative,
	// final) — and NO chat-completions call ever reached the gateway.
	assertSendEvent(t, waitSend(t, sends, "prefix 1"), llmSendKindCumulative, cumulativePreamble+"\n\nx.", "dev1")
	assertSendEvent(t, waitSend(t, sends, "prefix 2"), llmSendKindCumulative, "x. b c d", "dev1")
	assertSendEvent(t, waitSend(t, sends, "final"), llmSendKindFinal, FinalInput("x. b c d e f. g. h. i. j."), "dev1")
	assertNoMoreLLMSends(t, sends, "cumulative runs only")
	if n := g.countEvents("chat"); n != 0 {
		t.Errorf("%d chat-completions call(s) reached the gateway, want 0", n)
	}

	// Telemetry: three sends, three runs, one record finished completed.
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 3 || r.Runs != 3 || r.FirstOutputMS < 0 {
		t.Errorf("record = %+v, want completed with sends 3, runs 3, FirstOutputMS stamped", r)
	}
	st := s.Status()
	if st.PiecesSent != 2 || st.FinalsSent != 1 || st.Replies != 3 {
		t.Errorf("status = %+v, want PiecesSent 2, FinalsSent 1, Replies 3", st)
	}
}

// An ambiguous run-creating failure mid-utterance suppresses every further
// run-creating send (pieces AND the close): the record fails honestly, no
// blind retry reaches the gateway.
func TestCumulativeGateway_AmbiguousStartSuppresses(t *testing.T) {
	shrinkPollBudgets(t, 30*time.Second)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	sends := collectLLMSends(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Prefix 1 succeeds and completes.
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	g.waitRuns(t, 1)
	g.complete("run-1", "ack-1")
	waitReply(t, replies)

	// Both run-creating ATTEMPTS were real sends of text to the LLM, so
	// both published their llm_send (prefix 1, then the ambiguous prefix 2
	// — published BEFORE the POST, like every attempt).
	assertSendEvent(t, waitSend(t, sends, "prefix 1"), llmSendKindCumulative, cumulativePreamble+"\n\nx.", "dev1")
	g.setFailNext(1)
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.")
	g.waitEvent(t, "run500:")
	assertSendEvent(t, waitSend(t, sends, "the ambiguous prefix-2 attempt"), llmSendKindCumulative, "x. b c d", "dev1")

	// Further releases are suppressed: no run-creating POST reaches the
	// gateway, the Suppressed counter carries them.
	s.OnPartial("x. b c d e f. g. h. i. j. k. l.")
	s.OnPartial("x. b c d e f. g. h. i. j. k. l. m. n.")
	deadline := time.Now().Add(5 * time.Second)
	for s.Status().Suppressed == 0 {
		if time.Now().After(deadline) {
			t.Fatal("suppressed piece delivery never counted")
		}
		time.Sleep(2 * time.Millisecond)
	}

	// The close takes the same suppression branch: the record fails
	// honestly and NOTHING further is published or posted.
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j. k. l. m. n."))
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "failed" {
		t.Errorf("record outcome = %q, want failed (suppressed close)", r.Outcome)
	}
	if n := len(g.waitRuns(t, 1)); n != 1 {
		t.Errorf("%d accepted run(s), want exactly 1 (the suppressed sends posted nothing)", n)
	}
	assertNoMoreLLMSends(t, sends, "the suppressed pieces and close")
	assertNoReplies(t, replies, "only run-1 answered")
}

// A 409 on a cumulative run-creating POST (the gateway's one-active-run
// conflict against the previous prefix's run, whose poll gave up) gets the
// steer path's single-replacement convention: clean up the tracked run
// (Stop the non-terminal one), then start EXACTLY ONE replacement carrying
// the SAME full-prefix input — no further replacement on a second rejection.
func TestCumulativeGateway_409SingleReplacement(t *testing.T) {
	// A tight poll budget makes prefix 1's run give up WHILE it is still
	// running — the state that holds the gateway's single active slot and
	// forces the next run-creating POST into a 409.
	shrinkPollBudgets(t, 80*time.Millisecond)
	g := newCumGateway()
	rec := telemetry.NewRecorder()
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := newCumulativeGatewayStreamer(t, g, rec, bus)

	bus.Publish(events.Event{EventType: eventTypeWakewordDetected, DeviceID: "dev1"})

	// Prefix 1: run-1 starts, its poll gives up (run-1 stays "running"),
	// the run flag survives the give-up for exactly this cleanup.
	s.OnPartial("x. b c d")
	s.OnPartial("x. b c d e")
	g.waitRuns(t, 1)

	// Prefix 2 posts the full prefix → 409 (run-1 holds the slot) →
	// cleanup (GetRun + Stop) → ONE replacement with the SAME input.
	s.OnPartial("x. b c d e f. g.")
	s.OnPartial("x. b c d e f. g. h. i. j.")
	g.waitEvent(t, "run409:x. b c d")
	runs := g.waitRuns(t, 2)
	if runs[1].input != "x. b c d" || runs[1].session != cumTestSession {
		t.Errorf("replacement = %+v, want the SAME full-prefix input on session %q", runs[1], cumTestSession)
	}
	// "Single" means exactly one: one rejection, one replacement — no
	// second 409, no third attempt.
	if n := g.countEvents("run409:"); n != 1 {
		t.Errorf("%d 409 rejection(s) logged, want exactly 1", n)
	}
	// The conflicting run was cleaned up: its status polled, then stopped.
	g.waitEvent(t, "stop:run-1")
	if g.waitEvent(t, "start:run-2") < g.waitEvent(t, "stop:run-1") {
		t.Error("replacement posted before the conflicting run was stopped")
	}

	// The replacement run's output surfaces; the close completes the
	// exchange on the same session.
	g.complete("run-2", "ack-2")
	waitReply(t, replies)
	bus.Publish(speechEvent("x. b c d e f. g. h. i. j."))
	runs = g.waitRuns(t, 3)
	if runs[2].input != FinalInput("x. b c d e f. g. h. i. j.") || runs[2].session != cumTestSession {
		t.Errorf("close = %+v, want the [FINAL] close on session %q", runs[2], cumTestSession)
	}
	g.complete("run-3", "ack-3")
	e := waitReply(t, replies)
	if e.Transcription == nil || *e.Transcription != "ack-3" {
		t.Errorf("close reply = %v, want %q", e.Transcription, "ack-3")
	}

	// Every run carried the configured session (run-1 never answered — its
	// output never surfaces).
	_, allRuns := g.snapshot()
	for _, run := range allRuns {
		if run.session != cumTestSession {
			t.Errorf("run %+v on session %q, want %q", run, run.session, cumTestSession)
		}
	}
	r := awaitRecord(t, rec, 1)
	if r.Outcome != "completed" || r.Sends != 4 || r.Runs != 3 {
		t.Errorf("record = %+v, want completed with sends 4 (prefix, 409'd prefix, replacement, final), runs 3", r)
	}
	st := s.Status()
	if st.PiecesSent != 3 || st.FinalsSent != 1 || st.Replies != 2 {
		t.Errorf("status = %+v, want PiecesSent 3, FinalsSent 1, Replies 2", st)
	}
}
