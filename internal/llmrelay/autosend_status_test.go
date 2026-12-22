package llmrelay

// Tests for the AutoSender status seam: the mutex-guarded record the TUI
// displays (last transcript, last reply, last error, attempt count). The
// queue/drop/gate/shutdown behavior is pinned by autosend_test.go and must
// stay exactly as-is — these tests are purely additive. Hermetic: httptest
// and loopback only, the LAN LM Studio (127.0.0.1:1234) is never
// contacted.

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"audioserver/internal/events"
)

// autoSendStatusCapBytes is the pinned storage cap for LastReply and
// LastTranscript (4 KiB). The tests below pin the cap against the
// implementation constant, so a silent change to either fails the suite.
const testStatusCap = 4 * 1024

// waitForStatus polls s.Status() until pred holds (the worker is
// asynchronous), failing the test after 5s.
func waitForStatus(t *testing.T, s *AutoSender, pred func(AutoSendStatus) bool) AutoSendStatus {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		st := s.Status()
		if pred(st) {
			return st
		}
		if time.Now().After(deadline) {
			t.Fatalf("status never satisfied predicate; last = %+v", st)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// rawUpstream answers every request with the given raw body.
func rawUpstream(t *testing.T, body string, status int) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

// success: a completed attempt records the reply text, the transcript that
// produced it, the configured model, a non-zero LastAt, SentCount = 1 and
// an empty LastError.
func TestAutoSender_Status_SuccessRecordsReplyCount(t *testing.T) {
	srv, got, _ := completionUpstream(t, "pong from lm studio")

	cfg := enabledCfg(srv.URL)
	cfg.Model = "qwen3-35b-a3b"
	bus := events.NewBus()
	s := NewAutoSender(cfg, bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hello jarvis"))
	waitDecoded(t, got)

	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastReply != ""
	})
	if st.LastReply != "pong from lm studio" {
		t.Errorf("LastReply = %q, want %q", st.LastReply, "pong from lm studio")
	}
	if st.LastError != "" {
		t.Errorf("LastError = %q, want empty on success", st.LastError)
	}
	if st.LastTranscript != "hello jarvis" {
		t.Errorf("LastTranscript = %q, want %q", st.LastTranscript, "hello jarvis")
	}
	if st.LastModel != "qwen3-35b-a3b" {
		t.Errorf("LastModel = %q, want %q", st.LastModel, "qwen3-35b-a3b")
	}
	if st.LastAt.IsZero() {
		t.Error("LastAt is zero after a successful send")
	}
	if d := time.Since(st.LastAt); d > time.Minute {
		t.Errorf("LastAt = %v, unexpectedly old (%v ago)", st.LastAt, d)
	}
}

// error: a failing attempt records LastError, CLEARS the stale LastReply
// (the TUI shows the error, never an old reply), keeps counting (SentCount
// pins ATTEMPTS, not successes), and updates LastTranscript/LastAt.
func TestAutoSender_Status_ErrorRecordsAndClearsReply(t *testing.T) {
	var n atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if n.Add(1) == 1 {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"first reply"}}]}`))
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// Attempt 1 succeeds and records the reply.
	bus.Publish(speechEvent("first"))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastReply == "first reply"
	})
	if st.LastError != "" {
		t.Fatalf("LastError = %q after success, want empty", st.LastError)
	}

	// Attempt 2 fails upstream (500): the error is recorded, the stale
	// reply is cleared, and the attempt counter still advanced.
	bus.Publish(speechEvent("second"))
	st = waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 2 && st.LastError != ""
	})
	if st.LastReply != "" {
		t.Errorf("LastReply = %q, want cleared after an error", st.LastReply)
	}
	if !strings.Contains(st.LastError, "500") {
		t.Errorf("LastError = %q, want it to name the status 500", st.LastError)
	}
	if st.LastTranscript != "second" {
		t.Errorf("LastTranscript = %q, want %q", st.LastTranscript, "second")
	}
	if st.SentCount != 2 {
		t.Errorf("SentCount = %d, want 2 (attempts, not successes)", st.SentCount)
	}
}

// transport error: a connection failure is recorded as LastError with the
// reply cleared and the attempt counted.
func TestAutoSender_Status_TransportErrorRecorded(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	url := srv.URL
	srv.Close() // nothing listening any more → the POST fails to connect

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(url), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("doomed"))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastError != ""
	})
	if st.LastReply != "" {
		t.Errorf("LastReply = %q, want cleared after a transport error", st.LastReply)
	}
	if st.LastTranscript != "doomed" {
		t.Errorf("LastTranscript = %q, want %q", st.LastTranscript, "doomed")
	}
}

// caps: LastReply and LastTranscript are stored capped at 4 KiB, cut at a
// rune boundary (valid UTF-8), while the WIRE copy of the transcript is
// still sent in full (the cap is storage-only — existing behavior kept).
func TestAutoSender_Status_StoredStringsCappedAt4KiB(t *testing.T) {
	// The 4 KiB cut lands mid-rune: 4095 'a' bytes then two-byte runes, so
	// a naive byte cut would end on a lone 0xC3 (invalid UTF-8).
	reply := strings.Repeat("a", 4095) + "éééTAILNEVER"
	transcript := strings.Repeat("t", 5000)

	srv, got, _ := completionUpstream(t, reply)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent(transcript))
	d := waitDecoded(t, got)

	// The wire transcript is NOT capped.
	if len(d.Messages) != 1 || len(d.Messages[0]["content"]) != 5000 {
		t.Errorf("wire transcript length = %d, want the full 5000 (cap is storage-only)",
			len(d.Messages[0]["content"]))
	}

	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastReply != ""
	})
	if len(st.LastReply) > testStatusCap {
		t.Errorf("len(LastReply) = %d, want <= %d", len(st.LastReply), testStatusCap)
	}
	if !utf8.ValidString(st.LastReply) {
		t.Error("LastReply is not valid UTF-8 (cut must land on a rune boundary)")
	}
	if st.LastReply != reply[:len(st.LastReply)] {
		t.Error("LastReply is not a prefix of the original reply")
	}
	if len(st.LastReply) < testStatusCap-8 {
		t.Errorf("len(LastReply) = %d, want near the %d cap", len(st.LastReply), testStatusCap)
	}
	if len(st.LastTranscript) > testStatusCap {
		t.Errorf("len(LastTranscript) = %d, want <= %d", len(st.LastTranscript), testStatusCap)
	}
	if !utf8.ValidString(st.LastTranscript) {
		t.Error("LastTranscript is not valid UTF-8")
	}
	if st.LastTranscript != transcript[:len(st.LastTranscript)] {
		t.Error("LastTranscript is not a prefix of the original transcript")
	}
}

// race safety: Status() may be called concurrently with the worker while
// attempts complete — the suite runs -race, so an unguarded read/write
// pair fails the test.
func TestAutoSender_Status_ConcurrentReadersRaceSafe(t *testing.T) {
	srv, _, _ := completionUpstream(t, "ok")
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	stop := make(chan struct{})
	var readers sync.WaitGroup
	for i := 0; i < 4; i++ {
		readers.Add(1)
		go func() {
			defer readers.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = s.Status()
				}
			}
		}()
	}

	for i := 0; i < 8; i++ {
		bus.Publish(speechEvent("race"))
	}
	st := waitForStatus(t, s, func(st AutoSendStatus) bool { return st.SentCount == 8 })
	if st.SentCount != 8 {
		t.Errorf("SentCount = %d, want 8", st.SentCount)
	}
	close(stop)
	readers.Wait()
}

// waitForLog polls the captured log until substr appears (the worker logs
// through slog.Default). The log lines fire AFTER the status record is
// written, so a log hit is a reliable completion barrier.
func waitForLog(t *testing.T, cap *logCapture, substr string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cap.contains(substr) {
		if time.Now().After(deadline) {
			t.Fatalf("log line %q never appeared", substr)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// defensive parsing: a 2xx JSON body WITHOUT the content field is a
// success with an empty reply — never a panic, never a stale display.
func TestAutoSender_Status_MissingContentField_EmptyReplySuccess(t *testing.T) {
	cap := captureLogs(t)
	srv := rawUpstream(t, `{"choices":[{"message":{"role":"assistant"}}]}`, http.StatusOK)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hi"))
	waitForLog(t, cap, "llm auto-send reply") // recorded after the success path
	st := s.Status()
	if st.SentCount != 1 {
		t.Fatalf("SentCount = %d, want 1", st.SentCount)
	}
	if st.LastReply != "" {
		t.Errorf("LastReply = %q, want empty when the content field is absent", st.LastReply)
	}
	if st.LastError != "" {
		t.Errorf("LastError = %q, want empty (missing field is not an error)", st.LastError)
	}
}

// defensive parsing: a 2xx body with no choices is a success with an
// empty reply (the existing Warn-and-continue behavior, now visible).
func TestAutoSender_Status_NoChoices_EmptyReplySuccess(t *testing.T) {
	cap := captureLogs(t)
	srv := rawUpstream(t, `{"choices":[]}`, http.StatusOK)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hi"))
	waitForLog(t, cap, "carried no choices") // recorded after the success path
	st := s.Status()
	if st.SentCount != 1 {
		t.Fatalf("SentCount = %d, want 1", st.SentCount)
	}
	if st.LastReply != "" || st.LastError != "" {
		t.Errorf("status = %+v, want empty reply and empty error for a choices-less success", st)
	}
}

// defensive parsing: a 2xx body that is not valid JSON is an upstream
// fault — recorded as LastError so no stale reply can display.
func TestAutoSender_Status_MalformedJSON_RecordsDecodeError(t *testing.T) {
	srv := rawUpstream(t, `not json at all`, http.StatusOK)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hi"))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastError != ""
	})
	if st.LastReply != "" {
		t.Errorf("LastReply = %q, want cleared after a decode error", st.LastReply)
	}
	if !strings.Contains(st.LastError, "decode") {
		t.Errorf("LastError = %q, want it to name the decode failure", st.LastError)
	}
}
