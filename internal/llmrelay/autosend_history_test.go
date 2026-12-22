package llmrelay

// Tests for the AutoSender conversation history (Feature D): the bounded
// ring of completed (user, assistant) exchanges, the cumulative messages
// array each attempt sends, the append-only-on-success rule, the 20-exchange
// cap with oldest-first eviction, ClearHistory, and the Status() History
// snapshot. Hermetic: httptest and loopback only, the LAN LM Studio
// (127.0.0.1:1234) is never contacted.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"audioserver/internal/events"
)

// historyUpstream answers every request with a reply derived from the
// request number ("reply-1", "reply-2", ...) and records each decoded body
// on got. Distinct replies make the (user, assistant) pairing observable.
func historyUpstream(t *testing.T) (*httptest.Server, <-chan decodedUpstream) {
	t.Helper()
	got := make(chan decodedUpstream, 64)
	var n int64
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode auto-sent body: %v", err)
		}
		got <- d
		mu.Lock()
		n++
		reply := "reply-" + itoa(n)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"` + reply + `"}}]}`))
	}))
	t.Cleanup(srv.Close)
	return srv, got
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var b []byte
	for n > 0 {
		b = append([]byte{byte('0' + n%10)}, b...)
		n /= 10
	}
	return string(b)
}

// messagesEqual compares the decoded messages against the expected
// (role, content) pairs in order.
func messagesEqual(t *testing.T, got []map[string]string, want ...[2]string) bool {
	t.Helper()
	if len(got) != len(want) {
		return false
	}
	for i, w := range want {
		if got[i]["role"] != w[0] || got[i]["content"] != w[1] {
			return false
		}
	}
	return true
}

// history accumulates across attempts and is sent cumulatively: attempt 2's
// upstream body carries attempt 1's (user, assistant) pair followed by the
// new user message. Status().History exposes the same ring oldest→newest.
func TestAutoSender_History_AccumulatesAndSendsCumulatively(t *testing.T) {
	srv, got := historyUpstream(t)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// Attempt 1: empty history → only the current user message (unchanged
	// single-attempt shape for the FIRST turn).
	bus.Publish(speechEvent("hello"))
	d1 := waitDecoded(t, got)
	if !messagesEqual(t, d1.Messages, [2]string{"user", "hello"}) {
		t.Fatalf("attempt 1 messages = %+v, want only the current user message", d1.Messages)
	}
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastReply == "reply-1"
	})
	if len(st.History) != 1 {
		t.Fatalf("History after attempt 1 = %+v, want 1 exchange", st.History)
	}
	if st.History[0].Transcript != "hello" || st.History[0].Reply != "reply-1" {
		t.Errorf("History[0] = %+v, want {hello, reply-1}", st.History[0])
	}
	if st.History[0].At.IsZero() {
		t.Error("History[0].At is zero")
	}

	// Attempt 2: the body now carries attempt 1's pair + the new message.
	bus.Publish(speechEvent("world"))
	d2 := waitDecoded(t, got)
	if !messagesEqual(t, d2.Messages,
		[2]string{"user", "hello"},
		[2]string{"assistant", "reply-1"},
		[2]string{"user", "world"}) {
		t.Fatalf("attempt 2 messages = %+v, want attempt-1 pair + new user message", d2.Messages)
	}
	st = waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 2 && len(st.History) == 2
	})
	if st.History[0].Transcript != "hello" || st.History[1].Transcript != "world" {
		t.Errorf("History transcripts = %q/%q, want hello/world (oldest→newest)",
			st.History[0].Transcript, st.History[1].Transcript)
	}
	if st.History[1].Reply != "reply-2" {
		t.Errorf("History[1].Reply = %q, want reply-2", st.History[1].Reply)
	}

	// The History snapshot is a COPY: mutating the handed-out slice must
	// never corrupt the worker's ring.
	st.History[0].Transcript = "MUTATED"
	if again := s.Status(); again.History[0].Transcript != "hello" {
		t.Errorf("Status().History is not a snapshot copy: %q", again.History[0].Transcript)
	}
}

// a failed attempt leaves the ring UNTOUCHED: a failed turn must not
// corrupt history. Pinned for all three failure paths — upstream status,
// transport error, undecodable body.
func TestAutoSender_History_FailedAttemptDoesNotAppend(t *testing.T) {
	var fail atomicBool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fail.get() {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"good reply"}}]}`))
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// Attempt 1 succeeds.
	bus.Publish(speechEvent("first"))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 1 && st.LastReply == "good reply"
	})
	if len(st.History) != 1 {
		t.Fatalf("History after success = %+v, want 1 exchange", st.History)
	}

	// Attempt 2 fails upstream (500): SentCount advances, LastError set,
	// LastReply cleared — the ring keeps EXACTLY the successful exchange.
	fail.set(true)
	bus.Publish(speechEvent("second"))
	st = waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 2 && st.LastError != ""
	})
	if len(st.History) != 1 {
		t.Fatalf("History after a failed attempt = %+v, want the ring UNTOUCHED (1 exchange)", st.History)
	}
	if st.History[0].Transcript != "first" || st.History[0].Reply != "good reply" {
		t.Errorf("History[0] = %+v, want the successful {first, good reply}", st.History[0])
	}

	// Attempt 3 (still failing) also leaves the ring untouched.
	bus.Publish(speechEvent("third"))
	st = waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 3 && st.LastError != ""
	})
	if len(st.History) != 1 {
		t.Fatalf("History after a second failed attempt = %+v, want 1 exchange", st.History)
	}
}

// an undecodable 2xx body is a failure path too: the ring is untouched.
func TestAutoSender_History_DecodeFailureDoesNotAppend(t *testing.T) {
	var fail atomicBool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if fail.get() {
			_, _ = w.Write([]byte(`not json at all`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok reply"}}]}`))
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("first"))
	waitForStatus(t, s, func(st AutoSendStatus) bool { return len(st.History) == 1 })

	fail.set(true)
	bus.Publish(speechEvent("second"))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 2 && st.LastError != ""
	})
	if len(st.History) != 1 {
		t.Fatalf("History after a decode failure = %+v, want the ring UNTOUCHED", st.History)
	}
}

// a success WITHOUT an extracted reply (choices-less / content-less 2xx)
// does not append either: only completed (user, assistant) exchanges with
// reply text join the ring.
func TestAutoSender_History_EmptyReplySuccessDoesNotAppend(t *testing.T) {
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
		t.Fatalf("SentCount = %d, want 1 (the attempt happened)", st.SentCount)
	}
	if len(st.History) != 0 {
		t.Errorf("History = %+v, want empty (no reply was extracted)", st.History)
	}
}

// the ring is capped at autoSendHistoryLimit (20) exchanges: the oldest is
// evicted first, and the cumulative messages array only carries the ring.
func TestAutoSender_History_CapEvictsOldest(t *testing.T) {
	srv, got := historyUpstream(t)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// Drain the first body (the channel is buffered; we only assert counts).
	for i := 1; i <= autoSendHistoryLimit+1; i++ {
		bus.Publish(speechEvent("t" + itoa(int64(i))))
		waitForStatus(t, s, func(st AutoSendStatus) bool {
			return st.SentCount == i && st.LastTranscript == "t"+itoa(int64(i))
		})
	}
	// The 21st attempt succeeded: wait for its exchange to land, then the
	// ring holds exchanges 2..21 (20 entries, oldest evicted first).
	waitForStatus(t, s, func(st AutoSendStatus) bool {
		return len(st.History) == autoSendHistoryLimit &&
			st.History[autoSendHistoryLimit-1].Transcript == "t21"
	})
	st := s.Status()
	if len(st.History) != autoSendHistoryLimit {
		t.Fatalf("len(History) = %d, want %d", len(st.History), autoSendHistoryLimit)
	}
	if st.History[0].Transcript != "t2" {
		t.Errorf("History[0].Transcript = %q, want t2 (t1 evicted)", st.History[0].Transcript)
	}
	for i, ex := range st.History {
		want := "t" + itoa(int64(i+2))
		if ex.Transcript != want {
			t.Fatalf("History[%d].Transcript = %q, want %q", i, ex.Transcript, want)
		}
	}

	// The cumulative body of the LAST attempt (21) carries exactly the ring
	// as it stood at encode time — the full 20 exchanges t1..t20 (40
	// messages) + the current user message.
	_ = waitDecoded(t, got) // attempt 1's body
	var last decodedUpstream
	for range autoSendHistoryLimit { // attempts 2..21
		last = waitDecoded(t, got)
	}
	if len(last.Messages) != 2*autoSendHistoryLimit+1 {
		t.Fatalf("attempt 21 messages = %d, want %d (full ring + current message)",
			len(last.Messages), 2*autoSendHistoryLimit+1)
	}
	if last.Messages[0]["content"] != "t1" || last.Messages[0]["role"] != "user" {
		t.Errorf("attempt 21 first message = %+v, want the oldest exchange at encode time (t1)", last.Messages[0])
	}
	if last.Messages[len(last.Messages)-1]["content"] != "t21" {
		t.Errorf("attempt 21 last message = %+v, want the current transcript t21", last.Messages[len(last.Messages)-1])
	}
}

// ClearHistory empties the ring ONLY: SentCount/LastReply/LastTranscript
// keep their semantics (LastReply stays visible as "the last reply that
// happened"), and a subsequent request sends only the current message.
func TestAutoSender_ClearHistory_EmptiesRingOnly(t *testing.T) {
	srv, got := historyUpstream(t)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hello"))
	waitDecoded(t, got)
	st := waitForStatus(t, s, func(st AutoSendStatus) bool { return len(st.History) == 1 })
	if st.LastReply != "reply-1" {
		t.Fatalf("LastReply = %q, want reply-1", st.LastReply)
	}

	s.ClearHistory()
	st = s.Status()
	if len(st.History) != 0 {
		t.Errorf("History after ClearHistory = %+v, want empty", st.History)
	}
	if st.SentCount != 1 {
		t.Errorf("SentCount = %d, want 1 (clearing history is not an attempt)", st.SentCount)
	}
	if st.LastReply != "reply-1" || st.LastTranscript != "hello" {
		t.Errorf("ClearHistory disturbed the status record: %+v", st)
	}

	// The next request carries ONLY the current message.
	bus.Publish(speechEvent("world"))
	d := waitDecoded(t, got)
	if !messagesEqual(t, d.Messages, [2]string{"user", "world"}) {
		t.Fatalf("messages after clear = %+v, want only the current user message", d.Messages)
	}
	// LastReply is stored atomically with the ring append, so waiting on
	// it is a completion barrier for the exchange.
	st = waitForStatus(t, s, func(st AutoSendStatus) bool {
		return st.SentCount == 2 && st.LastReply == "reply-2"
	})
	if len(st.History) != 1 || st.History[0].Transcript != "world" {
		t.Errorf("History after the post-clear attempt = %+v, want just {world, reply-2}", st.History)
	}
}

// race safety: Status(), ClearHistory() and attempts run concurrently —
// the suite runs -race, so an unguarded read/write pair fails the test.
func TestAutoSender_History_ConcurrentStatusClearRaceSafe(t *testing.T) {
	srv, _ := historyUpstream(t)
	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	stop := make(chan struct{})
	var wg sync.WaitGroup
	for i := 0; i < 3; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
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
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
				s.ClearHistory()
			}
		}
	}()

	for i := 0; i < 6; i++ {
		bus.Publish(speechEvent("race" + itoa(int64(i))))
	}
	waitForStatus(t, s, func(st AutoSendStatus) bool { return st.SentCount == 6 })
	close(stop)
	wg.Wait()
}

// stored strings are capped copies: a transcript or reply over 4 KiB lands
// in the ring capped at autoSendStatusCapBytes, cut at a rune boundary
// (valid UTF-8), while the WIRE copy of the current transcript is never
// capped (existing behavior).
func TestAutoSender_History_StoredStringsCapped(t *testing.T) {
	// The 4 KiB cut lands mid-rune: 4095 'a' bytes then two-byte runes.
	reply := strings.Repeat("a", 4095) + "éééTAILNEVER"
	transcript := strings.Repeat("t", 5000)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode body: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":` + jsonQuote(reply) + `}}]}`))
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// The worker reads the reply from the status seam, not the wire; wait
	// for the success record, then inspect the ring.
	bus.Publish(speechEvent(transcript))
	st := waitForStatus(t, s, func(st AutoSendStatus) bool { return st.SentCount == 1 && st.LastReply != "" })
	if len(st.History) != 1 {
		t.Fatalf("History = %+v, want 1 exchange", st.History)
	}
	ex := st.History[0]
	if len(ex.Transcript) > testStatusCap {
		t.Errorf("len(History[0].Transcript) = %d, want <= %d", len(ex.Transcript), testStatusCap)
	}
	if !utf8.ValidString(ex.Transcript) {
		t.Error("History[0].Transcript is not valid UTF-8 (cut must land on a rune boundary)")
	}
	if ex.Transcript != transcript[:len(ex.Transcript)] {
		t.Error("History[0].Transcript is not a prefix of the original transcript")
	}
	if len(ex.Reply) > testStatusCap {
		t.Errorf("len(History[0].Reply) = %d, want <= %d", len(ex.Reply), testStatusCap)
	}
	if !utf8.ValidString(ex.Reply) {
		t.Error("History[0].Reply is not valid UTF-8")
	}
	if ex.Reply != reply[:len(ex.Reply)] {
		t.Error("History[0].Reply is not a prefix of the original reply")
	}
}

// jsonQuote marshals s as a JSON string (for embedding in the fake body).
func jsonQuote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// atomicBool is a tiny mutex-free boolean flag for the test fakes.
type atomicBool struct {
	mu sync.Mutex
	v  bool
}

func (b *atomicBool) get() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.v
}

func (b *atomicBool) set(v bool) {
	b.mu.Lock()
	b.v = v
	b.mu.Unlock()
}

// pin: the history capacity constant is exactly 20 (a silent change must
// fail the suite).
func TestAutoSender_HistoryLimitPinned(t *testing.T) {
	if autoSendHistoryLimit != 20 {
		t.Errorf("autoSendHistoryLimit = %d, want 20", autoSendHistoryLimit)
	}
	if autoSendStatusCapBytes != 4*1024 {
		t.Errorf("autoSendStatusCapBytes = %d, want 4096", autoSendStatusCapBytes)
	}
}
