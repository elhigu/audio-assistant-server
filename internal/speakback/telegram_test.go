package speakback

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
)

// tgSpy is the TelegramSender test double.
type tgSpy struct {
	mu    sync.Mutex
	sents []string
	err   error
	calls int
}

func (s *tgSpy) Send(ctx context.Context, text string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls++
	if s.err != nil {
		return s.err
	}
	s.sents = append(s.sents, text)
	return nil
}

func (s *tgSpy) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

// newTGHarness: the speakback flow with a Telegram sender attached;
// tgEnabled controls whether the service mirrors at all.
func newTGHarness(t *testing.T, tgEnabled bool) (*harness, *tgSpy) {
	t.Helper()
	spy := &tgSpy{}
	h := newHarnessOpt(t, true, func(svc *Service) { svc.SetTelegram(spy, tgEnabled) })
	return h, spy
}

func TestTelegram_OneMessagePerExchange(t *testing.T) {
	h, spy := newTGHarness(t, true)
	// A 3-chunk steer exchange: each chunk's agent_reply carries its spoken
	// text; exactly ONE sendMessage with the final combined text when the
	// exchange closes (the next wakeword).
	h.agentReply("mic-1", "[SAY]chunk one[/SAY]")
	h.agentReply("mic-1", "[SAY]chunk two[/SAY]")
	h.agentReply("mic-1", "[SAY]chunk three[/SAY]")
	h.bus.Publish(events.Event{EventType: "wakeword_detected", Timestamp: time.Now(), DeviceID: "mic-1"})
	waitFor(t, func() bool { return spy.count() == 1 })
	time.Sleep(50 * time.Millisecond)
	if spy.count() != 1 {
		t.Errorf("sendMessage calls = %d, want exactly 1", spy.count())
	}
	if spy.sents[0] != "chunk three" {
		t.Errorf("message = %q, want the final combined spoken text", spy.sents[0])
	}
}

func TestTelegram_SupersedeCarriesSupersedingText(t *testing.T) {
	h, spy := newTGHarness(t, true)
	h.agentReply("mic-1", "[SAY]first[/SAY]")
	h.agentReply("mic-1", "[SAY]second[/SAY]")
	h.bus.Publish(events.Event{EventType: "wakeword_detected", Timestamp: time.Now(), DeviceID: "mic-1"})
	waitFor(t, func() bool { return spy.count() == 1 })
	time.Sleep(50 * time.Millisecond)
	if spy.count() != 1 {
		t.Errorf("sendMessage calls = %d, want exactly 1", spy.count())
	}
	if spy.sents[0] != "second" {
		t.Errorf("message = %q, want the superseding text only", spy.sents[0])
	}
}

func TestTelegram_SendFailureSkippedEvent(t *testing.T) {
	h, spy := newTGHarness(t, true)
	spy.err = errors.New("telegram: status 401: unauthorized")
	h.agentReply("mic-1", "[SAY]hello[/SAY]")
	h.bus.Publish(events.Event{EventType: "wakeword_detected", Timestamp: time.Now(), DeviceID: "mic-1"})
	e := h.rec.waitFor(t, "tts_skipped")
	if got := e.Metadata["reason"]; got != "telegram-error" {
		t.Errorf("reason = %v, want telegram-error", got)
	}
	// The token never appears in event output (the sender's error text
	// must not carry it either).
	raw, _ := json.Marshal(e)
	if strings.Contains(string(raw), "s3cret") || strings.Contains(string(raw), "TELEGRAM_BOT_TOKEN") {
		t.Errorf("event leaks token-ish content: %s", raw)
	}
}

func TestTelegram_DisabledZeroCalls(t *testing.T) {
	h, spy := newTGHarness(t, false)
	h.agentReply("mic-1", "[SAY]hello[/SAY]")
	h.bus.Publish(events.Event{EventType: "wakeword_detected", Timestamp: time.Now(), DeviceID: "mic-1"})
	time.Sleep(80 * time.Millisecond)
	if spy.count() != 0 {
		t.Errorf("disabled Telegram sent %d messages, want 0", spy.count())
	}
}

// --- the real client against an httptest fake (never real Telegram) ---

func TestTelegramClient_SendRequestShape(t *testing.T) {
	t.Setenv("TG_TEST_TOKEN", "s3cret-token")
	var gotPath string
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &gotBody)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	s := NewTelegramSender(config.TelegramConfig{
		BotTokenEnv: "TG_TEST_TOKEN",
		ChatID:      "42",
		BaseURL:     srv.URL,
	})
	if err := s.Send(context.Background(), "hello there"); err != nil {
		t.Fatalf("Send: %v", err)
	}
	if gotPath != "/bots3cret-token/sendMessage" {
		t.Errorf("path = %q, want /bot<s3cret-token>/sendMessage", gotPath)
	}
	if gotBody["chat_id"] != "42" || gotBody["text"] != "hello there" {
		t.Errorf("body = %v, want chat_id 42 + the text", gotBody)
	}
}

func TestTelegramClient_TokenAbsent(t *testing.T) {
	t.Setenv("TG_TEST_TOKEN", "")
	called := false
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { called = true }))
	defer srv.Close()

	s := NewTelegramSender(config.TelegramConfig{BotTokenEnv: "TG_TEST_TOKEN", ChatID: "42", BaseURL: srv.URL})
	err := s.Send(context.Background(), "hi")
	if err == nil {
		t.Fatal("want error when the token env var is unset")
	}
	if called {
		t.Error("HTTP call made without a token")
	}
	if strings.Contains(err.Error(), "TG_TEST_TOKEN") {
		t.Errorf("error names the env var itself: %v", err)
	}
}

func TestTelegramClient_StatusErrorCarriesDescription(t *testing.T) {
	t.Setenv("TG_TEST_TOKEN", "s3cret-token")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"ok":false,"description":"Bad Request: chat not found"}`))
	}))
	defer srv.Close()

	s := NewTelegramSender(config.TelegramConfig{BotTokenEnv: "TG_TEST_TOKEN", ChatID: "42", BaseURL: srv.URL})
	err := s.Send(context.Background(), "hi")
	if err == nil || !strings.Contains(err.Error(), "400") || !strings.Contains(err.Error(), "chat not found") {
		t.Errorf("err = %v, want the status code + Telegram description", err)
	}
	if strings.Contains(err.Error(), "s3cret-token") {
		t.Errorf("error leaks the token: %v", err)
	}
}

func TestTelegramClient_TransportErrorNeverEchoesToken(t *testing.T) {
	t.Setenv("TG_TEST_TOKEN", "s3cret-token")
	// Port 1 refuses: the raw *url.Error would embed the token-bearing URL,
	// so the sender must return a generic message instead.
	s := NewTelegramSender(config.TelegramConfig{
		BotTokenEnv: "TG_TEST_TOKEN",
		ChatID:      "42",
		BaseURL:     "http://127.0.0.1:1",
	})
	err := s.Send(context.Background(), "hi")
	if err == nil {
		t.Fatal("want transport error")
	}
	if strings.Contains(err.Error(), "s3cret-token") {
		t.Errorf("error leaks the token: %v", err)
	}
}
