package speakback

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
)

// TelegramSender is the Bot API mirror seam (the telegramClient satisfies
// it structurally; tests use a spy). One Send = exactly one HTTP call.
type TelegramSender interface {
	Send(ctx context.Context, text string) error
}

// sendTimeout bounds one sendMessage call (the worker goroutine is never
// blocked longer than this per flush).
const sendTimeout = 15 * time.Second

// telegramClient posts to the Bot API sendMessage endpoint. The bot token
// is read from the environment variable BotTokenEnv names AT CALL TIME and
// never appears in errors, logs or events: the request URL embeds it, so
// transport errors are returned as generic messages (wrapping the raw
// *url.Error would leak the token-bearing URL).
type telegramClient struct {
	tokenEnv string
	chatID   string
	baseURL  string
	client   *http.Client
}

// NewTelegramSender builds the Bot API sender. Empty BotTokenEnv/BaseURL
// fall back to the documented defaults (the config layer supplies the same).
func NewTelegramSender(cfg config.TelegramConfig) TelegramSender {
	tokenEnv := cfg.BotTokenEnv
	if tokenEnv == "" {
		tokenEnv = "TELEGRAM_BOT_TOKEN"
	}
	baseURL := cfg.BaseURL
	if baseURL == "" {
		baseURL = "https://api.telegram.org"
	}
	return &telegramClient{
		tokenEnv: tokenEnv,
		chatID:   cfg.ChatID,
		baseURL:  baseURL,
		client:   &http.Client{Timeout: sendTimeout},
	}
}

// Send delivers one message. Returns a generic error when the token or
// chat id is unconfigured (no HTTP call), the status code + Telegram's
// description on non-200, and a token-free message on transport failure.
func (c *telegramClient) Send(ctx context.Context, text string) error {
	token := os.Getenv(c.tokenEnv)
	if token == "" || c.chatID == "" {
		return errors.New("telegram: not configured (token env var unset or chat id empty)")
	}
	url := strings.TrimRight(c.baseURL, "/") + "/bot" + token + "/sendMessage"
	body, err := json.Marshal(map[string]string{"chat_id": c.chatID, "text": text})
	if err != nil {
		return errors.New("telegram: request encode failed")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return errors.New("telegram: request build failed")
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		// NEVER wrap err: its *url.Error embeds the token-bearing URL.
		return errors.New("telegram: send failed (transport error)")
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("telegram: status %d: %s", resp.StatusCode, telegramDescription(raw))
	}
	return nil
}

// telegramDescription extracts the Bot API "description" field (best
// effort; the raw body when it is not JSON — the body never holds the
// token).
func telegramDescription(raw []byte) string {
	var out struct {
		Description string `json:"description"`
	}
	if err := json.Unmarshal(raw, &out); err == nil && out.Description != "" {
		return out.Description
	}
	s := strings.TrimSpace(string(raw))
	if s == "" {
		return "empty response"
	}
	return s
}

// --- service wiring ---

// SetTelegram attaches the mirror. Call BEFORE Start (the bus handler
// reads tgEnabled/tg without further synchronization). enabled false
// keeps the sender attached but inert.
func (s *Service) SetTelegram(sender TelegramSender, enabled bool) {
	s.tg = sender
	s.tgEnabled = enabled
	if s.tgPending == nil {
		s.tgPending = map[string]string{}
	}
}

// recordTelegramText is the per-device pending spoken text: each spoken
// reply REPLACES the device's entry, so a flush sends exactly the final
// combined text of the exchange. Recorded post-strip, independent of
// synthesis/playback success.
func (s *Service) recordTelegramText(deviceID, text string) {
	if !s.tgEnabled || s.tg == nil {
		return
	}
	s.tgMu.Lock()
	defer s.tgMu.Unlock()
	s.tgPending[deviceID] = text
}

// takeTelegramText removes and returns the device's pending text.
func (s *Service) takeTelegramText(deviceID string) (string, bool) {
	s.tgMu.Lock()
	defer s.tgMu.Unlock()
	text, ok := s.tgPending[deviceID]
	delete(s.tgPending, deviceID)
	return text, ok
}

// flushTelegram sends the device's pending text (one attempt) and reports
// tts_skipped{reason:telegram-error} on failure — playback is unaffected.
func (s *Service) flushTelegram(deviceID string) {
	if !s.tgEnabled || s.tg == nil {
		return
	}
	text, ok := s.takeTelegramText(deviceID)
	if !ok {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), sendTimeout)
	defer cancel()
	if err := s.tg.Send(ctx, text); err != nil {
		s.publish(events.Event{
			EventType: "tts_skipped",
			Timestamp: time.Now(),
			DeviceID:  deviceID,
			Metadata: map[string]any{
				"reason":       "telegram-error",
				"device_label": Label(s.cfg.Devices, deviceID),
				"error":        err.Error(),
			},
		})
	}
}

// flushAllTelegram is the shutdown flush: every device's pending text, sent
// once, in order.
func (s *Service) flushAllTelegram() {
	if !s.tgEnabled || s.tg == nil {
		return
	}
	s.tgMu.Lock()
	pending := make(map[string]string, len(s.tgPending))
	for k, v := range s.tgPending {
		pending[k] = v
	}
	s.tgMu.Unlock()
	for deviceID := range pending {
		s.flushTelegram(deviceID)
	}
}
