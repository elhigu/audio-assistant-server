// Session and StreamFactory for the Wyoming streaming-audio protocol.
//
// One Session owns ONE TCP connection per utterance: the factory dials,
// sends `transcribe` (pinning the language when configured) and
// `audio-start`, and the device pipeline Feeds every post-trigger PCM chunk
// WHILE the speaker talks. A BACKGROUND READER goroutine, started with the
// session, owns ALL socket reads for the session lifetime: the streaming
// server's `transcript-chunk` partials (and any `transcript-start` carrying
// text) reach the PartialSink DURING the feed — true realtime display while
// the speaker talks — instead of sitting in the TCP receive buffer until
// utterance close. At utterance close the detection worker calls Finish,
// which sends `audio-stop` and waits for the reader to record the server's
// FINAL `transcript` event — the final transcript is still required and is
// what Finish returns; partials alone are an error. `info`, `transcript-stop`
// and any unknown event types are ignored. The partial side channel is
// TUI-only: partials never touch the events bus.
//
// The user's server runs requires_external_vad=true: client-side endpointing
// stays exactly as-is — nothing in this package adds VAD.
//
// Concurrency: Feed is called from the device pipeline goroutine, Finish and
// Cancel from the detection worker, the reader from its own goroutine; every
// shared field is mutex-guarded. A write failure never panics or blocks the
// pipeline: every conn.Write carries a deadline (WriteTimeout), so Feed logs
// and marks the session broken on a stalled or failed write, and the next
// Finish reports it (the orchestrator then falls back to the buffered HTTP
// path). A reader error or EOF before the final transcript marks the session
// broken, is logged at Warn ("session broken mid-utterance") so the HTTP
// fallback is no longer silent, and wakes Finish with the stream-ended
// error. Finish NO LONGER holds the session mutex while waiting, so a
// concurrent Cancel now interrupts the wait (the connection closes, the
// reader exits on the read error, Finish reports it); the current
// orchestrator flow never races them — after attach, Finish and any Cancel
// run on the same detection worker goroutine. Every exit path (Finish
// success, Finish error, Cancel, broken write) closes the connection, which
// terminates the reader goroutine: no leaks.
package wyoming

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/url"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// DialTimeout pins the TCP connect bound for one session. A wyoming
	// server on the LAN must answer the handshake well inside it; anything
	// slower is treated as unreachable and the utterance falls back.
	DialTimeout = 5 * time.Second

	// WriteTimeout pins the bound on ONE conn.Write (handshake, audio-chunk,
	// audio-stop). Wyoming frames are small, so on a healthy LAN peer a write
	// completes in milliseconds; a write that needs the full budget means the
	// server stopped reading (hung process, full receive window) and the kernel
	// send buffer is full. Every write therefore carries a deadline: a stalled
	// write FAILS instead of blocking, Feed marks the session broken, and the
	// utterance falls back to the buffered HTTP path — one hung server can
	// never wedge a device pipeline or the shared detection worker.
	WriteTimeout = 5 * time.Second

	// The audio invariant: PCM16LE mono 16 kHz everywhere. The pipeline's
	// chunks ARE this format, so audio-chunk payloads are the raw bytes.
	audioRate     = 16000
	audioWidth    = 2 // bytes per sample (PCM16)
	audioChannels = 1
)

// PartialSink receives every server-side partial transcript a session
// observes (a transcript-chunk event, or a transcript-start event carrying
// text) on the connection's background reader. seg names the SESSION the
// partial belongs to — every session from one factory gets a unique,
// monotonic id ("seg-1", "seg-2", …) — so downstream consumers can tell a
// cap-continuation session's partials apart from the previous session's
// stragglers instead of merging two utterances into one state. It is
// called SYNCHRONOUSLY from that reader goroutine (from NewStream onward —
// partials arrive WHILE the speaker talks, not only at Finish):
// implementations must be non-blocking — the server's holder is a
// mutex-guarded assignment — or they stall the connection's reads. A nil
// sink is legal and inert.
type PartialSink func(seg, text string)

// StreamFactory dials one wyoming session per utterance. The zero-config
// shape: a URL (tcp://host:port), an optional language (empty = the server
// auto-detects) and a finish timeout bounding audio-stop → final transcript.
type StreamFactory struct {
	url           string
	language      string
	finishTimeout time.Duration

	// sink receives live partials (nil = partials are tracked and logged
	// at Debug only, the pre-sink behavior).
	sink PartialSink

	// writeTimeout bounds each conn.Write; <= 0 resolves to WriteTimeout.
	// Production always uses the pinned default — the field exists so
	// same-package tests can shrink it against a stalled server.
	writeTimeout time.Duration

	// segSeq mints each session's PartialSink segment id ("seg-N"): every
	// session (each utterance, each cap-continuation) gets a unique,
	// monotonic id for the lifetime of the process.
	segSeq atomic.Uint64
}

// NewStreamFactory builds a factory with NO partial sink: partials are
// tracked and logged at Debug exactly as before. finishTimeout <= 0 leaves
// Finish bounded only by its ctx (the server wiring resolves the config
// value to the pinned STT request timeout, so production never passes
// <= 0). It delegates to NewStreamFactoryWithSink with a nil sink.
func NewStreamFactory(url, language string, finishTimeout time.Duration) *StreamFactory {
	return NewStreamFactoryWithSink(url, language, finishTimeout, nil)
}

// NewStreamFactoryWithSink builds a factory whose sessions forward every
// partial they observe to sink (IN ADDITION to the existing Debug log —
// the log never goes away). sink may be nil, which is identical to
// NewStreamFactory.
func NewStreamFactoryWithSink(url, language string, finishTimeout time.Duration, sink PartialSink) *StreamFactory {
	return &StreamFactory{url: url, language: language, finishTimeout: finishTimeout, sink: sink, writeTimeout: WriteTimeout}
}

// NewStream dials the server (within DialTimeout) and sends `transcribe`
// (with the language when configured) followed by `audio-start` — the
// server is ready for audio before the first Feed. A dial, URL or handshake
// failure closes nothing half-open and returns the error; the orchestrator
// logs it and continues without streaming. On success the session's
// BACKGROUND READER goroutine is started and owns all socket reads for the
// session lifetime: server partials reach the sink while the speaker is
// still talking.
func (f *StreamFactory) NewStream() (*Session, error) {
	addr, err := parseAddress(f.url)
	if err != nil {
		return nil, err
	}
	conn, err := net.DialTimeout("tcp", addr, DialTimeout)
	if err != nil {
		return nil, fmt.Errorf("wyoming: dial %s: %w", addr, err)
	}

	writeTimeout := f.writeTimeout
	if writeTimeout <= 0 {
		writeTimeout = WriteTimeout
	}

	// Every write carries a deadline (see WriteTimeout): a server that
	// accepts the connection but stalls must fail the handshake writes
	// instead of hanging NewStream on the device pipeline goroutine.
	if err := conn.SetWriteDeadline(time.Now().Add(writeTimeout)); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("wyoming: set write deadline for %s: %w", addr, err)
	}

	data := map[string]any{}
	if f.language != "" {
		data["language"] = f.language
	}
	if err := writeEvent(conn, "transcribe", data, nil); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("wyoming: send transcribe to %s: %w", addr, err)
	}
	if err := writeEvent(conn, "audio-start", map[string]any{
		"rate":     audioRate,
		"width":    audioWidth,
		"channels": audioChannels,
	}, nil); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("wyoming: send audio-start to %s: %w", addr, err)
	}

	s := &Session{
		conn:          conn,
		dec:           NewDecoder(),
		finishTimeout: f.finishTimeout,
		writeTimeout:  writeTimeout,
		sink:          f.sink,
		seg:           fmt.Sprintf("seg-%d", f.segSeq.Add(1)),
		done:          make(chan struct{}),
	}
	go s.readLoop(conn) // owns ALL socket reads from here on
	return s, nil
}

// Session is one utterance's wyoming connection.
type Session struct {
	conn          net.Conn
	dec           *Decoder // owned exclusively by the reader goroutine
	finishTimeout time.Duration
	writeTimeout  time.Duration // bounds each conn.Write (WriteTimeout in production)
	sink          PartialSink   // live-partial side channel (nil = logged only)
	seg           string        // this session's segment id (PartialSink first arg)

	// done is closed exactly once when the reader goroutine is finished
	// (final transcript recorded, or a fatal read/decode error noted);
	// Finish waits on it instead of reading the socket itself.
	done chan struct{}
	// once guards the single close(done).
	once sync.Once

	// mu guards every field below AND serializes Feed (pipeline goroutine)
	// against Finish/Cancel (detection worker) and the reader goroutine.
	mu          sync.Mutex
	broken      bool   // a write OR read failed; the session can carry no more audio
	closed      bool   // connection closed (Finish returned or Cancel ran)
	lastPartial string // most recent transcript-chunk text (diagnostics only)
	finalText   string // the server's final transcript, once recorded by the reader
	hasFinal    bool   // the reader recorded the final transcript
	readErr     error  // fatal read/decode error the reader noted, if any
}

// Seg returns this session's segment id — the same id every PartialSink
// partial carries (minted at NewStream, immutable for the session
// lifetime). Consumers pair per-segment state (the streamer's sealed
// exchanges) with the utterance's close by this identity.
func (s *Session) Seg() string { return s.seg }

// Feed sends one audio-chunk event carrying chunk (raw PCM16LE, 16 kHz mono;
// the payload is copied into the wire frame, so the caller may reuse the
// buffer). It never returns an error and NEVER blocks past the write
// deadline (WriteTimeout): a write failure — including a stalled server's
// deadline expiry — is logged and marks the session broken, later Feeds are
// no-ops and Finish reports the breakage, which sends the utterance down
// the buffered HTTP path.
func (s *Session) Feed(chunk []byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.broken || s.closed || s.conn == nil {
		return
	}
	err := s.writeEventLocked("audio-chunk", map[string]any{
		"rate":     audioRate,
		"width":    audioWidth,
		"channels": audioChannels,
	}, chunk)
	if err != nil {
		s.broken = true
		slog.Error("wyoming: audio-chunk write failed; session broken, falling back to buffered transcription",
			"error", err)
	}
}

// Finish sends audio-stop and waits for the background reader to record the
// server's FINAL `transcript` event. ctx bounds the wait: the factory's
// finishTimeout is applied on top when > 0, and a ctx deadline bounds it
// too (a silent server cannot wedge the detection worker past it).
// transcript-chunk partials were already forwarded to the sink by the reader
// while the speaker talked; partials alone at the deadline (or at connection
// end) are an error — the final transcript is required. The connection is
// closed when Finish returns, success or failure (terminating the reader
// goroutine); a second Finish errors.
//
// Finish does NOT hold the session mutex while waiting, so a concurrent
// Cancel interrupts the wait: the connection closes, the reader exits on the
// read error, and Finish reports the stream ending. The current orchestrator
// flow never races them — after attach, Finish and any Cancel run on the
// same detection worker goroutine.
//
// The returned text is the server's transcript verbatim (no normalization:
// the wyoming server owns transcription quality; the HTTP path's
// normalization stays there).
func (s *Session) Finish(ctx context.Context) (string, error) {
	s.mu.Lock()
	if s.conn == nil || s.closed {
		s.mu.Unlock()
		return "", fmt.Errorf("wyoming: session already finished or cancelled")
	}
	readErr, lastPartial := s.readErr, s.lastPartial
	broken := s.broken
	s.mu.Unlock()

	if readErr != nil {
		// The reader saw a fatal connection error before Finish was even
		// called (the server died mid-utterance): report it with the same
		// stream-ended contract the wait below uses.
		s.closeConn()
		return "", streamEndedErr(readErr, lastPartial)
	}
	if broken {
		s.closeConn()
		return "", fmt.Errorf("wyoming: session broken: an earlier audio-chunk write failed")
	}
	if s.finishTimeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, s.finishTimeout)
		defer cancel()
	}

	// audio-stop under the mutex: a concurrent Cancel must not nil s.conn
	// mid-write, and the write is bounded by WriteTimeout, so the hold is
	// short (the old code held the mutex for the whole read loop — far
	// longer). The wait below holds NO lock, so Cancel interrupts it.
	s.mu.Lock()
	if s.conn == nil || s.closed {
		s.mu.Unlock()
		return "", fmt.Errorf("wyoming: session already finished or cancelled")
	}
	writeErr := s.writeEventLocked("audio-stop", nil, nil)
	s.mu.Unlock()
	if writeErr != nil {
		// The final may have arrived while the audio-stop write failed —
		// a final already on record still wins.
		s.mu.Lock()
		hasFinal, text := s.hasFinal, s.finalText
		s.mu.Unlock()
		s.closeConn()
		if hasFinal {
			return text, nil
		}
		return "", fmt.Errorf("wyoming: send audio-stop: %w", writeErr)
	}

	select {
	case <-s.done:
		// The reader recorded the final transcript or a fatal error.
	case <-ctx.Done():
		// Deadline (wyoming_timeout_seconds or a ctx deadline) or caller
		// cancellation. A final that raced in still wins over the timeout.
		s.mu.Lock()
		hasFinal, text, last := s.hasFinal, s.finalText, s.lastPartial
		s.mu.Unlock()
		s.closeConn()
		if hasFinal {
			return text, nil
		}
		return "", s.timeoutErr(last)
	}

	s.mu.Lock()
	hasFinal, text := s.hasFinal, s.finalText
	rerr, last := s.readErr, s.lastPartial
	s.mu.Unlock()
	s.closeConn() // terminates the reader goroutine (it has already exited)

	if hasFinal {
		return text, nil
	}
	if errors.Is(rerr, os.ErrDeadlineExceeded) {
		return "", s.timeoutErr(last)
	}
	return "", streamEndedErr(rerr, last)
}

// Cancel closes the connection (terminating the reader goroutine, whose
// next read fails). Safe any time: before Finish (abandons the utterance's
// stream), after Finish (no-op), and repeatedly (idempotent).
func (s *Session) Cancel() {
	s.closeConn()
}

// closeConn takes the session mutex, closes the connection and marks the
// session closed, terminating the reader goroutine (its next read fails on
// the closed conn). The mutex matters beyond atomicity: the reader's
// noteReadErr checks s.closed UNDER the mutex, so a deliberate close is
// always observed as closed before the post-Close read error is recorded —
// a normal teardown is never mislogged as a mid-utterance breakage.
// Safe to call concurrently and repeatedly.
func (s *Session) closeConn() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closeLocked()
}

// closeLocked closes the connection and marks the session closed.
// Callers must hold s.mu.
func (s *Session) closeLocked() {
	if s.conn != nil {
		_ = s.conn.Close()
		s.conn = nil
	}
	s.closed = true
}

// readLoop is the session's background reader: it owns ALL socket reads
// from NewStream onward and exits when the final transcript is recorded, a
// fatal decode/read error is noted, or the connection is closed (every
// session exit path closes the conn, so the reader never outlives the
// session). It is the ONLY goroutine touching s.dec.
func (s *Session) readLoop(conn net.Conn) {
	// conn is passed by value: closeLocked nils s.conn under the mutex,
	// and the reader keeps its own reference — Close on it unblocks the
	// Read below, which is how every exit path terminates the reader.
	buf := make([]byte, 32*1024)
	for {
		n, rerr := conn.Read(buf)
		if n > 0 {
			events, derr := s.dec.Feed(buf[:n])
			if derr != nil {
				s.noteReadErr(derr)
				return
			}
			for _, ev := range events {
				switch ev.Type {
				case "transcript":
					text, ok := ev.Data["text"].(string)
					if !ok {
						s.noteReadErr(fmt.Errorf("wyoming: transcript event without text (data %v)", ev.Data))
						return
					}
					s.mu.Lock()
					s.finalText, s.hasFinal = text, true
					s.mu.Unlock()
					s.wake()
					return
				case "transcript-chunk":
					if t, ok := ev.Data["text"].(string); ok {
						s.mu.Lock()
						s.lastPartial = t // REPLACES the previous partial, never appends
						s.mu.Unlock()
						slog.Debug("wyoming: partial transcript", "text", t)
						s.emitPartial(t)
					}
				case "transcript-start":
					// Lifecycle event — but a streaming server may carry the
					// first partial's text on it: forward that to the sink
					// too. lastPartial stays transcript-chunk-owned, keeping
					// the existing error diagnostics unchanged.
					if t, ok := ev.Data["text"].(string); ok && t != "" {
						slog.Debug("wyoming: partial transcript (start)", "text", t)
						s.emitPartial(t)
					}
				case "transcript-stop", "info":
					// Lifecycle/announcement events: ignored.
				default:
					// Unknown event types are ignored per the protocol.
				}
			}
		}
		if rerr != nil {
			s.noteReadErr(rerr)
			return
		}
	}
}

// noteReadErr records a fatal reader error (read failure, EOF, malformed
// frame) and wakes Finish — unless the session was closed on purpose
// (Finish/Cancel closing the conn is the normal teardown, not a breakage).
// A genuine mid-utterance breakage is logged at Warn so the HTTP fallback
// is no longer silent, and marks the session broken so later Feeds no-op.
func (s *Session) noteReadErr(err error) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return // our own close — expected teardown, not a fault
	}
	if s.readErr == nil {
		s.readErr = err
	}
	s.broken = true
	s.mu.Unlock()
	slog.Warn("wyoming: session broken mid-utterance; falling back to buffered transcription",
		"error", err)
	s.wake()
}

// wake releases Finish exactly once (the reader may note an error and a
// final in no order that matters; done closes a single time).
func (s *Session) wake() {
	s.once.Do(func() { close(s.done) })
}

// timeoutErr is the finish-timeout error, naming the last partial when one
// was seen (the existing error-message contract).
func (s *Session) timeoutErr(lastPartial string) error {
	if lastPartial != "" {
		return fmt.Errorf("wyoming: no final transcript within %v (last partial %q)",
			s.finishTimeout, lastPartial)
	}
	return fmt.Errorf("wyoming: no final transcript within %v", s.finishTimeout)
}

// streamEndedErr is the connection-ended-without-final error, naming the
// last partial when one was seen (the existing error-message contract).
func streamEndedErr(rerr error, lastPartial string) error {
	if lastPartial != "" {
		return fmt.Errorf("wyoming: stream ended without final transcript (last partial %q): %w",
			lastPartial, rerr)
	}
	return fmt.Errorf("wyoming: stream ended without final transcript: %w", rerr)
}

// emitPartial forwards one partial text to the factory's sink, if any.
// The sink runs synchronously on the session's reader goroutine (from
// NewStream onward — partials arrive while the speaker talks), so it must
// be non-blocking by contract (the server's holder is a mutex-guarded
// assignment); a nil sink is inert. A panicking sink is not expected and
// is NOT recovered here — it would crash the process.
func (s *Session) emitPartial(text string) {
	if s.sink != nil {
		s.sink(s.seg, text)
	}
}

// writeEventLocked encodes one event and writes the whole frame in a
// single conn.Write (header + data JSON + payload), bounded by the
// session's write timeout: a stalled peer fails the write at the deadline
// instead of blocking the caller. Callers hold s.mu.
func (s *Session) writeEventLocked(eventType string, data map[string]any, payload []byte) error {
	if err := s.conn.SetWriteDeadline(time.Now().Add(s.writeTimeout)); err != nil {
		return err
	}
	return writeEvent(s.conn, eventType, data, payload)
}

// writeEvent encodes one event and writes the whole frame in a single
// conn.Write (header + data JSON + payload). The deadline discipline lives
// in Session.writeEventLocked / StreamFactory.NewStream.
func writeEvent(conn net.Conn, eventType string, data map[string]any, payload []byte) error {
	wire, err := Encode(eventType, data, payload)
	if err != nil {
		return err
	}
	_, err = conn.Write(wire)
	return err
}

// parseAddress validates a wyoming URL — "tcp://host:port" ONLY — and
// returns the net.Dial address. Anything else (other schemes, missing host
// or port, out-of-range or non-numeric port, path/query/fragment/user info)
// is an error: the shipped config pins the tcp:// form.
func parseAddress(raw string) (string, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return "", fmt.Errorf("wyoming: invalid URL %q: %w", raw, err)
	}
	if u.Scheme != "tcp" {
		return "", fmt.Errorf("wyoming: unsupported URL scheme %q in %q; expected tcp://host:port", u.Scheme, raw)
	}
	host := u.Hostname()
	port := u.Port()
	if host == "" || port == "" {
		return "", fmt.Errorf("wyoming: URL %q must be tcp://host:port", raw)
	}
	n, err := strconv.Atoi(port)
	if err != nil || n < 1 || n > 65535 {
		return "", fmt.Errorf("wyoming: invalid port %q in %q", port, raw)
	}
	if (u.Path != "" && u.Path != "/") || u.RawQuery != "" || u.Fragment != "" || u.User != nil {
		return "", fmt.Errorf("wyoming: URL %q must carry no path, query, fragment or user info", raw)
	}
	return net.JoinHostPort(host, port), nil
}
