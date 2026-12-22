package wyoming

// Session / StreamFactory tests run against a FAKE wyoming server bound to
// 127.0.0.1 on an ephemeral port (net.Listen "127.0.0.1:0") — hermetic,
// never a LAN host. The fake decodes the client's byte stream with the
// production codec and asserts the exact event sequence:
//
//	transcribe → audio-start → audio-chunk* (exact payload_length) → audio-stop
//
// plus transcript extraction, language present/omitted, partial-then-final
// transcripts, dial-refused, finish timeout (silent server), EOF with
// partials, and Cancel closing the connection.

import (
	"bytes"
	"context"
	"net"
	"strings"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------- fake server

// fakeServer is a minimal wyoming STT server: it accepts one-or-more
// connections, decodes every client event with the production Decoder, and
// on audio-stop responds per its knobs (partials, final transcript,
// silence, close-after). connClosed is signaled every time a connection
// handler exits (client closed, or the server did).
type fakeServer struct {
	ln  net.Listener
	url string // tcp://127.0.0.1:<port>

	transcript   string
	partials     []string
	silent       bool   // audio-stop → send nothing at all
	closeAfter   bool   // close the connection right after responding
	infoOnAccept bool   // send an unknown "info" event on connect
	startPartial string // non-empty → send transcript-start carrying this text on connect

	mu         sync.Mutex
	events     []Event
	conns      int
	connClosed chan struct{}
}

// newFakeServer binds 127.0.0.1:0 and starts the serve loop. Knob fields
// (partials, silent, closeAfter, infoOnAccept) are configured through opts
// BEFORE the goroutine starts — the fake is immutable once serving.
func newFakeServer(t *testing.T, transcript string, opts ...func(*fakeServer)) *fakeServer {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	fs := &fakeServer{
		ln:         ln,
		url:        "tcp://" + ln.Addr().String(),
		transcript: transcript,
		connClosed: make(chan struct{}, 16),
	}
	for _, opt := range opts {
		opt(fs)
	}
	go fs.serve()
	t.Cleanup(fs.Close)
	return fs
}

func (fs *fakeServer) serve() {
	for {
		conn, err := fs.ln.Accept()
		if err != nil {
			return // Closed
		}
		fs.mu.Lock()
		fs.conns++
		fs.mu.Unlock()
		go fs.handle(conn)
	}
}

func (fs *fakeServer) handle(conn net.Conn) {
	defer func() {
		conn.Close()
		fs.connClosed <- struct{}{}
	}()
	if fs.infoOnAccept {
		if err := writeEvent(conn, "info", map[string]any{"runtime_endpoint": "faster-whisper"}, nil); err != nil {
			return
		}
	}
	if fs.startPartial != "" {
		// Streaming servers may carry the first partial's text on a
		// transcript-start event: it must reach the sink like a
		// transcript-chunk would.
		if err := writeEvent(conn, "transcript-start", map[string]any{"text": fs.startPartial}, nil); err != nil {
			return
		}
	}
	dec := NewDecoder()
	responded := false
	buf := make([]byte, 64*1024)
	for {
		n, err := conn.Read(buf)
		if n > 0 {
			events, derr := dec.Feed(buf[:n])
			if derr != nil {
				return
			}
			for _, ev := range events {
				fs.record(ev)
				if ev.Type == "audio-stop" && !responded {
					responded = true
					if !fs.silent {
						for _, p := range fs.partials {
							if err := writeEvent(conn, "transcript-chunk", map[string]any{"text": p}, nil); err != nil {
								return
							}
						}
						if fs.transcript != "" {
							if err := writeEvent(conn, "transcript", map[string]any{"text": fs.transcript}, nil); err != nil {
								return
							}
						}
					}
					if fs.closeAfter {
						return
					}
				}
			}
		}
		if err != nil {
			return
		}
	}
}

func (fs *fakeServer) record(ev Event) {
	fs.mu.Lock()
	fs.events = append(fs.events, ev)
	fs.mu.Unlock()
}

func (fs *fakeServer) received() []Event {
	fs.mu.Lock()
	defer fs.mu.Unlock()
	return append([]Event(nil), fs.events...)
}

// waitEvents polls until at least n events were recorded.
func (fs *fakeServer) waitEvents(t *testing.T, n int) []Event {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		got := fs.received()
		if len(got) >= n {
			return got
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d server-received events (have %d)", n, len(got))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func (fs *fakeServer) Close() {
	_ = fs.ln.Close()
}

// -------------------------------------------------------------------- tests

func TestStreamFactory_NewStream_SendsTranscribeThenAudioStart(t *testing.T) {
	fs := newFakeServer(t, "hey jarvis start monitoring")
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer sess.Cancel()

	// Construction alone must put transcribe + audio-start on the wire.
	evs := fs.waitEvents(t, 2)
	if evs[0].Type != "transcribe" {
		t.Errorf("first event = %q, want transcribe", evs[0].Type)
	}
	if _, ok := evs[0].Data["language"]; ok {
		t.Errorf("transcribe data = %v, want NO language key when unset (server auto-detects)", evs[0].Data)
	}
	if evs[1].Type != "audio-start" {
		t.Errorf("second event = %q, want audio-start", evs[1].Type)
	}
	assertAudioFormat(t, evs[1].Data)
}

func TestStreamFactory_LanguagePresent(t *testing.T) {
	fs := newFakeServer(t, "terve maailma")
	sess, err := NewStreamFactory(fs.url, "fi", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer sess.Cancel()

	evs := fs.waitEvents(t, 1)
	if got := evs[0].Data["language"]; got != "fi" {
		t.Errorf("transcribe language = %v (%T), want %q", got, got, "fi")
	}
}

func TestSession_ChunkSequenceAndFinalTranscript(t *testing.T) {
	fs := newFakeServer(t, "hey jarvis start monitoring")
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	chunk1 := bytes.Repeat([]byte{0x11}, 1024)
	chunk2 := bytes.Repeat([]byte{0x22}, 1024)
	sess.Feed(chunk1)
	sess.Feed(chunk2)

	// The four pre-stop events must already be on the wire and in order.
	evs := fs.waitEvents(t, 4)
	if evs[0].Type != "transcribe" || evs[1].Type != "audio-start" {
		t.Fatalf("prefix = [%s %s], want [transcribe audio-start]", evs[0].Type, evs[1].Type)
	}
	if evs[2].Type != "audio-chunk" || !bytes.Equal(evs[2].Payload, chunk1) {
		t.Errorf("chunk 1 = %s payload %d bytes, want audio-chunk with %d exact bytes",
			evs[2].Type, len(evs[2].Payload), len(chunk1))
	}
	if evs[3].Type != "audio-chunk" || !bytes.Equal(evs[3].Payload, chunk2) {
		t.Errorf("chunk 2 = %s payload %d bytes, want audio-chunk with %d exact bytes",
			evs[3].Type, len(evs[3].Payload), len(chunk2))
	}
	assertAudioFormat(t, evs[2].Data)

	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != "hey jarvis start monitoring" {
		t.Errorf("transcript = %q, want %q", text, "hey jarvis start monitoring")
	}

	// audio-stop is the LAST event the client sends.
	evs = fs.waitEvents(t, 5)
	if evs[4].Type != "audio-stop" {
		t.Errorf("fifth event = %q, want audio-stop", evs[4].Type)
	}
	if len(evs) != 5 {
		t.Errorf("server received %d events, want exactly 5: %v", len(evs), typesOf(evs))
	}
}

func TestSession_PartialChunksThenFinal(t *testing.T) {
	fs := newFakeServer(t, "hello world", func(fs *fakeServer) {
		fs.partials = []string{"hel", "hello ", "hello world"}
	})
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{1}, 64))
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	// Partials are tracked/logged; the FINAL transcript is what Finish returns.
	if text != "hello world" {
		t.Errorf("transcript = %q, want %q (final, not the last partial)", text, "hello world")
	}
}

// TestStreamFactoryWithSink_PartialsReachSink pins the TUI-only side
// channel's first link: every transcript-chunk partial the session
// observes is forwarded to the factory's sink synchronously (in order),
// while the FINAL transcript still wins the return value.
func TestStreamFactoryWithSink_PartialsReachSink(t *testing.T) {
	fs := newFakeServer(t, "hello world", func(fs *fakeServer) {
		fs.partials = []string{"hel", "hello ", "hello world"}
	})
	var (
		mu  sync.Mutex
		got []string
	)
	sess, err := NewStreamFactoryWithSink(fs.url, "", 2*time.Second, func(_ string, text string) {
		mu.Lock()
		got = append(got, text)
		mu.Unlock()
	}).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{1}, 64))
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != "hello world" {
		t.Errorf("transcript = %q, want %q (the final, not the sink's last partial)", text, "hello world")
	}
	mu.Lock()
	defer mu.Unlock()
	want := []string{"hel", "hello ", "hello world"}
	if len(got) != len(want) {
		t.Fatalf("sink received %d partials %v, want %d %v", len(got), got, len(want), want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("sink partial %d = %q, want %q", i, got[i], want[i])
		}
	}
}

// TestSession_SinkReceivesTranscriptStartWithText pins that a streaming
// server's first partial — carried on a transcript-start event — reaches
// the sink too, not just transcript-chunk events.
func TestSession_SinkReceivesTranscriptStartWithText(t *testing.T) {
	fs := newFakeServer(t, "final text", func(fs *fakeServer) {
		fs.startPartial = "opening words"
	})
	var (
		mu  sync.Mutex
		got []string
	)
	sess, err := NewStreamFactoryWithSink(fs.url, "", 2*time.Second, func(_ string, text string) {
		mu.Lock()
		got = append(got, text)
		mu.Unlock()
	}).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{1}, 64))
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != "final text" {
		t.Errorf("transcript = %q, want %q", text, "final text")
	}
	mu.Lock()
	defer mu.Unlock()
	if len(got) != 1 || got[0] != "opening words" {
		t.Errorf("sink received %v, want exactly [opening words] (transcript-start text)", got)
	}
}

// TestSession_SinkSegIsUniquePerSession pins the segment identity carried
// by the sink: every session mints a unique seg (monotonic per factory) and
// ALL of that session's partials carry it, so a downstream consumer can tell
// one utterance's partials from another's (the cap-continuation case).
func TestSession_SinkSegIsUniquePerSession(t *testing.T) {
	fs := newFakeServer(t, "hello world", func(fs *fakeServer) {
		fs.partials = []string{"hel", "hello "}
	})
	var (
		mu   sync.Mutex
		segs []string
	)
	f := NewStreamFactoryWithSink(fs.url, "", 2*time.Second, func(seg, text string) {
		mu.Lock()
		segs = append(segs, seg)
		mu.Unlock()
	})
	run := func() {
		sess, err := f.NewStream()
		if err != nil {
			t.Fatalf("NewStream: %v", err)
		}
		sess.Feed(bytes.Repeat([]byte{1}, 64))
		if _, err := sess.Finish(context.Background()); err != nil {
			t.Fatalf("Finish: %v", err)
		}
	}
	run()
	run()
	mu.Lock()
	defer mu.Unlock()
	// Each session emitted its two partials with ONE seg, and the two
	// sessions' segs differ.
	if len(segs) != 4 {
		t.Fatalf("sink received %d partials' segs, want 4", len(segs))
	}
	if segs[0] == "" || segs[1] != segs[0] || segs[2] != segs[3] {
		t.Errorf("per-session segs = %q, want each session's partials to share one non-empty seg", segs)
	}
	if segs[0] == segs[2] {
		t.Errorf("segs = %q, want distinct segs across sessions", segs)
	}
}

// TestStreamFactory_NilSinkPartialsStillWork pins the nil-sink contract:
// NewStreamFactory delegates with a nil sink and partial handling is
// inert — nothing panics, the final transcript still arrives (the existing
// partial tests run through this constructor; this pins it explicitly).
func TestStreamFactory_NilSinkPartialsStillWork(t *testing.T) {
	fs := newFakeServer(t, "hello world", func(fs *fakeServer) {
		fs.partials = []string{"hel", "hello "}
	})
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	sess.Feed(bytes.Repeat([]byte{1}, 64))
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != "hello world" {
		t.Errorf("transcript = %q, want %q", text, "hello world")
	}
}

func TestSession_SilentServer_FinishTimesOut(t *testing.T) {
	fs := newFakeServer(t, "", func(fs *fakeServer) { fs.silent = true })
	sess, err := NewStreamFactory(fs.url, "", 150*time.Millisecond).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{1}, 64))
	start := time.Now()
	_, err = sess.Finish(context.Background())
	elapsed := time.Since(start)
	if err == nil {
		t.Fatal("Finish against a silent server succeeded; want timeout error")
	}
	if elapsed > 3*time.Second {
		t.Errorf("Finish took %v, want bounded by the 150ms wyoming timeout", elapsed)
	}
	// audio-stop was still sent (the request went out; the server just never answered).
	fs.waitEvents(t, 4)
}

func TestSession_PartialsOnlyThenEOF_Errors(t *testing.T) {
	fs := newFakeServer(t, "", func(fs *fakeServer) {
		fs.partials = []string{"partial text"}
		fs.closeAfter = true
	})
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{1}, 64))
	_, err = sess.Finish(context.Background())
	if err == nil {
		t.Fatal("Finish with partials but no final transcript succeeded; want error")
	}
	// Partials alone at the deadline/connection end are an error, and the
	// diagnostic names the last partial.
	if !strings.Contains(err.Error(), "partial text") {
		t.Errorf("error = %v, want it to mention the last partial %q", err, "partial text")
	}
}

func TestStreamFactory_DialRefused(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	addr := ln.Addr().String()
	_ = ln.Close() // nothing listens on it anymore

	_, err = NewStreamFactory("tcp://"+addr, "", time.Second).NewStream()
	if err == nil {
		t.Fatal("NewStream to a refused port succeeded; want error")
	}
	if !strings.Contains(err.Error(), addr) {
		t.Errorf("error = %v, want it to name the address %s", err, addr)
	}
}

func TestSession_CancelClosesConn(t *testing.T) {
	fs := newFakeServer(t, "unused")
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	fs.waitEvents(t, 2) // transcribe + audio-start landed; the conn is live

	sess.Cancel()

	// The server side observes the connection close.
	select {
	case <-fs.connClosed:
	case <-time.After(5 * time.Second):
		t.Fatal("Cancel did not close the server-side connection")
	}

	// Cancel is idempotent, Finish after Cancel errors, Feed after Cancel
	// is a silent no-op (no panic, no write).
	sess.Cancel()
	if _, err := sess.Finish(context.Background()); err == nil {
		t.Error("Finish after Cancel succeeded; want error")
	}
	sess.Feed(bytes.Repeat([]byte{1}, 64))
}

func TestSession_InfoEventIgnored(t *testing.T) {
	fs := newFakeServer(t, "still works", func(fs *fakeServer) { fs.infoOnAccept = true })
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	sess.Feed(bytes.Repeat([]byte{2}, 64))
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != "still works" {
		t.Errorf("transcript = %q, want %q (info event must not derail the final transcript)", text, "still works")
	}
}

func TestSession_ConcurrentFeedAndCancel_NoRace(t *testing.T) {
	fs := newFakeServer(t, "x")
	sess, err := NewStreamFactory(fs.url, "", 2*time.Second).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 200; i++ {
			sess.Feed(bytes.Repeat([]byte{byte(i)}, 64))
		}
	}()
	sess.Cancel() // may race the feeder; the mutex serializes, writes fail soft
	wg.Wait()
	// Reachability: no panic, no data race (the gate runs -race).
	sess.Feed([]byte{1, 2, 3})
	if _, err := sess.Finish(context.Background()); err == nil {
		t.Error("Finish after Cancel succeeded; want error")
	}
}

func TestParseAddress(t *testing.T) {
	ok := []struct{ url, want string }{
		{"tcp://127.0.0.1:10300", "127.0.0.1:10300"},
		{"tcp://localhost:1", "localhost:1"},
	}
	for _, tc := range ok {
		got, err := parseAddress(tc.url)
		if err != nil {
			t.Errorf("parseAddress(%q) error: %v", tc.url, err)
			continue
		}
		if got != tc.want {
			t.Errorf("parseAddress(%q) = %q, want %q", tc.url, got, tc.want)
		}
	}

	bad := []string{
		"",
		"127.0.0.1:10300",            // no scheme
		"http://127.0.0.1:10300",     // wrong scheme
		"tcp://127.0.0.1",            // no port
		"tcp://:10300",               // no host
		"tcp://127.0.0.1:0",          // port out of range
		"tcp://127.0.0.1:99999",      // port out of range
		"tcp://127.0.0.1:abc",        // non-numeric port
		"tcp://127.0.0.1:10300/path", // path present
		"tcp://user@127.0.0.1:10300", // user info present
		"ws://127.0.0.1:10300",       // wrong scheme
	}
	for _, u := range bad {
		if _, err := parseAddress(u); err == nil {
			t.Errorf("parseAddress(%q) succeeded; want error (tcp://host:port only)", u)
		}
	}
}

// ------------------------------------------------------------------- helpers

func assertAudioFormat(t *testing.T, data map[string]any) {
	t.Helper()
	for key, want := range map[string]float64{"rate": 16000, "width": 2, "channels": 1} {
		got, ok := data[key].(float64)
		if !ok || got != want {
			t.Errorf("audio format %s = %v (%T), want %v", key, data[key], data[key], want)
		}
	}
}

func typesOf(evs []Event) []string {
	out := make([]string, len(evs))
	for i, ev := range evs {
		out[i] = ev.Type
	}
	return out
}

// TestSession_StalledServer_WritesBoundedByWriteDeadline is the review
// fix for unbounded TCP writes: a wyoming server that accepts the
// connection but never reads must not wedge the device pipeline (Feed)
// or the shared detection worker (Finish's audio-stop). Once the kernel
// send buffer fills, conn.Write blocks — so every write carries a
// deadline. This drives a server that accepts and never reads, with the
// factory's write timeout shrunk, and feeds far more than any send buffer
// holds (the loopback send buffer caps at a few MB). Before the fix Feed
// blocks indefinitely; after it the write fails at the deadline, the
// session is marked broken, and both the feed loop and Finish complete
// promptly.
func TestSession_StalledServer_WritesBoundedByWriteDeadline(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	held := make(chan net.Conn, 16)
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			select {
			case held <- conn: // accepted, but NEVER read
			default:
			}
		}
	}()
	t.Cleanup(func() {
		_ = ln.Close()
		for {
			select {
			case c := <-held:
				_ = c.Close()
			default:
				return
			}
		}
	})

	// Same-package literal: production code always goes through
	// NewStreamFactory (default write timeout); the test shrinks it.
	f := &StreamFactory{
		url:           "tcp://" + ln.Addr().String(),
		finishTimeout: 2 * time.Second,
		writeTimeout:  250 * time.Millisecond,
	}
	sess, err := f.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		chunk := make([]byte, 2*1024*1024)
		for i := 0; i < 32; i++ { // up to 64 MB total — far beyond any send buffer
			sess.Feed(chunk)
		}
	}()
	select {
	case <-done:
	case <-time.After(15 * time.Second):
		t.Fatal("Feed blocked indefinitely: wyoming TCP writes carry no write deadline")
	}

	// The stalled write must have marked the session broken, and Finish
	// reports that immediately (the orchestrator then falls back to the
	// buffered HTTP path) instead of blocking on the wedged connection.
	start := time.Now()
	_, err = sess.Finish(context.Background())
	if err == nil || !strings.Contains(err.Error(), "broken") {
		t.Errorf("Finish err = %v, want a broken-session error", err)
	}
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Errorf("Finish took %v, want bounded (a broken session reports immediately)", elapsed)
	}
}
