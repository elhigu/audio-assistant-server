package wyoming

// Realtime tests for the background reader in Session: the socket must be
// READ while the speaker is still talking, so a streaming server's
// transcript-chunk partials reach the PartialSink DURING Feed — not only
// when the detection worker calls Finish at utterance close. Loopback
// (127.0.0.1) only, never a LAN host.
//
// The fake gates its partials on RECEIVED AUDIO BYTES (the client has
// already fed them; Finish has NOT been called yet), exactly like the
// user's streaming server emitting ~1 cumulative partial/sec while the
// speaker talks.

import (
	"bytes"
	"context"
	"net"
	"runtime"
	"sync"
	"testing"
	"time"
)

// ---------------------------------------------------------------- fake server

// realtimeFake emits transcript-start + cumulative transcript-chunk
// partials as soon as it has received gateBytes of audio payload — WHILE
// the client is still feeding — then the final transcript + transcript-stop
// on audio-stop. emitted is closed once every partial is on the wire;
// finalDone once the final pair was written.
type realtimeFake struct {
	ln        net.Listener
	url       string
	startText string
	chunks    []string
	final     string
	gateBytes int64

	emitted   chan struct{} // closed once partials are on the wire
	finalDone chan struct{} // closed after final + transcript-stop written

	mu         sync.Mutex
	audioBytes int64
}

func newRealtimeFake(t *testing.T, gateBytes int64) *realtimeFake {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	f := &realtimeFake{
		ln:        ln,
		url:       "tcp://" + ln.Addr().String(),
		startText: "kuulen",
		chunks:    []string{"kuulen", "kuulen maailma", "kuulen maailma terve"},
		final:     "kuulen maailma terve",
		gateBytes: gateBytes,
		emitted:   make(chan struct{}),
		finalDone: make(chan struct{}),
	}
	go f.serve()
	t.Cleanup(func() { _ = f.ln.Close() })
	return f
}

func (f *realtimeFake) serve() {
	for {
		conn, err := f.ln.Accept()
		if err != nil {
			return // listener closed
		}
		go f.handle(conn)
	}
}

func (f *realtimeFake) handle(conn net.Conn) {
	defer conn.Close()
	dec := NewDecoder()
	buf := make([]byte, 64*1024)
	emitted, stopped := false, false
	for {
		n, err := conn.Read(buf)
		if n > 0 {
			evs, derr := dec.Feed(buf[:n])
			if derr != nil {
				return
			}
			for _, ev := range evs {
				switch ev.Type {
				case "audio-chunk":
					f.mu.Lock()
					f.audioBytes += int64(len(ev.Payload))
					f.mu.Unlock()
					if !emitted && f.audioBytes >= f.gateBytes {
						emitted = true
						if err := writeEvent(conn, "transcript-start",
							map[string]any{"text": f.startText}, nil); err != nil {
							return
						}
						for _, c := range f.chunks {
							if err := writeEvent(conn, "transcript-chunk",
								map[string]any{"text": c}, nil); err != nil {
								return
							}
						}
						close(f.emitted)
					}
				case "audio-stop":
					if stopped {
						continue
					}
					stopped = true
					if err := writeEvent(conn, "transcript",
						map[string]any{"text": f.final}, nil); err != nil {
						return
					}
					if err := writeEvent(conn, "transcript-stop", nil, nil); err != nil {
						return
					}
					close(f.finalDone)
					return
				}
			}
		}
		if err != nil {
			return
		}
	}
}

// --------------------------------------------------------------------- tests

// TestSession_RealtimePartialsReachSinkDuringFeed is the RED test for the
// write-only-session defect: the fake emits its partials as the client's
// audio arrives (BEFORE Finish is called), and the sink must observe them
// while the session is still being fed — the user's "text only appears at
// the end" complaint. Against a write-only session the sink stays empty
// until Finish's read loop drains the TCP buffer, so assertion (a) fails.
func TestSession_RealtimePartialsReachSinkDuringFeed(t *testing.T) {
	f := newRealtimeFake(t, 2048)

	var (
		mu  sync.Mutex
		got []string
	)
	sess, err := NewStreamFactoryWithSink(f.url, "", 5*time.Second, func(_ string, text string) {
		mu.Lock()
		got = append(got, text)
		mu.Unlock()
	}).NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer sess.Cancel()

	// Feed well past the gate: the fake sees the audio and emits its
	// partials WHILE the session is still in flight. Finish is NOT called.
	for i := 0; i < 4; i++ {
		sess.Feed(bytes.Repeat([]byte{byte(i)}, 1024))
	}

	select {
	case <-f.emitted:
	case <-time.After(5 * time.Second):
		t.Fatal("fake server never emitted its partials during audio feed")
	}

	// (a) the partials (transcript-start text + every transcript-chunk)
	// must reach the sink BEFORE Finish is called.
	want := len(f.chunks) + 1 // transcript-start + transcript-chunk*
	deadline := time.Now().Add(3 * time.Second)
	for {
		mu.Lock()
		n := len(got)
		mu.Unlock()
		if n >= want {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("only %d of %d partials reached the sink before Finish "+
				"(got %v): the session does not read during speech — partials "+
				"sit in the TCP receive buffer until Finish drains them",
				n, want, got)
		}
		time.Sleep(2 * time.Millisecond)
	}

	// (b) Finish still returns the FINAL text (never a partial), and the
	// wire sequence completed: final + transcript-stop were sent.
	text, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Finish: %v", err)
	}
	if text != f.final {
		t.Errorf("Finish transcript = %q, want %q (the final, not the last partial)", text, f.final)
	}
	select {
	case <-f.finalDone:
	case <-time.After(2 * time.Second):
		t.Error("fake never completed its final transcript sequence")
	}
}

// TestSession_ReaderGoroutineExitsOnEveryPath pins the goroutine-lifetime
// contract: every session exit path (Finish success, Finish timeout,
// Cancel) terminates the background reader — zero leaks over repeated
// sessions, each on its own listener that is closed within the iteration
// so no test-side goroutines inflate the count.
func TestSession_ReaderGoroutineExitsOnEveryPath(t *testing.T) {
	base := runtime.NumGoroutine()

	// runWithListener binds a private listener, serves it (optionally
	// answering audio-stop with a final transcript), runs fn, and closes
	// the listener so the serve goroutine exits WITHIN the iteration.
	runWithListener := func(t *testing.T, respondFinal bool, fn func(url string)) {
		t.Helper()
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen: %v", err)
		}
		go func() {
			for {
				conn, aerr := ln.Accept()
				if aerr != nil {
					return
				}
				go func() {
					defer conn.Close()
					dec := NewDecoder()
					buf := make([]byte, 64*1024)
					for {
						n, rerr := conn.Read(buf)
						if n > 0 && respondFinal {
							evs, derr := dec.Feed(buf[:n])
							if derr != nil {
								return
							}
							for _, ev := range evs {
								if ev.Type == "audio-stop" {
									b, werr := Encode("transcript", map[string]any{"text": "final text"}, nil)
									if werr != nil {
										return
									}
									_, _ = conn.Write(b)
									return
								}
							}
						}
						if rerr != nil {
							return
						}
					}
				}()
			}
		}()
		fn("tcp://" + ln.Addr().String())
		_ = ln.Close() // serve goroutine exits on the closed listener
	}

	const iterations = 12
	for i := 0; i < iterations; i++ {
		// Path 1: Finish success (final transcript).
		runWithListener(t, true, func(url string) {
			sess, err := NewStreamFactory(url, "", 2*time.Second).NewStream()
			if err != nil {
				t.Fatalf("NewStream: %v", err)
			}
			sess.Feed(bytes.Repeat([]byte{1}, 64))
			if _, err := sess.Finish(context.Background()); err != nil {
				t.Fatalf("Finish: %v", err)
			}
		})

		// Path 2: Finish timeout (silent server).
		runWithListener(t, false, func(url string) {
			sess, err := NewStreamFactory(url, "", 50*time.Millisecond).NewStream()
			if err != nil {
				t.Fatalf("NewStream: %v", err)
			}
			sess.Feed(bytes.Repeat([]byte{1}, 64))
			if _, err := sess.Finish(context.Background()); err == nil {
				t.Error("Finish against a silent server succeeded; want timeout error")
			}
		})

		// Path 3: Cancel before Finish.
		runWithListener(t, false, func(url string) {
			sess, err := NewStreamFactory(url, "", 2*time.Second).NewStream()
			if err != nil {
				t.Fatalf("NewStream: %v", err)
			}
			sess.Cancel()
		})
	}

	// Every reader (and every test-side handler/serve goroutine) must have
	// exited. Slack absorbs runtime/test-framework noise; the 36 sessions
	// above each own one reader that a leak would leave behind.
	deadline := time.Now().Add(5 * time.Second)
	for {
		n := runtime.NumGoroutine()
		if n <= base+16 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutine count = %d (base %d): background reader goroutines leaked", n, base)
		}
		time.Sleep(10 * time.Millisecond)
	}
}
