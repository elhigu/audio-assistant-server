package server

// Tests for the TUI-only live-partial side channel (Feature A.2/A.3):
// the sttStreamStatus holder, the clearing wrappers that reset it on
// EVERY terminal path, and the Build wiring (factory sink → holder →
// TUI Partial seam). The end-to-end test runs a fake wyoming server on
// 127.0.0.1 (loopback only, never a LAN host) and pins the full chain:
// transcript-chunk partial → holder → cleared when Finish returns.

import (
	"bytes"
	"context"
	"errors"
	"net"
	"sync"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/orchestrator"
	"audioserver/internal/stt"
	"audioserver/internal/stt/wyoming"
)

// ------------------------------------------------------------------ holder

func TestSttStreamStatus_Semantics(t *testing.T) {
	var h sttStreamStatus
	if text, ok := h.Latest(); ok || text != "" {
		t.Errorf("fresh holder Latest = (%q, %v), want (\"\", false)", text, ok)
	}
	h.Set("kuulen")
	if text, ok := h.Latest(); !ok || text != "kuulen" {
		t.Errorf("after Set Latest = (%q, %v), want (\"kuulen\", true)", text, ok)
	}
	// Empty text IS the terminal clear: a sink forwarding "" deactivates.
	h.Set("")
	if text, ok := h.Latest(); ok || text != "" {
		t.Errorf("after Set(\"\") Latest = (%q, %v), want (\"\", false)", text, ok)
	}
	h.Set("again")
	h.Clear()
	if text, ok := h.Latest(); ok || text != "" {
		t.Errorf("after Clear Latest = (%q, %v), want (\"\", false)", text, ok)
	}
}

// TestSttStreamStatus_Race pins the mutex guard: the sink fires on the
// wyoming read-loop goroutine while the TUI refresh and terminal clears
// touch the holder from other goroutines (the gate runs -race).
func TestSttStreamStatus_Race(t *testing.T) {
	h := &sttStreamStatus{}
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 200; j++ {
				h.Set("partial")
				if text, ok := h.Latest(); ok && text != "partial" {
					t.Errorf("Latest = %q under concurrent writes, want \"partial\"", text)
					return
				}
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for j := 0; j < 200; j++ {
			h.Clear()
		}
	}()
	wg.Wait()
}

// ------------------------------------------------- clearing wrapper paths

// fakeTermSession is a terminal-path stand-in: it records which terminal
// method was reached and returns a canned result.
type fakeTermSession struct {
	finishErr error
	finishCh  chan struct{}
	cancelCh  chan struct{}
}

func newFakeTermSession(finishErr error) *fakeTermSession {
	return &fakeTermSession{
		finishErr: finishErr,
		finishCh:  make(chan struct{}),
		cancelCh:  make(chan struct{}),
	}
}

func (s *fakeTermSession) Feed([]byte) {}

func (s *fakeTermSession) Finish(ctx context.Context) (string, error) {
	close(s.finishCh)
	if s.finishErr != nil {
		return "", s.finishErr
	}
	return "final transcript", nil
}

func (s *fakeTermSession) Cancel() { close(s.cancelCh) }

func (s *fakeTermSession) Seg() string { return "" }

type fakeTermFactory struct {
	sess  *fakeTermSession
	err   error
	calls int
}

func (f *fakeTermFactory) NewStream() (orchestrator.StreamSession, error) {
	f.calls++
	if f.err != nil {
		return nil, f.err
	}
	return f.sess, nil
}

// TestClearingSession_EveryTerminalPathClears audits the holder's
// terminal-path contract. The orchestrator reaches exactly one terminal
// path per session, and every one of them must leave the holder at
// ("", false) so the STREAM section never outlives the utterance:
//
//   - Finish success          → defer Clear in clearingSession.Finish
//   - Finish error            → same defer (also covers the
//     broken-session case, where Finish errors immediately)
//   - Cancel                  → defer Clear in clearingSession.Cancel
//     (vid-error, panic-recover, retrigger, cancelled outcome, and
//     pipeline-exit all funnel through Cancel)
//   - factory error           → no session exists; nothing was ever
//     streamed, so the holder was never set (pinned below)
//   - streaming off (no factory) → the holder is nil and the TUI seam
//     is nil (pinned in the Build wiring test)
func TestClearingSession_EveryTerminalPathClears(t *testing.T) {
	cases := []struct {
		name string
		err  error
		run  func(t *testing.T, s orchestrator.StreamSession)
	}{
		{"FinishSuccess", nil, func(t *testing.T, s orchestrator.StreamSession) {
			text, err := s.Finish(context.Background())
			if err != nil || text != "final transcript" {
				t.Errorf("Finish = (%q, %v), want (\"final transcript\", nil)", text, err)
			}
		}},
		{"FinishError", errors.New("wyoming: stream ended"), func(t *testing.T, s orchestrator.StreamSession) {
			if _, err := s.Finish(context.Background()); err == nil {
				t.Error("Finish succeeded; want error")
			}
		}},
		{"BrokenSession", errors.New("wyoming: session broken"), func(t *testing.T, s orchestrator.StreamSession) {
			if _, err := s.Finish(context.Background()); err == nil {
				t.Error("Finish on a broken session succeeded; want error")
			}
		}},
		{"Cancel", nil, func(t *testing.T, s orchestrator.StreamSession) {
			s.Cancel()
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			holder := &sttStreamStatus{}
			holder.Set("stale partial")
			sess := clearingSession{inner: newFakeTermSession(tc.err), holder: holder}
			tc.run(t, sess)
			if text, ok := holder.Latest(); ok || text != "" {
				t.Errorf("after %q Latest = (%q, %v), want (\"\", false)", tc.name, text, ok)
			}
		})
	}
}

func TestClearingFactory_DecoratesEverySession(t *testing.T) {
	holder := &sttStreamStatus{}
	inner := &fakeTermFactory{sess: newFakeTermSession(nil)}
	f := clearingFactory{inner: inner, holder: holder}

	sess, err := f.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	holder.Set("live partial")
	text, err := sess.Finish(context.Background())
	if err != nil || text != "final transcript" {
		t.Fatalf("Finish = (%q, %v), want (\"final transcript\", nil)", text, err)
	}
	if got, ok := holder.Latest(); ok || got != "" {
		t.Errorf("after decorated Finish Latest = (%q, %v), want (\"\", false)", got, ok)
	}

	// A factory error creates no session and leaves the holder untouched.
	bad := clearingFactory{inner: &fakeTermFactory{err: errors.New("dial refused")}, holder: holder}
	if _, err := bad.NewStream(); err == nil {
		t.Error("NewStream through a failing factory succeeded; want error")
	}
	if got, ok := holder.Latest(); ok || got != "" {
		t.Errorf("factory error disturbed the holder: (%q, %v)", got, ok)
	}
}

// ------------------------------------------------------------- Build wiring

func TestBuild_WyomingPartialWiring(t *testing.T) {
	cases := []struct {
		name string
		mode string
		url  string
		want bool
	}{
		{"fallback+url", stt.ModeFallback, "tcp://127.0.0.1:10300", true},
		{"strict+url", stt.ModeStrict, "tcp://127.0.0.1:10300", true},
		{"mock+url", stt.ModeMock, "tcp://127.0.0.1:10300", false},
		{"fallback+noUrl", stt.ModeFallback, "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := newServer(t, func(cfg *config.Config) {
				cfg.STT.Mode = tc.mode
				cfg.STT.WyomingURL = tc.url
			})
			if (srv.sttStream != nil) != tc.want {
				t.Fatalf("sttStream wired = %v, want %v", srv.sttStream != nil, tc.want)
			}
			if tc.want {
				cf, ok := srv.wyomingStreams.(clearingFactory)
				if !ok {
					t.Fatalf("wyomingStreams = %T, want clearingFactory", srv.wyomingStreams)
				}
				if cf.holder != srv.sttStream {
					t.Error("clearing factory holds a different holder than the server's sttStream")
				}
				seam := tuiPartialSeam(srv)
				if seam == nil {
					t.Fatal("TUI Partial seam nil although the holder is wired")
				}
				if text, ok := seam(); ok || text != "" {
					t.Errorf("fresh seam = (%q, %v), want (\"\", false)", text, ok)
				}
				// The seam and the holder are the same channel: a Set is
				// visible through the seam.
				srv.sttStream.Set("kuulen")
				if text, ok := seam(); !ok || text != "kuulen" {
					t.Errorf("seam after Set = (%q, %v), want (\"kuulen\", true)", text, ok)
				}
				srv.sttStream.Clear()
			} else {
				if srv.wyomingStreams != nil {
					t.Error("wyomingStreams set; want nil")
				}
				if tuiPartialSeam(srv) != nil {
					t.Error("TUI Partial seam set; want nil")
				}
			}
		})
	}
}

func TestDefaultTUI_Builds_WiredHolder(t *testing.T) {
	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = stt.ModeFallback
		cfg.STT.WyomingURL = "tcp://127.0.0.1:10300"
	})
	d, err := defaultTUI(srv)
	if err != nil {
		t.Fatalf("defaultTUI: %v", err)
	}
	if d == nil {
		t.Fatal("defaultTUI returned a nil dashboard")
	}
}

// ------------------------------------------------- end-to-end over loopback

// gatedFakeWyoming is a minimal fake wyoming server on loopback: on
// audio-stop it sends ONE transcript-chunk partial, signals partialSent,
// then blocks on release before sending the final transcript — so the
// test can observe the partial in the holder WHILE Finish is blocked.
type gatedFakeWyoming struct {
	ln          net.Listener
	url         string
	partialSent chan struct{}
	release     chan struct{}
	once        sync.Once
}

func newGatedFakeWyoming(t *testing.T, partial, final string) *gatedFakeWyoming {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	f := &gatedFakeWyoming{
		ln:          ln,
		url:         "tcp://" + ln.Addr().String(),
		partialSent: make(chan struct{}, 1),
		release:     make(chan struct{}),
	}
	go f.serve(partial, final)
	t.Cleanup(func() {
		f.unblock() // never wedge the serve goroutine on an early test exit
		_ = ln.Close()
	})
	return f
}

func (f *gatedFakeWyoming) unblock() { f.once.Do(func() { close(f.release) }) }

func (f *gatedFakeWyoming) serve(partial, final string) {
	conn, err := f.ln.Accept()
	if err != nil {
		return // listener closed
	}
	defer conn.Close()
	dec := wyoming.NewDecoder()
	buf := make([]byte, 64*1024)
	for {
		n, rerr := conn.Read(buf)
		if n > 0 {
			evs, derr := dec.Feed(buf[:n])
			if derr != nil {
				return
			}
			for _, ev := range evs {
				if ev.Type != "audio-stop" {
					continue
				}
				if b, err := wyoming.Encode("transcript-chunk", map[string]any{"text": partial}, nil); err == nil {
					_, _ = conn.Write(b)
				}
				select {
				case f.partialSent <- struct{}{}:
				default:
				}
				<-f.release
				if b, err := wyoming.Encode("transcript", map[string]any{"text": final}, nil); err == nil {
					_, _ = conn.Write(b)
				}
				return
			}
		}
		if rerr != nil {
			return
		}
	}
}

// TestBuild_WyomingPartial_EndToEnd_SinkToHolderToClear pins the whole
// Feature A chain over a real wyoming connection: the factory's sink
// (wired by Build) forwards the transcript-chunk partial into the holder,
// the holder exposes it to the TUI seam, and the clearing wrapper resets
// it exactly when the terminal Finish returns the final transcript.
func TestBuild_WyomingPartial_EndToEnd_SinkToHolderToClear(t *testing.T) {
	fake := newGatedFakeWyoming(t, "kuulen", "kuulen maailma")
	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = stt.ModeFallback
		cfg.STT.WyomingURL = fake.url
		cfg.STT.WyomingTimeoutSeconds = 10
	})

	sess, err := srv.wyomingStreams.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	sess.Feed(bytes.Repeat([]byte{0x11}, 1024))

	type finishResult struct {
		text string
		err  error
	}
	done := make(chan finishResult, 1)
	go func() {
		text, err := sess.Finish(context.Background())
		done <- finishResult{text: text, err: err}
	}()

	select {
	case <-fake.partialSent:
	case <-time.After(5 * time.Second):
		t.Fatal("fake server never reached audio-stop")
	}

	// While Finish is still blocked, the partial reaches the holder
	// through the factory's sink (polled: the session read loop processes
	// it on the Finish goroutine).
	deadline := time.Now().Add(5 * time.Second)
	for {
		if text, ok := srv.sttStream.Latest(); ok && text == "kuulen" {
			break
		}
		if time.Now().After(deadline) {
			text, ok := srv.sttStream.Latest()
			t.Fatalf("holder never saw the partial (Latest = (%q, %v))", text, ok)
		}
		time.Sleep(2 * time.Millisecond)
	}

	fake.unblock() // let the final transcript through

	select {
	case res := <-done:
		if res.err != nil {
			t.Fatalf("Finish: %v", res.err)
		}
		if res.text != "kuulen maailma" {
			t.Errorf("Finish transcript = %q, want %q (the final, not the partial)", res.text, "kuulen maailma")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Finish never returned after the final transcript")
	}

	// The terminal Finish cleared the holder: the STREAM section goes
	// dark exactly when the utterance ends.
	if text, ok := srv.sttStream.Latest(); ok || text != "" {
		t.Errorf("holder after terminal Finish = (%q, %v), want (\"\", false)", text, ok)
	}
}
