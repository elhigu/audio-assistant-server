package orchestrator

// End-to-end seam test through the REAL wyoming stack: a compact fake
// wyoming TCP server on 127.0.0.1 (hermetic — never LAN), the production
// framing codec + Session + StreamFactory, and the orchestrator. It pins
// the full path the server wires: the Trigger dials once, every
// post-trigger chunk is streamed, audio-stop yields the final transcript
// (a partial sent before it must not leak through), and the HTTP
// transcriber is NEVER called. No ONNX models are involved, so this is
// cheap enough to keep next to the orchestrator rather than in e2e.

import (
	"bytes"
	"net"
	"sync"
	"testing"
	"time"

	"audioserver/internal/stt/wyoming"
)

// wyomingAdapterFactory adapts *wyoming.StreamFactory to the
// orchestrator seam — the same conversion the server wiring does.
type wyomingAdapterFactory struct {
	inner *wyoming.StreamFactory
}

func (a wyomingAdapterFactory) NewStream() (StreamSession, error) {
	sess, err := a.inner.NewStream()
	if err != nil {
		return nil, err
	}
	return sess, nil
}

// wyomingFake is a compact fake wyoming server: one connection, client
// events decoded with the production codec, and a partial + final
// transcript answered on audio-stop. An info event arrives unprompted at
// accept (the session must ignore it). Everything it observes is recorded
// under a mutex; no *testing.T calls happen in the serve goroutine (the
// test asserts on the recorded data after the fact).
type wyomingFake struct {
	ln   net.Listener
	url  string
	mu   sync.Mutex
	recv []wyoming.Event
}

func newWyomingFake(t *testing.T, transcript string) *wyomingFake {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	f := &wyomingFake{ln: ln, url: "tcp://" + ln.Addr().String()}
	go f.serve(transcript)
	t.Cleanup(func() { ln.Close() })
	return f
}

func (f *wyomingFake) serve(transcript string) {
	conn, err := f.ln.Accept()
	if err != nil {
		return // listener closed during cleanup
	}
	defer conn.Close()
	writeWyomingBestEffort(conn, "info", map[string]any{"name": "fake-wyoming"}, nil)
	dec := wyoming.NewDecoder()
	buf := make([]byte, 64*1024)
	sawStop := false
	for !sawStop {
		n, rerr := conn.Read(buf)
		if n > 0 {
			evs, derr := dec.Feed(buf[:n])
			if derr != nil {
				return // undecodable stream: the test's assertions will fail
			}
			f.mu.Lock()
			f.recv = append(f.recv, evs...)
			for _, ev := range evs {
				if ev.Type == "audio-stop" {
					sawStop = true
				}
			}
			f.mu.Unlock()
		}
		if rerr != nil {
			return
		}
		if sawStop {
			// A partial REPLACES (never appends) and must not leak: the
			// final transcript below is the only one the session may
			// return.
			writeWyomingBestEffort(conn, "transcript-chunk", map[string]any{"text": "partial that must not win"}, nil)
			writeWyomingBestEffort(conn, "transcript", map[string]any{"text": transcript}, nil)
		}
	}
}

func writeWyomingBestEffort(conn net.Conn, eventType string, data map[string]any, payload []byte) {
	b, err := wyoming.Encode(eventType, data, payload)
	if err != nil {
		return
	}
	_, _ = conn.Write(b)
}

// received returns the client→server events recorded so far.
func (f *wyomingFake) received() []wyoming.Event {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]wyoming.Event(nil), f.recv...)
}

// waitUntilAudioStop polls until the fake observed audio-stop (the last
// event of the utterance) or times out.
func (f *wyomingFake) waitUntilAudioStop(t *testing.T) []wyoming.Event {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		got := f.received()
		if len(got) > 0 && got[len(got)-1].Type == "audio-stop" {
			return got
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for audio-stop (last event: %s of %d)",
				lastType(got), len(got))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func lastType(evs []wyoming.Event) string {
	if len(evs) == 0 {
		return "<none>"
	}
	return evs[len(evs)-1].Type
}

func TestOrchestrator_Wyoming_FullStackTranscriptReplacesHTTP(t *testing.T) {
	const wantText = "streamed via the real wyoming stack"
	fake := newWyomingFake(t, wantText)

	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := wyoming.NewStreamFactory(fake.url, "fi", 5*time.Second)
	h := buildStreamsFactory(t, wyomingAdapterFactory{inner: factory}, detectionProbs(), tr, triggerFirstWW())

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 8, t0)

	// The published transcript is the wyoming server's final text — the
	// partial must not win — and the HTTP transcriber NEVER runs.
	sd := h.rec.waitFor(t, "speech_detected")
	if sd.Transcription == nil || *sd.Transcription != wantText {
		t.Fatalf("transcription = %v, want %q", sd.Transcription, wantText)
	}
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none (the wyoming transcript replaces Transcribe)", got)
	}

	// Byte-stream assertions on what the fake server received, in order.
	got := fake.waitUntilAudioStop(t)
	wantTypes := []string{"transcribe", "audio-start"}
	for range 11 {
		wantTypes = append(wantTypes, "audio-chunk")
	}
	wantTypes = append(wantTypes, "audio-stop")
	if len(got) != len(wantTypes) {
		t.Fatalf("server received %d events (%v), want %d (%v)", len(got), typesOf(got), len(wantTypes), wantTypes)
	}
	for i, want := range wantTypes {
		if got[i].Type != want {
			t.Fatalf("event %d = %q, want %q (full sequence %v)", i, got[i].Type, want, typesOf(got))
		}
	}

	// transcribe carries the configured language; audio-start carries the
	// pinned PCM16LE mono 16 kHz format.
	if lang, _ := got[0].Data["language"].(string); lang != "fi" {
		t.Errorf("transcribe language = %v, want %q", got[0].Data["language"], "fi")
	}
	start := got[1].Data
	if start["rate"] != float64(16000) || start["width"] != float64(2) || start["channels"] != float64(1) {
		t.Errorf("audio-start data = %v, want rate 16000 / width 2 / channels 1", start)
	}

	// The streamed payload stream equals the utterance's post-trigger
	// audio byte-for-byte: frames 1-5 whole + frame 6's closing chunk.
	var streamed []byte
	for i, ev := range got[2:13] {
		if len(ev.Payload) != 1024 {
			t.Fatalf("audio-chunk %d payload = %d bytes, want 1024", i, len(ev.Payload))
		}
		streamed = append(streamed, ev.Payload...)
	}
	var want []byte
	for i := 1; i <= 5; i++ {
		want = append(want, bytes.Repeat([]byte{byte(i + 1)}, testFrameSize)...)
	}
	want = append(want, bytes.Repeat([]byte{7}, 1024)...)
	if !bytes.Equal(streamed, want) {
		t.Errorf("streamed %d bytes != post-trigger audio (%d bytes)", len(streamed), len(want))
	}
	if len(got[13].Payload) != 0 {
		t.Errorf("audio-stop carried %d payload bytes, want none", len(got[13].Payload))
	}
}

func typesOf(evs []wyoming.Event) []string {
	out := make([]string, 0, len(evs))
	for _, ev := range evs {
		out = append(out, ev.Type)
	}
	return out
}
