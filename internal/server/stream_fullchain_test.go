package server

// Decisive full-chain reproduction of the reported bug — "the TUI does not
// show live streaming partials; transcript text only appears at the end".
// Drives the REAL production chain end-to-end, loopback-only (127.0.0.1,
// never a LAN host):
//
//	fake wyoming STT server (transcript-start, cumulative
//	  transcript-chunk partials as audio arrives, gated final transcript +
//	  transcript-stop after audio-stop)
//	→ wyoming.NewStreamFactoryWithSink (the factory Build wires)
//	→ clearingFactory / sttStreamStatus holder
//	→ tuiPartialSeam → tui.Options.Partial
//	→ tui.Model refresh → View()
//
// and pins the four assertions of the investigation:
//
// (a) while the stream is in flight with a partial set, View() renders the
//     "streaming ▸ <text>" line between WAKE and EVENTS;
// (b) after the terminal Finish returns the final transcript, the STREAM
//     section is gone from View();
// (c) both hold at plausible terminal sizes (80x24, 100x24) under a
//     realistic store load — the budget solver never starves an active
//     partial;
// (d) the sink path fires for transcript-chunk events framed the wyoming
//     Python way — NO data in the header, the text arriving solely as the
//     trailing JSON merged on top (the merge-on-top quirk).

import (
	"bytes"
	"context"
	"fmt"
	"net"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/stt"
	"audioserver/internal/stt/wyoming"
	"audioserver/internal/tui"
	tea "github.com/charmbracelet/bubbletea"
)

// ------------------------------------------------------------------- fake

// fullchainFake is a loopback wyoming STT server for the full-chain test.
// On accept it optionally sends a transcript-start carrying the first
// partial's text; as the client's audio arrives it emits every cumulative
// transcript-chunk (then signals chunksDone); on audio-stop it holds the
// final transcript until unblocked, then sends the final transcript
// followed by transcript-stop — the exact event lifecycle of a
// streaming-capable server.
type fullchainFake struct {
	ln           net.Listener
	url          string
	startText    string
	chunks       []string
	final        string
	trailingOnly bool // frame chunks header-without-data + trailing JSON only

	chunksDone chan struct{} // closed once every partial is on the wire
	release    chan struct{} // closed to let the final transcript through
	once       sync.Once
}

func newFullchainFake(t *testing.T, startText string, chunks []string, final string, trailingOnly bool) *fullchainFake {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	f := &fullchainFake{
		ln:           ln,
		url:          "tcp://" + ln.Addr().String(),
		startText:    startText,
		chunks:       chunks,
		final:        final,
		trailingOnly: trailingOnly,
		chunksDone:   make(chan struct{}),
		release:      make(chan struct{}),
	}
	go f.serve()
	t.Cleanup(func() {
		f.unblock() // never wedge the serve goroutine on an early test exit
		_ = ln.Close()
	})
	return f
}

func (f *fullchainFake) unblock() { f.once.Do(func() { close(f.release) }) }

func (f *fullchainFake) serve() {
	conn, err := f.ln.Accept()
	if err != nil {
		return // listener closed
	}
	defer conn.Close()
	if f.startText != "" {
		// A streaming server may carry the first partial's text on a
		// transcript-start event.
		b, err := wyoming.Encode("transcript-start", map[string]any{"text": f.startText}, nil)
		if err != nil {
			return
		}
		if _, err := conn.Write(b); err != nil {
			return
		}
	}
	dec := wyoming.NewDecoder()
	buf := make([]byte, 64*1024)
	chunked, stopped := false, false
	for {
		n, rerr := conn.Read(buf)
		if n > 0 {
			evs, derr := dec.Feed(buf[:n])
			if derr != nil {
				return
			}
			for _, ev := range evs {
				switch ev.Type {
				case "audio-chunk":
					// Audio is arriving: emit every cumulative partial.
					// (A real streaming server emits ~1/sec while the
					// speaker talks; the burst is equivalent on the
					// wire — the client drains them in wire order.)
					if !chunked {
						chunked = true
						for _, c := range f.chunks {
							if !f.writeChunk(conn, c) {
								return
							}
						}
						close(f.chunksDone)
					}
				case "audio-stop":
					if stopped {
						continue
					}
					stopped = true
					<-f.release
					b, err := wyoming.Encode("transcript", map[string]any{"text": f.final}, nil)
					if err != nil {
						return
					}
					if _, err := conn.Write(b); err != nil {
						return
					}
					if b, err := wyoming.Encode("transcript-stop", nil, nil); err == nil {
						_, _ = conn.Write(b)
					}
					return
				}
			}
		}
		if rerr != nil {
			return
		}
	}
}

// writeChunk frames one cumulative partial. Default: the Go encoder shape —
// the data JSON in BOTH the header and the trailing bytes. trailingOnly:
// the wyoming Python library shape — the header carries NO data at all and
// the text arrives solely as the trailing JSON that a conforming decoder
// merges on top of the (empty) header data. Both must reach the sink
// identically.
func (f *fullchainFake) writeChunk(conn net.Conn, text string) bool {
	if !f.trailingOnly {
		b, err := wyoming.Encode("transcript-chunk", map[string]any{"text": text}, nil)
		if err != nil {
			return false
		}
		_, err = conn.Write(b)
		return err == nil
	}
	trailing := []byte(`{"text":` + strconv.Quote(text) + `}`)
	header := []byte(`{"type":"transcript-chunk","data_length":` +
		strconv.Itoa(len(trailing)) + `,"payload_length":0}`)
	_, err := conn.Write(append(append(header, '\n'), trailing...))
	return err == nil
}

// ------------------------------------------------------------------- test

const (
	fcPartial1 = "kuulen"
	fcPartial2 = "kuulen maailma"
	fcPartial3 = "kuulen maailma terve"
	fcFinal    = "kuulen maailma terve"
)

// TestFullChain_LivePartialsRenderInTUIView is the decisive reproduction:
// for every framing shape (Go encoder, wyoming-Python trailing-only) and
// every plausible terminal size, the REAL chain must render the live
// partial while the stream is in flight and drop the STREAM section the
// moment the terminal Finish returns.
func TestFullChain_LivePartialsRenderInTUIView(t *testing.T) {
	framings := []struct {
		name         string
		trailingOnly bool
	}{
		{"header+trailing", false},
		{"trailing-only-quirk", true},
	}
	sizes := []struct{ w, h int }{{80, 24}, {100, 24}}

	for _, fr := range framings {
		for _, sz := range sizes {
			t.Run(fr.name+"_"+fmt.Sprintf("%dx%d", sz.w, sz.h), func(t *testing.T) {
				runFullChainPartialRender(t, fr.trailingOnly, sz.w, sz.h)
			})
		}
	}
}

func runFullChainPartialRender(t *testing.T, trailingOnly bool, w, h int) {
	t.Helper()
	fake := newFullchainFake(t, fcPartial1,
		[]string{fcPartial1, fcPartial2, fcPartial3}, fcFinal, trailingOnly)
	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = stt.ModeFallback
		cfg.STT.WyomingURL = fake.url
		cfg.STT.WyomingTimeoutSeconds = 10
	})

	// A realistic store load: the budget solver must run against plausible
	// production content (device row, scoreboard, events with transcripts),
	// not an empty dashboard.
	dbfs := -12.5
	srv.Store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID: "udp_primary", SourceKind: "udp", LastSeen: time.Now(),
		AudioLevelDBFS: &dbfs, IngressOK: true, BufferDepthPackets: 3,
	})
	srv.Store.UpdateWakewordScore("hey jarvis", 0.97)
	now := time.Now()
	tr := "hei maailma"
	for i := 0; i < 5; i++ {
		srv.Store.AddEvent(events.Event{
			EventType:     "speech_detected",
			Timestamp:     now.Add(time.Duration(i) * time.Second),
			DeviceID:      "udp_primary",
			Transcription: &tr,
		})
	}

	seam := tuiPartialSeam(srv)
	if seam == nil {
		t.Fatal("TUI Partial seam nil although streaming STT is wired")
	}

	sess, err := srv.wyomingStreams.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	sess.Feed(bytes.Repeat([]byte{0x11}, 1024))

	// The fake emits transcript-start + every cumulative chunk as the audio
	// arrives; wait until all partials are on the wire.
	select {
	case <-fake.chunksDone:
	case <-time.After(5 * time.Second):
		t.Fatal("fake server never emitted its partials")
	}

	// Finish (the detection worker's terminal call) drains the wire: every
	// partial reaches the holder through the factory's sink while the final
	// transcript stays gated.
	type finishResult struct {
		text string
		err  error
	}
	done := make(chan finishResult, 1)
	go func() {
		text, err := sess.Finish(context.Background())
		done <- finishResult{text: text, err: err}
	}()

	// Poll the seam until the LAST cumulative partial is live.
	deadline := time.Now().Add(5 * time.Second)
	for {
		if text, ok := seam(); ok && text == fcPartial3 {
			break
		}
		if time.Now().After(deadline) {
			text, ok := seam()
			t.Fatalf("seam never showed the last partial (seam = (%q, %v))", text, ok)
		}
		time.Sleep(2 * time.Millisecond)
	}

	// (a)+(c): the REAL tui.Options.Partial seam into the REAL Model: while
	// the stream is in flight, View() renders the streaming line between
	// WAKE and EVENTS — at this terminal size, under this store load.
	opts := tui.Options{
		Store:      srv.Store,
		Bus:        srv.Bus,
		STTStatus:  srv.sttSvc.Status,
		WyomingOn:  srv.wyomingStreams != nil,
		Partial:    seam,
		WakePhrase: srv.Cfg.WakePhrase,
		LLMModel:   srv.Cfg.LLM.Model,
	}
	m := tui.NewModel(opts)
	next, _ := m.Update(tea.WindowSizeMsg{Width: w, Height: h})
	m = next.(tui.Model)
	m.Refresh()
	v := m.View()
	if !strings.Contains(v, "streaming ▸ "+fcPartial3) {
		t.Fatalf("in-flight partial not rendered (%q missing) at %dx%d, framing=%v:\n%s",
			"streaming ▸ "+fcPartial3, w, h, trailingOnly, v)
	}
	iWake, iStream, iEvents := strings.Index(v, "WAKE"), strings.Index(v, "streaming"), strings.Index(v, "EVENTS")
	if iWake < 0 || iStream < iWake || iEvents < iStream {
		t.Errorf("streaming line not between WAKE and EVENTS (WAKE=%d streaming=%d EVENTS=%d)",
			iWake, iStream, iEvents)
	}

	// (b): release the final transcript. Finish returns it, and the terminal
	// clear wipes the holder: the next refresh renders NO stream section.
	fake.unblock()
	select {
	case res := <-done:
		if res.err != nil {
			t.Fatalf("Finish: %v", res.err)
		}
		if res.text != fcFinal {
			t.Errorf("Finish transcript = %q, want %q (the final, not the last partial)", res.text, fcFinal)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Finish never returned after the final transcript")
	}
	if text, ok := seam(); ok || text != "" {
		t.Errorf("seam after terminal Finish = (%q, %v), want (\"\", false)", text, ok)
	}
	m.Refresh()
	if v2 := m.View(); strings.Contains(v2, "streaming") {
		t.Errorf("STREAM section survived the terminal Finish at %dx%d, framing=%v:\n%s",
			w, h, trailingOnly, v2)
	}
}
