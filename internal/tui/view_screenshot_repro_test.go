package tui

// Hermetic repro of the owner's 122x46 screenshot report (four claimed
// rendering defects: A event order, B device/scoreboard interleaving,
// C highlight-vs-detail mismatch, D stray block above the header). The
// fixture reproduces the screenshot's state exactly — same device row
// ("microphone (microphone) ... -31.9dBFS ok buf 50"), same scoreboard
// entry ("Hey Jarvis ... 0.00"), same event mix with the same
// timestamps (02:07:42 → 02:08:01 → agent_reply 02:10:18), an LLM history
// exchange whose reply is the screenshot's stray text ("blackmailing me.
// I'm hoping..."), and the selection pinned on the llm_send 02:08:01 row.
//
// These tests PIN the correct behavior: section order, event order,
// highlight/detail pairing, and nothing rendering above the header.

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
	"github.com/muesli/termenv"
)

// shotNow pins the screenshot's clock: newest event agent_reply 02:10:18,
// server started 3 minutes earlier ("up 3m").
var shotNow = time.Date(2026, 12, 15, 2, 10, 18, 0, time.UTC)

// shotModel builds the screenshot-state fixture at 122x46 with the
// selection on the llm_send 02:08:01 row (newest-first index 1).
func shotModel(t *testing.T, sel int) Model {
	t.Helper()
	forceProfile(t, termenv.ANSI)
	store := events.NewStore(64, 16, shotNow.Add(-3*time.Minute))
	dbfs := -31.9
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:           "microphone",
		SourceKind:         "microphone",
		LastSeen:           shotNow,
		AudioLevelDBFS:     &dbfs,
		IngressOK:          true,
		BufferDepthPackets: 50,
	})
	store.UpdateWakewordScore("Hey Jarvis", 0.0)

	speech := "hey jarvis are you there"
	reply := "blackmailing me. I'm hoping you're well"
	store.AddEvent(events.Event{EventType: "wakeword_detected", Timestamp: shotNow.Add(-156 * time.Second), DeviceID: "microphone"})                                                                            // 02:07:42
	store.AddEvent(events.Event{EventType: "llm_send", Timestamp: shotNow.Add(-152 * time.Second), DeviceID: "microphone", Transcription: fs(speech)})                                                          // 02:07:46
	store.AddEvent(events.Event{EventType: "speech_detected", Timestamp: shotNow.Add(-151 * time.Second), DeviceID: "microphone", Transcription: &speech})                                                      // 02:07:47
	store.AddEvent(events.Event{EventType: "wakeword_detected", Timestamp: shotNow.Add(-147 * time.Second), DeviceID: "microphone"})                                                                            // 02:07:51
	store.AddEvent(events.Event{EventType: "llm_send", Timestamp: shotNow.Add(-137 * time.Second), DeviceID: "microphone", Transcription: &speech, Metadata: map[string]any{"kind": "steer", "mode": "steer"}}) // 02:08:01
	store.AddEvent(events.Event{EventType: "agent_reply", Timestamp: shotNow, DeviceID: "microphone", Transcription: &reply})                                                                                   // 02:10:18

	m := newModel(Options{
		Store: store,
		STTStatus: func() stt.ServiceStatus {
			return stt.ServiceStatus{Available: true, Mode: stt.ModeFallback}
		},
		AutoSend: func() llmrelay.AutoSendStatus {
			return llmrelay.AutoSendStatus{
				LastModel: "qwen4",
				LastReply: reply,
				History:   []llmrelay.Exchange{{At: shotNow, Transcript: speech, Reply: reply}},
			}
		},
		WakePhrase: "hey jarvis",
		LLMModel:   "qwen4",
		Now:        func() time.Time { return shotNow },
	})
	m.width, m.height = 122, 46
	m.follow = false
	m.sel = sel
	return m
}

// headingIdx returns the index of the first line whose stripped content
// starts with the section heading.
func headingIdx(lines []string, heading string) int {
	for i, l := range lines {
		if strings.Contains(l, heading) {
			return i
		}
	}
	return -1
}

// between returns the lines strictly between the two heading lines.
func between(lines []string, from, to int) []string {
	if from < 0 || to < 0 || to <= from+1 {
		return nil
	}
	return lines[from+1 : to]
}

// Anomaly D: nothing renders above the "AUDIO SERVER" header — the first
// frame-interior line is the header, and no content line precedes it.
func TestViewRepro_D_NoStrayBlockAboveHeader(t *testing.T) {
	m := shotModel(t, 1)
	lines := viewLines(m)
	iHead := headingIdx(lines, "AUDIO SERVER")
	if iHead < 0 {
		t.Fatalf("AUDIO SERVER header missing in:\n%s", m.View())
	}
	// Line 0 is the frame's top border; line 1 is the header — nothing
	// between them, and nothing above the border either.
	if iHead != 1 {
		t.Errorf("header at line %d, want 1 (frame border only above) in:\n%s", iHead, m.View())
	}
	if strings.Contains(lines[0], "blackmailing") {
		t.Errorf("stray text above the header: %q", lines[0])
	}
	// The screenshot's stray text exists ONLY inside sections (header LLM
	// line / LLM panel), never above the header.
	for i := 0; i < iHead; i++ {
		if strings.Contains(lines[i], "blackmailing") {
			t.Errorf("line %d above the header carries LLM text: %q", i, lines[i])
		}
	}
}

// Anomaly B: device-status and scoreboard lines render ONLY inside their
// own sections, never between EVENTS rows.
func TestViewRepro_B_DeviceAndWakeLinesStayInSections(t *testing.T) {
	m := shotModel(t, 1)
	lines := viewLines(m)
	iDev := headingIdx(lines, "DEVICES")
	iWake := headingIdx(lines, "WAKE")
	iEv := headingIdx(lines, "EVENTS")
	iDet := headingIdx(lines, "DETAIL")
	if iDev < 0 || iWake < 0 || iEv < 0 || iDet < 0 {
		t.Fatalf("DEVICES/WAKE/EVENTS/DETAIL not all present in:\n%s", m.View())
	}
	// Section order: DEVICES < WAKE < EVENTS < DETAIL.
	if !(iDev < iWake && iWake < iEv && iEv < iDet) {
		t.Fatalf("section order wrong: dev@%d wake@%d ev@%d det@%d in:\n%s", iDev, iWake, iEv, iDet, m.View())
	}
	// The device row renders inside DEVICES.
	devBody := between(lines, iDev, iWake)
	found := false
	for _, l := range devBody {
		if strings.Contains(l, "microphone (microphone)") && strings.Contains(l, "-31.9dBFS") && strings.Contains(l, "buf 50") {
			found = true
		}
	}
	if !found {
		t.Errorf("device row missing from the DEVICES section in:\n%s", m.View())
	}
	// The scoreboard line renders inside WAKE.
	wakeBody := between(lines, iWake, iEv)
	found = false
	for _, l := range wakeBody {
		if strings.Contains(l, "Hey Jarvis") && strings.Contains(l, "0.00") {
			found = true
		}
	}
	if !found {
		t.Errorf("scoreboard line missing from the WAKE section in:\n%s", m.View())
	}
	// Nothing between event rows: no device/scoreboard content inside the
	// EVENTS window (the window is event rows only).
	evBody := between(lines, iEv, iDet)
	for _, l := range evBody {
		for _, bad := range []string{"dBFS", "buf ", "(microphone) ░", "Hey Jarvis"} {
			if strings.Contains(l, bad) {
				t.Errorf("non-event content %q interleaved in the EVENTS window in:\n%s", bad, m.View())
			}
		}
	}
}

// Anomaly A: the EVENTS window renders the snapshot's newest-first order
// with non-increasing timestamps (no 02:08:01 landing below 02:07:42).
func TestViewRepro_A_EventWindowNewestFirstOrdered(t *testing.T) {
	m := shotModel(t, 1)
	lines := viewLines(m)
	iEv := headingIdx(lines, "EVENTS")
	iDet := headingIdx(lines, "DETAIL")
	evBody := between(lines, iEv, iDet)
	want := []string{"02:10:18", "02:08:01", "02:07:51", "02:07:47", "02:07:46", "02:07:42"}
	var got []string
	for _, l := range evBody {
		for _, w := range want {
			if strings.Contains(l, w) {
				got = append(got, w)
				break
			}
		}
	}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Errorf("event window order = %v, want %v (newest first) in:\n%s", got, want, m.View())
	}
}

// Anomaly C: the reverse-video highlighted row and the DETAIL section
// describe the SAME event (llm_send 02:08:01), never two different ones.
func TestViewRepro_C_HighlightMatchesDetail(t *testing.T) {
	m := shotModel(t, 1)
	lines := viewLines(m)

	// Exactly one reverse-video line: the selected llm_send 02:08:01 row.
	var hl []string
	for _, l := range lines {
		if strings.Contains(l, "\x1b[7m") {
			hl = append(hl, l)
		}
	}
	if len(hl) != 1 {
		t.Fatalf("reverse-video rows = %d, want exactly 1 in:\n%s", len(hl), m.View())
	}
	if !strings.Contains(hl[0], "llm_send") || !strings.Contains(hl[0], "02:08:01") {
		t.Errorf("highlighted row = %q, want the llm_send 02:08:01 row in:\n%s", hl[0], m.View())
	}

	// DETAIL describes the same event.
	d := detailSection(m.View())
	joined := strings.Join(d, "\n")
	if !strings.Contains(joined, "type: llm_send") {
		t.Errorf("DETAIL type disagrees with the highlighted llm_send row in:\n%s", m.View())
	}
	if !strings.Contains(joined, "timestamp: "+events.FormatISO(shotNow.Add(-137*time.Second))) {
		t.Errorf("DETAIL timestamp disagrees with the highlighted 02:08:01 row in:\n%s", m.View())
	}
	if strings.Contains(joined, "type: agent_reply") {
		t.Errorf("DETAIL shows a different event than the highlight in:\n%s", m.View())
	}
}

// Diagnostic for anomaly A: the EVENTS window renders the STORE's
// insertion order verbatim (no timestamp re-sorting in the view). When two
// producer goroutines record events out of timestamp order, an older
// timestamp can sit below a newer one — that ordering is fixed UPSTREAM of
// the TUI (event production), not in the rendering layer. This test pins
// that the view never reorders what the store hands it.
func TestViewRepro_A_StoreOrderIsRenderedVerbatim(t *testing.T) {
	forceProfile(t, termenv.ANSI)
	store := events.NewStore(64, 16, shotNow.Add(-3*time.Minute))
	// AddEvent order: 02:08:01 recorded first, 02:07:42 recorded second
	// (timestamp capture and recording interleaved across goroutines).
	// The store reads back newest-INSERTION first, so 02:07:42 lands on
	// TOP and 02:08:01 BELOW it — a non-monotonic timestamp column that
	// the view faithfully renders (it never re-sorts).
	store.AddEvent(events.Event{EventType: "llm_send", Timestamp: shotNow.Add(-137 * time.Second)})          // 02:08:01, recorded first
	store.AddEvent(events.Event{EventType: "wakeword_detected", Timestamp: shotNow.Add(-156 * time.Second)}) // 02:07:42, recorded second
	m := newModel(Options{Store: store, Now: func() time.Time { return shotNow }})
	m.width, m.height = 122, 46
	lines := viewLines(m)
	iEv := headingIdx(lines, "EVENTS")
	iDet := headingIdx(lines, "DETAIL")
	evBody := between(lines, iEv, iDet)
	var order []string
	for _, l := range evBody {
		if strings.Contains(l, "02:08:01") {
			order = append(order, "02:08:01")
		}
		if strings.Contains(l, "02:07:42") {
			order = append(order, "02:07:42")
		}
	}
	if len(order) != 2 || order[0] != "02:07:42" || order[1] != "02:08:01" {
		t.Errorf("view did not render the store's insertion order verbatim: %v in:\n%s", order, m.View())
	}
}

// The render is a pure function of state even in the screenshot fixture.
func TestViewRepro_PureAt122x46(t *testing.T) {
	m := shotModel(t, 1)
	if m.View() != m.View() {
		t.Error("View() is not a pure function of model state at 122x46")
	}
}
