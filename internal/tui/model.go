// Package tui is the Bubble Tea dashboard for audio-server: a read-only
// view over the events store and the STT / LLM auto-send status seams.
// The model is a pure function of its snapshot — View() never touches the
// store, the bus, or the terminal, so every rendering rule is testable
// without a TTY.
package tui

import (
	"io"
	"reflect"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
	tea "github.com/charmbracelet/bubbletea"
)

// DefaultTickInterval is the poll period when Options.TickInterval is unset:
// the model re-reads the store and seams every 500ms. Bus wakeups redraw
// earlier, but a dropped wakeup only costs at most one tick of latency.
const DefaultTickInterval = 500 * time.Millisecond

// defaultEventLines caps the EVENTS panel at ~8 lines before the height
// budget trims it further.
const defaultEventLines = 8

// eventScanLimit bounds how many events (newest first) the snapshot holds so
// the selection cursor can traverse well beyond the visible window. The
// store is itself bounded (Python default recent_events_max=50), so in
// production this cap is never the binding one.
const eventScanLimit = 128

// Options wires the dashboard to its data sources. Everything is injected;
// a zero Options with a Store renders a valid (if sparse) dashboard.
type Options struct {
	Store *events.Store // required data source (nil renders empty panels)
	Bus   *events.Bus   // optional: subscribed for instant redraws (nil skips)

	// STTStatus returns the STT service status; nil means "unknown"
	// (auto-send/probe disabled). WyomingOn reflects the streaming-STT
	// factory seam (wyoming on/off in the header line).
	STTStatus func() stt.ServiceStatus
	WyomingOn bool

	// Partial returns the latest live streaming-STT partial, if a stream
	// is currently in flight (ok == false, or empty text, renders nothing).
	// nil disables the STREAM section entirely. Called on the event-loop
	// goroutine only (via refresh).
	Partial func() (string, bool)

	// AutoSend returns the LLM auto-send status; nil means auto-send is
	// off entirely (the LLM panel renders "off").
	AutoSend func() llmrelay.AutoSendStatus

	// ClearAutoSend clears the LLM conversation history (the 'c' key);
	// nil means the key is ignored (auto-send off). Called on the
	// event-loop goroutine only.
	ClearAutoSend func()

	// SendMode returns the active Hermes send-mode as a lowercase string
	// ("batch" / "steer" / "cumulative"); nil means streaming is off and
	// the LLM panel renders no "send:" line. Called on the event-loop
	// goroutine only (via refresh) — the streamer's Mode() is atomic.
	SendMode func() string

	// CycleSendMode advances the send-mode to the next in the pinned order
	// batch → steer → cumulative → batch (the 'm' key); nil means the key
	// is ignored (streaming off), mirroring ClearAutoSend's nil discipline.
	// Called on the event-loop goroutine only.
	CycleSendMode func()

	// WriteDiagnostics writes the session diagnostics bundle (the 'd'
	// key) and returns the absolute bundle directory; nil means the key
	// is ignored, mirroring ClearAutoSend's nil discipline. The call runs
	// OFF the event loop (writeDiagCmd) — the writer does file I/O.
	WriteDiagnostics func() (string, error)

	WakePhrase string // configured wakeword phrase (WAKE panel heading)
	LLMModel   string // configured LLM model name (LLM panel heading)

	// Devices is the devices: metadata map — DEVICES rows label known ids
	// "name · location" and fall back to raw ids (speakback.Label's rule).
	Devices map[string]config.DeviceConfig

	// LLMBackend is the short static name of the LLM that actually receives
	// prompts ("hermes" / "lmstudio" / "lmstudio (fallback)"), wired from
	// the server's Build-time selection (Server.LLMBackend). A plain field
	// by design — the decision is made once at Build, so unlike the dynamic
	// SendMode it needs no getter seam. Empty renders no backend line (the
	// existing behavior when nothing was wired).
	LLMBackend string

	// SpeakOn reflects tts.enabled (the speak-back feature's on/off state):
	// the LLM panel renders " speak: on|off" next to the send/llm lines. A
	// plain field — decided once at Build.
	SpeakOn bool

	// Now is the clock used for uptime; nil → time.Now. Tests pin it so
	// rendering is deterministic.
	Now func() time.Time

	TickInterval time.Duration // 0 → DefaultTickInterval (500ms)
	Out          io.Writer     // render target; nil → os.Stdout
	NoInput      bool          // hermetic runs disable keyboard input

	tickInterval time.Duration // resolved TickInterval
}

// NextMode returns the next send-mode in the pinned cycle
// batch → steer → cumulative → batch. An unrecognised mode falls back to
// steer (the pinned default). Pure and total — the server wires it into the
// dashboard's CycleSendMode seam, and it is unit-tested directly.
func NextMode(m llmrelay.SendMode) llmrelay.SendMode {
	switch m {
	case llmrelay.ModeBatch:
		return llmrelay.ModeSteer
	case llmrelay.ModeSteer:
		return llmrelay.ModeCumulative
	case llmrelay.ModeCumulative:
		return llmrelay.ModeBatch
	default:
		return llmrelay.ModeSteer
	}
}

// snapshot is the immutable view data captured on every refresh. View renders
// ONLY the snapshot, never the live store/seams.
type snapshot struct {
	startedAt   time.Time
	now         time.Time
	devices     []events.DeviceStatus
	events      []events.Event // newest first, at most eventScanLimit
	scoreboard  map[string]float64
	stt         stt.ServiceStatus
	sttKnown    bool
	auto        llmrelay.AutoSendStatus
	autoKnown   bool
	sendMode    string // active Hermes send-mode ("" = seam nil / streaming off)
	backend     string // active LLM backend name ("" = seam empty)
	speakOn     bool   // speak-back enabled (tts.enabled)
	partial     string // latest live STT partial
	partialOn   bool   // a stream is currently in flight
	diagMsg     string // 'd'-key diagnostics toast ("" = no toast)
	sttFallback string // device whose NEWEST speech_detected carries the fallback label ("" = none)
}

// Model is the Bubble Tea model. It implements tea.Model; Update refreshes
// the snapshot on tick/wakeup messages, moves the event selection cursor,
// and quits on q / Ctrl+C.
//
// Selection state: sel indexes the snapshot's newest-first event list
// (0 = newest); follow means the cursor tracks the newest event; newCount
// counts events that arrived while follow was paused (shown as the
// "+N new (f to follow)" indicator).
type Model struct {
	opts   Options
	snap   snapshot
	width  int
	height int

	sel      int  // selected event index into snap.events (newest first)
	follow   bool // selection tracks the newest event (default true)
	newCount int  // events arrived since follow was paused
	helpOn   bool // HELP keybinding overlay shown (the '?' toggle)

	diagMsg     string // the current diagnostics toast text ("" = none)
	diagPending bool   // a 'd' write is in flight (guards re-entry)
}

type tickMsg time.Time

// wakeupMsg is forwarded from the bus subscriber via a non-blocking channel;
// it triggers an immediate snapshot refresh (a dropped wakeup is fine — the
// 500ms tick covers it).
type wakeupMsg struct{}

func newModel(opts Options) Model {
	if opts.tickInterval <= 0 {
		opts.tickInterval = DefaultTickInterval
	}
	m := Model{opts: opts, width: 80, height: 24, follow: true}
	m.refresh()
	return m
}

// NewModel builds the dashboard Model from opts with the initial snapshot
// already captured — the exact construction Program.Run performs. Exported
// so cross-package tests (internal/server) can drive the real wyoming →
// holder → seam chain into a rendered View without a terminal.
func NewModel(opts Options) Model { return newModel(opts) }

// Refresh re-reads every data source — exactly what the tick and wakeup
// message paths do to the snapshot. Exported alongside NewModel so
// cross-package tests can advance a Model without the Bubble Tea loop.
func (m *Model) Refresh() { m.refresh() }

// refresh re-reads every data source. The store's getters are mutex-guarded
// and return copies; the seams are called on the event-loop goroutine only
// (the bus subscriber never touches them).
func (m *Model) refresh() {
	prev := m.snap.events
	m.snap = snapshot{now: time.Now()}
	if m.opts.Now != nil {
		m.snap.now = m.opts.Now()
	}
	if m.opts.Store != nil {
		m.snap.startedAt = m.opts.Store.StartedAt
		m.snap.devices = m.opts.Store.Devices()
		m.snap.events = m.opts.Store.RecentEventsNewestFirst(eventScanLimit)
		m.snap.scoreboard = m.opts.Store.WakewordScoreboard()
		// Self-clearing STT-fallback badge: gate on CURRENT state, not on
		// session history — the NEWEST speech_detected (the list is
		// newest-first, so the first hit is the newest) carrying the pinned
		// placeholder keeps the header badge lit; the next successful
		// detection clears it.
		for _, e := range m.snap.events {
			if e.EventType == "speech_detected" {
				if e.Transcription != nil && *e.Transcription == stt.FallbackTranscript {
					m.snap.sttFallback = e.DeviceID
				}
				break
			}
		}
	}
	if m.opts.STTStatus != nil {
		m.snap.stt, m.snap.sttKnown = m.opts.STTStatus(), true
	}
	if m.opts.AutoSend != nil {
		m.snap.auto, m.snap.autoKnown = m.opts.AutoSend(), true
	}
	if m.opts.SendMode != nil {
		m.snap.sendMode = m.opts.SendMode()
	}
	m.snap.backend = m.opts.LLMBackend
	m.snap.speakOn = m.opts.SpeakOn
	m.snap.diagMsg = m.diagMsg
	if m.opts.Partial != nil {
		m.snap.partial, m.snap.partialOn = m.opts.Partial()
	}

	// Selection follows the follow flag: while following, the cursor sits on
	// the newest event and the counter stays zero; while paused, arrivals
	// shift the cursor down the newest-first list (so it keeps pointing at
	// the SAME event) and accumulate in newCount.
	if m.follow {
		m.sel = 0
		m.newCount = 0
	} else {
		added := countNewEvents(prev, m.snap.events)
		m.newCount += added
		m.sel += added
		m.clampSel()
	}
}

// clampSel keeps sel inside the snapshot bounds.
func (m *Model) clampSel() {
	n := len(m.snap.events)
	if n == 0 {
		m.sel = 0
		return
	}
	m.sel = min(max(m.sel, 0), n-1)
}

// countNewEvents returns how many events arrived at the front of the
// newest-first list since prev (both snapshots of the same bounded store).
// Below the store cap the count is exact: the list simply grows at the
// front. At the cap the length is constant and arrivals push the oldest
// events out, so the count is the smallest shift k with cur[k:] equal to
// prev[:len(prev)-k] — a burst larger than the store's own capacity can
// only be counted as the capacity (the surplus is invisible).
func countNewEvents(prev, cur []events.Event) int {
	switch {
	case len(cur) < len(prev):
		return 0 // stores never shrink; defensive
	case len(cur) > len(prev):
		// Below the cap the list only grows at the front: the delta is the
		// exact arrival count.
		return len(cur) - len(prev)
	default:
		// Equal lengths: the store sits at its cap. Find the smallest shift
		// k where the tail of cur matches the head of prev (k arrivals
		// displaced k slots); k == len(cur) means a full replacement.
		for k := 0; k <= len(cur); k++ {
			if equalEvents(cur[k:], prev[:len(prev)-k]) {
				return k
			}
		}
		return len(cur)
	}
}

// equalEvents compares two event slices element-wise. Event contains maps
// and slices, so == is not usable; reflect.DeepEqual is exact for the
// value-equality semantics the counter needs.
func equalEvents(a, b []events.Event) bool {
	return reflect.DeepEqual(a, b)
}

func tickCmd(d time.Duration) tea.Cmd {
	return tea.Tick(d, func(t time.Time) tea.Msg { return tickMsg(t) })
}

// Init starts the poll loop; the snapshot is already captured by newModel so
// the first frame is complete.
func (m Model) Init() tea.Cmd {
	return tickCmd(m.opts.tickInterval)
}

// Update handles exactly four message kinds: the poll tick (refresh +
// re-arm), a bus wakeup (refresh), window resizes, and the keys —
// navigation (up/down/k/j move the selection, home/end jump, pgup/pgdown
// page — added with the layout plan), the follow toggle (f), the
// conversation-history clear (c), the send-mode cycle (m), the session
// diagnostics write (d), the HELP overlay toggle (?), and quit
// (q / Ctrl+C).
func (m Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.KeyMsg:
		switch msg.String() {
		case "q", "ctrl+c":
			return m, tea.Quit
		case "up", "k":
			m.moveSel(-1)
		case "down", "j":
			m.moveSel(+1)
		case "pgup":
			m.moveSel(-m.pageStep())
		case "pgdown":
			m.moveSel(+m.pageStep())
		case "home":
			m.gotoOldest()
		case "end", "f":
			m.refollow()
		case "?":
			// Toggle the HELP keybinding overlay — purely additive: it
			// never touches the snapshot, the selection, or follow state,
			// and every other key keeps its semantics while it is shown.
			m.helpOn = !m.helpOn
		case "c":
			// Clear the LLM conversation history — works regardless of
			// follow state and never disturbs the selection (the refresh
			// keeps the cursor on the same event). A nil seam (auto-send
			// off) makes the key a no-op.
			if m.opts.ClearAutoSend != nil {
				m.opts.ClearAutoSend()
				m.refresh()
			}
		case "m":
			// Cycle the Hermes send-mode — same discipline as 'c': works
			// regardless of follow state, never disturbs the selection,
			// and a nil seam (streaming off) makes the key a no-op. The
			// refresh re-reads the mode so the panel shows the new one.
			if m.opts.CycleSendMode != nil {
				m.opts.CycleSendMode()
				m.refresh()
			}
		case "d":
			// Write the session diagnostics bundle OFF the event loop (the
			// writer does file I/O); diagPending guards re-entry while the
			// write is in flight. A nil seam makes the key a no-op.
			if m.opts.WriteDiagnostics != nil && !m.diagPending {
				m.diagPending = true
				return m, writeDiagCmd(m.opts.WriteDiagnostics)
			}
		}
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil
	case diagDoneMsg:
		// The write finished: toast the result for diagTTL. A stale tick
		// can only clear a message it carried (diagClearMsg compares).
		m.diagPending = false
		if msg.err != nil {
			m.diagMsg = "diagnostics failed: " + msg.err.Error()
		} else {
			m.diagMsg = "diagnostics: " + msg.dir
		}
		m.refresh()
		return m, tea.Tick(diagTTL, func(t time.Time) tea.Msg {
			return diagClearMsg{msg: m.diagMsg}
		})
	case diagClearMsg:
		if msg.msg == m.diagMsg {
			m.diagMsg = ""
			m.refresh()
		}
		return m, nil
	case tickMsg:
		m.refresh()
		return m, tickCmd(m.opts.tickInterval)
	case wakeupMsg:
		m.refresh()
		return m, nil
	}
	return m, nil
}

// diagTTL is how long the diagnostics toast survives before it clears.
const diagTTL = 10 * time.Second

// diagDoneMsg carries the outcome of an off-loop WriteDiagnostics call.
type diagDoneMsg struct {
	dir string
	err error
}

// diagClearMsg clears the toast — but ONLY when it still carries the same
// message the tick was armed with (a stale tick from an older write can't
// wipe a newer toast).
type diagClearMsg struct{ msg string }

// writeDiagCmd runs the diagnostics seam off the event loop and reports
// the outcome as a diagDoneMsg.
func writeDiagCmd(fn func() (string, error)) tea.Cmd {
	return func() tea.Msg {
		dir, err := fn()
		return diagDoneMsg{dir: dir, err: err}
	}
}

// pageStep is the PageUp/PageDown step: the number of event rows the
// current layout renders for the EVENTS panel (at least 1). It goes through
// the same planSections solver View uses, so paging always matches the
// visible panel height.
func (m Model) pageStep() int {
	w, h := m.width, m.height
	if w <= 0 {
		w = 80
	}
	if h <= 0 {
		h = 24
	}
	contentW := max(w-4, 1)
	budget := max(h-2-1-3, 0) // header is a fixed 3 lines
	// The HELP overlay (when shown) consumes budget exactly like View's
	// take() discipline does, so paging stays consistent with the rendered
	// panel height while the overlay is up.
	if m.helpOn {
		if need := 1 + len(helpLines()); budget >= need {
			budget -= need
		}
	}
	return max(m.planSections(contentW, budget).evRows, 1)
}

// moveSel shifts the selection cursor by delta (clamped to the snapshot)
// and pauses follow — any manual navigation stops the view from being
// yanked to the newest event.
func (m *Model) moveSel(delta int) {
	if len(m.snap.events) == 0 {
		return
	}
	m.follow = false
	m.sel += delta
	m.clampSel()
}

// gotoOldest jumps the cursor to the oldest event and pauses follow.
func (m *Model) gotoOldest() {
	if len(m.snap.events) == 0 {
		return
	}
	m.follow = false
	m.sel = len(m.snap.events) - 1
}

// refollow snaps the cursor to the newest event and re-enables follow,
// clearing the paused-arrivals counter.
func (m *Model) refollow() {
	m.follow = true
	m.sel = 0
	m.newCount = 0
}
