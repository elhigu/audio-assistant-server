package tui

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/speakback"
	"audioserver/internal/stt"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
)

// Layout constants: bar widths, per-panel caps, and truncation budgets.
const (
	deviceBarWidth = 6
	wakeBarWidth   = 10
	maxDeviceLines = 6
	maxWakeScores  = 4

	transcriptRunes  = 24
	errorRunes       = 20
	replyRunes       = 40
	phraseRunes      = 16
	deviceIDRunes    = 12
	deviceLabelRunes = 24 // "name · location" labels truncate more generously
	kindRunes        = 10
)

// maxDetailLines caps the DETAIL body: the wrapped detail takes its full
// length up to this cap — beyond it, whole lines are dropped (the detail is
// never truncated with an ellipsis).
const maxDetailLines = 16

// maxStreamLines caps the STREAM body: the wrapped partial takes its full
// length up to this cap; beyond it the last visible line is cut with an
// ellipsis (the partial is live text — losing the tail is fine).
const maxStreamLines = 3

var (
	titleStyle    = lipgloss.NewStyle().Bold(true)
	sectionStyle  = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("244"))
	dimStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("244"))
	cyanStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("14"))
	greenStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("10"))
	redStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("9"))
	selectedStyle = lipgloss.NewStyle().Reverse(true)
	frameStyle    = lipgloss.NewStyle().Border(lipgloss.RoundedBorder())
)

// View renders the whole dashboard as a pure function of the model state
// (snapshot + selection + size): header, the HELP overlay section (when
// toggled on with '?'), DEVICES, WAKE, the heading-less
// STREAM partial line (when a stream is in flight), EVENTS, DETAIL and LLM
// panels inside one rounded frame, and the key-hint footer below it. Every
// line is clipped to the terminal width (ANSI-aware), the line count never
// exceeds the terminal height (low-priority panels are dropped bottom-up,
// the footer survives), so even a 1x1 terminal renders without overflow or
// panic.
func (m Model) View() string {
	w, h := m.width, m.height
	if w <= 0 {
		w = 80
	}
	if h <= 0 {
		h = 24
	}
	contentW := w - 4 // frame borders (2) + one space margin per side
	if contentW < 1 {
		contentW = 1
	}

	s := m.snap
	body := headerLines(m.opts, s, contentW)
	budget := h - 2 /* frame */ - 1 /* footer */ - len(body)
	if budget < 0 {
		budget = 0
	}

	// HELP overlay (the '?' toggle): a section directly under the header,
	// rendered with the same take() discipline as the other panels — it is
	// dropped entirely when it does not fit, and whatever budget it consumes
	// is subtracted before planSections resolves the remaining panels.
	if m.helpOn {
		help := helpLines()
		if need := 1 + len(help); budget >= need {
			body = append(body, sectionLine("HELP", contentW))
			body = append(body, help...)
			budget -= need
		}
	}

	// planSections resolves EVENTS/DETAIL/LLM against the budget left after
	// DEVICES/WAKE (the same subtraction take() below performs, so the two
	// can never disagree).
	plan := m.planSections(contentW, budget)

	take := func(heading string, lines []string) {
		need := 1 + len(lines)
		if budget < need {
			return
		}
		body = append(body, sectionLine(heading, contentW))
		body = append(body, lines...)
		budget -= need
	}
	take("DEVICES", deviceLines(m.opts, s))
	take("WAKE", wakeLines(m.opts, s))

	// STREAM: a heading-less thin section between WAKE and EVENTS — live
	// partials only, nothing rendered (not even blank space) when no stream
	// is in flight.
	if stream := m.streamBody(contentW); budget >= len(stream) {
		for _, l := range stream {
			body = append(body, " "+l)
		}
		budget -= len(stream)
	}

	if plan.evShown {
		body = append(body, sectionLine("EVENTS", contentW))
		if plan.badge {
			body = append(body, " "+dimStyle.Render(fmt.Sprintf("+%d new (f to follow)", m.newCount)))
		}
		body = append(body, eventWindowLines(s, m.sel, plan.evRows)...)
	}
	if plan.detail != nil {
		body = append(body, sectionLine("DETAIL", contentW))
		for _, l := range plan.detail {
			body = append(body, " "+l)
		}
	}
	if plan.llmShown {
		body = append(body, sectionLine("LLM", contentW))
		body = append(body, llmLines(m.opts, s)...)
	}

	// DIAGNOSTICS: the 'd'-key toast — the absolute bundle directory (or
	// the failure) for diagTTL after a write. Its two rows are RESERVED by
	// planSections before EVENTS is sized, so this take()
	// always fits whenever the reservation was made; it is dropped only on
	// terminals too short to reserve anything.
	if s.diagMsg != "" {
		take("DIAGNOSTICS", []string{" " + s.diagMsg})
	}

	// Clip every content line to the frame's inner width.
	for i, l := range body {
		body[i] = ansi.Truncate(l, contentW, "…")
	}

	// Footer: the width-guarded key hints (footerLine) — the 'd'
	// diagnostics binding is listed at every width (owner requirement:
	// its command key is listed at the bottom of the screen).
	size := strconv.Itoa(w) + "x" + strconv.Itoa(h)
	footer := footerLine(w, size)

	var lines []string
	if w >= 8 {
		frame := frameStyle.Width(w - 2).Render(strings.Join(body, "\n"))
		lines = append(lines, strings.Split(frame, "\n")...)
	} else {
		lines = append(lines, body...)
	}
	lines = append(lines, footer)
	return enforceSize(lines, w, h)
}

// enforceSize trims to at most h lines (the footer always survives as the
// last line) and clips each line to w columns, ANSI-aware.
func enforceSize(lines []string, w, h int) string {
	if len(lines) > h {
		if h <= 1 {
			lines = lines[len(lines)-1:]
		} else {
			keep := make([]string, 0, h)
			keep = append(keep, lines[:h-1]...)
			keep = append(keep, lines[len(lines)-1])
			lines = keep
		}
	}
	for i, l := range lines {
		lines[i] = ansi.Truncate(l, w, "…")
	}
	return strings.Join(lines, "\n")
}

// footerLine renders the key-hint footer for a terminal `w` columns wide
// (size is the pre-rendered "WxH" suffix). The candidates run narrowest
// first; the WIDEST one that fits wins. The drop order when the terminal
// is tight: mode and clear-history hints first, then the follow hint and
// the long "d diagnostics" label — the 'd' binding itself is listed at
// every width (owner requirement: its command key is shown at the bottom
// of the screen; the 122-column full footer carries "m mode" and
// "d diagnostics"). When even the narrowest candidate does not fit, the
// narrowest is returned and enforceSize clips it, as before.
func footerLine(w int, size string) string {
	const sep = " · "
	candidates := []string{
		"↑/↓ select · PgUp/PgDn · ? help · d diag · q quit",
		"↑/↓ select · PgUp/PgDn · f follow · ? help · d diagnostics · q quit",
		"↑/↓ select · PgUp/PgDn · f follow · ? help · m mode · d diagnostics · q quit",
		"↑/↓ select · PgUp/PgDn · f follow · ? help · c clear history · m mode · d diagnostics · q quit",
	}
	best := " " + candidates[0] + sep + size
	for _, c := range candidates {
		if line := " " + c + sep + size; ansi.StringWidth(line) <= w {
			best = line
		}
	}
	return best
}

// helpLines renders the HELP overlay body: every keyboard binding with a
// one-line description (keys left-padded to a shared column). Pure — no
// state, no wrapping: the lines are short and View clips every body line
// to the frame width anyway.
func helpLines() []string {
	return []string{
		" ?           show/hide this help",
		" q / ctrl+c  quit",
		" ↑/↓ or k/j  move the selection",
		" PgUp/PgDn   page through events",
		" home        jump to the oldest event",
		" end or f    follow the newest event",
		" c           clear the LLM history",
		" m           cycle the send-mode",
		" d           write session diagnostics",
	}
}

// sectionLine renders a bold section heading padded with rules to contentW.
func sectionLine(heading string, contentW int) string {
	fill := contentW - 2 - ansi.StringWidth(heading)
	if fill < 0 {
		fill = 0
	}
	return " " + sectionStyle.Render(heading) + " " + strings.Repeat("─", fill)
}

// headerLines: bold title + uptime, STT line (mode + availability +
// wyoming on/off), LLM line (auto ON/OFF + last reply or error).
func headerLines(opts Options, s snapshot, contentW int) []string {
	title := titleStyle.Render("AUDIO SERVER")
	if !s.startedAt.IsZero() && s.now.After(s.startedAt) {
		title += dimStyle.Render(" · up " + formatUptime(s.now.Sub(s.startedAt)))
	}

	sttText := "STT: unknown UNKNOWN"
	if s.sttKnown {
		avail := "DOWN"
		if s.stt.Available {
			avail = "OK"
		}
		sttText = fmt.Sprintf("STT: %s %s", s.stt.Mode, avail)
	}
	wy := "wyoming off"
	if opts.WyomingOn {
		wy = "wyoming on"
	}
	sttText += " · " + wy
	if s.sttFallback != "" {
		// Degraded-state badge: the newest detection came back as the
		// pinned placeholder label. Red like the error rows; self-clears
		// on the next successful detection (snapshot.sttFallback).
		sttText += redStyle.Render(" · STT FALLBACK " + s.sttFallback)
	}

	llmText := "LLM: auto OFF"
	if s.autoKnown {
		llmText = "LLM: auto ON"
		switch {
		case s.auto.LastError != "":
			llmText += " · error: " + truncRunes(s.auto.LastError, errorRunes)
		case s.auto.LastReply != "":
			llmText += " · " + strconv.Quote(truncRunes(s.auto.LastReply, replyRunes))
		}
	}
	return []string{" " + title, " " + sttText, " " + llmText}
}

// deviceLines: one row per device — label ("name · location" from the
// devices: metadata, raw id when unknown), source kind, level bar, numeric
// dBFS (n/a when nil), ingress status, buffer depth.
func deviceLines(opts Options, s snapshot) []string {
	var out []string
	for i, d := range s.devices {
		if i >= maxDeviceLines {
			out = append(out, dimStyle.Render(" …"))
			break
		}
		status := greenStyle.Render("ok")
		if !d.IngressOK {
			status = redStyle.Render("DOWN")
		}
		dbfs := "n/a"
		if d.AudioLevelDBFS != nil {
			dbfs = fmt.Sprintf("%.1fdBFS", *d.AudioLevelDBFS)
		}
		label := speakback.Label(opts.Devices, d.DeviceID)
		out = append(out, fmt.Sprintf(" %s (%s) %s %s %s buf %d",
			truncRunes(label, deviceLabelRunes),
			truncRunes(d.SourceKind, kindRunes),
			levelBar(d.AudioLevelDBFS, deviceBarWidth),
			dbfs, status, d.BufferDepthPackets))
	}
	if len(out) == 0 {
		out = append(out, dimStyle.Render(" no devices yet"))
	}
	return out
}

// wakeLines: the configured phrase plus the latest scoreboard scores with
// 0..1 bars (phrases sorted for deterministic rendering).
func wakeLines(opts Options, s snapshot) []string {
	var out []string
	if opts.WakePhrase != "" {
		out = append(out, " phrase: "+opts.WakePhrase)
	}
	phrases := make([]string, 0, len(s.scoreboard))
	for p := range s.scoreboard {
		phrases = append(phrases, p)
	}
	sort.Strings(phrases)
	for i, p := range phrases {
		if i >= maxWakeScores {
			break
		}
		out = append(out, fmt.Sprintf(" %s %s %.2f",
			truncRunes(p, phraseRunes),
			scoreBar(s.scoreboard[p], wakeBarWidth),
			s.scoreboard[p]))
	}
	return out
}

// streamBody renders the STREAM section body for the snapshot's live
// partial, or nil when no stream is in flight (inactive seam, empty text).
// width accounts for the one-space left margin View adds to each body line.
func (m Model) streamBody(contentW int) []string {
	s := m.snap
	if !s.partialOn || s.partial == "" {
		return nil
	}
	return streamLines(s.partial, contentW-1)
}

// streamLines renders the STREAM body: a "streaming ▸ <text>" line
// word-wrapped to width and capped at maxStreamLines lines, with "…" on
// the last visible line marking the cut. Empty text yields nothing.
func streamLines(text string, width int) []string {
	if text == "" {
		return nil
	}
	lines := wrapText("streaming ▸ "+text, width)
	if len(lines) <= maxStreamLines {
		return lines
	}
	lines = lines[:maxStreamLines]
	last := lines[maxStreamLines-1]
	lines[maxStreamLines-1] = ansi.Truncate(last, max(width-1, 0), "") + "…"
	return lines
}

// eventRowText renders one EVENTS row: time, type, device, quoted +
// truncated transcript, error suffix (!…), the compact STT-path badge
// ([wyoming] / [fallback] / [buffered]) when the event carries it, and
// the compact playback latency ("1.2s" = first_audio_ms at one decimal)
// when the event carries it. Rows stay single-line truncated by design —
// the DETAIL section exists so the full text can be read there — but the
// ellipsis makes it obvious text continues.
func eventRowText(e events.Event) string {
	device := e.DeviceID
	if device == "" {
		device = "-"
	}
	parts := []string{e.Timestamp.Format("15:04:05"), e.EventType, device}
	if e.Transcription != nil && *e.Transcription != "" {
		parts = append(parts, strconv.Quote(truncRunes(*e.Transcription, transcriptRunes)))
	}
	if e.Error != nil && *e.Error != "" {
		parts = append(parts, "!"+truncRunes(*e.Error, errorRunes))
	}
	// Compact STT-path badge ([wyoming] / [fallback] / [buffered]) —
	// only when the event carries the metadata field (a non-string or
	// empty value renders no badge; the DETAIL section shows the full row).
	if p, ok := e.Metadata["stt_path"].(string); ok && p != "" {
		parts = append(parts, "["+p+"]")
	}
	// Compact playback latency ("1.2s" = first_audio_ms/1000, one
	// decimal) — the DETAIL section carries the full ms values. Only
	// when the field is present and numeric.
	if ms, ok := metaMs(e.Metadata["first_audio_ms"]); ok {
		parts = append(parts, fmt.Sprintf("%.1fs", float64(ms)/1000))
	}
	line := strings.Join(parts, " ")
	switch e.EventType {
	case "wakeword_detected":
		line = cyanStyle.Render(line)
	case "speech_detected":
		line = greenStyle.Render(line)
	case "detection_error":
		line = redStyle.Render(line)
	case "stt_fallback":
		// STT degraded to the pinned placeholder label — red like the
		// error rows (the [stt_path] badge names the path that
		// substituted it; the DETAIL section shows the full row).
		line = redStyle.Render(line)
	case "llm_send":
		// One LLM delivery row — the calm cyan like the wakeword rows
		// (the kind/mode metadata shows in the DETAIL section).
		line = cyanStyle.Render(line)
	case "tts_spoken":
		// Spoken answer — green like the speech rows (the reason/label
		// metadata shows in the DETAIL section).
		line = greenStyle.Render(line)
	case "tts_skipped":
		// Not spoken (no block / empty after strip / superseded / synth
		// error) — dim: a quiet, non-actionable row.
		line = dimStyle.Render(line)
	}
	return line
}

// eventWindowLines renders the visible slice of the event list: rows
// [start, start+n) of the newest-first snapshot, color-coded by type, with
// the selected row in reverse video. The window start is derived (no stored
// offset, so View stays a pure function of state): the cursor sits at its
// natural position until it reaches the window bottom, then the list slides
// down to keep it visible.
func eventWindowLines(s snapshot, sel, n int) []string {
	if n <= 0 {
		return nil
	}
	if len(s.events) == 0 {
		return []string{dimStyle.Render(" no events yet")}
	}
	sel = min(max(sel, 0), len(s.events)-1)
	start := min(max(sel-(n-1), 0), max(len(s.events)-n, 0))
	var out []string
	for i := start; i < start+n && i < len(s.events); i++ {
		line := eventRowText(s.events[i])
		if i == sel {
			line = selectedStyle.Render(line)
		}
		out = append(out, " "+line)
	}
	return out
}

// sectionPlan is the resolved height budget for the EVENTS / DETAIL / LLM
// sections. Both View and the PageUp/PageDown step consume it, so the
// cursor and the rendering can never disagree about panel heights.
type sectionPlan struct {
	evShown  bool     // EVENTS section rendered
	evRows   int      // event rows under the EVENTS heading
	badge    bool     // "+N new (f to follow)" indicator line shown
	detail   []string // DETAIL body lines (nil = section omitted)
	llmShown bool     // LLM section rendered
}

// planSections resolves how EVENTS, DETAIL and LLM share the budget left
// after header/DEVICES/WAKE. Sacrifice order (pinned by tests): the event
// list shrinks first, then the DETAIL body, then DETAIL is dropped
// entirely, then EVENTS; LLM is dropped last. The DETAIL body is capped at
// maxDetailLines and DETAIL is only rendered with at least one body line.
func (m Model) planSections(contentW, budget int) sectionPlan {
	s := m.snap

	// Budget left after DEVICES/WAKE (take() semantics: a section is skipped
	// entirely when it does not fit).
	b := budget
	dev := deviceLines(m.opts, s)
	wake := wakeLines(m.opts, s)
	if b >= 1+len(dev) {
		b -= 1 + len(dev)
	}
	if b >= 1+len(wake) {
		b -= 1 + len(wake)
	}
	// STREAM (same take-semantics as View: skipped when it does not fit).
	if stream := m.streamBody(contentW); b >= len(stream) {
		b -= len(stream)
	}

	// Reserve the diagnostics toast (heading + 1 body line) BEFORE EVENTS
	// is sized: the toast is the LAST take() in View, so once
	// the event list filled the budget it was dropped at every terminal
	// size — 'd' showed nothing. Reserving here keeps View's take() and
	// pageStep() consistent (both resolve the same plan). Reserve only
	// what the budget can actually spare; less than that and the toast is
	// dropped, as the take() discipline dictates.
	if m.snap.diagMsg != "" && b >= 2 {
		b -= 2
	}

	var selEv *events.Event
	if len(s.events) > 0 {
		selEv = &s.events[min(max(m.sel, 0), len(s.events)-1)]
	}
	detail := detailLines(selEv, contentW-1, s.auto.History)
	if len(detail) > maxDetailLines {
		detail = detail[:maxDetailLines]
	}

	evRows := min(len(s.events), defaultEventLines)
	if evRows == 0 {
		evRows = 1 // "no events yet" placeholder row
	}
	badge := !m.follow && m.newCount > 0
	evNeed := evRows + 1 // heading (+ badge line below)
	if badge {
		evNeed++
	}
	detNeed := 0
	if len(detail) > 0 {
		detNeed = len(detail) + 1
	}
	// LLM panel: heading + the model/reply line; a known seam adds the
	// "history: N" line, the send-mode seam adds the "send: <mode>" line,
	// and the backend seam adds the "llm: <backend>" line (the off state
	// renders its single line, as today).
	llmNeed := 2
	if s.autoKnown {
		llmNeed = 3
	}
	if s.sendMode != "" {
		llmNeed++
	}
	if s.backend != "" {
		llmNeed++
	}
	// The "speak: on/off" line is unconditional (llmLines always appends
	// it) — the budget must carry it or the panel renders one row over.
	llmNeed++

	// Events shrink first, down to heading + 1 row.
	for evNeed+detNeed+llmNeed > b && evNeed > 2 {
		evNeed--
		evRows--
	}
	// Then the detail body shrinks, down to heading + 1 line.
	for detNeed > 2 && evNeed+detNeed+llmNeed > b {
		detNeed--
		detail = detail[:detNeed-1]
	}
	// Detail with no body lines is dropped entirely.
	if evNeed+detNeed+llmNeed > b {
		detail, detNeed = nil, 0
	}
	// EVENTS is dropped only when even heading + 1 row does not fit.
	evShown := true
	if evNeed+detNeed+llmNeed > b {
		evShown, evNeed, evRows = false, 0, 0
	}
	llmShown := evNeed+detNeed+llmNeed <= b

	return sectionPlan{
		evShown:  evShown,
		evRows:   evRows,
		badge:    badge && evShown,
		detail:   detail,
		llmShown: llmShown,
	}
}

// metaMs extracts an integer millisecond value from event metadata — an
// int from the in-memory bus, a float64 after a JSON round-trip — and
// reports whether the value was present and numeric.
func metaMs(v any) (int, bool) {
	switch n := v.(type) {
	case int:
		return n, true
	case float64:
		return int(n), true
	}
	return 0, false
}

// detailLines renders the DETAIL body for the selected event: one labelled
// entry per field the event actually carries (nil/empty fields are omitted,
// mirroring the monitor's only-when-set rendering), each value word-wrapped
// to width and NEVER truncated. A speech_detected event whose transcript
// pairs with an LLM history exchange (pairReply) gains a full "llm reply"
// row after the transcription — history nil/empty renders as today. Returns
// nil for a nil event.
func detailLines(e *events.Event, width int, history []llmrelay.Exchange) []string {
	if e == nil {
		return nil
	}
	var out []string
	add := func(label, value string) {
		out = append(out, wrapText(label+": "+value, width)...)
	}
	add("type", e.EventType)
	add("timestamp", events.FormatISO(e.Timestamp))
	if e.DeviceID != "" {
		add("device", e.DeviceID)
	}
	if e.WakewordPhrase != nil && *e.WakewordPhrase != "" {
		add("wakeword", *e.WakewordPhrase)
	}
	if len(e.WakewordScores) > 0 {
		parts := make([]string, 0, len(e.WakewordScores))
		for _, s := range e.WakewordScores {
			parts = append(parts, strconv.FormatFloat(s, 'f', -1, 64))
		}
		add("scores", strings.Join(parts, ", "))
	}
	if e.SpeakerID != nil && *e.SpeakerID != "" {
		add("speaker", *e.SpeakerID)
	}
	if e.SpeakerConfidence != nil {
		add("confidence", strconv.FormatFloat(*e.SpeakerConfidence, 'f', -1, 64))
	}
	if e.Transcription != nil && *e.Transcription != "" {
		add("transcription", *e.Transcription)
		// The paired LLM answer (Feature E): the full reply text that
		// followed this transcript, word-wrapped like any other field —
		// never truncated. The maxDetailLines budget applies to these
		// rows like to any other detail field.
		if reply, ok := pairReply(e, history); ok && reply != "" {
			add("llm reply", reply)
		}
	}
	if e.Error != nil && *e.Error != "" {
		add("error", *e.Error)
	}
	// The STT path as a full field row (the EVENTS row carries only the
	// compact [wyoming]/[fallback]/[buffered] badge).
	if p, ok := e.Metadata["stt_path"].(string); ok && p != "" {
		add("stt_path", p)
	}
	// llm_send delivery fields (the EVENTS row shows the type only):
	// the delivery kind and the send mode, as full field rows.
	if k, ok := e.Metadata["kind"].(string); ok && k != "" {
		add("kind", k)
	}
	if m, ok := e.Metadata["mode"].(string); ok && m != "" {
		add("mode", m)
	}
	// Speak-back fields (tts_spoken / tts_skipped rows): the skip reason,
	// the device display label, and the synthesized byte count.
	if r, ok := e.Metadata["reason"].(string); ok && r != "" {
		add("reason", r)
	}
	if l, ok := e.Metadata["device_label"].(string); ok && l != "" {
		add("device label", l)
	}
	switch b := e.Metadata["bytes"].(type) {
	case int:
		add("bytes", strconv.Itoa(b))
	case float64:
		add("bytes", strconv.FormatFloat(b, 'f', -1, 64))
	}
	// playback_started latency fields: the ms readout is the only honest
	// latency surface (timestamps have 1s resolution). Only when present —
	// an event without the keys renders no latency lines. (device_label
	// already renders above as "device label".)
	if ms, ok := metaMs(e.Metadata["first_audio_ms"]); ok {
		add("first_audio_ms", strconv.Itoa(ms))
	}
	if ms, ok := metaMs(e.Metadata["queue_ms"]); ok {
		add("queue_ms", strconv.Itoa(ms))
	}
	if id, ok := e.Metadata["item_id"].(string); ok && id != "" {
		add("item_id", id)
	}
	return out
}

// pairReply pairs the selected event with the LLM reply that followed it —
// a PURE function of (event, history); it never touches the bus or the
// store. A match is EXACT string equality between the event's
// transcription and an Exchange transcript, compared against the
// transcript AS SENT (the auto-send worker trims before queueing, so the
// event side is trimmed too). When several exchanges share the
// transcript, the EARLIEST one with At >= event.Timestamp wins (history is
// handed out oldest → newest, so the first such match in iteration order
// is the earliest). The fallback label never pairs (it is filtered before
// auto-send, hence never in history); a nil/empty history, nil event,
// non-speech_detected event, or missing/blank transcription yields ok=false.
func pairReply(e *events.Event, history []llmrelay.Exchange) (string, bool) {
	if e == nil || e.EventType != "speech_detected" || e.Transcription == nil {
		return "", false
	}
	transcript := strings.TrimSpace(*e.Transcription)
	if transcript == "" || transcript == stt.FallbackTranscript {
		return "", false
	}
	for _, ex := range history {
		if ex.Transcript == transcript && !ex.At.Before(e.Timestamp) {
			return ex.Reply, true
		}
	}
	return "", false
}

// llmLines renders the LLM panel body: the model + reply/error/idle line
// as today, plus the conversation-history size ("history: N") on a second
// line when the seam is known, plus the active Hermes send-mode ("send:
// <mode>") when the SendMode seam is set (streaming on), plus the active
// LLM backend ("llm: <backend>") when the LLMBackend seam is set. The off
// state (seams nil/empty) renders its single line, as today.
func llmLines(opts Options, s snapshot) []string {
	out := []string{llmLine(opts, s)}
	if s.autoKnown {
		out = append(out, " history: "+strconv.Itoa(len(s.auto.History)))
	}
	if s.sendMode != "" {
		out = append(out, " send: "+s.sendMode)
	}
	if s.backend != "" {
		out = append(out, " llm: "+s.backend)
	}
	// Speak-back on/off next to send/llm (the tts.enabled state).
	state := "off"
	if s.speakOn {
		state = "on"
	}
	out = append(out, " speak: "+state)
	return out
}

// llmLine renders the LLM panel body: the model + truncated reply, the
// error, or "idle" (auto-send on, nothing yet) / "off" (seam absent).
func llmLine(opts Options, s snapshot) string {
	if !s.autoKnown {
		return " off"
	}
	model := s.auto.LastModel
	if model == "" {
		model = opts.LLMModel
	}
	prefix := ""
	if model != "" {
		prefix = model + ": "
	}
	switch {
	case s.auto.LastError != "":
		return " " + redStyle.Render(prefix+"error: "+truncRunes(s.auto.LastError, errorRunes))
	case s.auto.LastReply != "":
		return " " + greenStyle.Render(prefix+strconv.Quote(truncRunes(s.auto.LastReply, replyRunes)))
	default:
		return " " + dimStyle.Render(prefix+"idle")
	}
}

// formatUptime renders a duration compactly: 45s, 13m, 2h13m, 3d4h.
func formatUptime(d time.Duration) string {
	if d < time.Minute {
		return fmt.Sprintf("%ds", int(d.Seconds()))
	}
	if d < time.Hour {
		return fmt.Sprintf("%dm", int(d.Minutes()))
	}
	h := int(d.Hours())
	if h < 24 {
		return fmt.Sprintf("%dh%dm", h, int(d.Minutes())-h*60)
	}
	return fmt.Sprintf("%dd%dh", h/24, h%24)
}

// truncRunes truncates s to n runes, marking the cut with an ellipsis.
func truncRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n]) + "…"
}
