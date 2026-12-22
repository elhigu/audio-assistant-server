// Package server assembles the complete audio server: config → store/bus →
// STT/wakeword/VAD/voice-id → ingestion → UDP → orchestrator → API router →
// terminal monitor. It mirrors the Python oracle's src/audio_server/__main__.py
// (build_server / start_server / main): Build wires everything without
// binding a socket or loading a model (lazy parity), Start probes STT once
// and brings the inputs up in the oracle's order, and Shutdown stops the
// components in the oracle's finally order.
package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"sync"
	"time"

	"audioserver/internal/api"
	"audioserver/internal/audio"
	"audioserver/internal/config"
	"audioserver/internal/diagnostics"
	"audioserver/internal/endpoint"
	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/ingest"
	"audioserver/internal/llmrelay"
	"audioserver/internal/monitor"
	"audioserver/internal/orchestrator"
	"audioserver/internal/playback"
	"audioserver/internal/speakback"
	"audioserver/internal/stt"
	"audioserver/internal/stt/wyoming"
	"audioserver/internal/telemetry"
	"audioserver/internal/tts"
	"audioserver/internal/tui"
	"audioserver/internal/vad"
	"audioserver/internal/voiceid"
	"audioserver/internal/wakeword"
	tea "github.com/charmbracelet/bubbletea"
	"golang.org/x/term"
)

// Model paths, relative to the repo root (the process working directory).
// They are package vars so tests can point them at temp files; nothing is
// opened at Build — every loader downstream is lazy.
var (
	wakewordModelPath = "models/wakeword/hey_jarvis_v0.1.onnx"
	vadModelPath      = "models/vad/silero_vad.onnx"
	speakerModelPath  = "models/speaker/resemblyzer.onnx"
)

// Oracle-pinned constants (src/audio_server/__main__.py): SAMPLE_RATE 16000,
// CHANNELS 1, ingestion device "udp_primary", buffer depth 50.
const (
	sampleRate     = 16000
	channels       = 1
	udpDeviceID    = "udp_primary"
	maxBufferDepth = 50

	// sttRequestTimeout is the caller-side default bounding a transcription
	// POST; the probe timeout comes from stt.probe_timeout_seconds.
	sttRequestTimeout = 30 * time.Second

	monitorInterval     = time.Second
	httpShutdownTimeout = 5 * time.Second

	// tuiJoinTimeout bounds the dashboard goroutine join at Shutdown —
	// the same serial-shutdown-drain contract as the monitor join.
	tuiJoinTimeout = 2 * time.Second

	// httpReadHeaderTimeout bounds how long a client may take to send
	// request headers (final-review M3, slowloris mitigation).
	httpReadHeaderTimeout = 10 * time.Second

	// hermesMinTimeoutSeconds is the API-doc §6 floor for Hermes client
	// timeouts: the configured llm.hermes.timeout_seconds is clamped UP to
	// it in Build (a run-creating POST is never blind-retried after a
	// timeout, so a short client timeout would silently drop utterances).
	hermesMinTimeoutSeconds = 300
)

// Names for the LLM backend the TUI panel shows ("which LLM actually
// receives prompts"). Computed exactly ONCE in Build's streaming-selection
// block (the single decision point next to the Warn/fallback wiring) and
// exposed via LLMBackend / tui.Options.LLMBackend.
const (
	llmBackendHermes           = "hermes"
	llmBackendLMStudio         = "lmstudio"
	llmBackendLMStudioFallback = "lmstudio (fallback)"
)

// buildHermesClient constructs the Hermes delivery client for the resolved
// config. A package-var seam: the streaming tests capture the resolved
// hermes.Config (the >= 300 s timeout clamp pin) and swap it out. The API
// key travels ONLY from hermes.ResolveAPIKey into this Config — it is never
// logged, echoed in errors, or written anywhere else.
var buildHermesClient = func(cfg hermes.Config) *hermes.Client { return hermes.New(cfg) }

// Server is the assembled application. Build fills every exported field
// except Mic (created by Start when the microphone is enabled); the
// unexported fields are test seams (fake microphone factory, probe stub,
// shutdown recorder) and the run context cancelled at Shutdown.
type Server struct {
	Cfg        *config.Config
	Store      *events.Store
	Bus        *events.Bus
	Ingestion  *ingest.Service
	UDP        *ingest.UDPServer
	Mic        audio.Input
	MicEnabled bool
	Orch       *orchestrator.Orchestrator
	Mon        *monitor.Monitor
	HTTP       *http.Server

	// --- internal seams -------------------------------------------------
	sttSvc   *stt.Service
	vid      *voiceid.Service     // nil unless the speaker model exists
	autoSend *llmrelay.AutoSender // nil unless llm.enabled && llm.auto_send

	// streamer is the Hermes streaming sender: non-nil exactly when the
	// streaming selection won (llm.enabled && llm.auto_send &&
	// llm.stream_pieces AND a resolvable API key AND a configured
	// hermes.base_url). The TUI reaches Mode()/SetMode() through it. Test
	// seam; written once in Build, read by the wyoming sink and the TUI
	// after Build has returned.
	streamer *llmrelay.PieceStreamer
	// recorder is the telemetry recorder handed to the streamer: non-nil
	// exactly when the streamer is. Telemetry() exposes it to the API's
	// /api/telemetry route (nil when streaming is off = the route is
	// absent).
	recorder *telemetry.Recorder
	// playQueue is the speak-back playback queue: non-nil exactly when
	// tts.enabled (Build constructs the local speaker once). Its Active()
	// is the half-duplex gate. playSpeaker owns the device lifetime.
	playQueue   *playback.Queue
	playSpeaker playback.Speaker
	ttsClient   *tts.Client
	svc         *speakback.Service
	// llmBackend is the static name of the LLM that actually receives
	// prompts (see LLMBackend). Written exactly once in Build's
	// streaming-selection block — it cannot drift from the wiring.
	llmBackend string

	// The session-diagnostics trio, all built in Build: logRing (the
	// debug-log ring; InstallLogRing puts it in front of the process
	// logger), diagCapture (the utterance-audio ring behind the
	// orchestrator's Capture seam) and diagWriter (the serialized bundle
	// writer behind the TUI 'd' key and POST /api/diagnostics/write).
	logRing     *diagnostics.LogRing
	diagCapture *diagnostics.Capture
	diagWriter  *diagnostics.Writer

	// wyomingStreams is the streaming-STT factory passed to the
	// orchestrator: non-nil exactly when stt.wyoming_url is set AND the
	// resolved STT mode transcribes through the service. Test seam.
	wyomingStreams orchestrator.StreamFactory
	// sttStream is the TUI-only live-partial holder: non-nil exactly when
	// wyomingStreams is (streaming STT wired). The wyoming factory's sink
	// writes each partial here; the TUI reads it via tuiPartialSeam; the
	// clearing wrapper resets it on every terminal path. Test seam.
	sttStream      *sttStreamStatus
	newMic         func(deviceIndex *int, sampleRate int) (audio.Input, error)
	micSleep       func(time.Duration)
	probeSTT       func() (stt.ServiceStatus, error)
	onShutdownStep func(step string)
	// closeModels releases the native ONNX sessions (wakeword Scorer,
	// speaker embedder) at Shutdown — see Shutdown for the ordering rule.
	// A test seam; always non-nil after Build.
	closeModels  func()
	runCtx       context.Context
	cancelRun    context.CancelFunc
	shutdownOnce sync.Once

	// newTUI constructs the terminal dashboard (test seam; Build wires
	// the default). Used only when monitorEnabled AND dashboardTTY().
	newTUI func(*Server) (dashboard, error)

	// dashboard runtime state (tuiMu-guarded): the running program, the
	// channel closed when its goroutine finishes, and whether the line
	// monitor started (the dashboard REPLACES it, never joins it).
	tuiMu      sync.Mutex
	tuiProg    dashboard
	tuiDone    chan struct{}
	monStarted bool
}

// dashboard is the terminal-dashboard seam: Run blocks until the program
// exits, Kill forces the exit. Tests swap in a fake via srv.newTUI.
type dashboard interface {
	Run() error
	Kill()
}

// tuiAdapter narrows *tui.Program to the dashboard seam. The intentional
// Kill during Shutdown maps ErrProgramKilled to nil — a killed dashboard is
// the shutdown path, not an error.
type tuiAdapter struct{ prog *tui.Program }

func (a tuiAdapter) Run() error {
	_, err := a.prog.Run()
	if errors.Is(err, tea.ErrProgramKilled) {
		return nil
	}
	return err
}

func (a tuiAdapter) Kill() { a.prog.Kill() }

// defaultDashboardTTY reports whether the process should run the TUI
// dashboard: stdout is a real terminal and TERM is not "dumb" (the ONLY
// excluded TERM value). Package var so tests can force either mode.
var defaultDashboardTTY = func() bool {
	if os.Getenv("TERM") == "dumb" {
		return false
	}
	return term.IsTerminal(int(os.Stdout.Fd()))
}

var dashboardTTY = defaultDashboardTTY

// dashboardRunning reports whether the TUI dashboard is ACTUALLY on screen —
// the only correct "terminal is owned" signal for the silencing
// seams. dashboardTTY alone says stdout COULD host a dashboard (tests swap
// it): a TTY session that never starts one — or whose construction failed
// and fell back to the line monitor — has no alt screen to protect, and
// its logs must keep flowing to the terminal. A dashboard that exited on
// its own (crash, q) is NOT running: the terminal is free again, and the
// exit's own error log plus every shutdown log must reach it.
func (s *Server) dashboardRunning() bool {
	s.tuiMu.Lock()
	defer s.tuiMu.Unlock()
	if s.tuiProg == nil {
		return false
	}
	select {
	case <-s.tuiDone:
		return false // the program's goroutine finished: it no longer owns the terminal
	default:
		return true
	}
}

// defaultTUI wires the real Bubble Tea dashboard from the server's state.
// It renders to the REAL os.Stdout — never the monitor's lockedWriter:
// the alternate-screen program owns the terminal while it runs.
func defaultTUI(s *Server) (dashboard, error) {
	var sttStatus func() stt.ServiceStatus
	if s.sttSvc != nil {
		sttStatus = s.sttSvc.Status
	}
	var autoStatus func() llmrelay.AutoSendStatus
	var clearAuto func()
	if s.autoSend != nil {
		autoStatus = s.autoSend.Status
		clearAuto = s.autoSend.ClearHistory
	}
	sendMode, cycleMode := tuiSendModeSeams(s)
	return tuiAdapter{prog: tui.New(tui.Options{
		Store:         s.Store,
		Bus:           s.Bus,
		STTStatus:     sttStatus,
		WyomingOn:     s.wyomingStreams != nil,
		AutoSend:      autoStatus,
		ClearAutoSend: clearAuto,
		SendMode:      sendMode,
		CycleSendMode: cycleMode,
		Partial:       tuiPartialSeam(s),
		WakePhrase:    s.Cfg.WakePhrase,
		LLMModel:      s.Cfg.LLM.Model,
		LLMBackend:    s.LLMBackend(),
		SpeakOn:       s.Cfg.TTS.Enabled,
		Devices:       s.Cfg.Devices,
		WriteDiagnostics: func() (string, error) {
			res, err := s.diagWriter.Write()
			if err != nil {
				return "", err
			}
			return res.Dir, nil
		},
	})}, nil
}

// tuiPartialSeam exposes the live-partial holder to the dashboard as its
// Partial seam: nil when streaming STT is off (no holder wired). The seam
// is called on the TUI event-loop goroutine only; the holder is
// mutex-guarded because the wyoming read loop writes it.
func tuiPartialSeam(s *Server) func() (string, bool) {
	if s.sttStream == nil {
		return nil
	}
	return s.sttStream.Latest
}

// tuiSendModeSeams exposes the Hermes send-mode to the dashboard: both nil
// when streaming is off (no streamer — the LLM panel renders no mode line
// and the 'm' key is a no-op), otherwise a getter for the active mode and
// a cycler that advances it through the pinned batch → steer → cumulative
// → batch order (tui.NextMode). Both run on the TUI event-loop goroutine
// only; the streamer's Mode()/SetMode() are atomic, so a mode cycle from
// the dashboard never races the streamer worker's per-send mode read.
func tuiSendModeSeams(s *Server) (func() string, func()) {
	if s.streamer == nil {
		return nil, nil
	}
	return func() string { return string(s.streamer.Mode()) },
		func() { s.streamer.SetMode(tui.NextMode(s.streamer.Mode())) }
}

// Build assembles every component from cfg. It binds NO socket and loads NO
// model (the oracle's build_server parity): the STT probe is deferred to
// Start, the wakeword/VAD/embedder models load lazily on first use, and the
// HTTP server only gets an Addr + Handler. VoiceID is wired only when the
// speaker model file exists; otherwise /api/enroll reports 503.
func Build(cfg *config.Config) (*Server, error) {
	s := &Server{Cfg: cfg, MicEnabled: cfg.Microphone.Enabled}
	s.runCtx, s.cancelRun = context.WithCancel(context.Background())

	s.Store = events.NewStore(cfg.State.RecentEventsMax, cfg.State.RecentErrorsMax, time.Now())
	s.Bus = events.NewBus()

	// STT: the caller-side probe timeout comes from config; the request
	// timeout is the pinned 30s default. "local" is resolved to fallback
	// inside stt.New.
	probeTimeout := time.Duration(cfg.STT.ProbeTimeoutSeconds * float64(time.Second))
	sttSvc, err := stt.New(cfg.STT.Mode, cfg.STT.ServiceBaseURL, probeTimeout, sttRequestTimeout)
	if err != nil {
		return nil, fmt.Errorf("server: stt: %w", err)
	}
	s.sttSvc = sttSvc
	s.probeSTT = func() (stt.ServiceStatus, error) { return sttSvc.CheckAvailable() }

	// Wakeword: the real ONNX scorer (lazy per-device model load).
	ww, err := wakeword.New(wakewordModelPath, cfg.WakePhrase,
		cfg.Wakeword.Threshold, cfg.Wakeword.CooldownSeconds, nil)
	if err != nil {
		return nil, fmt.Errorf("server: wakeword: %w", err)
	}

	// VAD factory: silero, resolving the empty config path to the repo
	// default. A real factory never returns (nil, nil) — the nil guard is
	// belt-and-braces for the interface contract.
	vadPath := cfg.Endpointing.VadModelPath
	vadFactory := func() (vad.VAD, error) {
		p := vadPath
		if p == "" {
			p = vadModelPath
		}
		v, err := vad.NewSilero(p)
		if err != nil {
			return nil, err
		}
		if v == nil {
			return nil, fmt.Errorf("vad: nil VAD without error (model %q)", p)
		}
		return v, nil
	}

	// Ingestion: the oracle's udp_primary service; the UDP adapter uses
	// per-peer device ids ("udp:<ip>:<port>").
	s.Ingestion = ingest.New(udpDeviceID, sampleRate, channels, maxBufferDepth)

	// VoiceID only when the speaker model is present (the embedder is
	// lazy, so the stat is the only file access). Typed-nil trap: the
	// orchestrator's Identifier seam needs an UNTYPED nil when absent.
	// The embedder itself is kept for Shutdown's session cleanup (M1).
	var id orchestrator.Identifier
	var embedder *voiceid.ONNXEmbedder
	if _, err := os.Stat(speakerModelPath); err == nil {
		embedder = voiceid.NewONNXEmbedder(speakerModelPath)
		s.vid = voiceid.New(embedder.EmbedFunc(), cfg.SpeakerID.AcceptThreshold)
		id = s.vid
	}

	// Native ONNX session cleanup at Shutdown (final-review M1): the
	// wakeword Scorer and the speaker embedder are both lazy-loaders whose
	// Close is nil-safe when nothing was ever loaded. The orchestrator owns
	// the per-device VAD sessions and closes them in its own Shutdown.
	s.closeModels = func() {
		if err := ww.Close(); err != nil {
			slog.Debug("wakeword scorer close failed", "error", err)
		}
		if embedder != nil {
			if err := embedder.Close(); err != nil {
				slog.Debug("speaker embedder close failed", "error", err)
			}
		}
	}

	// LLM delivery selection — Hermes streaming vs the plain AutoSender
	// fallback. This runs BEFORE the wyoming factory wiring below because
	// the factory's sink composes with the streamer when streaming wins.
	// Streaming needs enabled && auto_send && stream_pieces AND a
	// resolvable API key AND a configured hermes.base_url; anything else
	// keeps the existing AutoSender behavior EXACTLY (single Warn on the
	// fallback, never a retry storm — the key resolution happens once here
	// at Build, and the fallback path makes no Hermes calls at all). The
	// key travels only from ResolveAPIKey into the client Config; the Warn
	// carries a fixed reason string and never file content or key material.
	// The send mode itself is resolved inside the streamer ("" → steer,
	// unknown → steer); config.Load already rejects values outside
	// config.ValidSendModes().
	streaming := cfg.LLM.Enabled && cfg.LLM.AutoSend && cfg.LLM.StreamPieces
	streamingRequested := streaming // true even after the switch below degrades
	if streaming {
		// Doc §6 clamp: client timeouts are >= 300 s.
		timeout := time.Duration(max(cfg.LLM.Hermes.TimeoutSeconds, hermesMinTimeoutSeconds)) * time.Second
		key, keyErr := hermes.ResolveAPIKey(cfg.LLM.Hermes.EnvFile)
		switch {
		case keyErr != nil:
			slog.Warn("Hermes streaming disabled; falling back to AutoSender path", "reason", "api key not found")
			streaming = false
		case cfg.LLM.Hermes.BaseURL == "":
			slog.Warn("Hermes streaming disabled; falling back to AutoSender path", "reason", "hermes.base_url not configured")
			streaming = false
		default:
			s.recorder = telemetry.NewRecorder()
			s.streamer = llmrelay.NewPieceStreamerUpstream(cfg.LLM, s.Bus,
				buildHermesClient(hermes.Config{
					BaseURL:   cfg.LLM.Hermes.BaseURL,
					Model:     cfg.LLM.Hermes.Model,
					SessionID: cfg.LLM.Hermes.SessionID,
					APIKey:    key,
					Timeout:   timeout,
				}),
				s.recorder)
			// Agent replies must reach the events Store (the TUI event
			// list renders it), not just the bus — record-then-publish.
			s.streamer.SetEventRecorder(s.Store)
		}
	}

	// THE single decision point for "which LLM actually receives prompts" —
	// computed here, right beside the selection/Warn wiring above, so the
	// exposed value can never drift from it. Hermes when streaming won;
	// the plain AutoSender (LM Studio) otherwise, annotated "(fallback)"
	// when streaming was requested but degraded (the Warn above); empty
	// when no auto-send is wired at all (nothing receives prompts).
	switch {
	case streaming:
		s.llmBackend = llmBackendHermes
	case cfg.LLM.Enabled && cfg.LLM.AutoSend && streamingRequested:
		s.llmBackend = llmBackendLMStudioFallback
	case cfg.LLM.Enabled && cfg.LLM.AutoSend:
		s.llmBackend = llmBackendLMStudio
	}

	// Wyoming streaming STT: wire a StreamFactory only when the config
	// points at a wyoming server AND the effective STT mode actually
	// transcribes through the service (strict / fallback). The mode goes
	// through stt.ResolveMode — the SINGLE source of the "local" alias
	// mapping stt.New itself uses — so this gate can never diverge from
	// the effective transcription mode. Mock mode never gets a factory
	// — it must never dial. Building never connects: the factory dials on
	// the first Trigger. The session bounds its own Finish wait with the
	// configured timeout; unset (<= 0) resolves to the pinned default
	// request timeout.
	if cfg.STT.WyomingURL != "" {
		switch stt.ResolveMode(cfg.STT.Mode) {
		case stt.ModeStrict, stt.ModeFallback:
			timeout := sttRequestTimeout
			if cfg.STT.WyomingTimeoutSeconds > 0 {
				timeout = time.Duration(cfg.STT.WyomingTimeoutSeconds * float64(time.Second))
			}
			// TUI-only partial side channel: the factory's sink writes every
			// transcript-chunk partial into the holder, and the clearing
			// wrapper resets the holder on every terminal path (Finish
			// success / error, Cancel). Partials NEVER touch the events bus.
			// When the Hermes streamer won the selection above, the sink is
			// the combined function (display first, streamer second);
			// otherwise it collapses to exactly s.sttStream.Set.
			s.sttStream = &sttStreamStatus{}
			s.wyomingStreams = clearingFactory{
				inner: wyomingAdapterFactory{
					inner: wyoming.NewStreamFactoryWithSink(cfg.STT.WyomingURL, cfg.STT.WyomingLanguage, timeout, composePartialSink(s.sttStream, s.streamer)),
				},
				holder: s.sttStream,
			}
		}
	}

	// Speak-back half-duplex: when tts.enabled, the local output speaker +
	// serial queue are constructed here and the speak-back service subscribes
	// to agent_reply; the queue's Active() gates frame processing (mic AND
	// udp — every frame flows through OnFrame) while audio plays. tts
	// disabled => no playback objects, nil gate, zero behavior change.
	var gate orchestrator.Gate
	if cfg.TTS.Enabled {
		sp, err := playback.NewLocalSpeaker()
		if err != nil {
			return nil, fmt.Errorf("server: playback: %w", err)
		}
		s.playSpeaker = sp
		s.ttsClient = tts.New(tts.Config{
			API:            cfg.TTS.API,
			BaseURL:        cfg.TTS.BaseURL,
			Model:          cfg.TTS.Model,
			Voice:          cfg.TTS.Voice,
			Language:       cfg.TTS.Language,
			Steps:          cfg.TTS.Steps,
			TimeoutSeconds: cfg.TTS.TimeoutSeconds,
		})
		s.svc = speakback.New(speakback.Config{
			Enabled:    true,
			WakePhrase: cfg.WakePhrase,
			Synthesize: s.ttsClient.Synthesize,
			Steps:      cfg.TTS.Steps,
			StepsRest:  cfg.TTS.StepsRest,
			// Bound ONE synthesis call: the gate is held from the
			// first enqueued audio, so a hung later chunk must fail
			// the chunk early instead of muting every device for the
			// tts client's clamped-up-to-120 s timeout.
			SynthTimeout:  time.Duration(cfg.TTS.SynthTimeoutSeconds) * time.Second,
			Devices:       cfg.Devices,
			Recorder:      s.recorder,
			Bus:           s.Bus,
			EventRecorder: s.Store,
		})
		// The queue's terminal callbacks complete each item's event; the
		// service's methods are nil-safe until Start, and the worker cannot
		// fire them before the first Enqueue (after SetQueue + Start below).
		s.playQueue = playback.NewQueue(sp,
			playback.WithOnStarted(s.svc.OnStarted),
			playback.WithOnSuperseded(s.svc.OnSuperseded),
			playback.WithOnFailed(s.svc.OnFailed),
			playback.WithOnPlayed(s.svc.OnPlayed),
		)
		s.svc.SetQueue(s.playQueue)
		if cfg.Telegram.Enabled {
			s.svc.SetTelegram(speakback.NewTelegramSender(cfg.Telegram), true)
		}
		s.svc.Start()
		gate = playbackGate{q: s.playQueue, svc: s.svc}
	}

	// Diagnostics: the log ring, the utterance-audio ring and the bundle
	// writer. The ring INSTALL is main.run's job (a process-global
	// slog.SetDefault); Build only wires the seams.
	s.logRing = diagnostics.NewLogRing(diagnostics.DefaultLogRingLines)
	s.diagCapture = diagnostics.NewCapture(diagnostics.DefaultCaptureItems, diagnostics.DefaultCaptureBytes)
	s.diagWriter = diagnostics.NewWriter(diagnostics.Options{
		Dir:       cfg.Diagnostics.Dir,
		Cfg:       cfg,
		Store:     s.Store,
		Telemetry: s.recorder,
		Capture:   s.diagCapture,
		LogRing:   s.logRing,
	})
	// Announce the RESOLVED ABSOLUTE bundle root once at startup: the
	// default is CWD-relative, and the owner must always know where the
	// 'd' key / POST /api/diagnostics/write land their bundles.
	slog.Info("diagnostics bundle root", "dir", s.diagWriter.Root())

	s.Orch = orchestrator.New(orchestrator.Config{
		Phrase:            cfg.WakePhrase,
		WakewordThreshold: cfg.Wakeword.Threshold,
		Cooldown:          time.Duration(cfg.Wakeword.CooldownSeconds * float64(time.Second)),
		MaxDevices:        cfg.Orchestrator.MaxDevices,
		DeviceIdleEvict:   time.Duration(cfg.Orchestrator.DeviceIdleEvictSeconds * float64(time.Second)),
		Endpoint: endpoint.Config{
			PreRollSeconds:          cfg.Endpointing.PreRollSeconds,
			MinSpeechMS:             cfg.Endpointing.MinSpeechMS,
			SilenceThresholdSeconds: cfg.Endpointing.SilenceThresholdSeconds,
			MaxUtteranceSeconds:     cfg.Endpointing.MaxUtteranceSeconds,
			MaxWaitForSpeechSeconds: cfg.Endpointing.MaxWaitForSpeechSeconds,
			MaxAutoContinuations:    cfg.Endpointing.MaxAutoContinuations,
			VadThreshold:            float32(cfg.Endpointing.VadThreshold),
			SampleRate:              sampleRate,
			SpeculativeCloseSeconds: cfg.Endpointing.SpeculativeCloseSeconds,
		},
		// The voice-ID service's own accept threshold governs
		// identification; the orchestrator passes no per-call override.
		SpeakerThreshold: 0,
		PlaybackGate:     gate,
		// Every closed utterance taps the diagnostics audio ring.
		Capture: s.diagCapture.Add,
	}, s.Store, s.Bus, ww, vadFactory, sttSvc, id,
		func(deviceID string) int { return s.Ingestion.GetBufferDepth(deviceID) },
		s.wyomingStreams)
	s.Ingestion.OnFrame(s.Orch.OnFrame)

	// Empty fixed id → the UDP server mints one device id per source
	// ip:port, so a sender rotating through ephemeral ports keeps creating
	// new devices. The orchestrator bounds that table (default cap 16):
	// a new id is admitted only by evicting an IDLE device (releasing its
	// pipeline goroutine and wake-word scorer) and rejected otherwise —
	// actively streaming devices are never evicted.
	s.UDP = ingest.NewUDPServer(cfg.UDP.Host, cfg.UDP.Port, s.Ingestion, "")

	// Monitor: one per bus (Subscribe dedupes by code pointer), writing
	// through a mutex-wrapped stdout — the monitor does not serialize
	// concurrent renders.
	sttAvailable := func() bool { return sttSvc.Status().Available }
	s.Mon = monitor.New(s.Store, s.Bus, cfg.STT.Mode, sttAvailable,
		&lockedWriter{w: os.Stdout}, monitorInterval)
	// Raw "EVENT ..." lines printed over the alt-screen dashboard
	// corrupt it — drop them while the dashboard
	// actually owns the terminal (the monitor's own render replaces them;
	// a line-monitor fallback or a non-dashboard run keeps them).
	s.Mon.SetDashboardActive(s.dashboardRunning)

	// Telemetry seam for GET /api/telemetry: mounted ONLY when the
	// recorder exists (streaming won above) — nil keeps the route absent,
	// the same discipline as the LLM-nil state. The closure reads the
	// recorder's own mutex at request time; no streamer state is touched.
	var telemetrySeam func() telemetry.Snapshot
	if s.recorder != nil {
		rec := s.recorder
		telemetrySeam = func() telemetry.Snapshot { return rec.Snapshot() }
	}

	// API router: one per bus. VoiceID nil is the typed "not wired" state
	// (enroll 503). Health reads the CACHED stt availability (no live probe
	// per request — oracle parity) and DERIVES components.stt from it via
	// the shared stt.ComponentStatus mapping, so a post-boot outage shows
	// up instead of contradicting stt_service_available. The LLM relay is
	// always mounted; a disabled config answers 503 "llm relay disabled".
	s.HTTP = &http.Server{
		Addr:              fmt.Sprintf("%s:%d", cfg.API.Host, cfg.API.Port),
		ReadHeaderTimeout: httpReadHeaderTimeout,
		Handler: api.NewRouter(api.Deps{
			Store:        s.Store,
			Bus:          s.Bus,
			VoiceID:      s.vid,
			STTMode:      cfg.STT.Mode,
			STTAvailable: sttAvailable,
			LLM:          llmrelay.Handler(cfg.LLM, nil),
			Telemetry:    telemetrySeam,
			Diagnostics:  func() (diagnostics.Result, error) { return s.diagWriter.Write() },
		}),
	}

	// LLM auto-send: ONLY when the relay is enabled AND auto_send is set —
	// the worker subscribes to the bus and forwards each transcript to the
	// LLM, one in-flight request at a time (LM Studio has 3 slots). When
	// the Hermes streamer owns the LLM sends (streaming selected above),
	// the worker is the SUPPRESSED variant — it stays wired for the TUI's
	// status seam but never queues a transcript (the streamer would
	// double-send every utterance). When streaming is off, the plain
	// AutoSender is exactly today's behavior.
	if cfg.LLM.Enabled && cfg.LLM.AutoSend {
		if streaming {
			s.autoSend = llmrelay.NewAutoSenderSuppressed(cfg.LLM, s.Bus)
		} else {
			s.autoSend = llmrelay.NewAutoSender(cfg.LLM, s.Bus)
		}
		s.autoSend.Start()
	}
	if streaming {
		// The streamer subscribes to the bus (wakeword/speech) and spawns
		// its single delivery worker.
		s.streamer.Start()
	}

	s.newMic = newPortAudioMic
	s.newTUI = defaultTUI
	return s, nil
}

// wyomingAdapterFactory adapts *wyoming.StreamFactory to the orchestrator's
// StreamFactory seam. The concrete NewStream returns *wyoming.Session —
// which satisfies orchestrator.StreamSession structurally — but Go method
// sets must match exactly (return types included), so the interface
// conversion happens here.
type wyomingAdapterFactory struct {
	inner *wyoming.StreamFactory
}

func (a wyomingAdapterFactory) NewStream() (orchestrator.StreamSession, error) {
	sess, err := a.inner.NewStream()
	if err != nil {
		return nil, err
	}
	return sess, nil
}

// composePartialSink builds the wyoming factory's PartialSink. With the
// Hermes streamer wired, each cumulative partial goes to BOTH the TUI holder
// (display FIRST) and the streamer's locked-words machine (streamer SECOND)
// — the two share nothing but the call order, and partials still NEVER
// touch the events bus. Without a streamer the sink collapses to exactly
// holder.Set: the pre-streaming behavior, byte for byte. It runs on the
// wyoming reader goroutine: the holder is mutex-guarded and OnPartial is
// non-blocking by contract (the piece signal is a bounded queue send), so
// the sink can never stall the reader or block a bus publisher.
func composePartialSink(holder *sttStreamStatus, streamer *llmrelay.PieceStreamer) wyoming.PartialSink {
	if streamer == nil {
		return func(_ string, text string) { holder.Set(text) }
	}
	return func(seg, text string) {
		holder.Set(text)                     // display first
		streamer.OnPartialSegment(seg, text) // streamer second
	}
}

// Telemetry returns the exchange recorder for the API's /api/telemetry
// route: nil exactly when Hermes streaming is off (the route then stays
// absent — the same nil discipline as the API's LLM dep, and a nil
// *telemetry.Recorder is itself valid disabled telemetry).
func (s *Server) Telemetry() *telemetry.Recorder { return s.recorder }

// LLMBackend returns the short static name of the LLM that actually
// receives prompts ("hermes" when streaming won; "lmstudio" on the plain
// AutoSender path; "lmstudio (fallback)" when streaming was requested but
// degraded; "" when no auto-send is wired — nothing receives prompts).
// Written exactly once in Build's streaming-selection block (the single
// decision point beside the Warn/fallback wiring) — same accessor
// discipline as Telemetry().
func (s *Server) LLMBackend() string { return s.llmBackend }

// InstallLogRing routes the process-default logger through the diagnostics
// log ring (ring sees debug+, terminal stays info+). Called once from the
// entry point after Build — a process-global slog.SetDefault, so tests
// that call Build repeatedly never nest tee handlers.
func (s *Server) InstallLogRing() {
	// The ring still records every line (the diagnostics bundle is
	// unaffected), but INFO+ stops being teed to the terminal while the
	// dashboard actually owns it.
	s.logRing.SetTerminalQuiet(s.dashboardRunning)
	diagnostics.InstallLogRing(s.logRing)
}

// sttStreamStatus is the TUI-only side channel for live streaming-STT
// partials: the wyoming factory's sink writes each transcript-chunk text
// here, and the dashboard's STREAM section reads it on every refresh. It
// NEVER touches the events bus — partials are ephemeral UI state and the
// event contract (monitor, API, e2e oracle) is byte-identity pinned.
//
// Single-holder limitation (by design): with multiple concurrent devices
// one utterance's terminal clear may wipe another's active partial; the
// next partial simply re-sets it.
type sttStreamStatus struct {
	mu   sync.Mutex
	text string
}

// Set stores the latest partial. Empty text IS the terminal clear: Latest
// then reports ("", false).
func (h *sttStreamStatus) Set(text string) {
	h.mu.Lock()
	h.text = text
	h.mu.Unlock()
}

// Clear resets the holder to the inactive state.
func (h *sttStreamStatus) Clear() { h.Set("") }

// Latest returns the current partial and whether a stream is in flight.
func (h *sttStreamStatus) Latest() (string, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.text, h.text != ""
}

// clearingSession decorates a wyoming session so the holder is cleared on
// EVERY terminal path: Finish success, Finish error (including the
// broken-session case, where Finish errors immediately), and Cancel all
// defer Clear(). The orchestrator reaches exactly one terminal path per
// session — its detection worker never races Finish against Cancel — so
// the holder can never keep a stale partial alive past the utterance.
type clearingSession struct {
	inner  orchestrator.StreamSession
	holder *sttStreamStatus
}

func (c clearingSession) Feed(chunk []byte) { c.inner.Feed(chunk) }

func (c clearingSession) Finish(ctx context.Context) (string, error) {
	defer c.holder.Clear()
	return c.inner.Finish(ctx)
}

func (c clearingSession) Cancel() {
	defer c.holder.Clear()
	c.inner.Cancel()
}

func (c clearingSession) Seg() string { return c.inner.Seg() }

// clearingFactory decorates every session it creates with the holder's
// terminal clear. A factory error creates no session and leaves the holder
// untouched: nothing was ever streamed, so there is no stale partial.
type clearingFactory struct {
	inner  orchestrator.StreamFactory
	holder *sttStreamStatus
}

func (f clearingFactory) NewStream() (orchestrator.StreamSession, error) {
	sess, err := f.inner.NewStream()
	if err != nil {
		return nil, err
	}
	return clearingSession{inner: sess, holder: f.holder}, nil
}

// playbackGate adapts the playback queue to the orchestrator's half-duplex
// Gate seam. v1 is GLOBAL: any active playback pauses every device (a
// self-echo on the local speaker would trigger the mic; the UDP sources are
// paused conservatively with it). The speak-back service's Speaking()
// widens the gate: an utterance synthesized in sentence chunks leaves the
// queue IDLE during the inter-chunk synthesis gaps — Speaking() (true from
// the FIRST ENQUEUED chunk to the final chunk's terminal callback) holds
// the mic closed across those gaps (self-echo risk). Before the first
// enqueue the gate is deliberately OPEN: no audio exists for the utterance
// yet, so closing it would be a pure deaf window. Per-device
// routing arrives with the devices[id].speaker router.
type playbackGate struct {
	q   *playback.Queue
	svc *speakback.Service
}

func (g playbackGate) Paused(string) bool {
	return g.q.Active() || (g.svc != nil && g.svc.Speaking())
}

// Start brings the inputs up in the oracle's start_server order:
//
//  1. probe STT once → component "stt" = ok | degraded (fallback mode only)
//     | error;
//  2. component "wakeword" = ok;
//  3. bind UDP — a bind error is fatal ("failed to bind UDP host:port:
//     <cause>", the cause wrapped for diagnosis);
//  4. microphone when enabled: real PortAudio mic wrapped in the restart
//     supervisor (3 restarts, 1s/2s/4s backoff). Construction errors,
//     supervisor start errors, and restart exhaustion all record the
//     microphone ingress-down (markMicIngressDown) and log ERROR (approved
//     deviation), so /api/devices never silently loses the device. A mic
//     failure NEVER kills the server;
//  5. pump microphone frames into ingestion as "microphone" packets;
//  6. start the terminal monitor when enabled.
func (s *Server) Start(monitorEnabled bool) error {
	// 1) STT probe once. The probe itself succeeds in determining
	// unavailability (CheckAvailable's error is only a malformed URL);
	// branch on Status.Available, never on the error.
	st, _ := s.probeSTT()
	// The mapping lives in stt.ComponentStatus — the single source shared
	// with /api/health's request-time derivation, so boot and runtime can
	// never drift.
	sttStatus := stt.ComponentStatus(st.Available, st.Mode)
	s.Store.SetComponentStatus("stt", sttStatus)

	// 2) Wakeword component.
	s.Store.SetComponentStatus("wakeword", "ok")

	// 3) UDP bind — fatal on failure (oracle RuntimeError).
	if err := s.UDP.Start(); err != nil {
		// Wrap the cause: the runbook anticipates a stale process holding
		// the port — the owner must see "address already in use" in the
		// fatal error, not a bare bind message.
		return fmt.Errorf("failed to bind UDP %s:%d: %w", s.Cfg.UDP.Host, s.Cfg.UDP.Port, err)
	}
	s.Store.SetComponentStatus("udp", "ok")
	slog.Info("udp ingress listening", "host", s.Cfg.UDP.Host, "port", s.UDP.BoundPort())

	// 4) Microphone, when enabled. Construction or supervision failures
	// degrade to logs + the ingress-down device status (markMicIngressDown,
	// the same record micGiveUp makes on restart exhaustion) so
	// /api/devices shows the microphone with ingress_ok:false instead of
	// the device silently vanishing; they never abort Start (the server
	// keeps serving UDP ingress).
	if s.MicEnabled {
		mic, err := s.newMic(s.Cfg.Microphone.DeviceIndex, s.Cfg.Microphone.SampleRate)
		if err != nil {
			s.markMicIngressDown()
			slog.Error("microphone input unavailable; microphone disabled, server continues without it",
				"error", err)
		} else {
			restartable := audio.NewRestartableMic(mic, s.micGiveUp, s.micSleep)
			if err := restartable.Start(s.runCtx); err != nil {
				s.markMicIngressDown()
				slog.Error("microphone supervisor failed to start", "error", err)
			} else {
				s.Mic = restartable
				// 5) Pump: Frames() is captured ONCE — always pump the
				// wrapper (its channel survives inner restarts).
				go ingest.Pump(s.runCtx, restartable, s.Ingestion, audio.MicDeviceID)
			}
		}
	}

	// 6) Monitor — or the TUI dashboard when stdout is a real terminal
	// (and TERM is not "dumb"). The dashboard REPLACES the line monitor;
	// the two never run at once.
	if monitorEnabled {
		if dashboardTTY() {
			s.startDashboard()
		} else {
			s.Mon.Start()
			s.monStarted = true
		}
	}
	return nil
}

// startDashboard constructs the dashboard and runs it on its own goroutine;
// stopDashboard joins that goroutine at Shutdown. A construction failure
// degrades to the line monitor instead of losing the terminal output.
func (s *Server) startDashboard() {
	newTUI := s.newTUI
	if newTUI == nil {
		newTUI = defaultTUI
	}
	prog, err := newTUI(s)
	if err != nil {
		slog.Error("dashboard construction failed; falling back to the line monitor", "error", err)
		s.Mon.Start()
		s.monStarted = true
		return
	}
	done := make(chan struct{})
	s.tuiMu.Lock()
	s.tuiProg, s.tuiDone = prog, done
	s.tuiMu.Unlock()
	go func() {
		err := prog.Run()
		// Mark the exit BEFORE the error log: the running predicate keys
		// on this channel, so the crash log (and every shutdown log that
		// follows) reaches the terminal instead of staying silenced.
		close(done)
		if err != nil {
			slog.Error("dashboard exited", "error", err)
		}
	}()
}

// TUIExited returns a channel that closes when the dashboard program exits
// for ANY reason (q, Ctrl+C, crash), letting main trigger the same graceful
// shutdown SIGINT would. Nil when the dashboard is not running — a nil
// channel blocks forever in a select, which is exactly right.
func (s *Server) TUIExited() <-chan struct{} {
	s.tuiMu.Lock()
	defer s.tuiMu.Unlock()
	return s.tuiDone
}

// stopDashboard terminates a running dashboard and joins its goroutine —
// the TUI teardown (alternate-screen restore included) completes before
// Shutdown proceeds, and no goroutine outlives the process. A dashboard
// that already exited on its own (the q key) needs no kill.
func (s *Server) stopDashboard() {
	s.tuiMu.Lock()
	prog, done := s.tuiProg, s.tuiDone
	s.tuiMu.Unlock()
	if done == nil {
		return
	}
	select {
	case <-done:
		return
	default:
	}
	if prog != nil {
		prog.Kill()
	}
	select {
	case <-done:
	case <-time.After(tuiJoinTimeout):
		slog.Error("dashboard did not exit within the join timeout", "timeout", tuiJoinTimeout)
	}
}

// markMicIngressDown records the microphone as ingress-down in the store —
// the loud-degradation fix: every mic-unavailable path (construction error,
// supervisor start error, restart exhaustion) writes the same
// DeviceStatus{DeviceID:"microphone", ingress_ok:false} so /api/devices
// always SHOWS the dead input instead of the device silently vanishing.
func (s *Server) markMicIngressDown() {
	s.Store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:   audio.MicDeviceID,
		SourceKind: audio.MicSourceKind,
		LastSeen:   time.Now(),
		IngressOK:  false,
	})
}

// micGiveUp is the restart supervisor's exhaustion callback: the oracle's
// adapter only logs; the approved deviation also records the microphone as
// ingress-down so /api/devices reflects the dead input.
func (s *Server) micGiveUp() {
	s.markMicIngressDown()
	slog.Error("microphone ingress unavailable after restart attempts",
		"device_id", audio.MicDeviceID)
}

// Serve runs the HTTP server (blocking). A bind error is returned as-is —
// main treats it as fatal; a graceful Shutdown maps to nil.
func (s *Server) Serve() error {
	if err := s.HTTP.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

// Shutdown stops the components in the oracle's finally order: microphone →
// UDP → monitor → orchestrator → graceful HTTP. Idempotent; safe to call
// before Start (each step tolerates an unstarted component).
func (s *Server) Shutdown() {
	s.shutdownOnce.Do(func() {
		if s.Mic != nil {
			_ = s.Mic.Close()
			s.step("mic")
		}
		_ = s.UDP.Stop() // always nil (oracle parity)
		s.step("udp")
		s.stopDashboard() // kills + joins the TUI when it runs; no-op otherwise
		s.Mon.Stop()      // no-op when never started (also in dashboard mode)
		s.step("monitor")
		// Cancel the streamer's stop context BEFORE joining the orchestrator
		// (shutdown-ordering fix): the detection worker publishes
		// speech_detected synchronously on its own goroutine, and the
		// streamer's bus handler does a blocking-with-stopCtx send into the
		// depth-8 close queue — a full queue behind a slow agent would make
		// the join below hang forever (Ctrl+C stuck). The cancel only
		// unblocks those sends; the worker join and the bounded run stop stay
		// in Stop below. NOT a recorded step — the oracle's order stays
		// mic/udp/monitor/orchestrator/http.
		if s.streamer != nil {
			s.streamer.BeginStop()
		}
		s.Orch.Shutdown()
		s.step("orchestrator")
		// Stop speak-back playback AFTER the orchestrator (no more frames or
		// agent replies are submitted) and BEFORE the HTTP drain: stop the
		// service (the Telegram mirror flushes its pending text here, Task 7),
		// then cancel the in-flight play, drop queued items, close the
		// device. Bounded — shutdown never hangs on audio.
		if s.svc != nil {
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			_ = s.svc.Stop(ctx)
			cancel()
		}
		if s.playQueue != nil {
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			_ = s.playQueue.Stop(ctx)
			cancel()
			s.playSpeaker.Close()
		}
		// Stop the Hermes streamer next to the auto-send worker — same
		// ordering rule: AFTER the orchestrator (no more transcripts are
		// published) and BEFORE the HTTP drain. Stop joins the streamer's
		// worker and issues one bounded best-effort run stop (2 s — shutdown
		// never hangs on the agent). NOT recorded steps — the oracle's order
		// stays mic/udp/monitor/orchestrator/http.
		if s.streamer != nil {
			s.streamer.Stop()
		}
		if s.autoSend != nil {
			s.autoSend.Stop()
		}
		s.cancelRun() // stops the microphone pump and any in-flight supervision
		s.step("http")
		ctx, cancel := context.WithTimeout(context.Background(), httpShutdownTimeout)
		defer cancel()
		_ = s.HTTP.Shutdown(ctx)
		// Release the native ONNX sessions LAST (final-review M1 + round-1
		// correction): after the orchestrator join above AND after HTTP has
		// drained. An in-flight /api/enroll holds the session pointer
		// outside the embedder's mutex, so destroying the session while the
		// HTTP server could still serve is a use-after-destroy window — and
		// an enroll arriving after the close would lazily RECREATE the
		// session, undoing the cleanup. Not a recorded step: the oracle's
		// order is mic/udp/monitor/orchestrator/http.
		if s.closeModels != nil {
			s.closeModels()
		}
	})
}

func (s *Server) step(name string) {
	if s.onShutdownStep != nil {
		s.onShutdownStep(name)
	}
}

// lockedWriter serializes writes to a shared sink (the monitor's terminal
// output races with any other stdout writer in the process).
type lockedWriter struct {
	mu sync.Mutex
	w  io.Writer
}

func (l *lockedWriter) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.w.Write(p)
}
