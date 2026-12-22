package tui

import (
	"os"
	"sync"

	"audioserver/internal/events"
	tea "github.com/charmbracelet/bubbletea"
)

// Program wraps the Bubble Tea dashboard. Run blocks until the program
// exits (q / Ctrl+C, an external Kill, or a panic bubbletea recovers);
// Kill and Quit are safe from other goroutines and even before Run starts
// (a Kill/Quit before Run means Run never takes over the terminal).
type Program struct {
	opts Options

	mu      sync.Mutex
	p       *tea.Program
	killed  bool
	stopped bool // Quit called
}

// New builds a dashboard program. Out nil → os.Stdout; NoInput disables
// keyboard input entirely (hermetic runs).
func New(opts Options) *Program {
	if opts.Out == nil {
		opts.Out = os.Stdout
	}
	return &Program{opts: opts}
}

// Run starts the dashboard and blocks until it exits. It subscribes to the
// bus for instant redraws, runs the event loop on the calling goroutine, and
// joins its forwarder goroutine before returning — so no goroutine leaks and
// the alternate screen is always restored (bubbletea restores on every
// exit path, panics included).
func (prog *Program) Run() (tea.Model, error) {
	prog.mu.Lock()
	if prog.killed || prog.stopped {
		prog.mu.Unlock()
		return nil, nil // killed/quitted before start: never take the terminal
	}
	teaOpts := []tea.ProgramOption{
		tea.WithAltScreen(),
		tea.WithoutSignalHandler(), // SIGINT/SIGTERM are the server's, not bubbletea's
		tea.WithOutput(prog.opts.Out),
	}
	if prog.opts.NoInput {
		teaOpts = append(teaOpts, tea.WithInput(nil))
	}
	p := tea.NewProgram(newModel(prog.opts), teaOpts...)
	prog.p = p
	prog.mu.Unlock()

	wakeups := make(chan struct{}, 1)
	fwdQuit := make(chan struct{})
	fwdDone := make(chan struct{})
	var handler events.Handler
	if prog.opts.Bus != nil {
		handler = func(events.Event) {
			// NEVER block: bus.Publish is synchronous on the publisher's
			// goroutine. A dropped wakeup is fine — the 500ms tick covers it.
			select {
			case wakeups <- struct{}{}:
			default:
			}
		}
		prog.opts.Bus.Subscribe(handler)
		defer prog.opts.Bus.Unsubscribe(handler)
	}
	go func() {
		defer close(fwdDone)
		for {
			select {
			case <-wakeups:
				// Send blocks only while the event loop is alive; Run's
				// shutdown cancels the program context before returning, so
				// this can never outlive the join below.
				p.Send(wakeupMsg{})
			case <-fwdQuit:
				return
			}
		}
	}()

	returned, err := p.Run()

	close(fwdQuit)
	<-fwdDone // join the forwarder: no goroutine may outlive Run

	return returned, err
}

// Kill forcibly terminates the program (the terminal is restored); Run
// returns ErrProgramKilled. Safe before Run: the program then never starts.
func (prog *Program) Kill() {
	prog.mu.Lock()
	defer prog.mu.Unlock()
	prog.killed = true
	if prog.p != nil {
		prog.p.Kill()
	}
}

// Quit requests a graceful exit (same teardown path as pressing q).
func (prog *Program) Quit() {
	prog.mu.Lock()
	prog.stopped = true
	p := prog.p
	prog.mu.Unlock()
	if p != nil {
		p.Quit()
	}
}
