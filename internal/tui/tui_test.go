package tui

import (
	"io"
	"testing"
	"time"

	"audioserver/internal/events"
)

func testProgram(t *testing.T) (*Program, *events.Bus) {
	t.Helper()
	bus := events.NewBus()
	prog := New(Options{
		Store:        fixtureStore(t),
		Bus:          bus,
		Out:          io.Discard,
		NoInput:      true,
		TickInterval: 5 * time.Millisecond,
	})
	return prog, bus
}

// runAsync starts Run in a goroutine and returns a channel of the exit error.
func runAsync(prog *Program) chan error {
	done := make(chan error, 1)
	go func() {
		_, err := prog.Run()
		done <- err
	}()
	return done
}

func TestProgram_QuitExits(t *testing.T) {
	prog, _ := testProgram(t)
	done := runAsync(prog)
	time.Sleep(50 * time.Millisecond)
	prog.Quit()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Run after Quit = %v, want nil", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after Quit — goroutine leak / hang")
	}
}

func TestProgram_KillExits(t *testing.T) {
	prog, _ := testProgram(t)
	done := runAsync(prog)
	time.Sleep(50 * time.Millisecond)
	prog.Kill()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after Kill — goroutine leak / hang")
	}
}

func TestProgram_KillBeforeRunNeverStarts(t *testing.T) {
	prog, _ := testProgram(t)
	prog.Kill()
	// Must return immediately (nil error) without ever touching the terminal.
	done := runAsync(prog)
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Run after pre-Kill = %v, want nil", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("Run hung after pre-Run Kill")
	}
}

func TestProgram_BusPublishNeverBlocks(t *testing.T) {
	prog, bus := testProgram(t)
	done := runAsync(prog)
	time.Sleep(50 * time.Millisecond) // let the event loop come up

	// bus.Publish is synchronous on the publishing goroutine: if the
	// subscriber ever blocked, this loop would hang. A burst of 1000
	// publishes with a full wakeup channel exercises the select/default drop.
	published := make(chan struct{})
	go func() {
		for i := 0; i < 1000; i++ {
			bus.Publish(events.Event{EventType: "speech_detected", Timestamp: time.Now()})
		}
		close(published)
	}()
	select {
	case <-published:
	case <-time.After(5 * time.Second):
		t.Fatal("bus.Publish blocked — the TUI subscriber must never block")
	}

	prog.Quit()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Run = %v, want nil", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return after Quit")
	}

	// After Run returns the subscription is gone: publishing is inert.
	bus.Publish(events.Event{EventType: "speech_detected"})
}

func TestProgram_NoBusRuns(t *testing.T) {
	prog := New(Options{
		Store:        fixtureStore(t),
		Out:          io.Discard,
		NoInput:      true,
		TickInterval: 5 * time.Millisecond,
	})
	done := runAsync(prog)
	time.Sleep(50 * time.Millisecond)
	prog.Quit()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Run without bus = %v, want nil", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not return without a bus")
	}
}
