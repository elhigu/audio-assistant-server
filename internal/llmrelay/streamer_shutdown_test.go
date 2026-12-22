package llmrelay

// Shutdown-ordering tests for the fix in server.go: BeginStop (the early
// stopCtx cancel issued BEFORE the orchestrator join) must release the
// blocking-with-stopCtx close send, so a detection-worker stand-in blocked
// in bus.Publish can never hang the join behind a slow agent. Hermetic:
// the recording fake upstream behind a never-closed gate is the slow agent.

import (
	"testing"
	"time"

	"audioserver/internal/events"
)

// A full close queue behind a gated (slow) delivery is released by
// BeginStop, and the full Stop still returns promptly afterwards.
func TestBeginStop_UnblocksFullFinalQueue_Bounded(t *testing.T) {
	old := streamFinalDepth
	streamFinalDepth = 2
	t.Cleanup(func() { streamFinalDepth = old })

	gate := make(chan struct{}) // never closed by the body: only ctx cancels
	up := newFakeUpstream()
	up.gate = gate
	bus := events.NewBus()
	s := NewPieceStreamerUpstream(modeCfg(ModeCumulative), bus, up, nil)
	s.Start()
	// LIFO: the gate close runs BEFORE srv-style Stop cleanup, so a failed
	// body can never leave the worker gated while Stop joins it.
	t.Cleanup(func() { close(gate); s.Stop() })

	// The worker takes the first close and blocks in the gated Chat — the
	// slow-agent case.
	bus.Publish(speechEvent("first transcript"))
	up.awaitCalls(t, 1)

	// Fill the close queue (depth 2): the worker is busy, nothing drains.
	bus.Publish(speechEvent("filler one"))
	bus.Publish(speechEvent("filler two"))

	// A detection-worker stand-in (bus.Publish is synchronous) blocks in
	// the finalCh send — the exact goroutine Orch.Shutdown would join.
	done := make(chan struct{})
	go func() {
		defer close(done)
		bus.Publish(speechEvent("the blocked close"))
	}()
	select {
	case <-done:
		t.Fatal("close send did not block on the full queue — precondition broken")
	case <-time.After(200 * time.Millisecond):
	}

	// BeginStop — the cancel server.Shutdown now issues before the
	// orchestrator join — releases the blocked publisher.
	s.BeginStop()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("blocked close send survived BeginStop — the orchestrator join would hang")
	}

	// The full Stop still completes promptly: the worker aborts the gated
	// call on the cancelled context and returns.
	stopDone := make(chan struct{})
	go func() {
		defer close(stopDone)
		s.Stop()
	}()
	select {
	case <-stopDone:
	case <-time.After(2 * time.Second):
		t.Fatal("Stop() did not complete after BeginStop")
	}
}
