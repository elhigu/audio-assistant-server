package llmrelay

// Wiring tests for the EventRecorder seam: publishAgentReply must record
// the agent_reply into the store BEFORE publishing it on the bus (a
// synchronous bus handler already sees it in the store), and a nil
// recorder must keep the bus-only behavior without panicking. Hermetic —
// no upstream, no network.

import (
	"reflect"
	"sync"
	"testing"

	"audioserver/internal/events"
)

// captureRecorder is an EventRecorder that keeps every event in order.
type captureRecorder struct {
	mu     sync.Mutex
	events []events.Event
}

func (r *captureRecorder) AddEvent(e events.Event) {
	r.mu.Lock()
	r.events = append(r.events, e)
	r.mu.Unlock()
}

func (r *captureRecorder) snapshot() []events.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]events.Event(nil), r.events...)
}

// With a recorder wired, publishAgentReply records the EXACT event
// (type agent_reply, Transcription = the reply, Metadata nil) into the
// recorder before the bus publish: the synchronous subscriber observes
// the event already recorded when it fires.
func TestStreamer_PublishAgentReply_RecordsBeforePublish(t *testing.T) {
	bus := events.NewBus()
	rec := &captureRecorder{}
	// Snapshot the recorder from INSIDE the bus handler: the bus is
	// synchronous, so whatever is recorded at handler time was recorded
	// before the publish — the record-then-publish ordering.
	var recordedAtPublish []events.Event
	var published events.Event
	bus.Subscribe(func(e events.Event) {
		published = e
		recordedAtPublish = rec.snapshot()
	})
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, nil, nil)
	s.SetEventRecorder(rec)

	s.publishAgentReply("dev1", "hello reply")

	got := rec.snapshot()
	if len(got) != 1 {
		t.Fatalf("recorder holds %d events, want exactly 1", len(got))
	}
	e := got[0]
	if e.EventType != eventTypeAgentReply {
		t.Errorf("recorded event type = %q, want agent_reply", e.EventType)
	}
	if e.DeviceID != "dev1" {
		t.Errorf("recorded device_id = %q, want dev1", e.DeviceID)
	}
	if e.Transcription == nil || *e.Transcription != "hello reply" {
		t.Errorf("recorded transcription = %v, want the reply text", e.Transcription)
	}
	if e.Metadata != nil {
		t.Errorf("recorded metadata = %v, want nil (the 12-key contract)", e.Metadata)
	}
	if !reflect.DeepEqual(recordedAtPublish, []events.Event{published}) {
		t.Error("event was not recorded before the bus publish")
	}
	if s.Status().Replies != 1 {
		t.Errorf("Replies = %d, want 1", s.Status().Replies)
	}
}

// A nil recorder keeps the pre-wiring behavior: the event still reaches
// the bus, and nothing panics.
func TestStreamer_PublishAgentReply_NilRecorder_NoPanic(t *testing.T) {
	bus := events.NewBus()
	replies := collectReplies(bus)
	s := NewPieceStreamerUpstream(modeCfg(ModeSteer), bus, nil, nil) // no SetEventRecorder

	s.publishAgentReply("dev1", "nil recorder reply")

	e := waitReply(t, replies)
	if e.EventType != eventTypeAgentReply {
		t.Errorf("event type = %q, want agent_reply", e.EventType)
	}
	if e.DeviceID != "dev1" {
		t.Errorf("device_id = %q, want dev1", e.DeviceID)
	}
	if e.Transcription == nil || *e.Transcription != "nil recorder reply" {
		t.Errorf("transcription = %v, want the reply text", e.Transcription)
	}
}
