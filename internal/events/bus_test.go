package events

import (
	"bytes"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func testEvent(name string) Event {
	return Event{
		EventType: name,
		Timestamp: time.Now(),
		DeviceID:  "device_1",
	}
}

// TestBus_PublishDeliversToAllSubscribersInOrder mirrors the first three
// Python tests: every subscriber receives every event, in subscription order.
func TestBus_PublishDeliversToAllSubscribersInOrder(t *testing.T) {
	bus := NewBus()
	var order []string
	bus.Subscribe(Handler(func(Event) { order = append(order, "first") }))
	bus.Subscribe(Handler(func(Event) { order = append(order, "second") }))

	for range 5 {
		bus.Publish(testEvent("test_event"))
	}
	want := []string{"first", "second", "first", "second", "first", "second",
		"first", "second", "first", "second"}
	if !slices.Equal(order, want) {
		t.Errorf("delivery order = %v, want %v", order, want)
	}
}

// TestBus_UnsubscribeStopsDelivery mirrors test_unsubscribe_stops_delivery.
func TestBus_UnsubscribeStopsDelivery(t *testing.T) {
	bus := NewBus()
	var received []Event
	h := Handler(func(e Event) { received = append(received, e) })

	bus.Subscribe(h)
	bus.Publish(testEvent("one"))
	bus.Unsubscribe(h)
	bus.Publish(testEvent("two"))

	if len(received) != 1 {
		t.Fatalf("received %d events, want 1", len(received))
	}
	if got := received[0].EventType; got != "one" {
		t.Errorf("received event_type %q, want %q", got, "one")
	}
}

// TestBus_UnsubscribeUnknownHandlerIsNoop: Python's unsubscribe removes only
// if present; Go must not panic for a handler that was never subscribed.
func TestBus_UnsubscribeUnknownHandlerIsNoop(t *testing.T) {
	bus := NewBus()
	bus.Unsubscribe(Handler(func(Event) {}))
	bus.Publish(testEvent("test_event")) // no subscribers, no panic
}

// TestBus_UnsubscribingDuringPublishDoesNotSkipDelivery mirrors
// test_unsubscribing_during_publish_does_not_skip_delivery: the subscriber
// list is snapshotted at publish start, so a handler that unsubscribes
// another mid-publish cannot make the in-flight delivery skip anyone.
func TestBus_UnsubscribingDuringPublishDoesNotSkipDelivery(t *testing.T) {
	bus := NewBus()
	var order []string

	var second Handler
	first := Handler(func(Event) {
		order = append(order, "first")
		bus.Unsubscribe(second)
	})
	second = Handler(func(Event) {
		order = append(order, "second")
	})

	bus.Subscribe(first)
	bus.Subscribe(second)

	bus.Publish(testEvent("test_event"))
	if !slices.Equal(order, []string{"first", "second"}) {
		t.Errorf("first publish order = %v, want [first second]", order)
	}

	// second is gone now, so only first runs.
	bus.Publish(testEvent("test_event"))
	if !slices.Equal(order, []string{"first", "second", "first"}) {
		t.Errorf("second publish order = %v, want [first second first]", order)
	}
}

// TestBus_SubscribeIsIdempotent: subscribing the same handler twice must
// deliver it exactly once (Python: `if handler not in self._subscribers`).
func TestBus_SubscribeIsIdempotent(t *testing.T) {
	bus := NewBus()
	var calls int
	h := Handler(func(Event) { calls++ })

	bus.Subscribe(h)
	bus.Subscribe(h)
	bus.Publish(testEvent("test_event"))

	if calls != 1 {
		t.Errorf("handler called %d times, want 1 (idempotent subscribe)", calls)
	}
}

// TestBus_SubscriberPanicIsLoggedAndContained mirrors
// test_failing_subscriber_is_logged_and_does_not_break_others: a panicking
// subscriber is recovered and logged (Python: _logger.exception, "boom" in
// caplog), later subscribers still receive the event, and Publish returns
// normally.
func TestBus_SubscriberPanicIsLoggedAndContained(t *testing.T) {
	var buf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	bus := NewBus()
	var received []Event
	bus.Subscribe(Handler(func(Event) { panic("boom") }))
	bus.Subscribe(Handler(func(e Event) { received = append(received, e) }))

	bus.Publish(testEvent("test_event"))

	if len(received) != 1 {
		t.Errorf("healthy subscriber received %d events, want 1", len(received))
	}
	logged := buf.String()
	if !strings.Contains(logged, "boom") {
		t.Errorf("panic value not logged; log = %q", logged)
	}
	if !strings.Contains(logged, "test_event") {
		t.Errorf("event_type not logged; log = %q", logged)
	}
}

// TestBus_ConcurrentPublishAndSubscribe_NoRace exercises the mutex under
// -race: h is subscribed for the whole run, so all 4x50 publishes must
// deliver to it exactly once each, while another goroutine churns
// subscribe/unsubscribe.
func TestBus_ConcurrentPublishAndSubscribe_NoRace(t *testing.T) {
	bus := NewBus()
	var mu sync.Mutex
	var count int
	bus.Subscribe(Handler(func(Event) {
		mu.Lock()
		count++
		mu.Unlock()
	}))

	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				bus.Publish(testEvent("test_event"))
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 50 {
			bus.Subscribe(Handler(func(Event) {}))
			bus.Unsubscribe(Handler(func(Event) {}))
		}
	}()
	wg.Wait()

	if count != 200 {
		t.Errorf("handler received %d events, want 200", count)
	}
}
