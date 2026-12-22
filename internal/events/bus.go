package events

import (
	"log/slog"
	"reflect"
	"runtime/debug"
	"slices"
	"sync"
)

// Handler is a subscriber callback receiving each published Event.
type Handler func(Event)

// Bus is a simple, thread-safe synchronous event bus, mirroring the Python
// oracle's application/event_bus.py::EventPublisher. Delivery is synchronous
// in subscription order on the publishing goroutine; the subscriber list is
// snapshotted at publish start so handlers that subscribe or unsubscribe
// mid-publish cannot corrupt in-flight delivery; subscriber panics are
// recovered and logged, never propagated.
type Bus struct {
	mu          sync.Mutex
	subscribers []Handler
}

// NewBus returns an empty bus. The zero Bus is also usable.
func NewBus() *Bus { return &Bus{} }

// Subscribe registers a subscriber (idempotent: a handler already
// subscribed is not added twice).
//
// Go functions are not comparable, so identity is deduped via the code
// pointer reflect.ValueOf(h).Pointer(). Accepted edge: two distinct
// closures created from the same func literal share a code pointer and
// are therefore treated as the same handler.
func (b *Bus) Subscribe(h Handler) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, s := range b.subscribers {
		if reflect.ValueOf(s).Pointer() == reflect.ValueOf(h).Pointer() {
			return
		}
	}
	b.subscribers = append(b.subscribers, h)
}

// Unsubscribe removes a previously registered handler; a no-op when the
// handler is not subscribed.
func (b *Bus) Unsubscribe(h Handler) {
	b.mu.Lock()
	defer b.mu.Unlock()
	key := reflect.ValueOf(h).Pointer()
	for i, s := range b.subscribers {
		if reflect.ValueOf(s).Pointer() == key {
			b.subscribers = append(b.subscribers[:i], b.subscribers[i+1:]...)
			return
		}
	}
}

// Publish delivers the event synchronously to a snapshot of the subscribers
// taken at publish start, in subscription order, on the publishing
// goroutine. A handler that subscribes or unsubscribes mid-publish does not
// affect this delivery (everyone subscribed when publish started still
// receives the event). Panicking subscribers are recovered and logged; the
// panic never reaches the publisher or stops delivery to other subscribers.
func (b *Bus) Publish(e Event) {
	b.mu.Lock()
	snapshot := slices.Clone(b.subscribers)
	b.mu.Unlock()

	for _, h := range snapshot {
		func() {
			defer func() {
				if r := recover(); r != nil {
					slog.Error("event subscriber failed",
						"event_type", e.EventType,
						"panic", r,
						"stack", string(debug.Stack()))
				}
			}()
			h(e)
		}()
	}
}
