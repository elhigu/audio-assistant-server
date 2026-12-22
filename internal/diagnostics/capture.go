package diagnostics

import (
	"bytes"
	"sync"
	"time"

	"audioserver/internal/endpoint"
)

// Bounds for the always-on utterance audio ring. The caps are the numbers
// to revisit if an operator runs many long monologues: evict-oldest-first
// guarantees the bound either way.
const (
	// DefaultCaptureItems is the newest-utterances cap of the ring.
	DefaultCaptureItems = 10
	// DefaultCaptureBytes is the total-payload cap of the ring (32 MiB).
	// A worst-case 120 s monologue is ~3.8 MB, so the cap holds roughly
	// eight full-length monologues; typical utterances are seconds.
	DefaultCaptureBytes = 32 << 20
)

// Item is one captured utterance: the complete audio (frozen pre-roll +
// all post-trigger bytes) plus the identity the diagnostics writer needs
// to pair it with the speech_detected event.
type Item struct {
	DeviceID      string
	TriggeredAt   time.Time
	FinalizedBy   string
	WakewordScore float64
	PreAudio      []byte
	PostAudio     []byte
}

// Capture is a mutex-guarded ring of the newest finalized utterances,
// fed by the orchestrator's Capture seam on every closed utterance
// (silence/cap closes, including continuations; cancels are excluded —
// no transcript, no exchange). Add clones both payloads defensively: the
// utterance slices are not written after close, but the ring must not
// alias anything downstream can touch.
type Capture struct {
	mu       sync.Mutex
	items    []Item
	maxItems int
	maxBytes int
	total    int // summed len(PreAudio)+len(PostAudio) of the retained items
}

// NewCapture builds a ring with the given caps; values below 1 fall back
// to the defaults (a zero-value Capture is not usable — build with this).
func NewCapture(maxItems, maxBytes int) *Capture {
	if maxItems < 1 {
		maxItems = DefaultCaptureItems
	}
	if maxBytes < 1 {
		maxBytes = DefaultCaptureBytes
	}
	return &Capture{maxItems: maxItems, maxBytes: maxBytes}
}

// Add records one finalized utterance (nil-safe) and evicts oldest items
// until the ring satisfies BOTH caps. Pure memory work (clone + append):
// it runs on the device pipeline goroutine and must never do I/O.
func (c *Capture) Add(u *endpoint.Utterance) {
	if u == nil {
		return
	}
	pre := bytes.Clone(u.PreAudio)
	post := bytes.Clone(u.PostAudio)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.items = append(c.items, Item{
		DeviceID:      u.DeviceID,
		TriggeredAt:   u.TriggeredAt,
		FinalizedBy:   u.FinalizedBy,
		WakewordScore: u.WakewordScore,
		PreAudio:      pre,
		PostAudio:     post,
	})
	c.total += len(pre) + len(post)
	for len(c.items) > c.maxItems || c.total > c.maxBytes {
		if len(c.items) == 0 {
			break
		}
		old := c.items[0]
		c.total -= len(old.PreAudio) + len(old.PostAudio)
		c.items = c.items[1:]
	}
}

// Snapshot returns copies of the retained items, oldest first — the
// writer's audio/ sequence order.
func (c *Capture) Snapshot() []Item {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]Item, 0, len(c.items))
	for _, it := range c.items {
		out = append(out, Item{
			DeviceID:      it.DeviceID,
			TriggeredAt:   it.TriggeredAt,
			FinalizedBy:   it.FinalizedBy,
			WakewordScore: it.WakewordScore,
			PreAudio:      bytes.Clone(it.PreAudio),
			PostAudio:     bytes.Clone(it.PostAudio),
		})
	}
	return out
}
