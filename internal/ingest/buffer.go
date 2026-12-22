// This file is part of package ingest; see parse.go for the package doc.
package ingest

import (
	"errors"
	"time"
)

// errMaxPackets carries the oracle's exact message (Python:
// AudioBuffer.__init__ raises ValueError("max_packets must be >= 1")).
var errMaxPackets = errors.New("max_packets must be >= 1")

// packet is a buffered PCM payload with its ingestion timestamp. The Python
// oracle buffers AudioPacket dataclasses (device_id, timestamp,
// pcm16_bytes); device_id is implicit in the buffer's owning device, so
// only payload and timestamp are retained.
type packet struct {
	pcm []byte
	ts  time.Time
}

// AudioBuffer is a bounded FIFO of recent PCM packets for one device,
// mirroring the Python oracle's services/ingestion.py::AudioBuffer — a
// deque with maxlen, so appending past capacity trims the oldest packet
// automatically.
//
// The zero AudioBuffer is not usable; construct with NewAudioBuffer.
// AudioBuffer is NOT safe for concurrent use: the oracle relied on the GIL
// and single-receiver-thread buffer access, while Service guards its
// buffers with a mutex.
type AudioBuffer struct {
	maxPackets int
	packets    []packet
}

// NewAudioBuffer creates a buffer retaining at most maxPackets packets
// (Python default: 50). maxPackets < 1 → errMaxPackets
// ("max_packets must be >= 1"), mirroring the oracle's ValueError.
func NewAudioBuffer(maxPackets int) (*AudioBuffer, error) {
	if maxPackets < 1 {
		return nil, errMaxPackets
	}
	return &AudioBuffer{maxPackets: maxPackets}, nil
}

// Add appends a PCM payload with its ingestion timestamp, trimming the
// oldest packets when over capacity (deque maxlen semantics).
func (b *AudioBuffer) Add(pcm []byte, ts time.Time) {
	b.packets = append(b.packets, packet{pcm: pcm, ts: ts})
	if over := len(b.packets) - b.maxPackets; over > 0 {
		b.packets = b.packets[over:]
	}
}

// Len returns the current number of retained packets (Python: depth).
func (b *AudioBuffer) Len() int { return len(b.packets) }

// Recent returns the PCM payloads of up to n most recent packets, oldest
// first (Python: list(self._packets)[-max_frames:]). Mirrors the oracle's
// slice semantics, as already ported for
// events.Store.RecentEventsNewestFirst:
//
//	n == 0  -> all payloads (Python's list[-0:] is the whole list)
//	n > 0   -> the last n payloads; n >= Len() -> all
//	n < 0   -> drop the first |n| payloads (clamped to Len())
//
// Payloads are shallow-shared with the buffer, like the oracle's shallow
// list() copies.
func (b *AudioBuffer) Recent(n int) [][]byte {
	pkts := b.recentPackets(n)
	out := make([][]byte, 0, len(pkts))
	for _, p := range pkts {
		out = append(out, p.pcm)
	}
	return out
}

// recentPackets exposes the retained packets behind Recent for Service's
// frame reconstruction (same package — keeps the public API to the brief).
// Callers must not mutate the returned view or the buffer concurrently.
func (b *AudioBuffer) recentPackets(n int) []packet {
	packets := b.packets
	start := 0
	if n > 0 {
		if n < len(packets) {
			start = len(packets) - n
		}
	} else {
		start = min(-n, len(packets))
	}
	return packets[start:]
}

// Clear drops all retained packets (Python: clear()).
func (b *AudioBuffer) Clear() { b.packets = nil }
