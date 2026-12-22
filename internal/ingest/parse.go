// Package ingest handles wire-level audio ingestion: datagram parsing (raw
// PCM vs float64-epoch-prefixed), per-device bounded buffering, and
// normalized audio.Frame dispatch to handlers. It mirrors the Python
// oracle's services/ingestion.py.
package ingest

import (
	"encoding/binary"
	"math"
	"time"
)

// Wire-format sniffing constants — exact values from the Python oracle's
// services/ingestion.py.
const (
	// MinPlausibleEpoch is the earliest float64 prefix decoded as a
	// timestamp (Python: MIN_PLAUSIBLE_EPOCH, 2021-07-14T15:20:00Z).
	MinPlausibleEpoch = 1_500_000_000.0
	// MaxFutureSkewSeconds is how far ahead of receive time a prefix
	// timestamp may lie and still be trusted (Python:
	// MAX_FUTURE_SKEW_SECONDS).
	MaxFutureSkewSeconds = 300.0
	// StaleClampSeconds clamps prefix timestamps older than this to receive
	// time (Python: STALE_CLAMP_SECONDS, monitoring freshness).
	StaleClampSeconds = 10.0
)

// staleClamp is StaleClampSeconds as a time.Duration.
const staleClamp = time.Duration(StaleClampSeconds * float64(time.Second))

// ParseAudioPacket parses a raw datagram into a PCM16LE payload and its
// timestamp, implementing the oracle's parse_audio_packet wire-format sniff:
//
//   - raw PCM: the whole datagram is PCM16LE audio.
//   - timestamp-prefixed: an 8-byte little-endian float64 epoch timestamp
//     followed by PCM16LE audio.
//
// A datagram is treated as timestamp-prefixed only when its first 8 bytes
// decode to a finite float within a plausible epoch window
// (MinPlausibleEpoch .. now+MaxFutureSkewSeconds); otherwise the entire
// datagram is raw PCM. Prefix timestamps older than StaleClampSeconds are
// clamped to the receive time `now` (monitoring freshness). Empty payloads
// are rejected (ok == false), as are datagrams that are nothing but a
// timestamp prefix ("timestamp only, no audio").
//
// The sniff is heuristic by nature; senders should use one format
// consistently. On the raw path the returned payload aliases `data` (the
// oracle's bytes were immutable; Go slices are not) — callers must not
// mutate a datagram buffer after handing it over.
func ParseAudioPacket(data []byte, now time.Time) (payload []byte, ts time.Time, ok bool) {
	if len(data) == 0 {
		return nil, time.Time{}, false
	}

	if len(data) >= 8 {
		candidate := math.Float64frombits(binary.LittleEndian.Uint64(data[:8]))
		if plausibleEpoch(candidate, now) {
			rest := data[8:]
			if len(rest) == 0 {
				return nil, time.Time{}, false // timestamp only, no audio
			}
			return rest, clampStale(epochToTime(candidate), now), true
		}
	}

	// Sniff failure (or datagram shorter than the prefix): whole datagram
	// is raw PCM, stamped with receive time.
	return data, now, true
}

// plausibleEpoch reports whether a decoded prefix is a finite float within
// the oracle's plausible epoch window (Python: math.isfinite(candidate)
// and MIN_PLAUSIBLE_EPOCH <= candidate <= time.time() +
// MAX_FUTURE_SKEW_SECONDS). `now` is the receive time the oracle reads
// from time.time().
func plausibleEpoch(candidate float64, now time.Time) bool {
	if math.IsInf(candidate, 0) || math.IsNaN(candidate) {
		return false
	}
	nowSec := float64(now.Unix()) + float64(now.Nanosecond())/1e9
	return candidate >= MinPlausibleEpoch && candidate <= nowSec+MaxFutureSkewSeconds
}

// clampStale clamps timestamps older than staleClamp to receive time
// (Python: "if (datetime.now() - parsed).total_seconds() >
// STALE_CLAMP_SECONDS: parsed = datetime.now()"). The comparison is strict
// — exactly StaleClampSeconds old is not stale.
func clampStale(ts, now time.Time) time.Time {
	if now.Sub(ts) > staleClamp {
		return now
	}
	return ts
}

// epochToTime converts float64 Unix seconds to a LOCAL time.Time — the Go
// parity of Python's datetime.fromtimestamp. int64 truncation plus a
// nanosecond remainder reproduces the oracle's microsecond-resolution
// datetimes (Go keeps full nanosecond precision). Accepted seconds are
// always >= MinPlausibleEpoch > 0, so truncation toward zero equals floor
// and cannot overflow int64.
func epochToTime(sec float64) time.Time {
	whole := int64(sec)
	nanos := int64((sec - float64(whole)) * 1e9)
	return time.Unix(whole, nanos)
}
