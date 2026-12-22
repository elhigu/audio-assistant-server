package ingest

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
	"time"
)

// pcm is a deterministic PCM16LE pattern (Python oracle: PCM =
// b"\x00\x01" * 160). Its first 8 bytes decode to a denormal-ish tiny
// float — far outside any plausible epoch window — so raw-packet tests
// exercise the raw path unambiguously.
var pcm = bytes.Repeat([]byte{0x00, 0x01}, 160)

// prefix packs a float64 epoch timestamp as an 8-byte little-endian prefix
// (Python: struct.pack("<d", ts)).
func prefix(ts float64) []byte {
	out := make([]byte, 8)
	binary.LittleEndian.PutUint64(out, math.Float64bits(ts))
	return out
}

// TestParseRawPCMPacketPreservesEveryByte mirrors
// test_raw_pcm_packet_preserves_every_byte: a raw PCM packet must NOT lose
// bytes to timestamp sniffing, and the receive time is used when no plausible
// prefix is present. The oracle asserts |now - timestamp| < 5s because
// datetime.now() runs inside parse; the Go signature threads `now` through,
// so the raw path returns it exactly.
func TestParseRawPCMPacketPreservesEveryByte(t *testing.T) {
	now := time.Unix(1700000005, 0)
	payload, ts, ok := ParseAudioPacket(pcm, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected a non-empty raw datagram")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload = %d bytes, want byte-identical %d bytes", len(payload), len(pcm))
	}
	if !ts.Equal(now) {
		t.Errorf("ts = %v, want receive time %v", ts, now)
	}
}

// TestParseTimestampPrefixedPacketIsStrippedAndParsed mirrors
// test_timestamp_prefixed_packet_is_stripped_and_parsed with a controlled
// clock: the prefix (1700000000.0) is 5s old against now — plausible and not
// stale — so it is stripped and used as the packet timestamp exactly.
func TestParseTimestampPrefixedPacketIsStrippedAndParsed(t *testing.T) {
	now := time.Unix(1700000005, 0)
	data := append(prefix(1700000000.0), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected a timestamp-prefixed datagram")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	want := time.Unix(1700000000, 0)
	if !ts.Equal(want) {
		t.Errorf("ts = %v, want prefix timestamp %v", ts, want)
	}
}

// TestParseTimestampPrefixedPacketRealTime mirrors the oracle's wall-clock
// variant (ts = time.time(), asserted within 5s).
func TestParseTimestampPrefixedPacketRealTime(t *testing.T) {
	now := time.Now()
	data := append(prefix(float64(now.Unix())), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected a timestamp-prefixed datagram")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	if d := now.Sub(ts); d > 5*time.Second || d < -5*time.Second {
		t.Errorf("ts = %v is %v from receive time, want within 5s", ts, d)
	}
}

// TestParseImplausibleFloatPrefixIsTreatedAsRawPCM mirrors
// test_implausible_float_prefix_is_treated_as_raw_pcm: bytes decoding to an
// absurd float must not corrupt or crash parsing — the whole datagram is
// treated as raw PCM.
func TestParseImplausibleFloatPrefixIsTreatedAsRawPCM(t *testing.T) {
	now := time.Unix(1700000005, 0)
	absurd := append(prefix(1e300), pcm...)
	payload, ts, ok := ParseAudioPacket(absurd, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected an implausible-prefix datagram")
	}
	if !bytes.Equal(payload, absurd) {
		t.Errorf("whole datagram must be treated as raw PCM, got %d bytes (want %d)",
			len(payload), len(absurd))
	}
	if !ts.Equal(now) {
		t.Errorf("ts = %v, want receive time %v", ts, now)
	}
}

// TestParseSniffRejects covers the remaining oracle sniff-rejection paths:
// non-finite floats (math.isfinite), floats below MIN_PLAUSIBLE_EPOCH,
// floats beyond now+MAX_FUTURE_SKEW_SECONDS, and datagrams shorter than the
// 8-byte prefix (the oracle skips sniffing entirely for len(data) < 8).
func TestParseSniffRejects(t *testing.T) {
	now := time.Unix(1700000005, 0)
	cases := []struct {
		name string
		data []byte
	}{
		{"nan prefix", append(prefix(math.NaN()), pcm...)},
		{"+inf prefix", append(prefix(math.Inf(1)), pcm...)},
		{"-inf prefix", append(prefix(math.Inf(-1)), pcm...)},
		{"below min plausible epoch", append(prefix(1_499_999_999.0), pcm...)},
		{"future beyond skew window", append(prefix(1700000306.0), pcm...)},
		{"shorter than prefix", []byte{0x00, 0x01, 0x02}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			payload, ts, ok := ParseAudioPacket(tc.data, now)
			if !ok {
				t.Fatal("datagram rejected; want raw-PCM acceptance")
			}
			if !bytes.Equal(payload, tc.data) {
				t.Errorf("sniff failure must keep the whole datagram raw")
			}
			if !ts.Equal(now) {
				t.Errorf("ts = %v, want receive time %v", ts, now)
			}
		})
	}
}

// TestParseMinEpochBoundaryIsAcceptedAndClamped pins the inclusive lower
// bound (Python: MIN_PLAUSIBLE_EPOCH <= candidate): exactly 1.5e9 is
// plausible, so the prefix is stripped — and, being years old, clamped to
// receive time.
func TestParseMinEpochBoundaryIsAcceptedAndClamped(t *testing.T) {
	now := time.Unix(1700000005, 0)
	data := append(prefix(MinPlausibleEpoch), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("prefix at MIN_PLAUSIBLE_EPOCH rejected; want acceptance")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	if !ts.Equal(now) {
		t.Errorf("ts = %v, want stale-clamped receive time %v", ts, now)
	}
}

// TestParseFutureSkewBoundaryIsInclusive pins the inclusive upper bound
// (Python: candidate <= time.time() + MAX_FUTURE_SKEW_SECONDS): exactly
// now+300s is still accepted as a prefix timestamp (and, being in the
// future, not stale).
func TestParseFutureSkewBoundaryIsInclusive(t *testing.T) {
	now := time.Unix(1700000000, 0)
	data := append(prefix(1700000300.0), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("prefix at now+MAX_FUTURE_SKEW_SECONDS rejected; want acceptance")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	want := time.Unix(1700000300, 0)
	if !ts.Equal(want) {
		t.Errorf("ts = %v, want %v", ts, want)
	}
}

// TestParseStalePlausibleTimestampIsClampedToReceiveTime mirrors
// test_stale_plausible_timestamp_is_clamped_to_receive_time with a
// controlled clock: the prefix is 11s old (> STALE_CLAMP_SECONDS), so ts is
// clamped to receive time exactly.
func TestParseStalePlausibleTimestampIsClampedToReceiveTime(t *testing.T) {
	now := time.Unix(1700000011, 0)
	data := append(prefix(1700000000.0), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected a stale-prefixed datagram")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	if !ts.Equal(now) {
		t.Errorf("ts = %v, want clamped receive time %v", ts, now)
	}
}

// TestParseStaleBoundaryTenSecondsIsNotClamped pins the strict comparison
// (Python: total_seconds() > STALE_CLAMP_SECONDS): exactly 10s old is NOT
// stale.
func TestParseStaleBoundaryTenSecondsIsNotClamped(t *testing.T) {
	now := time.Unix(1700000010, 0)
	data := append(prefix(1700000000.0), pcm...)
	_, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected a 10s-old datagram")
	}
	want := time.Unix(1700000000, 0)
	if !ts.Equal(want) {
		t.Errorf("ts = %v, want unclamped prefix timestamp %v", ts, want)
	}
}

// TestParseStaleRealTimeIsClamped mirrors the oracle's wall-clock variant
// (ts = time.time() - 3600).
func TestParseStaleRealTimeIsClamped(t *testing.T) {
	now := time.Now()
	data := append(prefix(float64(now.Unix())-3600), pcm...)
	payload, ts, ok := ParseAudioPacket(data, now)
	if !ok {
		t.Fatal("ParseAudioPacket rejected an hour-old datagram")
	}
	if !bytes.Equal(payload, pcm) {
		t.Errorf("payload != PCM after 8-byte prefix strip")
	}
	if !ts.Equal(now) {
		t.Errorf("ts = %v, want clamped receive time %v", ts, now)
	}
}

// TestParseEmptyDatagramIsRejected covers the oracle's empty-payload guard
// (Python: "if not data: return None"). The oracle test exercises it through
// the service (test_empty_datagram_is_rejected); the parse-level guard is
// pinned here and the service-level rejection in service_test.go.
func TestParseEmptyDatagramIsRejected(t *testing.T) {
	now := time.Now()
	for _, data := range [][]byte{nil, {}} {
		payload, ts, ok := ParseAudioPacket(data, now)
		if ok {
			t.Errorf("empty datagram accepted; want rejection")
		}
		if payload != nil {
			t.Errorf("payload = %v, want nil on rejection", payload)
		}
		if !ts.IsZero() {
			t.Errorf("ts = %v, want zero time on rejection", ts)
		}
	}
}

// TestParsePrefixOnlyIsRejected pins the oracle's "timestamp only, no audio"
// guard: a plausible 8-byte prefix with an empty remainder is rejected
// (Python: "if not payload: return None").
func TestParsePrefixOnlyIsRejected(t *testing.T) {
	now := time.Now()
	data := prefix(float64(now.Unix())) // plausible against any sane now
	payload, ts, ok := ParseAudioPacket(data, now)
	if ok {
		t.Errorf("prefix-only datagram accepted; want rejection")
	}
	if payload != nil {
		t.Errorf("payload = %v, want nil on rejection", payload)
	}
	if !ts.IsZero() {
		t.Errorf("ts = %v, want zero time on rejection", ts)
	}
}
