#!/usr/bin/env python3
"""Generate the long-utterance fixture for the Go e2e replay acceptance test
(internal/e2e/replay_test.go, Task 16).

Concatenates — stdlib `wave` only, output canonical 16 kHz mono PCM16:

    test_assets/audio/wakeword/speaker_a_positive_01.wav  ("Hey Jarvis, ...")
  + GAP_SECONDS of synthesized silence
  + test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav
  + TAIL_SECONDS of synthesized silence

The two clips carry only ~6.5 s of real speech between them, and the clips
are surrounded by room tone that the real silero VAD classifies as silence.
The span >= 8 s contract therefore FORCES a wide join: the speech-to-speech
gap must land in [~1.5, 2.0) s — wide enough that the captured utterance
spans 8+ s of audio, narrow enough that the endpoint machine's 2.0 s silence
threshold does not close it early (the very truncation this task proves is
fixed). Both clips are trimmed around their measured speech envelope
(10 ms RMS windows, threshold SPEECH_RMS_THRESHOLD tuned to track silero):
the positive clip keeps KEEP_POS_TAIL seconds past its last speech, the
enrollment clip is head-trimmed to first-speech minus PAD_HEAD_SECONDS, and
GAP_SECONDS (<= 0.3) of synthesized silence bridges them.

The tail silence exists because the endpoint machine only closes an utterance
when Add() is called with a silence run >= silence_threshold_seconds (2.0 s):
without synthesized tail, the fixture would simply end mid-capture. TAIL_SECONDS
exceeds 2.0 s with margin so the close always lands inside the fixture even if
the real VAD classifies some quiet room tone as speech.

The script verifies its own geometry contract (gap < 2.0 s, speech span
>= 8.0 s — the span behind the >= 8 s post-audio assertion) and exits
non-zero on violation. It NEVER touches test_assets/audio/manifest.yaml or any
existing fixture (the Python oracle pins 15 fixtures there).

Usage (from the repo root):
    .venv/bin/python scripts/make_long_fixture.py
"""

import array
import math
import os
import wave

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POSITIVE = os.path.join(REPO_ROOT, "test_assets/audio/wakeword/speaker_a_positive_01.wav")
ENROLL = os.path.join(REPO_ROOT, "test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav")
OUTPUT = os.path.join(REPO_ROOT, "test_assets/endpointing/speaker_a_long_01.wav")

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # PCM16
CHANNELS = 1
BYTES_PER_SECOND = SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH  # 32000

WINDOW = SAMPLE_RATE // 100        # 10 ms analysis windows

# SPEECH_RMS_THRESHOLD 500 empirically tracks the real silero VAD envelope on
# these clips (measured 2026-12-11: silero speech 0.768-2.816 / 1.162-5.610
# vs RMS-thr500 0.78-2.75 / 1.16-5.47). Room tone (~RMS 200-300) is silence
# to silero, so a lower threshold would misplace the joins.
SPEECH_RMS_THRESHOLD = 500.0

# Join geometry. The two clips carry ~6.5 s of real speech between them, so
# the span >= 8 s contract FORCES a wide join: the speech-to-speech gap must
# land in [~1.5, 2.0) s — wide enough to reach an 8 s span, narrow enough
# that the 2.0 s silence threshold does not close the utterance early.
KEEP_POS_TAIL_SECONDS = 1.3        # positive clip: keep this much past its last speech
PAD_HEAD_SECONDS = 0.2             # enrollment clip: keep this much before its first speech
GAP_SECONDS = 0.3                  # synthesized silence between the clips (<= 0.3, brief-pinned)
TAIL_SECONDS = 2.3                 # synthesized trailing silence (> 2.0 s close threshold)

SILENCE_THRESHOLD_SECONDS = 2.0    # endpointing.silence_threshold_seconds (oracle default)
MIN_SPAN_SECONDS = 8.0             # the >= 8 s post-audio assertion's audio-time floor


def read_pcm(path):
    """Read a WAV as (pcm_bytes, sample_rate); enforce the audio invariant."""
    with wave.open(path, "rb") as w:
        if w.getframerate() != SAMPLE_RATE:
            raise SystemExit(f"{path}: sample rate {w.getframerate()}, want {SAMPLE_RATE}")
        if w.getnchannels() != CHANNELS:
            raise SystemExit(f"{path}: {w.getnchannels()} channels, want {CHANNELS}")
        if w.getsampwidth() != SAMPLE_WIDTH:
            raise SystemExit(f"{path}: sample width {w.getsampwidth()}, want {SAMPLE_WIDTH}")
        return w.readframes(w.getnframes())


def rms_profile(pcm):
    """Per-WINDOW RMS of a PCM16LE buffer."""
    samples = array.array("h")
    samples.frombytes(pcm)
    profile = []
    for start in range(0, len(samples) - WINDOW + 1, WINDOW):
        window = samples[start : start + WINDOW]
        profile.append(math.sqrt(sum(s * s for s in window) / len(window)))
    return profile


def speech_bounds(pcm):
    """(first_active_seconds, last_active_end_seconds) at the threshold."""
    profile = rms_profile(pcm)
    active = [i for i, rms in enumerate(profile) if rms >= SPEECH_RMS_THRESHOLD]
    if not active:
        raise SystemExit("no speech-like windows found; threshold is wrong")
    return active[0] * WINDOW / SAMPLE_RATE, (active[-1] + 1) * WINDOW / SAMPLE_RATE


def main():
    pos_pcm = read_pcm(POSITIVE)
    enroll_pcm = read_pcm(ENROLL)

    pos_first, pos_last = speech_bounds(pos_pcm)
    enroll_first, enroll_last = speech_bounds(enroll_pcm)

    # Trim around the measured speech envelope: keep KEEP_POS_TAIL past the
    # positive speech (the span contract needs the wide join) and PAD_HEAD
    # before the enrollment speech. All offsets are BYTES (2 bytes/sample);
    # sec_to_bytes rounds to whole samples.
    def sec_to_bytes(sec):
        b = int(sec * BYTES_PER_SECOND)
        return b - b % 2

    pos_trim_end = min(len(pos_pcm), sec_to_bytes(pos_last + KEEP_POS_TAIL_SECONDS))
    enroll_start = min(len(enroll_pcm), max(0, sec_to_bytes(enroll_first - PAD_HEAD_SECONDS)))
    enroll_trimmed = enroll_pcm[enroll_start:]

    gap_bytes = sec_to_bytes(GAP_SECONDS)
    tail_bytes = sec_to_bytes(TAIL_SECONDS)

    out_pcm = (pos_pcm[:pos_trim_end] + b"\x00" * gap_bytes
               + enroll_trimmed + b"\x00" * tail_bytes)

    # Geometry contract — the same measurements the e2e relies on.
    pos_trim_end_s = pos_trim_end / BYTES_PER_SECOND
    enroll_start_s = enroll_start / BYTES_PER_SECOND
    # Speech-to-speech gap in absolute fixture time: the kept pad after the
    # positive speech, the synthesized gap, the kept pad before enrollment speech.
    speech_gap = (pos_trim_end_s - pos_last) + GAP_SECONDS + (enroll_first - enroll_start_s)
    # First speech start .. last speech end, enrollment offsets shifted into
    # absolute fixture time.
    span = (pos_trim_end_s + GAP_SECONDS + (enroll_last - enroll_start_s)) - pos_first

    if speech_gap >= SILENCE_THRESHOLD_SECONDS:
        raise SystemExit(
            f"geometry violation: speech gap {speech_gap:.3f}s >= "
            f"{SILENCE_THRESHOLD_SECONDS}s silence threshold"
        )
    if span < MIN_SPAN_SECONDS:
        raise SystemExit(f"geometry violation: speech span {span:.3f}s < {MIN_SPAN_SECONDS}s")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with wave.open(OUTPUT, "wb") as w:
        w.setnchannels(CHANNELS)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(out_pcm)

    duration = len(out_pcm) / BYTES_PER_SECOND
    print(f"wrote {os.path.relpath(OUTPUT, REPO_ROOT)}")
    print(f"  duration:        {duration:.3f}s ({len(out_pcm)} bytes)")
    print(f"  positive speech: {pos_first:.3f}s .. {pos_last:.3f}s (kept .. {pos_trim_end_s:.3f}s)")
    print(f"  enrollment:      speech {enroll_first:.3f}s .. {enroll_last:.3f}s, kept from {enroll_start_s:.3f}s")
    print(f"  speech gap:      {speech_gap:.3f}s (< {SILENCE_THRESHOLD_SECONDS}s — VAD bridges it)")
    print(f"  speech span:     {span:.3f}s (>= {MIN_SPAN_SECONDS}s)")
    print(f"  tail silence:    {TAIL_SECONDS}s (> {SILENCE_THRESHOLD_SECONDS}s close threshold)")


if __name__ == "__main__":
    main()
