#!/usr/bin/env python3
"""Dump openwakeword oracle scores for the Go score-parity harness.

Runs the REAL openwakeword Model (the Python oracle) over every fixture in
test_assets/audio/wakeword/*.wav, feeding it exactly the 2560-byte (1280
sample, 80 ms) windows the Go Scorer consumes, and writes
internal/wakeword/testdata/parity_scores.json:

    {"fixtures": {"<name>": {"chunks": [{"score": f}, ...], "max_score": f}},
     "threshold": 0.5}

Each fixture gets a FRESH Model instance: the oracle Model is stateful
(prediction buffer + AudioFeatures frontend), so a fresh instance per
fixture matches the fresh Go Scorer the parity test builds per fixture.
Windows are fed one predict() call per 80 ms window (streaming, identical
to Go's Process contract); trailing partial samples are dropped, matching
Go's byte-buffer semantics.

Run from the repo root with the project venv (openwakeword is installed
there; the system python3 will NOT have it):

    .venv/bin/python scripts/dump_wakeword_scores.py

The generated JSON is small and committed; regenerate it only when the
fixtures or the model change.
"""

import json
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
    from openwakeword.model import Model
except ImportError as exc:  # pragma: no cover - environment guard
    sys.exit(
        "dump_wakeword_scores.py needs openwakeword + numpy: run it with the "
        f"project venv, e.g. '.venv/bin/python scripts/dump_wakeword_scores.py' "
        f"(import error: {exc})"
    )

MODEL_PATH = REPO_ROOT / "models" / "wakeword" / "hey_jarvis_v0.1.onnx"
FIXTURE_DIR = REPO_ROOT / "test_assets" / "audio" / "wakeword"
OUT_PATH = REPO_ROOT / "internal" / "wakeword" / "testdata" / "parity_scores.json"

THRESHOLD = 0.5  # the parity test's trigger threshold (plan-pinned)
WINDOW_SAMPLES = 1280  # 80 ms at 16 kHz - openwakeword's inference window
WINDOW_BYTES = WINDOW_SAMPLES * 2  # PCM16LE


def load_pcm16(path: Path) -> np.ndarray:
    with wave.open(str(path), mode="rb") as f:
        if f.getframerate() != 16000 or f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError(
                f"{path.name}: expected 16 kHz mono 16-bit WAV, got "
                f"{f.getframerate()} Hz {f.getnchannels()}ch {f.getsampwidth() * 8}-bit"
            )
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)


def main() -> None:
    if not MODEL_PATH.exists():
        sys.exit(f"wakeword model not found at {MODEL_PATH}; run scripts/fetch_models.sh")
    fixtures = sorted(FIXTURE_DIR.glob("*.wav"))
    if not fixtures:
        sys.exit(f"no WAV fixtures found in {FIXTURE_DIR}")

    result = {"fixtures": {}, "threshold": THRESHOLD}
    for fx in fixtures:
        data = load_pcm16(fx)
        # Suppress onnxruntime's environmental noise (e.g. missing CUDA
        # provider), exactly like the oracle service does at model load.
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = Model(wakeword_model_paths=[str(MODEL_PATH)])

        n_windows = len(data) // WINDOW_SAMPLES
        chunks = []
        for i in range(n_windows):
            window = data[i * WINDOW_SAMPLES : (i + 1) * WINDOW_SAMPLES]
            predictions = model.predict(window)
            score = float(max(predictions.values())) if predictions else 0.0
            chunks.append({"score": score})
        max_score = max((c["score"] for c in chunks), default=0.0)
        result["fixtures"][fx.stem] = {"chunks": chunks, "max_score": max_score}
        print(f"{fx.stem}: {n_windows} windows, max_score={max_score:.4f}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()