"""Export the resemblyzer embed_utterance path to ONNX for the Go voice-id service.

Task 10 stretch. The oracle embedder (src/audio_server/services/voice_id.py)
wraps ``resemblyzer.VoiceEncoder.embed_utterance``; this script re-implements
that exact path as a traceable torch module and exports it to
``models/speaker/resemblyzer.onnx``:

    waveform [1, 128000] float32 (PCM16 samples / 32768, truncated or
    tiled to 8 s = 128000 samples @ 16 kHz — tiling, not zero-padding,
    because measured zero-padding of the short (< 8 s) enrollment clips
    floods the partials with silence and destroys discriminability; see
    the Task 10 report escalation note)
      -> librosa-compatible mel spectrogram (n_fft=400, hop=160, n_mels=40,
         power=2, center=True reflect-pad, periodic hann, slaney filterbank)
      -> the 9 partial slices of embed_utterance(rate=1.3, min_coverage=0.75)
         (computed once here and baked in as constants — for the pinned
         128000-sample input the mel has 801 frames and the last slice ends
         at frame 776, so no out-of-range gather and no wav padding is needed)
      -> resemblyzer LSTM (3 layers, hidden 256) + linear + relu
      -> per-partial L2 norm, mean over partials, final L2 norm
      -> embedding [1, 256]

Behaviour parity with the oracle is the target, not identical scores (the
STFT goes through torch's FFT rather than numpy's, so expect ~1e-4-level
float differences). ``--verify`` compares the ONNX session against the live
``VoiceEncoder.embed_utterance`` on the same tile-padded clips and reports the
max abs difference and cosine between the two embeddings.

Usage (from the repo root, inside ``nix develop``):
    .venv/bin/python scripts/export_speaker_model.py
    .venv/bin/python scripts/export_speaker_model.py --verify \
        test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "models" / "speaker" / "resemblyzer.onnx"

# Pinned by the brief: 8 s @ 16 kHz.
N_SAMPLES = 128000
SAMPLE_RATE = 16000

# resemblyzer hparams (mirrors the installed package's defaults).
N_FFT = int(SAMPLE_RATE * 25 / 1000)  # mel_window_length = 25 ms -> 400
HOP_LENGTH = int(SAMPLE_RATE * 10 / 1000)  # mel_window_step = 10 ms -> 160
N_MELS = 40
PARTIALS_N_FRAMES = 160
RATE = 1.3
MIN_COVERAGE = 0.75
EMBEDDING_SIZE = 256


class SpeakerEmbedder(nn.Module):
    """Traceable re-implementation of VoiceEncoder.embed_utterance."""

    def __init__(self, encoder: nn.Module, mel_filter: np.ndarray, slice_starts: list[int]):
        super().__init__()
        self.lstm = encoder.lstm
        self.linear = encoder.linear
        self.relu = encoder.relu
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True))
        self.register_buffer(
            "mel_filter", torch.from_numpy(np.ascontiguousarray(mel_filter, dtype=np.float32))
        )
        self.slice_starts = list(slice_starts)  # python ints: baked as constants

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: [1, N_SAMPLES] float32, already scaled by 1/32768."""
        spec = torch.stft(
            waveform,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window=self.window,
            center=True,
            pad_mode="reflect",
            return_complex=False,
        )  # [1, F, T, 2]
        mag_sq = spec[..., 0] ** 2 + spec[..., 1] ** 2  # [1, F, T] (power=2.0)
        mel = torch.matmul(self.mel_filter, mag_sq)  # [1, n_mels, T]
        mel = mel.squeeze(0).transpose(0, 1)  # [T, n_mels]

        parts = torch.stack(
            [mel[start : start + PARTIALS_N_FRAMES] for start in self.slice_starts]
        )  # [P, 160, n_mels]

        _, (hidden, _) = self.lstm(parts)
        emb = torch.relu(self.linear(hidden[-1]))  # [P, E]
        emb = emb / emb.norm(dim=1, keepdim=True)
        raw = emb.mean(dim=0)  # [E]
        return (raw / raw.norm()).unsqueeze(0)  # [1, E]


def build_module():
    """Load the pretrained VoiceEncoder and bake the pinned slice geometry."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from resemblyzer import VoiceEncoder

    encoder = VoiceEncoder(device=torch.device("cpu"), verbose=False)

    import librosa

    mel_filter = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS
    ).astype(np.float32)  # [n_mels, 1 + n_fft/2]

    # The oracle pads the wav to wav_slices[-1].stop before the mel; for the
    # pinned 128000-sample input that stop is 124160 < 128000, so the input
    # is never padded and the slices are pure constants.
    _, mel_slices = VoiceEncoder.compute_partial_slices(N_SAMPLES, RATE, MIN_COVERAGE)
    starts = [int(s.start) for s in mel_slices]
    assert all(s.stop <= N_SAMPLES * 2 // HOP_LENGTH + 1 for s in mel_slices), (
        "slice geometry drifted from the pinned 128000-sample input"
    )

    module = SpeakerEmbedder(encoder, mel_filter, starts)
    module.eval()
    return module, starts


def export(module: nn.Module, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, N_SAMPLES, dtype=torch.float32)
    torch.onnx.export(
        module,
        dummy,
        str(output_path),
        dynamo=True,
        input_names=["waveform"],
        output_names=["embedding"],
    )
    inline_external_data(output_path)
    print(f"exported {output_path}")


def inline_external_data(path: Path) -> None:
    """Re-save the export with weights inline, dropping the sibling .onnx.data.

    The dynamo exporter writes initializers to a sidecar external-data file;
    the Go binding (onnxruntime_go) loads the model from an in-memory buffer,
    where ORT cannot resolve relative external-data paths. The model is only
    a few MB, so inlining is safe (protobuf's 2 GB limit is nowhere in sight).
    """
    import onnx

    model = onnx.load(str(path), load_external_data=True)
    onnx.save(model, str(path), save_as_external_data=False)
    data_path = path.with_suffix(".onnx.data")
    if data_path.exists():
        data_path.unlink()


def verify(module: nn.Module, output_path: Path, wav_paths: list[Path]) -> int:
    """Compare the ONNX session against the live embed_utterance path."""
    import onnxruntime as ort
    import wave

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from resemblyzer import VoiceEncoder

    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    encoder = VoiceEncoder(device=torch.device("cpu"), verbose=False)

    failures = 0
    for path in wav_paths:
        with wave.open(str(path), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
        # Production input construction (mirrors the Go ONNXEmbedder.Embed):
        # truncate long clips, TILE short clips to the pinned 8 s width.
        # Zero-padding was measured to destroy short-clip discriminability
        # (see the Task 10 report escalation note).
        if len(samples) >= N_SAMPLES:
            pcm = samples[:N_SAMPLES]
        else:
            reps = -(-N_SAMPLES // len(samples))
            pcm = np.tile(samples, reps)[:N_SAMPLES]
        waveform = (pcm.astype(np.float32) / 32768.0).reshape(1, N_SAMPLES)

        oracle = encoder.embed_utterance(waveform[0])
        (onnx_emb,) = session.run(None, {"waveform": waveform})[0]

        diff = float(np.max(np.abs(oracle - onnx_emb)))
        cos = float(
            np.dot(oracle, onnx_emb) / (np.linalg.norm(oracle) * np.linalg.norm(onnx_emb))
        )
        status = "OK" if cos >= 0.999 else "MISMATCH"
        if cos < 0.999:
            failures += 1
        print(f"{path.name}: max|diff|={diff:.2e} cos={cos:.6f} {status}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--verify",
        type=Path,
        nargs="*",
        default=[],
        metavar="WAV",
        help="wav clips to compare ONNX output against the live resemblyzer path",
    )
    args = parser.parse_args()

    torch.manual_seed(0)
    module, starts = build_module()
    print(f"partial slice starts: {starts}")
    export(module, args.output)

    if args.verify:
        failures = verify(module, args.output, args.verify)
        if failures:
            print(f"{failures} clip(s) failed parity verification", file=sys.stderr)
            return 1
        print("parity verification passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())