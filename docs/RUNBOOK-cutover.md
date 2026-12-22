# Cutover Runbook — Python Oracle → Go Audio Server

Procedure for building, running and verifying the Go audio server
(`cmd/audio-server`) after the cutover from the Python oracle
(`src/audio_server`). The oracle is **removed** (commit `7fbda6b`, on top of
pre-removal commit `cd059d8`); if the cutover must be undone, step 8 covers
rollback.

All commands run from the **repo root** on the cutover machine. The model
paths (`models/wakeword/hey_jarvis_v0.1.onnx`, `models/vad/silero_vad.onnx`,
`models/speaker/resemblyzer.onnx`) are CWD-relative hardcoded vars in
`internal/server/server.go` — they are NOT config keys, so the process **must**
run from the repo root.

---

## 1. Enter the dev shell

```bash
nix develop
```

Notes:

- First entry creates `.venv` (via `uv`) and installs `requirements.txt`.
  The venv is **tooling-only** now — the Go server needs no Python at
  runtime. It exists for `scripts/export_speaker_model.py` (step 2),
  `scripts/dump_wakeword_scores.py` and `scripts/fetch_models.sh`. It runs
  **Python 3.12.11** (uv's default interpreter) — NOT the flake's `python311`.
  Tooling invocations below use `.venv/bin/python` explicitly; the shell no
  longer activates the venv.
- The shell exports a sanitized `LD_LIBRARY_PATH` pointing at the flake's
  locked runtime libs (including alsa-lib). PortAudio-linked binaries load
  correctly inside it; do not append your own `LD_LIBRARY_PATH` entries.
- `nix build` / `nix develop` may print `warning: Git tree ... is dirty` while
  unrelated local files are uncommitted. Expected — warning only.

## 2. Stage the models

```bash
bash scripts/fetch_models.sh
```

(`fetch_models.sh` is NOT executable — invoke it with `bash`. It verifies by
size only.) It stages four files copied/extracted from `.venv` and PyPI:

| file | expected size |
|---|---|
| `models/wakeword/hey_jarvis_v0.1.onnx` | 1271370 B |
| `models/wakeword/melspectrogram.onnx` | 1087958 B |
| `models/wakeword/embedding_model.onnx` | 1328103 B |
| `models/vad/silero_vad.onnx` | 1250932 B |

**Then export the speaker model — `fetch_models.sh` does NOT stage it.**
Without this file the server starts, but speaker-ID is silently disabled and
`POST /api/enroll` answers 503 "speaker enrollment unavailable":

```bash
.venv/bin/python scripts/export_speaker_model.py
```

Needs `torch`/`resemblyzer`/`librosa`/`onnx` from `requirements.txt`; the
first run downloads the pretrained resemblyzer weights (network required) and
writes `models/speaker/resemblyzer.onnx` (~5875145 B). Optional parity check
against the reference resemblyzer `VoiceEncoder` (the pip package — not the
removed oracle):

```bash
.venv/bin/python scripts/export_speaker_model.py --verify \
    test_assets/audio/speakers/enrollment/speaker_a_enroll_01.wav
```

Confirm all five files:

```bash
ls -l models/wakeword/*.onnx models/vad/silero_vad.onnx models/speaker/resemblyzer.onnx
```

## 3. Clear any stale oracle process (if present)

The Python oracle is removed from the tree — there is no oracle to start or
restart. On a machine that ran the pre-removal code, an old oracle process
may still be alive and holding the ports:

```bash
pgrep -af audio_server        # find any stale pre-removal oracle PID
kill -INT <pid>               # graceful stop; the oracle exits 0
```

If nothing is listening, skip. The Go server binds the API port
(`127.0.0.1:8080`) and UDP port (`5005`) — only one audio server may run at
a time.

## 4. Build and start the Go server

```bash
nix build
./result/bin/audio-server --config config/config.yaml --microphone
```

- The packaged binary is portaudio-tagged (real microphone) and wrapped with
  `LD_LIBRARY_PATH` covering the locked runtime libs — onnxruntime is
  dlopen'ed lazily at first model load, so the wrapper is what makes
  `./result/bin/audio-server` work outside the dev shell.
- Development alternative inside the dev shell:
  `go run -tags portaudio ./cmd/audio-server --config config/config.yaml --microphone`.
- On startup the server sends **one** `GET /health` availability probe to the
  configured STT service (`service_with_fallback` mode). Do not send
  audio/transcription POSTs to the STT service as part of verification.
- Microphone device: the config leaves `microphone.device_index` unset →
  PortAudio's **default input**. On this machine that is the pipewire-routed
  device whose current source is the PDM digital mic; the ALC245 analog mic
  is also present. Note the ALSA host API rejects 16 kHz directly on the raw
  hw devices (`hw:1,0`, `hw:2,0` fail with "Invalid sample rate") — keep the
  default/pipewire device unless you have verified a specific index.
  `./result/bin/audio-server` links the same libs; enumerate devices with the
  hardware test (appendix) or the Go server's `/api/devices` after start.

> **Pitfall — an untagged `go run` silently degrades to the stub mic.** The
> microphone factory has two build variants: the real PortAudio mic
> (`portaudio && cgo`) and the untagged default (`internal/server/mic_stub.go`,
> whose factory errors). An untagged `go run` compiles the stub: the server
> still starts, but serves with NO microphone. Look for the startup ERROR
> `microphone input unavailable; microphone disabled, server continues without
> it`, and `/api/devices` shows the `microphone` device with
> `"ingress_ok":false` (on builds predating this note the device is missing
> from `/api/devices` entirely — the degradation was silent). Inside the dev
> shell `GOFLAGS` now carries `-tags=portaudio` (flake devShell), so the plain
> `go run ./cmd/audio-server ... --microphone` above works as-is; **outside**
> the dev shell you must pass `-tags portaudio` explicitly.

## 5. Verify the API

```bash
curl -s 127.0.0.1:8080/api/health
# expect: "status":"ok", components stt/udp/wakeword "ok",
#         "stt_mode":"service_with_fallback", "stt_service_available":true

curl -s 127.0.0.1:8080/api/devices
# expect (after the first mic frames, ~1 s): the "microphone" device with
# "ingress_ok":true and a negative audio_level_dbfs

curl -s 127.0.0.1:8080/api/speakers     # empty list (or 200 with profiles)
```

`stt_service_available:false` means the probe to the whisper service failed —
in `service_with_fallback` mode health still reports overall status
`degraded`, not `error`; check `components.stt`.

## 6. OWNER VOICE SMOKE SCRIPT — final proof of parity

With the server running from step 4 (terminal monitor visible):

1. Say **"Hey Jarvis"** clearly, at normal distance.
2. **Immediately** continue with a continuous sentence of **≥ 8 seconds**
   (e.g. describe what you did today — anything unbroken).
3. **Stop and stay silent.**

Pass criteria (all must hold):

- `wakeword_detected` appears in the terminal/`/api/events/history`
  **immediately** (within ~1 s of saying the phrase).
- `speech_detected` appears **~2 s after you stop speaking**
  (`endpointing.silence_threshold_seconds` default 2.0).
- That event's `transcription` contains the **full sentence — not truncated**.
  Compare against what you actually said; a transcript ending mid-sentence is
  a FAIL (the endpointing max-utterance/silence geometry regression this
  cutover exists to prevent).
- `/api/devices` shows the microphone `ingress_ok:true` with plausible
  audio levels throughout.

```bash
curl -s 127.0.0.1:8080/api/events/history   # newest-first events with transcriptions
```

If any criterion fails: do NOT proceed. Stop the Go server (SIGINT), follow
step 8 to roll back, and file the failure against the parity tests
(`internal/e2e`, `scripts/test.sh`).

## 7. Adjust or disable the LLM relay

> **Corrected 2026-12-13.** This step previously claimed `config/config.yaml`
> has **no `llm` block** and told the reader to append one. That was wrong:
> the shipped config enables the relay (`llm.enabled: true`,
> `llm.auto_send: true`) plus Hermes streaming delivery (`llm.stream_pieces:
> true`), so transcripts reach the agent from the first run — no enabling
> step is needed. Appending a second top-level
> `llm:` block as the old text instructed also **breaks startup** — see the
> warning below.

The shipped `config/config.yaml` carries this relay block:

```yaml
llm:
  enabled: true       # mounts POST /api/llm/chat; false → 503 "llm relay disabled"
  auto_send: true     # auto-forward each transcript to the relay (single in-flight)
  stream_pieces: true # deliver LOCKED words to Hermes as they are confirmed
  send_mode: steer    # batch | steer | cumulative — the streaming strategy (TUI: m)
  hermes:
    base_url: "http://127.0.0.1:8642/v1"  # or the Mac's mDNS name
    model: "hermes-agent"
    session_id: "audio-server-voice"
    timeout_seconds: 300
    env_file: "~/hermes.env"  # API_SERVER_KEY lives here — never in this file
  base_url: "http://127.0.0.1:1234/v1"
  model: ""           # empty = whatever model is loaded in LM Studio
```

What that means for the cutover verification:

- With `stream_pieces` on **and** a resolvable `API_SERVER_KEY` in
  `~/hermes.env` **and** a set `hermes.base_url`, confirmed speech is
  delivered to the Hermes agent mid-utterance (steer mode by default) and
  agent replies surface as `agent_reply` events. `GET /api/telemetry`
  reports per-exchange records and per-mode aggregates (route absent when
  streaming is off). Note: live partials require wyoming streaming STT
  (`stt.wyoming_url` set); without it, delivery degrades to
  final-transcript-only.
- If the key or `hermes.base_url` is missing, the server logs one warning
  (`Hermes streaming disabled; falling back to AutoSender path`) and every
  `speech_detected` transcript is **auto-sent** to LM Studio instead — one
  in-flight request at a time.
- LM Studio exposes only **3 inference slots** — never load-test the relay.

A **single** manual check against the running server confirms the relay
answers (do not repeat it in a loop):

```bash
curl -s -X POST 127.0.0.1:8080/api/llm/chat \
     -H 'Content-Type: application/json' \
     -d '{"text":"hello"}'
```

To disable the relay, **edit the existing block** and restart:

- `llm.enabled: false` — relay unmounted entirely; `POST /api/llm/chat`
  answers 503 "llm relay disabled" and nothing is auto-sent; or
- `llm.auto_send: false` — the endpoint stays mounted, but transcripts are
  no longer forwarded automatically.

> **WARNING — never append a SECOND top-level `llm:` block.** The config is
> parsed with yaml.v3, which hard-errors on duplicate mapping keys
> (verified empirically: `yaml: unmarshal errors: line 3: mapping key "llm"
> already defined at line 1`). `config.Load` then fails and the server will
> **not start**. Change the values inside the existing `llm:` block instead.

## 8. Rollback

The Python oracle has been **removed** (removal commit `7fbda6b`, plus
follow-ups `673a039`, `99b0926`, `536298f` and the README/runbook doc
commits on top). There is no oracle process to fall back to. Rollback means
restoring the removed code from git:

```bash
# Option A — revert the removal commits (oldest first):
git revert 7fbda6b 673a039 99b0926 536298f   # then the doc commits, if needed
#   and rebuild the venv before running the oracle:
#   rm -rf .venv && nix develop   (recreates .venv from the restored requirements.txt)

# Option B — check out the last commit that still contained the oracle:
git checkout cd059d8          # pre-removal HEAD (2026-12-12); detached HEAD
```

The last commit containing the full oracle + Python test suite is **`cd059d8`**
(`config: enable the LLM chat relay`). From there the oracle runs as before:

```bash
PYTHONPATH=src .venv/bin/python -m audio_server --config config/config.yaml --microphone
```

Stop the Go server with SIGINT (graceful: microphone → UDP → monitor →
orchestrator → HTTP) before starting either, since both bind the same ports.

---

## Appendix — test gates and packaging notes

- Default gate (tag-agnostic, race-enabled): `nix develop -c bash scripts/test.sh`.
- Hardware tests (real microphones, both tags required — `hardware` alone
  does not compile because `NewPortAudioMic` lives behind `portaudio && cgo`):

  ```bash
  RUN_HARDWARE_TESTS=1 nix develop -c go test -tags "hardware portaudio" ./internal/audio/ -v
  ```

  Skips cleanly without `RUN_HARDWARE_TESTS=1`; strict-fails when set.
- `nix build` check phase runs `go test ./...` in the sandbox; asset-dependent
  tests (real ONNX models, fixtures) skip cleanly because gitignored `models/`
  is not part of the package source.
- The packaged binary at `./result/bin/audio-server` needs no dev shell: the
  wrapper carries the locked runtime libraries (onnxruntime, portaudio,
  alsa-lib, libstdc++, zlib, libsndfile).
