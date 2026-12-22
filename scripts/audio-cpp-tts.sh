#!/usr/bin/env bash
#
# audio-cpp-tts.sh — start the audio.cpp Vulkan Supertonic TTS server
# (127.0.0.1:7799) and warm it so the first real utterance is fast.
#
# The server eagerly loads the model at startup (--model, no config ->
# lazy_load=false; weights are uploaded to the GPU before it listens).
# The warmup synthesis below additionally absorbs the first-inference
# Vulkan pipeline compile (the residual ~1-10 s cold-start cost, worst
# case after a Mesa/driver update wipes ~/.cache/mesa_shader_cache), so
# the first [SAY] runs fully warm.
#
# Deliberately NOT used: --ui-management (gates /v1/models/load — eager
# load already covers weights, and the flag exposes extra management
# endpoints) and --idle-unload-ms (default 0 = disabled; setting it would
# re-trigger slow lazy reloads mid-session).
#
# Env overrides: AUDIOCPP_DIR, AUDIOCPP_MODEL, AUDIOCPP_PORT, AUDIOCPP_LOG,
# AUDIOCPP_READY_TIMEOUT_S. Nix store lib paths must stay in sync with the
# config/config.yaml tts-section comment.
#
# Usage: ./scripts/audio-cpp-tts.sh   (stays in the foreground; Ctrl-C
# stops the server; `bash scripts/audio-cpp-tts.sh` works too)

set -euo pipefail

INSTALL_DIR="${AUDIOCPP_DIR:-$HOME/.local/share/audio.cpp/v0.9.8-vulkan}"
MODEL="${AUDIOCPP_MODEL:-$HOME/.local/share/audio.cpp/models/Supertonic-3-GGUF/supertonic-3-orig.gguf}"
PORT="${AUDIOCPP_PORT:-7799}"
LOG="${AUDIOCPP_LOG:-/tmp/audiocpp-serve.log}"
READY_TIMEOUT_S="${AUDIOCPP_READY_TIMEOUT_S:-120}"
BASE="http://127.0.0.1:$PORT"

cd "$INSTALL_DIR"
LD_LIBRARY_PATH="/nix/store/lk4614327cn1h9z3m6cvnls95n13m1cj-vulkan-loader-1.4.357.0/lib:/nix/store/7a2cjhcgzyym5zaz6m4fksw47qvm150w-gcc-16.2.0-lib/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
VK_ICD_FILENAMES=/run/opengl-driver/share/vulkan/icd.d/radeon_icd.x86_64.json \
  ./audiocpp_server --backend vulkan --host 127.0.0.1 --port "$PORT" --no-ui \
    --model "$MODEL" --family supertonic --log >>"$LOG" 2>&1 &
server_pid=$!

cleanup() { kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# 1) Wait for /health. The server binds only AFTER the eager model load,
#    so health == weights resident. Fail fast if the process died (e.g.
#    the port is already in use by another instance).
ready=0
for ((i = 0; i < READY_TIMEOUT_S; i++)); do
  kill -0 "$server_pid" 2>/dev/null || { echo "audio.cpp server exited during startup; see $LOG" >&2; exit 1; }
  if curl -fsS -o /dev/null --max-time 2 "$BASE/health" 2>/dev/null; then ready=1; break; fi
  sleep 1
done
[ "$ready" = 1 ] || { echo "audio.cpp server not healthy after ${READY_TIMEOUT_S}s; see $LOG" >&2; exit 1; }

# 2) One warmup synthesis: compiles the first-run Vulkan pipelines and
#    fills the style cache. Shape verified live (HTTP 200 RIFF/WAVE).
#    num_inference_steps matches production (8); a tiny Finnish text warms
#    the same language/voice path. Body-free errors: status only.
if ! curl -fsS -o /dev/null --max-time 60 -H 'Content-Type: application/json' \
     -d '{"model":"supertonic","input":"testi","voice":"F1","language":"fi","num_inference_steps":8,"response_format":"wav"}' \
     "$BASE/v1/audio/speech"; then
  echo "warmup synthesis failed (see $LOG); server is up but cold" >&2
  # non-fatal: server is ready, first utterance may be slow
fi

echo "audio.cpp TTS ready on $BASE (log: $LOG)"
wait "$server_pid"