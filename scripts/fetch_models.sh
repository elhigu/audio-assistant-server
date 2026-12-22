#!/usr/bin/env bash
#
# fetch_models.sh — stage the model files the Go audio server needs.
#
#   models/wakeword/hey_jarvis_v0.1.onnx  (copied from the openwakeword
#                                          package inside .venv)
#   models/wakeword/melspectrogram.onnx   (same source: the openwakeword mel
#   models/wakeword/embedding_model.onnx  frontend the Go scorer runs)
#   models/vad/silero_vad.onnx            (extracted from the silero-vad 6.3
#                                          wheel, downloaded from PyPI)
#
# Idempotent: a file already present at its expected size is left alone (no
# re-download, no clobbering copy); anything else is (re)fetched and verified.
# Exits non-zero on any failure. models/ is gitignored.
#
# Usage: bash scripts/fetch_models.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

WAKEWORD_RES_GLOB='.venv/lib/python*/site-packages/openwakeword/resources/models'
WAKEWORD_SIZE=1271370
# The Go wakeword scorer reproduces openwakeword's AudioFeatures frontend by
# running the same two ONNX models the Python preprocessor uses: the mel
# spectrogram extractor and the speech-embedding network.
FRONTEND_MODELS=(
	'melspectrogram.onnx:1087958'
	'embedding_model.onnx:1328103'
)

SILERO_URL='https://files.pythonhosted.org/packages/45/e4/5b8e7edbd7dd64c56a5f2b6794cef3479a9cf6953cd369386a94e5a45f21/silero_vad-6.3-py3-none-any.whl'
SILERO_PYPI_JSON='https://pypi.org/pypi/silero-vad/json'
SILERO_VERSION='6.3'
SILERO_WHEEL_MEMBER='silero_vad/data/silero_vad_16k_op15.onnx'
SILERO_DEST='models/vad/silero_vad.onnx'
SILERO_SIZE=1250932

fail() {
	echo "fetch_models.sh: ERROR: $*" >&2
	exit 1
}

file_size() {
	# Print the size of $1 in bytes, or 0 when the file does not exist.
	if [ -f "$1" ]; then
		stat -c %s "$1"
	else
		echo 0
	fi
}

command -v python3 >/dev/null 2>&1 || fail "python3 is required (for wheel extraction) but not on PATH"

mkdir -p models/wakeword models/vad

# ---------------------------------------------------------------------------
# (a) Wakeword models: copy from the openwakeword package inside .venv —
#     the hey_jarvis scorer model plus the mel frontend models
#     (melspectrogram + embedding) that the Go port runs.
# ---------------------------------------------------------------------------
stage_wakeword_model() {
	# stage_wakeword_model <filename> <expected_size_bytes>
	local name="$1" want_size="$2"
	local dest="models/wakeword/$name"
	if [ "$(file_size "$dest")" -eq "$want_size" ]; then
		echo "wakeword: $dest present at expected size ($want_size B) — leaving as-is"
		return 0
	fi
	local src=""
	for candidate in $WAKEWORD_RES_GLOB/"$name"; do
		if [ -f "$candidate" ]; then
			src="$candidate"
			break
		fi
	done
	[ -n "$src" ] || fail "model $name not found under $WAKEWORD_RES_GLOB — is .venv set up (uv pip install -r requirements.txt)?"
	[ "$(file_size "$src")" -eq "$want_size" ] || fail "$name source $src has unexpected size $(file_size "$src"), want $want_size"
	cp "$src" "$dest.tmp"
	mv "$dest.tmp" "$dest"
	echo "wakeword: copied $src -> $dest"
	[ "$(file_size "$dest")" -eq "$want_size" ] || fail "verification failed: $dest is $(file_size "$dest") B, want $want_size B"
}

stage_wakeword_model hey_jarvis_v0.1.onnx "$WAKEWORD_SIZE"
for entry in "${FRONTEND_MODELS[@]}"; do
	stage_wakeword_model "${entry%%:*}" "${entry##*:}"
done

# ---------------------------------------------------------------------------
# (b) Silero VAD model: download the silero-vad 6.3 wheel and extract the
#     16k op15 ONNX export. python3 handles both download (urllib) and
#     extraction (zipfile).
# ---------------------------------------------------------------------------
SILERO_STATUS="skipped"
if [ "$(file_size "$SILERO_DEST")" -eq "$SILERO_SIZE" ]; then
	SILERO_STATUS="already present"
	echo "silero: $SILERO_DEST present at expected size ($SILERO_SIZE B) — skipping download"
else
	tmpdir="$(mktemp -d)"
	trap 'rm -rf "$tmpdir"' EXIT

	wheel="$tmpdir/silero_vad.whl"

	download_url="$SILERO_URL"
	if ! python3 -c '
import sys, urllib.request
url, dest = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "fetch_models.sh"})
with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
    f.write(r.read())
' "$download_url" "$wheel" 2>"$tmpdir/download.err"; then
		echo "silero: pinned wheel URL failed ($(tr -d '\n' <"$tmpdir/download.err" | head -c 200)); resolving $SILERO_VERSION via PyPI JSON API..." >&2
		download_url="$(python3 -c '
import json, sys, urllib.request
version = sys.argv[1]
data = json.load(urllib.request.urlopen("https://pypi.org/pypi/silero-vad/json", timeout=60))
for f in data["releases"].get(version, []):
    if f["filename"].endswith("-py3-none-any.whl"):
        print(f["url"])
        break
' "$SILERO_VERSION")" || fail "could not resolve silero-vad $SILERO_VERSION wheel URL from $SILERO_PYPI_JSON"
		[ -n "$download_url" ] || fail "no py3-none-any wheel for silero-vad $SILERO_VERSION in $SILERO_PYPI_JSON"
		python3 -c '
import sys, urllib.request
url, dest = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "fetch_models.sh"})
with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
    f.write(r.read())
' "$download_url" "$wheel" || fail "wheel download failed from resolved URL $download_url"
	fi

	python3 -c '
import sys, zipfile
wheel, member, dest = sys.argv[1], sys.argv[2], sys.argv[3]
with zipfile.ZipFile(wheel) as z:
    with z.open(member) as src, open(dest, "wb") as out:
        out.write(src.read())
' "$wheel" "$SILERO_WHEEL_MEMBER" "$tmpdir/silero_vad.onnx" || fail "extraction of $SILERO_WHEEL_MEMBER from wheel failed"

	mv "$tmpdir/silero_vad.onnx" "$SILERO_DEST"
	SILERO_STATUS="extracted from $download_url"
	echo "silero: extracted $SILERO_WHEEL_MEMBER -> $SILERO_DEST"
fi

[ "$(file_size "$SILERO_DEST")" -eq "$SILERO_SIZE" ] || fail "verification failed: $SILERO_DEST is $(file_size "$SILERO_DEST") B, want $SILERO_SIZE B"

# ---------------------------------------------------------------------------
# (c) Summary.
# ---------------------------------------------------------------------------
echo ""
echo "fetch_models.sh summary:"
printf '  %-46s %10d B\n' "models/wakeword/hey_jarvis_v0.1.onnx" "$(file_size models/wakeword/hey_jarvis_v0.1.onnx)"
for entry in "${FRONTEND_MODELS[@]}"; do
	printf '  %-46s %10d B\n' "models/wakeword/${entry%%:*}" "$(file_size "models/wakeword/${entry%%:*}")"
done
printf '  %-46s %10d B\n' "$SILERO_DEST" "$(file_size "$SILERO_DEST")"
echo "all models verified"