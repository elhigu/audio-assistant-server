#!/usr/bin/env bash
# Full test gate for the Go audio server: the race-enabled stdlib runner
# over every package in the module. This gate stays TAG-AGNOSTIC (no build
# tags) — and pins GOFLAGS EMPTY deliberately: the dev shell exports
# GOFLAGS="-tags=portaudio ..." (flake.nix), which would otherwise leak into
# this run and make the gate tag-DEPENDENT (compiling the real PortAudio mic
# into the test binaries). hardware-gated tests (real PortAudio microphone
# capture, behind `hardware && portaudio && cgo`) are NOT part of it; they
# run separately with:
#
#   RUN_HARDWARE_TESTS=1 nix develop -c go test -tags "hardware portaudio" ./internal/audio/ -v
set -e
cd "$(dirname "$0")/.."

# Formatting gate (final-review M6): every Go file in the module must be
# gofmt-clean. Fails the run on any unformatted file.
if command -v gofmt >/dev/null 2>&1; then
	unformatted="$(gofmt -l .)"
	if [ -n "$unformatted" ]; then
		echo "gofmt: unformatted files (run 'gofmt -w .'):" >&2
		echo "$unformatted" >&2
		exit 1
	fi
fi

# GOFLAGS pinned empty (see header): the gate never inherits the dev shell's
# -tags=portaudio, so it compiles the untagged stub path like CI does.
GOFLAGS= go test -race ./...
echo
echo "note: hardware tests (real microphone) are gated separately:"
echo '  RUN_HARDWARE_TESTS=1 nix develop -c go test -tags "hardware portaudio" ./internal/audio/ -v'
