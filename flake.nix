{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, utils }:
    utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs { inherit system; };
        python = pkgs.python311;
        # Task 17 fix: the locked alsa-lib must be IN this list. The user's
        # login environment exports an inherited LD_LIBRARY_PATH entry pointing
        # at an alsa-lib-1.2.16.1 built against glibc-2.44 (needs GLIBC_2.43),
        # while the locked closure is glibc-2.42 + alsa-lib-1.2.15.1. With the
        # inherited entry present, libasound.so.2 gets hijacked at load time
        # and every portaudio-linked binary fails to start. Putting pkgs.alsa-lib
        # here (and NOT appending the inherited value in shellHook, below) makes
        # the locked chain win regardless of the ambient environment.
        runtimeLibPath = pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc
          pkgs.zlib
          pkgs.portaudio
          pkgs.alsa-lib
          pkgs.libsndfile
          (pkgs.lib.getLib pkgs.onnxruntime)
        ];
        # Task 17 packaging. Toolchain decision (diagnostics item 5): go.mod
        # declares `go 1.26` while the locked nixpkgs' pkgs.go is 1.25.7, and
        # the build sandbox cannot fetch toolchains (GOTOOLCHAIN=auto would
        # need network). The locked nixpkgs provides buildGoLatestModule
        # (= buildGo126Module, toolchain buildPackages.go_1_26 = 1.26.0,
        # matching the go.mod directive exactly) — so packages.default uses
        # it and go.mod stays untouched. Verified: plain pkgs.buildGoModule
        # (= buildGo125Module) fails the go-modules phase with "go.mod
        # requires go >= 1.26 (running go 1.25.7; GOTOOLCHAIN=local)".
        # Lowering the go directive was NOT needed — no 1.26 compile error
        # surfaced anywhere once the matching toolchain was used.

        # Source subset for the Go module: everything except docs, fixtures,
        # tooling scripts, and local-only trees (the filter still names the
        # removed Python trees — harmless, and safe if they ever reappear).
        # Tracked testdata goldens
        # (internal/*/testdata) ride along; gitignored models/ never does, so
        # asset-dependent tests skip cleanly in the sandbox check phase.
        goSrc = pkgs.lib.cleanSourceWith {
          src = self;
          filter = path: type:
            let base = pkgs.lib.last (pkgs.lib.splitString "/" (toString path));
            in !pkgs.lib.elem base [
              ".git"
              ".venv"
              ".superpowers"
              "__pycache__"
              "docs"
              "models"
              "scripts"
              "src"
              "test_assets"
              "tests"
            ];
        };
      in {
        packages.default = pkgs.buildGoLatestModule {
          pname = "audio-server";
          version = "0.1.0";

          src = goSrc;
          vendorHash = "sha256-5R2bu93vAM5p6JwAQ43z7qYN6+aLJyau2LwYrRrjuk8=";

          # pkg-config for the portaudio binding's `#cgo pkg-config:
          # portaudio-2.0` directive (the go 1.26 toolchain itself is wired
          # in by buildGoLatestModule).
          nativeBuildInputs = [ pkgs.pkg-config pkgs.makeWrapper ];
          buildInputs = [ pkgs.portaudio pkgs.onnxruntime ];

          # Ship the REAL microphone: the cutover runbook runs
          # --microphone, which needs NewPortAudioMic (internal/audio/
          # mic_portaudio.go, behind the portaudio tag). The untagged
          # default build uses mic_stub.go instead. module.nix offers no
          # clean tag hook (no buildFlags attr; the `tags` var in its
          # buildPhase is dead code; a GOFLAGS attr collides with the
          # computed env.GOFLAGS) — so prepend the tag to GOFLAGS in
          # preBuild. All phases share one shell, so build, check, and
          # install all see it.
          preBuild = ''
            export GOFLAGS="-tags=portaudio ''${GOFLAGS:-}"
          '';

          # onnxruntime has NO pkg-config file — replicate the devShell
          # flags manually (headers in the dev output, lib/ in the main
          # output). GOTOOLCHAIN=local keeps the sandbox from trying to
          # fetch a toolchain.
          env = {
            CGO_CFLAGS = "-I${pkgs.onnxruntime.dev}/include";
            CGO_LDFLAGS = "-L${pkgs.onnxruntime}/lib";
            PKG_CONFIG_PATH = "${pkgs.portaudio}/lib/pkgconfig";
            GOTOOLCHAIN = "local";
          };

          # CRITICAL: onnxruntime is dlopen'ed at RUNTIME via LD_LIBRARY_PATH
          # scanning (internal/voiceid findOnnxRuntimeLibrary), not linked —
          # a bare packaged binary starts fine but fails LAZILY at the first
          # model load outside the devShell. The wrapper carries the locked
          # runtime libs (onnxruntime, portaudio, alsa-lib, libstdc++, zlib,
          # libsndfile) so ./result/bin/audio-server works standalone.
          postInstall = ''
            wrapProgram $out/bin/audio-server \
              --prefix LD_LIBRARY_PATH : "${runtimeLibPath}"
            mkdir -p $out/share/doc/audio-server
            cat > $out/share/doc/audio-server/README <<EOF
            audio-server 0.1.0 (nix package)

            Run from the REPO ROOT: the model paths (models/wakeword/,
            models/vad/, models/speaker/) are CWD-relative hardcoded vars
            (internal/server/server.go). Stage them first:

              bash scripts/fetch_models.sh
              .venv/bin/python scripts/export_speaker_model.py   # speaker model

            See docs/RUNBOOK-cutover.md for the full cutover procedure.
            EOF
          '';

          meta = {
            description = "Audio server: wakeword → VAD endpointing → STT → LLM relay (Go rewrite of the Python oracle)";
            mainProgram = "audio-server";
            platforms = [ "x86_64-linux" ];
          };
        };

        devShells.default = pkgs.mkShell {
          name = "assistant-audio-server";

          packages = [
            python
            pkgs.uv
            pkgs.git
            pkgs.pkg-config
            pkgs.gcc  # webrtcvad (resemblyzer dependency) builds from source
            pkgs.portaudio
            pkgs.ffmpeg
            pkgs.sox
            pkgs.libsndfile
            pkgs.sqlite
            pkgs.zlib
            pkgs.go
            pkgs.onnxruntime
          ];

          # cgo link/compile flags for onnxruntime_go (and portaudio) so
          # later Go tasks need no per-task flake edits. Note: the locked
          # onnxruntime 1.23.2 main output ships only lib/; the C headers
          # (onnxruntime_c_api.h etc.) live in its dev output.
          CGO_LDFLAGS = "-L${pkgs.onnxruntime}/lib";
          CGO_CFLAGS = "-I${pkgs.onnxruntime.dev}/include";

          shellHook = ''
            # Deliberately NOT appending $LD_LIBRARY_PATH: an inherited entry
            # (e.g. a newer alsa-lib built against a different glibc) would
            # shadow the locked closure and break every linked binary at load
            # time. The locked runtimeLibPath is complete on its own —
            # libportaudio's own RUNPATH already resolves libasound to the
            # locked alsa-lib.
            export LD_LIBRARY_PATH="${runtimeLibPath}"

            # Ship the REAL microphone by default in dev builds: prepend the
            # portaudio tag to GOFLAGS (mirrors packages.default preBuild,
            # above). Without it, plain `go run`/`go build` compile
            # internal/server/mic_stub.go — the untagged stub whose factory
            # errors — and the server degrades to no microphone (ERROR log
            # names the remedy; /api/devices shows the microphone with
            # ingress_ok:false). The test gate
            # (scripts/test.sh) pins GOFLAGS empty, so it stays tag-agnostic
            # regardless of this export.
            export GOFLAGS="-tags=portaudio ''${GOFLAGS:-}"

            # Tooling venv ONLY — the Go server needs no Python at runtime.
            # .venv exists for the tooling scripts: export_speaker_model.py
            # (regenerates the gitignored models/speaker/resemblyzer.onnx),
            # dump_wakeword_scores.py (parity goldens), and fetch_models.sh
            # (copies the openwakeword ONNX frontend out of site-packages).
            # Nothing interactive needs it on PATH, so it is deliberately NOT
            # activated; invoke it as .venv/bin/python (the runbook and the
            # package README do exactly that).
            if [ ! -d .venv ]; then
              uv venv .venv
              uv pip install -r requirements.txt
            fi

            echo "assistant-audio-server shell"
            echo ""
            echo "Primary docs:"
            echo "  docs/plans/2026-03-14-audio-monitoring-benchmark-design.md"
            echo "  docs/plans/2026-03-14-audio-monitoring-benchmark-implementation-plan.md"
            echo "  docs/IMPLEMENTATION_NOTES.md"
            echo ""
            echo "Fixture root:"
            echo "  test_assets/audio"
            echo ""
            echo "App usage:"
            echo "  go run ./cmd/audio-server --config config/config.yaml"
            echo "  go run ./cmd/audio-server --config config/config.yaml --microphone"
            echo "  (GOFLAGS carries -tags=portaudio in this shell, so plain go run gets"
            echo "   the real PortAudio mic; outside the dev shell add -tags portaudio"
            echo "   explicitly or the build uses the untagged stub: the server logs an"
            echo "   ERROR and /api/devices shows the microphone down)"
            echo "  packaged: nix build && ./result/bin/audio-server ...   or   nix run .#"
            echo ""
            echo "  curl http://127.0.0.1:8080/api/health"
            echo "  bash scripts/test.sh   # full Go gate (gofmt + race, tag-agnostic)"
          '';
        };
      });
}
