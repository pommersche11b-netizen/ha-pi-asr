# Build report — Wyoming Parakeet STT add-on

Run date: 2026-12-12. Work dir `/home/dennis/ha-parakeet-stt`. Python 3.11.15. x86_64 dev box
(8 logical cores, 15 GB RAM), Docker 26.1.5, buildx 0.13.1.

Overall: **Phases 0–3 PASS. Phase 4 PARTIAL — the SPEC §9 gate is still OPEN, because item 3
(arm64 build + describe) was not run.** amd64 build/run/transcribe and the config check are
green; arm64 was skipped because no QEMU binfmt handler exists and installing one needs a
privileged container plus a kernel binfmt write, which is a permissions escalation. aarch64
wheel resolution was verified instead, which is supporting evidence, not gate completion.
See "Open items" at the end.

Note on delegation: `delegate_task` was attempted for Phase 1 (W1/W2/W3 in parallel) and
was refused by the runtime ("delegation budget for this one-shot run is exhausted,
0/2 subagents used"). All phases were therefore implemented inline in this session, with
each gate run and re-run by the lead. File sets remained disjoint by design: shared
contracts (`protocols.py`, `audio.py` public signature, `pyproject.toml`) were written by
the lead before the module split, so `handler.py` never depended on `models.py` internals.

## Phase status

| Phase | Status | Commit |
|---|---|---|
| 0 — Ground truth | PASS | `4332108` |
| 1 — Core package | PASS | `32dcb0c` |
| 2 — Integration | PASS | `7c86711` |
| 3 — Add-on packaging | PASS | `1f7a574` |
| 4 — Container verification | **PARTIAL** — amd64 green; arm64 not run (gate item 3 open) | `0d0f765`, this commit |

## Phase 0 — ground truth

Commands:

```
/home/dennis/.local/bin/python3.11 -m venv .venv      # Python 3.11.15
.venv/bin/pip install sherpa-onnx wyoming numpy pytest pytest-asyncio ruff
# sherpa-onnx 2.0.4, sherpa-onnx-core 2.0.4, wyoming 1.12.0,
# numpy 2.4.6, pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.7

cd .cache/models
curl -sSL -O https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<archive>
sha256sum -c   # both OK: f628312e… / 17f94500…
tar -xjf <archive>       # both
.venv/bin/python notes/phase0_probe.py
```

Result: `GATE: PASS`. Both variants transcribed `test_wavs/0.wav`:

```
"Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait."
```

Verified ground truth (details in `notes/phase0.md`): TDT int8 = `encoder.int8.onnx` +
`decoder.int8.onnx` + `joiner.int8.onnx` + `tokens.txt`; CTC int8 = `model.int8.onnx` +
`tokens.txt`. sherpa-onnx 2.0.4 accepts SPEC's `from_transducer(..., model_type=
"nemo_transducer", decoding_method="greedy_search")` and `from_nemo_ctc(model=, tokens=)`
unchanged. wyoming 1.12.0 has `Info/AsrProgram/AsrModel/Attribution` including
`supports_transcript_streaming`, so no raw-Event fallback was needed.

## Phase 1 — core package

```
.venv/bin/ruff check .            -> All checks passed!
.venv/bin/python -m pytest -m "not integration" -q -> 40 passed in 0.37s
```

Modules: `audio.py` (PCM→float32), `models.py` (variant table, glob discovery, sherpa
wrapper), `download.py` (streamed fetch, SHA-256, traversal-safe extraction), `handler.py`
(Wyoming events, buffered decode, shared lock), `__main__.py` (CLI, warm-up), `protocols.py`
(`Transcriber` protocol). Tests cover int16/int32 scaling, stereo downmix, partial-frame
trimming, bad width/channels, hash mismatch, path traversal, idempotent skip, download
disabled, info-event shape, empty/too-long audio, chunk-before-start, connection reuse,
transcriber failure, lock serialisation, CLI defaults.

Two defects were found by my own gate run and fixed before committing: an unused import plus
line-length violations, and `_extract` assuming the archive's inner directory name equals
the variant stem (now tolerant; see deviations D6).

## Phase 2 — integration

```
.venv/bin/python -m pytest -m integration -q -> 2 passed, 40 deselected in 2.89s
.venv/bin/python scripts/bench.py --model-dir .cache/models --all --threads 4 --runs 3 --pretty
```

`test_integration.py` starts the real `serve()` on an ephemeral port, checks the info event
(`parakeet-onnx`, correct model name per variant) and transcribes `test_wavs/0.wav` through
the real socket, for both `tdt-int8` and `ctc-int8`; it skips if the model is absent.

### x86 benchmark (int8, 4 threads, best of 3, 1 warm-up excluded)

| Variant | Load | Clip | Audio | Decode | RTF | Peak RSS |
|---|---|---|---|---|---|---|
| tdt-int8 | 0.998 s | 0.wav | 7.435 s | 0.159 s | 0.021 | 324 MB |
| tdt-int8 | | en-english.wav | 0.993 s | 0.060 s | 0.060 | |
| ctc-int8 | 1.035 s | 0.wav | 7.435 s | 0.100 s | 0.013 | 320 MB |
| ctc-int8 | | 1.wav | 0.993 s | 0.027 s | 0.027 | |

fp32 variants were not downloaded (453/434 MB); `bench.py` reports them as `missing`.
Full detail: `notes/bench-x86.md`.

## Phase 3 — add-on packaging

```
.venv/bin/python scripts/check_addon_config.py wyoming-parakeet/config.yaml -> OK
.venv/bin/python -c "json.load(repository.json); yaml.safe_load(config.yaml); yaml.safe_load(docker-compose.yml)" -> OK
bash -n wyoming-parakeet/run.sh -> clean
```

Shipped: `config.yaml` (wyoming discovery, four variants, `num_threads` 1–4, `max_seconds`
5–120, `log_level`, no `image:` key), `Dockerfile` (`python:3.11-slim-bookworm`, jq+curl,
venv, prebuilt wheels only), `run.sh` (jq options, background supervisor discovery post
after the port opens, `exec` so it is PID 1), `requirements.txt` (pinned), `DOCS.md`,
`CHANGELOG.md`, `repository.json`, `README.md`, `docker-compose.yml`, `.dockerignore`.

## Phase 4 — container verification

```
docker build -t wyoming-parakeet:dev wyoming-parakeet
# Successfully installed numpy-2.4.6 sherpa-onnx-2.0.4 sherpa-onnx-core-2.0.4 wyoming-1.12.0
# image 284 MB, Architecture=amd64, id 8836806f7614  (target < 600 MB)

docker run -d --name wyoming-parakeet-dev -p 127.0.0.1:10399:10300 \
  -v "$PWD/.cache/models:/data/models:ro" \
  -v "$PWD/.cache/dockerrun/options.json:/data/options.json:ro" wyoming-parakeet:dev
# cid 528bde51db86 -> describe: parakeet-onnx 0.1.0 / parakeet-tdt_ctc-110m-tdt-int8
# transcribe test_wavs/0.wav -> full Phoebe sentence, exit 0
# stop + rm 528bde51db86

# rerun with variant=ctc-int8 (cid 02156770123e) to prove run.sh option plumbing
# -> "loaded ctc-int8 recognizer", describe shows ctc model, 1.wav -> "I love you"
# stop + rm 02156770123e

docker ps -aq --filter name=wyoming-parakeet | wc -l -> 0
```

### arm64 — not runtime-verified

No `qemu-aarch64` binfmt handler exists on this host, and installing one requires
`docker run --privileged ... tonistiigi/binfmt --install arm64` plus a kernel binfmt write.
That is a permissions escalation, which is a hard stop under the operating rules, and
BUILD_PLAN's fallback is to record and skip. Nothing was installed.

Substitute check (no privilege needed): every pinned dependency resolves to a published
aarch64 CPython 3.11 wheel, so the Pi build is a plain `pip install` with no compiler:

```
sherpa_onnx-2.0.4-cp311-cp311-manylinux2014_aarch64...whl
sherpa_onnx_core-2.0.4-py3-none-manylinux2014_aarch64.whl
numpy-2.4.6-cp311-cp311-manylinux_2_27_aarch64...whl
wyoming-1.12.0-py3-none-any.whl
```

### Lint

`ghcr.io/frenck/action-addon-linter` is a GitHub Action needing a repo, network and GH
context, so BUILD_PLAN's "local schema check" path was used: `scripts/check_addon_config.py`
validates required keys, unknown keys, slug/version formats, arch/startup/boot enums, port
shape, options↔schema agreement and range checks, the absence of `image:`, and the presence
of the files HA expects beside config.yaml. `OK`.

## Deviations

Full text in `notes/deviations.md`. Summary:

- **D1** archive internal names are as discovered (TDT three-file, CTC single model) — code
  globs and prefers int8 rather than hardcoding.
- **D2** SPEC's sherpa-onnx API names were correct for 2.0.4; nothing renamed.
- **D3** typed `wyoming.info` objects used (no raw Event fallback).
- **D4** SPEC §6's plain-Dockerfile add-on kept; the moonshine ref's S6/`$BUILD_FROM`/
  MQTT/host-network conventions deliberately not copied (they contradict SPEC §6).
- **D5** arm64 build/run skipped (privileged binfmt = hard stop); aarch64 wheels verified.
- **D6** `_extract` now tolerates a differently named archive top-level directory.
- **D7** local config checker instead of the official action linter.

Additions beyond SPEC, both small and justified: `scripts/check_addon_config.py`, and
`protocols.py` (shared `Transcriber` protocol so the handler has no dependency on the model
layer, which is what makes it unit-testable with a fake).

## What the user must do on the Raspberry Pi

1. **Push/clone the repo** (this run committed locally only — nothing was pushed, no remote
   created). Then add the repo URL in *Settings → Add-ons → Add-on store → ⋮ → Repositories*.
2. **Install "Wyoming Parakeet ASR"** and start it. `arch:
   [aarch64, amd64]` means HAOS on a Pi 4 (64-bit) is supported; 32-bit HAOS is not.
3. **First start downloads 108 MB** into `/data/models` and verifies SHA-256. On a slow
   uplink this can take a few minutes; the add-on is not listening until the load finishes.
4. **Add the service**: it should auto-discover via the supervisor. If not, *Add integration
   → Wyoming Protocol*, host = HA host IP, port `10300`. If you also run the Moonshine
   add-on, change one of the two ports (both default to 10300).
5. **Measure the real numbers** and tell me if the Pi misses the targets. `scripts/` is not
   baked into the image (it is a dev tool), so run the benchmark on the Pi with the repo
   checked out and a 3.11 venv:

   ```
   /home/dennis/.local/bin/python3.11 -m venv .venv && .venv/bin/pip install -r wyoming-parakeet/requirements.txt
   .venv/bin/python scripts/bench.py --model-dir <path-to-extracted-model-dir> --variant tdt-int8 --threads 4
   ```

   Targets: RSS < 500 MB, cold start < 15 s, RTF ≤ 0.35 for a 4 s command. If RTF is too
   high, drop `num_threads` to 3 (HA needs a core) or switch to `ctc-int8`.
6. **Select it in an Assist pipeline** as the speech-to-text engine (`parakeet-onnx`), and
   say a command to confirm end to end.
7. If you want the arm64 image verified before installing, run on the Pi: `docker buildx
   build --platform linux/arm64 --load -t wyoming-parakeet:arm64 wyoming-parakeet` (native on
   arm64, no QEMU).

## Open items (not closed by this run)

1. **arm64 build + `describe` (SPEC §9 item 3) — OPEN.** Not attempted; see Phase 4 §4 and
   deviations D5. Closing it on this x86 box requires registering a QEMU binfmt handler via
   `docker run --privileged --rm tonistiigi/binfmt --install arm64`, which mutates kernel
   binfmt state and is a permissions escalation. I did not run it without your say-so. Two
   ways to close it: (a) you approve the privileged binfmt registration and I run the
   arm64 buildx build + `describe` here, then remove the builder; or (b) build natively on
   an arm64 host (the Pi), which needs no emulation at all. Until one of those happens, SPEC
   §9 is not fully satisfied.
2. **fp32 variants not benchmarked.** BUILD_PLAN Phase 2 asks for per-variant numbers; the
   453 MB / 434 MB fp32 archives were deliberately not downloaded (int8 is the default and
   the Pi target), so `bench.py` reports them `missing`. Their load/decode paths are covered
   only by unit tests of the glob preference, not by a real inference run.
3. **Supervisor discovery URI is untested.** `run.sh` posts
   `tcp://$(hostname):10300` to `http://supervisor/discovery`. Whether HA resolves the
   add-on's container hostname for that record cannot be verified outside HAOS. If
   auto-discovery does not surface the service on the Pi, add it manually by host IP and port
   10300, and tell me so I can switch the posted URI to the supervisor-provided address.
4. **Parallel-worker structure not exercised.** The W1/W2/W3 and W4/W5 splits were designed
   and their file ownership kept disjoint, but `delegate_task` was refused by the runtime
   (budget 0/2), so no subagent actually ran. All code and all test runs in this report are
   the lead's own.
5. **Commit author is `Hermes <hermes@local>`** (set per-command with `-c`, not globally). If
   you push this repo, either rewrite the author or keep it deliberately.

