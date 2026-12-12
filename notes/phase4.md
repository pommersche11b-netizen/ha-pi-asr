# Phase 4 — Container verification

Date: 2026-12-12. Docker 26.1.5, buildx 0.13.1 on x86_64 Linux.

## 1. amd64 build

```
docker build --progress=plain -t wyoming-parakeet:dev wyoming-parakeet
```

Result: **success**. Everything is a prebuilt wheel (no compiler in the image, no source
build):

```
Successfully installed numpy-2.4.6 sherpa-onnx-2.0.4 sherpa-onnx-core-2.0.4 wyoming-1.12.0
naming to docker.io/library/wyoming-parakeet:dev done
```

Image: `wyoming-parakeet:dev` — **284 MB**, `Architecture=amd64`, `Os=linux`,
id `8836806f7614`. SPEC target is < 600 MB with the model not baked in. ✔

## 2. Run + smoke test (tdt-int8)

Container started with a temp `/data`, the extracted models bind-mounted read-only and an
`options.json` so `run.sh` is exercised rather than bypassed:

```
docker run -d --name wyoming-parakeet-dev -p 127.0.0.1:10399:10300 \
  -v "$PWD/.cache/models:/data/models:ro" \
  -v "$PWD/.cache/dockerrun/options.json:/data/options.json:ro" \
  wyoming-parakeet:dev
# container id 528bde51db86...
```

`options.json` = `{"variant":"tdt-int8","num_threads":2,"max_seconds":30,"log_level":"DEBUG"}`.

describe:

```
program: parakeet-onnx 0.1.0
  model: parakeet-tdt_ctc-110m-tdt-int8 languages=['en']
```

transcribe `test_wavs/0.wav` (7.4 s) → exit 0:

```
Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait.
```

Container stopped and removed: `docker rm 528bde51db86`.

## 3. Option plumbing (ctc-int8)

Re-ran the same image with `{"variant":"ctc-int8","num_threads":2,...}` to prove `run.sh`
actually passes options through to the CLI (container `02156770123e...`):

```
wyoming-parakeet: variant=ctc-int8 threads=2 max_seconds=30 log_level=INFO
wyoming-parakeet: model_dir=/data/models (arch=x86_64)
wyoming-parakeet: SUPERVISOR_TOKEN unset (standalone mode); skipping discovery
INFO wyoming_parakeet.models: loaded ctc-int8 recognizer from /data/models/... (2 threads)
INFO wyoming_parakeet: listening on tcp://0.0.0.0:10300 (variant=ctc-int8)
```

describe → `parakeet-tdt_ctc-110m-ctc-int8`; `test_wavs/1.wav` → `I love you`. Stopped and
removed. Final check: `docker ps -aq --filter name=wyoming-parakeet` → **0** containers.

Note: the supervisor discovery post was correctly skipped because `SUPERVISOR_TOKEN` is
unset outside HAOS; inside the add-on it runs in the background and failure is non-fatal,
as specified.

## 4. arm64 — NOT run (skipped, see below)

No `qemu-aarch64` handler is registered in `/proc/sys/fs/binfmt_misc`, and
`docker buildx ls` only offers `linux/amd64*`. Enabling arm64 emulation needs:

```
docker run --privileged --rm tonistiigi/binfmt --install arm64
```

which is a privileged container plus a kernel binfmt registration, i.e. a permissions
escalation. That is a hard stop under the operating rules, and BUILD_PLAN §Phase 4.2 says
to record and skip rather than install. **No arm64 image was built or run here.**

What was verified instead, without privilege escalation: every pinned dependency resolves
to a real aarch64 wheel for CPython 3.11.

```
pip download --only-binary=:all: --platform manylinux2014_aarch64 \
  --platform manylinux_2_17_aarch64 --platform manylinux_2_28_aarch64 \
  --python-version 3.11 --implementation cp --abi cp311 \
  -d .cache/arm64-wheels -r wyoming-parakeet/requirements.txt
```

```
sherpa_onnx-2.0.4-cp311-cp311-manylinux2014_aarch64.manylinux_2_17_aarch64.whl   4.9 MB
sherpa_onnx_core-2.0.4-py3-none-manylinux2014_aarch64.whl                       14.5 MB
numpy-2.4.6-cp311-cp311-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl       16.0 MB
wyoming-1.12.0-py3-none-any.whl                                                  47 kB
```

So the Pi build is a pure `pip install` against published aarch64 wheels: no compiler, no
source build of sherpa-onnx. The exact commands for the user are in notes/REPORT.md.

## 5. config.yaml lint

The official linter (`ghcr.io/frenck/action-addon-linter`) is a GitHub Action wrapper and
was not run (no repo, and it needs network + GH context). Per BUILD_PLAN's fallback, a
local schema check was written and run:

```
.venv/bin/python scripts/check_addon_config.py wyoming-parakeet/config.yaml
OK wyoming-parakeet/config.yaml
```

It checks: required keys present, no unknown keys (HA silently ignores those), slug
regex, `x.y.z` version, `arch` ⊆ {aarch64, amd64, armv7, armhf, i386}, `startup`/`boot`
enums, `ports` shape (`10300/tcp` → int), `discovery` is a list, every `options` key has a
`schema` entry and vice versa, `list(...)` defaults are in range, `int(lo,hi)` defaults are
in range, no `image:` key (SPEC §6), and Dockerfile/DOCS/CHANGELOG/run.sh/requirements.txt
are present next to config.yaml.

`bash -n wyoming-parakeet/run.sh` → clean.

## 6. Gate

SPEC §9 items 1–4:

| Item | Status |
|---|---|
| 1. pytest unit + integration green, tdt-int8 and ctc-int8 on x86 | PASS (40 unit, 2 integration) |
| 2. `docker build` amd64 succeeds; container answers describe and transcribes a WAV | PASS |
| 3. arm64 buildx build + describe | **SKIPPED** (no QEMU binfmt; privileged install is a hard stop) — aarch64 wheel resolution verified instead |
| 4. config.yaml passes an add-on schema check | PASS (local checker; official action not runnable here) |
| 5. Manual, on the Pi | User action — see notes/REPORT.md |
