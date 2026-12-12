# Build plan — Wyoming Parakeet STT add-on

Spec: `SPEC.md` (same folder). Reference code: `ref/homeassistant-moonshine-addons/` (read-only).
Work directory: `/home/dennis/ha-parakeet-stt/` (its own git repo; never touch `ref/` or any
other directory, never touch `~/.hermes`, `~/.t3`, or running services).

Target layout:

```
ha-parakeet-stt/
  repository.json
  README.md
  docker-compose.yml
  scripts/bench.py
  scripts/smoke_client.py        # send a WAV to a Wyoming server, print transcript
  wyoming-parakeet/              # the add-on
    config.yaml  Dockerfile  run.sh  requirements.txt  DOCS.md  CHANGELOG.md
    wyoming_parakeet/__init__.py __main__.py handler.py audio.py models.py download.py
    tests/ test_audio.py test_handler.py test_download.py test_integration.py
  pyproject.toml                 # pytest + ruff config, dev deps
```

## Phase 0 — Ground truth (sequential, 1 worker)

1. `python3.11 -m venv .venv` (or `uv venv -p 3.11`) in the work dir; install pinned
   `sherpa-onnx`, `wyoming`, `numpy`, `pytest`, `pytest-asyncio`, `ruff`. Record exact versions.
2. Download + SHA-256 verify the two int8 archives into `.cache/models/` (gitignored).
3. List the extracted file names; confirm the sherpa-onnx constructor names/kwargs for nemo
   transducer and nemo CTC by running a 10-line script on `test_wavs/0.wav` for each.
4. Confirm `wyoming` version's `Info`/`AsrProgram`/`AsrModel` fields (incl.
   `supports_transcript_streaming`).
5. Write findings to `notes/phase0.md`. **Gate:** both variants transcribe the test WAV.

## Phase 1 — Core package (parallel, 3 workers; disjoint files)

- **W1 `audio.py` + `tests/test_audio.py`** — `pcm_to_float32(pcm: bytes, width, channels) -> np.ndarray`.
- **W2 `download.py` + `models.py` + `tests/test_download.py`** — variant table (from SPEC §3),
  `ensure_model(model_dir, variant, allow_download)`, `load_recognizer(path, variant, num_threads)`.
- **W3 `handler.py` + `__main__.py` + `tests/test_handler.py`** — against interfaces
  `pcm_to_float32` and a `Transcriber` protocol `transcribe(samples: np.ndarray, rate: int) -> str`;
  shared lock, warm-up, info event, CLI from SPEC §5. Tests use a fake transcriber.

**Gate:** `ruff check` + `pytest -m "not integration"` green.

## Phase 2 — Integration (sequential, 1 worker)

1. `scripts/smoke_client.py` (wyoming `AsyncTcpClient`: transcribe → audio-start → chunks →
   audio-stop → read transcript).
2. `tests/test_integration.py` per SPEC §8, both int8 variants.
3. `scripts/bench.py`: load time, RTF over test WAVs, peak RSS, per variant.
4. Record x86 numbers in `notes/bench-x86.md`. **Gate:** integration green.

## Phase 3 — Add-on packaging (parallel, 2 workers)

- **W4** `config.yaml`, `Dockerfile`, `run.sh` (options.json + discovery post), `requirements.txt` pins.
- **W5** `repository.json`, `README.md`, `DOCS.md`, `CHANGELOG.md`, `docker-compose.yml`, `.gitignore`.

## Phase 4 — Container verification (sequential, 1 worker)

1. `docker build -t wyoming-parakeet:dev wyoming-parakeet` (amd64). Run with a temp `/data`
   containing an `options.json`; wait for the port; `smoke_client.py` against it with a test WAV.
2. arm64: if `docker run --privileged --rm tonistiigi/binfmt --install arm64` is permitted, create
   a buildx builder and `docker buildx build --platform linux/arm64 --load`; run `describe` only.
   If QEMU cannot be installed, record that and skip (do not install system packages).
3. Lint `config.yaml` (docker `ghcr.io/frenck/action-addon-linter` if runnable, else a schema
   sanity script). Stop and remove every container started; leave no builder running.
4. `notes/phase4.md` with commands + output. **Gate:** SPEC §9 items 1–4.

## Phase 5 — Optional, not in this run

GHCR multi-arch publish workflow mirroring the moonshine repo, then add `image:` to config.yaml.

## Rules for all workers

- Python 3.11 compatible, typed, small functions, no speculative features.
- No network except Phase 0/2 model download from the pinned GitHub release and PyPI.
- Don't commit model files, `.venv`, `.cache`. Commit after each green gate with a conventional
  message.
- Return a short JSON: `{task, status, files, tests, notes}`.
