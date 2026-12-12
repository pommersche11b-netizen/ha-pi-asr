# Wyoming Parakeet STT — Home Assistant add-on (Raspberry Pi 4)

## 1. Goal

A Home Assistant add-on that runs NVIDIA **Parakeet TDT-CTC 110M** (English) locally on a
Raspberry Pi 4 and exposes it as a **Wyoming protocol** speech-to-text service. It must be a
drop-in sibling of the existing `moonshine-onnx` service the user already has in
*Settings → Devices & services → Wyoming Protocol*.

Reference implementation (cloned under `ref/`):
`cronus42/homeassistant-moonshine-addons` → add-on `wyoming-moonshine` (Wyoming program name
`moonshine-onnx`). We keep its shape: add-on repo with `repository.json`, one add-on folder with
`config.yaml`, `Dockerfile`, `run.sh`, and a small Python package with `__main__.py` + `handler.py`.

## 2. Non-goals

- Streaming / partial transcripts (HA Assist sends the whole utterance; batch is enough).
- Languages other than English (the 110M model is English-only).
- Own VAD, wake word or TTS. HA / the satellite already does VAD.
- GPU / NPU acceleration. Pi 4 is CPU-only (4× Cortex-A72).
- 32-bit ARM (`armv7`/`armhf`). sherpa-onnx wheels and HAOS Wyoming add-ons need 64-bit.

## 3. Runtime choice

| Option | Verdict |
|---|---|
| **sherpa-onnx** (`pip install sherpa-onnx`) | **Chosen.** Official manylinux aarch64 + x86_64 wheels, no compiler needed on the Pi. Ships ready-made int8 exports of this exact model with both decoder heads. Handles resampling internally. |
| onnx-asr | No packaged 110M export; would need our own export pipeline. |
| NeMo / PyTorch | Far too heavy for a Pi 4 image. |
| parakeet.cpp (GGUF) | Needs compiling on aarch64; less mature. |

### Model artifacts (pinned)

From the `k2-fsa/sherpa-onnx` GitHub release tag `asr-models`. Pin by SHA-256 — the release tag
is mutable, the digest is not.

| Option value | Archive | Size | SHA-256 |
|---|---|---|---|
| `tdt-int8` (**default**) | `sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2` | 108 MB | `f628312e9fdf8686374cb01a69425c41732529d540860311f16f37cbc32cfe9b` |
| `ctc-int8` | `sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2` | 104 MB | `17f945007b52ccd8b7200ffc7c5652e9e8e961dfdf479cefcabd06cf5703630b` |
| `tdt-fp32` | `sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000.tar.bz2` | 453 MB | `20358a9587ce150a87afd7aa4984ee7aebb1e35c154fc38a6639a3ed9b6adbb6` |
| `ctc-fp32` | `sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000.tar.bz2` | 434 MB | `c3305c7f9ca024ede34c091dba69a2970152553af49c68035f72a942bbfbe645` |

URL pattern: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/<archive>`.

- **TDT (transducer)** head: best accuracy, punctuation + capitalisation. Default.
- **CTC** head: same encoder, greedy CTC decode; slightly faster, slightly less accurate.
  Exposed as an option so the user can trade on the Pi.
- The exact file names inside each archive (`encoder*.onnx`, `decoder*.onnx`, `joiner*.onnx`,
  `model*.onnx`, `tokens.txt`, `test_wavs/`) must be read from the extracted archive during
  Phase 0, not guessed. Model loading code locates files by glob, preferring `*.int8.onnx` for
  int8 variants.

sherpa-onnx Python API (verify against the installed version in Phase 0):
- TDT: `sherpa_onnx.OfflineRecognizer.from_transducer(encoder=, decoder=, joiner=, tokens=, num_threads=, model_type="nemo_transducer", decoding_method="greedy_search")`
- CTC: `sherpa_onnx.OfflineRecognizer.from_nemo_ctc(model=, tokens=, num_threads=)`
- Use: `s = rec.create_stream(); s.accept_waveform(sample_rate, float32_mono); rec.decode_stream(s); s.result.text`

## 4. Wyoming behaviour

Package `wyoming_parakeet`, run as `python -m wyoming_parakeet`.

Events handled per connection (`AsyncEventHandler`, one per TCP connection):

| In | Action |
|---|---|
| `describe` | Reply `info` (below). |
| `transcribe` | Reset buffer. Ignore requested `name`; record requested `language` only for logging. |
| `audio-start` | Store rate/width/channels, reset buffer. |
| `audio-chunk` | Append PCM. Stop appending once over `max_seconds` (flag too-long). Chunk before start → ignore. |
| `audio-stop` | Empty or too-long → `transcript` with `""`. Else decode off the event loop and reply `transcript(text, language="en")`. Clear buffer. |
| anything else | Ignore, keep connection. |

PCM → float32: support width 2 (int16, the HA default) and width 4 (int32); downmix multi-channel by
averaging; pass the real sample rate to `accept_waveform` (sherpa resamples). Width other than
2/4 → log error, empty transcript.

`info` event:

```json
{"asr": [{
  "name": "parakeet-onnx",
  "description": "NVIDIA Parakeet TDT-CTC 110M (sherpa-onnx)",
  "attribution": {"name": "NVIDIA NeMo / k2-fsa sherpa-onnx", "url": "https://huggingface.co/nvidia/parakeet-tdt_ctc-110m"},
  "installed": true,
  "version": "<package version>",
  "models": [{
    "name": "parakeet-tdt_ctc-110m-<variant>",
    "description": "Parakeet TDT-CTC 110M (<variant>)",
    "attribution": {"name": "NVIDIA", "url": "https://huggingface.co/nvidia/parakeet-tdt_ctc-110m"},
    "installed": true,
    "languages": ["en"],
    "version": "36000"
  }],
  "supports_transcript_streaming": false
}]}
```

Build it with `wyoming.info.Info/AsrProgram/AsrModel/Attribution` if the installed `wyoming`
version supports those fields; fall back to a raw `Event` only if it does not.

### Concurrency

One recognizer is loaded once at startup and shared. Decoding runs in `asyncio.to_thread`
behind a process-wide `asyncio.Lock` (or `threading.Lock`) so two satellites cannot run two
4-thread decodes at once on a 4-core Pi. Model load failure = process exits non-zero (HA
watchdog restarts it).

### Startup warm-up

After load, decode 1 s of silence once so the first real request does not pay ONNX graph
initialisation.

## 5. CLI

```
python -m wyoming_parakeet
  --uri tcp://0.0.0.0:10300
  --model-dir /data/models          # where archives are extracted
  --variant tdt-int8|ctc-int8|tdt-fp32|ctc-fp32   (default tdt-int8)
  --num-threads 4
  --max-seconds 30
  --download / --no-download        # default download if missing
  --log-level INFO
```

`download.py`: if `<model-dir>/<archive-stem>/tokens.txt` is missing, stream the archive to a
temp file in `<model-dir>`, verify SHA-256, extract (tarfile with `filter="data"` — no path
traversal), atomically rename into place, delete the archive. Wrong hash → delete and exit
non-zero with a clear message. No network after that.

## 6. Home Assistant add-on

`wyoming-parakeet/config.yaml`:

```yaml
name: "Wyoming Parakeet ASR"
slug: wyoming_parakeet
description: "NVIDIA Parakeet TDT-CTC 110M speech-to-text via the Wyoming protocol."
version: "0.1.0"
arch: [aarch64, amd64]
startup: services
boot: auto
init: false
ports: {"10300/tcp": 10300}
discovery: [wyoming]
hassio_api: true
homeassistant_api: false
options:
  variant: "tdt-int8"
  num_threads: 4
  max_seconds: 30
  log_level: "INFO"
schema:
  variant: list(tdt-int8|ctc-int8|tdt-fp32|ctc-fp32)
  num_threads: int(1,4)
  max_seconds: int(5,120)
  log_level: list(DEBUG|INFO|WARNING|ERROR)
```

No `image:` key in v0.1: HA builds the Dockerfile locally on the Pi (sherpa-onnx is a prebuilt
wheel, so the build is just `pip install`, a few minutes). A GHCR workflow mirroring the
moonshine repo is Phase 5 (optional) and adds `image:` only once images exist.

`Dockerfile`: `python:3.11-slim-bookworm` (same as moonshine), install `jq`, `curl`; venv;
`pip install -r requirements.txt` (`wyoming==<pin>`, `sherpa-onnx==<pin>`, `numpy`);
copy package + `run.sh`; `CMD ["/run.sh"]`.

`run.sh`: read `/data/options.json` with `jq`; if `SUPERVISOR_TOKEN` is set, post discovery in
the background once the port is listening:
`curl -sf -X POST -H "Authorization: Bearer $SUPERVISOR_TOKEN" http://supervisor/discovery -d '{"service":"wyoming","config":{"uri":"tcp://<container hostname>:10300"}}'`
(failure is logged, never fatal — the user can still add the service manually by host:port as
they did for moonshine). Then `exec python3 -m wyoming_parakeet ...` with `--model-dir /data/models`.

Also ship: `DOCS.md` (add-on docs tab), `CHANGELOG.md`, `icon.png`/`logo.png` are optional
(skip in v0.1), repo-level `repository.json`, `README.md`.

### Standalone (non-HAOS) Pi

`docker-compose.yml` at repo root running the same image with `./data:/data` and
`command: python3 -m wyoming_parakeet ...` (bypassing `run.sh`'s options.json), port 10300.

## 7. Performance targets (Pi 4, 4 GB, 64-bit)

Not verifiable on this x86 dev box; record x86 numbers and an aarch64-under-QEMU smoke test only.

| Metric | Target |
|---|---|
| RAM resident (tdt-int8) | < 500 MB |
| Cold start (model cached) | < 15 s |
| Latency for a 4 s command | < 1.5 s (RTF ≲ 0.35) |
| Image size | < 600 MB (model not baked in) |

`scripts/bench.py` prints load time, RTF and RSS so the user can run it on the Pi.

## 8. Tests

- `tests/test_audio.py` — PCM conversion: int16/int32, stereo downmix, odd byte counts trimmed.
- `tests/test_handler.py` — fake recognizer; describe→info shape; full transcribe flow; empty
  audio; too-long audio; chunk before start; second utterance on same connection.
- `tests/test_download.py` — hash mismatch rejected; traversal-safe extraction; idempotent skip.
- `tests/test_integration.py` (marked `integration`, skipped unless model present) — start the
  real server on a free port, send `test_wavs/0.wav` from the archive via the `wyoming` client,
  assert non-empty transcript with expected words.

## 9. Acceptance

1. `pytest` green (unit) and integration test green with `tdt-int8` and `ctc-int8` on x86.
2. `docker build` for `linux/amd64` succeeds; container answers `describe` and transcribes a WAV.
3. `docker buildx build --platform linux/arm64` succeeds (QEMU) and the arm64 container answers
   `describe` (decode under QEMU allowed to be slow).
4. `config.yaml` passes the HA add-on linter (`frenck/action-addon-linter` rules, or a local
   schema check if the linter cannot run).
5. Manual (user, on the Pi): add repo URL → install → start → *Wyoming Protocol* shows
   `parakeet-onnx` (auto-discovered or via *Add service* `core-…`/host IP, port 10300) → select in
   an Assist pipeline → spoken command works.
