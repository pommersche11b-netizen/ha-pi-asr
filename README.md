# Wyoming Parakeet ASR

Local speech-to-text for Home Assistant: NVIDIA **Parakeet** and **Canary**, Cohere **Transcribe** (Nano and 2B) and
Telegram **TinyASR** models running on CPU
via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) (the Cohere GGUF models via
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), TinyASR via its C API), exposed as a **Wyoming**
protocol service on port 10300. A drop-in sibling of `moonshine-onnx`: both appear in
*Settings → Devices & services → Wyoming Protocol*, and you pick one per Assist pipeline.

Built for a Raspberry Pi 4 (4 GB, 64-bit HAOS), runs anywhere manylinux wheels for
`sherpa-onnx` and `transcribe-cpp` exist (aarch64 and x86_64).

## What it does

- Batch transcription of one utterance per Wyoming request (streaming models transcribe while
  you speak), with voice activity detection in the add-on by default so the transcript comes
  back as soon as you stop talking.
- Default: Parakeet TDT-CTC 110M, English, punctuation and capitalisation.
- Multilingual options: Parakeet TDT 0.6B v3 (25 European languages, detects the language
  itself), Canary 180M Flash (English, German, Spanish, French; uses the pipeline's
  language), Cohere Transcribe 2.0 Nano (14 languages; uses the pipeline's language;
  8-bit, or smaller GGUF files with less memory), Cohere Transcribe 2.0 (2B, 14 languages,
  larger GGUF model for a faster machine than a Pi 4) and TinyASR (8 languages; uses the
  pipeline's language; small Rust library).
- Downloads and SHA-256-verifies its model on first start, then never touches the network
  while running.
- Voice activity detection (Silero VAD, on by default, switchable) inside the service: sends Wyoming
  `voice-started` / `voice-stopped` and answers as soon as you stop talking, with a
  configurable silence length. Silence before and after the speech is trimmed before
  decoding, and digital silence is skipped.
- Optional voice lock: learns your voice from your next few commands, then ignores
  other voices.
- Word lists (on by default, can be switched off): edit names the model gets wrong under *Open Web UI → Words*;
  they are boosted while decoding (TDT/streaming models) and spelling-fixed in the transcript
  for every model, starting with the next command.
- Per-command diagnostics: `stream:` (arrival rate, gaps) and `level:` (SNR, noise floor,
  clipping, digital-silence share) log lines with actionable warnings, plus an optional WAV
  recorder (`debug_recordings`) that you browse and play in the Home Assistant sidebar panel
  (including iOS Safari). The same page shows the startup/service status.
- Serialises decodes behind one lock so two satellites cannot thrash four Pi cores.
- Optional early decode (`early_decode`, off by default, with `vad` and a Cohere GGUF model (`cohere-nano-*` or `cohere-2b-q4km`)): starts decoding at the first 0.3 s pause and saves up to `vad_silence_seconds - 0.3` s per command; see [DOCS.md](wyoming-parakeet/DOCS.md#early-decode).

## Performance

Measured on x86 (8 cores, 4 threads), int8 weights:

| Variant | Load | RTF (7.4 s clip) | Peak RSS |
|---|---|---|---|
| `tdt-int8` (default, recommended for a Pi 4) | 1.0 s | 0.021 | 324 MB |
| `ctc-int8` | 1.0 s | 0.014 | 320 MB |

Other variants, measured in one run on the same x86 box against `tdt-int8`, with German,
Spanish and French test clips all transcribed correctly:

| Variant | Languages | Download | Peak RSS | Speed vs `tdt-int8` |
|---|---|---|---|---|
| `parakeet-v3-int8` | 25 European | 487 MB | ~920 MB | ~3x slower |
| `canary-int8` | en, de, es, fr | 154 MB | ~430 MB | ~5.5x slower |
| `cohere-nano-int8` | 14 languages | 518 MB | ~610 MB | ~2.5x slower; uses the pipeline language |
| `cohere-nano-q4km` | 14 languages | 335 MB | 403 MB | ~2x slower; 4-bit GGUF via transcribe.cpp (emulated Pi 4: about 2x the time of int8) |
| `cohere-nano-q4ks` | 14 languages | 307 MB | 377 MB | ~2.5x slower; smaller 4-bit GGUF (community, English-calibrated) |
| `cohere-nano-q3km` | 14 languages | 279 MB | 350 MB | ~3x slower; 3-bit GGUF (community, English-calibrated) |
| `cohere-nano-q3ks` | 14 languages | 252 MB | 324 MB | ~2.5x slower; smaller 3-bit GGUF |
| `cohere-nano-q2k` | 14 languages | 224 MB | 298 MB | ~2.5x slower; 2-bit GGUF, smallest, slightly less accurate |
| `cohere-2b-q4km` | 14 languages | 1.4 GB | ~1.5 GB (PC) | 77 ms per second of audio on a PC, about 3x `cohere-nano-q4km`; word error 3.5 % en / 3.0 % de on a PC; not timed on a Pi 4 |
| `tinyasr` | 8 languages | 100 MB (gzip) | ~50 MB per loaded pack (PC) | 10 ms per second of audio on a PC; word error 7.3 % en / 7.6 % de on a PC; not timed on a Pi 4 |
| `nemotron-int8` | en, streaming | 464 MB | ~950 MB | ~9x compute; not for a Pi 4 |

Seconds per model are in [DOCS.md](wyoming-parakeet/DOCS.md#speed). On a real Pi 4, `tdt-int8` takes about
0.9 s for a 3 to 4 second command without word lists; `cohere-nano-q3km` takes about 0.9 s per second of audio.
Word error and ms per second of audio on a PC: see the table in [DOCS.md](wyoming-parakeet/DOCS.md#speed);
neither `cohere-2b-q4km` nor `tinyasr` has been timed on a Raspberry Pi 4.

Design targets for a Pi 4 (run `scripts/bench.py` on the Pi): RSS < 500 MB,
cold start < 15 s, RTF ≤ 0.35. `scripts/bench.py` produces the real numbers.

## Install as a Home Assistant add-on

1. *Settings → Add-ons → Add-on store → ⋮ → Repositories* → add `https://github.com/pommersche11b-netizen/ha-pi-asr`.
2. Install **Wyoming Parakeet ASR**, pick `variant` (`tdt-int8` for English,
   `parakeet-v3-int8`, `canary-int8`, `cohere-2b-q4km`, `tinyasr` or a `cohere-nano*` variant for other languages), start it.
3. It should be auto-discovered as a Wyoming service. Otherwise *Settings → Devices &
   services → Add integration → Wyoming Protocol*, host = your HA host, port `10300`.
4. In an Assist pipeline, choose `parakeet-onnx` as the speech-to-text engine.

First start downloads the model (~108 MB for `tdt-int8`, up to 518 MB for `cohere-nano-int8`) into `/data/models` (one to three minutes on a
Pi's uplink); afterwards it starts from disk in a few seconds.

## Standalone (Docker, not HAOS)

```bash
docker compose up -d
# or
docker build -t wyoming-parakeet:local wyoming-parakeet
docker run --rm -p 127.0.0.1:10300:10300 -v "$PWD/data:/data" wyoming-parakeet:local
```

## Develop

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -m "not integration" -q     # unit tests, no model needed
.venv/bin/python -m pytest -m integration -q           # needs .cache/models
.venv/bin/ruff check .
```

Send a WAV to a running server:

```bash
.venv/bin/python scripts/smoke_client.py --host 127.0.0.1 --port 10300 --describe
.venv/bin/python scripts/smoke_client.py --host 127.0.0.1 --port 10300 some.wav
```

## Layout

```
repository.json                     add-on repository manifest
docker-compose.yml                  standalone deployment
scripts/smoke_client.py             Wyoming client: describe + transcribe a WAV
scripts/bench.py                    load time, RTF, peak RSS per variant
wyoming-parakeet/                   the add-on
  config.yaml  Dockerfile  run.sh  requirements.txt  DOCS.md  CHANGELOG.md
  wyoming_parakeet/                 audio, download, models, handler, CLI
  tests/                            unit + integration tests
```

## Repository guard

Audio recordings, transcript/subtitle files and the learned voice profile must never be
committed: this repository is public and the add-on writes raw room audio. Two layers
enforce it:

- `.gitignore` keeps recordings and audio out of `git status`.
- `scripts/check_no_audio.py` refuses them (by extension, by file signature so a renamed
  WAV is still caught, and by the recorder's own file names) and runs from
  `.githooks/pre-commit` on every commit. It judges the staged bytes, not the working
  tree.

Enable the hook once per clone:

```sh
git config core.hooksPath .githooks
```

Audit everything already tracked, or check the index by hand:

```sh
python3 scripts/check_no_audio.py --all
python3 scripts/check_no_audio.py --staged
```

A deliberate exception needs an entry in `.audio-allowlist` with a `# reason`.
`git commit --no-verify` bypasses the hook, so CI or a reviewer is still the backstop.

## Licence and attribution

Code here: MIT ([`LICENSE`](LICENSE)). Every model, library, licence and notice file is linked in
[`wyoming-parakeet/THIRD_PARTY_NOTICES.md`](wyoming-parakeet/THIRD_PARTY_NOTICES.md). Models: NVIDIA Parakeet TDT-CTC 110M
([card](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m)), Parakeet TDT 0.6B v3
([card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)), Canary 180M Flash
([card](https://huggingface.co/nvidia/canary-180m-flash)), all CC-BY-4.0; Nemotron Speech
Streaming 0.6B ([card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)),
NVIDIA Open Model License; Cohere Transcribe 2.0 Nano
([card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)) and Cohere Transcribe 2.0 (2B,
[card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)), Apache-2.0, in the
sherpa-onnx conversion by [Sporer](https://huggingface.co/Sporer) and the GGUF
conversions by
[handy-computer](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf) and
[stridell](https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF);
Telegram TinyASR ([card](https://huggingface.co/TelegramMessenger/TinyASR)), Apache-2.0.
Runtime: k2-fsa sherpa-onnx (Apache-2.0), transcribe.cpp with ggml (both MIT) and tinyasr
(Apache-2.0, [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)); the image
ships a patched transcribe.cpp library, see `wyoming-parakeet/native/transcribe-cpp/`, and
the tinyasr library, see `wyoming-parakeet/native/tinyasr/`.
