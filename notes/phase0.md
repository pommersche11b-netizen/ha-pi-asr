# Phase 0 — Ground truth (verified)

Date: 2026-12-12. Host: x86_64 Linux (Debian 13 kernel 6.12), dev box (not the Pi).

## 1. Environment

Interpreter: `/home/dennis/.local/bin/python3.11 -m venv .venv` → **Python 3.11.15**

Installed from PyPI (unpinned on install, then pinned below):

| Package | Version |
|---|---|
| sherpa-onnx | 2.0.4 |
| sherpa-onnx-core | 2.0.4 |
| wyoming | 1.12.0 |
| numpy | 2.4.6 |
| pytest | 9.2.0 |
| pytest-asyncio | 1.5.0 |
| ruff | 0.17.7 |

Chosen pins (see `wyoming-parakeet/requirements.txt`, `pyproject.toml`):
`sherpa-onnx==2.0.4`, `wyoming==1.12.0`, `numpy==2.4.6`.

## 2. Model archives (SHA-256 verified)

Downloaded to `.cache/models/` (gitignored) from
`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/`.

| Archive | Size | SHA-256 | Result |
|---|---|---|---|
| `sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2` | 108,035,095 B | `f628312e…32cfe9b` | OK |
| `sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2` | 104,337,827 B | `17f94500…5703630b` | OK |

Verified with `sha256sum -c` against the SPEC §3 digests.

## 3. Extracted layout (ground truth, not guessed)

```
sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8/   (131 MB)
  encoder.int8.onnx
  decoder.int8.onnx
  joiner.int8.onnx
  tokens.txt
  test_wavs/0.wav, test_wavs/en-english.wav

sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8/          (126 MB)
  model.int8.onnx
  tokens.txt
  test_wavs/0.wav, test_wavs/1.wav
```

Note: TDT uses the three-file encoder/decoder/joiner set; CTC uses a single
`model.int8.onnx`. Both archives contain `tokens.txt` and a `test_wavs/` dir.
`test_wavs/0.wav` is 16 kHz, 16-bit mono, 7.435 s.

## 4. sherpa-onnx API (2.0.4) — actual signatures

```python
OfflineRecognizer.from_transducer(
    encoder, decoder, joiner, tokens, num_threads=1, sample_rate=16000,
    feature_dim=80, dither=0.0, decoding_method="greedy_search",
    max_active_paths=4, ..., provider="cpu", model_type="transducer", ...
)
OfflineRecognizer.from_nemo_ctc(
    model, tokens, num_threads=1, sample_rate=16000, feature_dim=80,
    decoding_method="greedy_search", ...
)
```

`model_type="nemo_transducer"` is accepted by `from_transducer` in 2.0.4.

## 5. wyoming 1.12.0 info fields

```python
Attribution(name: str, url: str)
AsrModel(name, attribution, installed, description, version, languages)
AsrProgram(name, attribution, installed, description, version, models,
           supports_transcript_streaming=False, requires_external_vad=True,
           prefers_auto_gain_enabled=True, prefers_noise_reduction_enabled=True)
Info(asr=[...], tts=[...], handle=[...], intent=[...], wake=[...], mic=[...],
     snd=[...], satellite=None)
```

`supports_transcript_streaming` exists → build info with the typed
`wyoming.info.Info/AsrProgram/AsrModel/Attribution` objects, not a raw Event.

## 6. Gate result — PASS

Command: `.venv/bin/python notes/phase0_probe.py`

```
TDT 0.wav -> "Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait."
CTC 0.wav -> "Well, I don't wish to see it any more, observed Phoebe, turning away her eyes. It is certainly very like the old portrait."
GATE: PASS
```

Both variants transcribe the test WAV correctly with punctuation and
capitalisation (TDT carries punctuation; CTC output matched here on this clip).
