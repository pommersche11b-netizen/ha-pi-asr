# Wyoming Parakeet ASR

Local speech-to-text for Home Assistant: NVIDIA **Parakeet TDT-CTC 110M** running on CPU
via [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), exposed as a **Wyoming**
protocol service on port 10300. A drop-in sibling of `moonshine-onnx`: both appear in
*Settings → Devices & services → Wyoming Protocol*, and you pick one per Assist pipeline.

Built for a Raspberry Pi 4 (4 GB, 64-bit HAOS), runs anywhere a manylinux wheel for
`sherpa-onnx` exists (aarch64 and x86_64).

## What it does

- Batch transcription of one utterance per Wyoming request (no partial transcripts; HA
  Assist already does VAD, so this is the right shape).
- English, punctuation and capitalisation (TDT head), 110M parameters.
- Downloads and SHA-256-verifies its model on first start, then never touches the network.
- Serialises decodes behind one lock so two satellites cannot thrash four Pi cores.

## Performance

Measured on x86 (8 cores, 4 threads), int8 weights:

| Variant | Load | RTF (7.4 s clip) | Peak RSS |
|---|---|---|---|
| `tdt-int8` (default) | 1.0 s | 0.021 | 324 MB |
| `ctc-int8` | 1.0 s | 0.014 | 320 MB |

Targets on a Pi 4: RSS < 500 MB, cold start < 15 s, RTF ≤ 0.35. Run `scripts/bench.py`
on the Pi to get the real numbers.

## Install as a Home Assistant add-on

1. *Settings → Add-ons → Add-on store → ⋮ → Repositories* → add `https://github.com/pommersche11b-netizen/ha-pi-asr`.
2. Install **Wyoming Parakeet ASR**, pick `variant` (start with `tdt-int8`), start it.
3. It should be auto-discovered as a Wyoming service. Otherwise *Settings → Devices &
   services → Add integration → Wyoming Protocol*, host = your HA host, port `10300`.
4. In an Assist pipeline, choose `parakeet-onnx` as the speech-to-text engine.

First start downloads ~108 MB of model into `/data/models` (one to three minutes on a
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
/home/dennis/.local/bin/python3.11 -m venv .venv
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

## Licence and attribution

Code here: MIT. Model: NVIDIA Parakeet TDT-CTC 110M
([card](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m)), CC-BY-4.0. Runtime: k2-fsa
sherpa-onnx (Apache-2.0).
