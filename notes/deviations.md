# Deviations from SPEC

Each entry: what the SPEC said, what reality is, and what the code does.

## D1 — Model archive internal file names (SPEC §3)

SPEC said the exact names must be read from the extracted archive during Phase 0.
Ground truth (verified Phase 0):

- TDT int8: `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`.
- CTC int8: single `model.int8.onnx`, `tokens.txt`.

`models.py` locates files by glob (`encoder*.onnx`, `decoder*.onnx`, `joiner*.onnx`,
`model*.onnx`), preferring `*.int8.onnx` for int8 variants, and asserts presence at load
time, so fp32 variants (single non-int8 `.onnx` per component) resolve without a hardcoded name.

## D2 — sherpa-onnx API names (SPEC §3)

SPEC's `from_transducer(..., model_type="nemo_transducer", decoding_method="greedy_search")`
and `from_nemo_ctc(model=, tokens=)` are correct for **sherpa-onnx 2.0.4**. No rename was
needed; the pins are `sherpa-onnx==2.0.4`, `wyoming==1.12.0`, `numpy==2.4.6`.

## D3 — wyoming Info construction (SPEC §4)

SPEC allowed a raw `Event` fallback. Not needed: wyoming 1.12.0 exposes
`Info/AsrProgram/AsrModel/Attribution` (incl. `supports_transcript_streaming`), so the
typed objects are used and serialised via `.event()`.

## D4 — Add-on base image / no `image:` key (SPEC §6)

SPEC mandates `python:3.11-slim-bookworm` with HA building the Dockerfile locally and no
`image:` key in v0.1. Kept as specified (this is a plain Dockerfile add-on, not an
S6/`$BUILD_FROM` base-image add-on like the moonshine reference).
