# Changelog

## 0.1.0

Initial release.

- Wyoming ASR service (`parakeet-onnx`) for NVIDIA Parakeet TDT-CTC 110M via sherpa-onnx.
- Four variants: `tdt-int8` (default), `ctc-int8`, `tdt-fp32`, `ctc-fp32`, each pinned by
  archive SHA-256 and downloaded on demand.
- Batch transcription with `max_seconds` guard, 16/32-bit PCM input, stereo downmix, and
  a shared decode lock so concurrent satellites serialise on a 4-core Pi.
- Info event with `supports_transcript_streaming: false`, model name
  `parakeet-tdt_ctc-110m-<variant>`.
- Add-on packaging: `config.yaml`, `Dockerfile` (python:3.11-slim-bookworm, prebuilt
  wheels, no compiler), `run.sh` with supervisor discovery post, DOCS.md.
- Standalone `docker-compose.yml` for non-HAOS hosts.
