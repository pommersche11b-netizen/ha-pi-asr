# Changelog

## 0.6.0

- Every command now logs two diagnosis lines before the transcript: `stream:` (audio
  length against wall time, chunk count, longest gap) and `level:` (speech level, noise
  floor, SNR, clipping, DC offset), plus one warning per problem found.
- New option `vad_threshold` (default 0.5): how sure Silero must be that someone is
  speaking. Raise it for noisy or hissy microphones that never stop "talking".
- New option `debug_recordings` (default 0): keep the last N commands as WAV files with a
  JSON sidecar (transcript, outcome, diagnosis) in `/share/parakeet-debug`, and browse,
  play, download or delete them in **Open Web UI** (sidebar panel *Parakeet*, port 8099,
  reachable only through Home Assistant ingress and localhost). With 0 the directory is
  emptied at start.

## 0.5.0

- New `variant: nemotron-int8`: NVIDIA Nemotron Speech Streaming 0.6B (English, 560 ms
  chunks). It transcribes while you speak, so the transcript is ready about 0.15 s after
  you stop. Heavy: about 17x the compute of `tdt-int8`, too slow for a Pi 4.
- The transcript log line shows the decode time after speech and while speaking for
  streaming models.

## 0.4.0

- Voice lock (speaker verification, 3D-Speaker CAM++ via sherpa-onnx), off by default:
  `voice_lock`, `voice_lock_samples`, `voice_lock_threshold`, `voice_lock_reset`. The next
  commands after switching it on teach it your voice; other voices then get an empty
  transcript.
- Each transcript log line now shows audio length, decode time, RTF and the pipeline
  language (labelled as such: `parakeet-v3-int8` detects the language itself).

## 0.3.2

- Model download and unpack log progress every 5 % (and at least every 30 s) with MB/s and
  time remaining, then the total time and average speed when done.
- Unpacking reads the archive once instead of twice, which roughly halves the unpack time.
- The add-on now announces itself to Home Assistant however long the first download takes;
  before, it gave up after 3 minutes, so a new install of `parakeet-v3-int8` on a Pi was
  not discovered.
- Docs: what to expect on first start and after changing the model.

## 0.3.1

- `vad` is now on by default for new installs. Existing installs keep the value saved in
  their configuration; switch it on under *Configuration* and reload the Wyoming integration.
- Docs: troubleshooting for "port 10300 is already in use" during upgrades.

## 0.3.0

- Optional server-side voice activity detection (Silero VAD via sherpa-onnx), off by default:
  - `vad` switch and `vad_silence_seconds` (default 0.7) in the add-on settings.
  - Reports `requires_external_vad: false` so Home Assistant hands end-of-speech detection to
    the add-on, sends `voice-started` / `voice-stopped` events, and returns the transcript as
    soon as the silence is reached.
  - Honours the Wyoming `vad_sensitivity` field (relaxed / default / aggressive).
- Setting names and descriptions in English and German.

## 0.2.0

- Multilingual variants:
  - `parakeet-v3-int8`: NVIDIA Parakeet TDT 0.6B v3, 25 European languages, detects the
    language itself (487 MB download, ~920 MB RAM).
  - `canary-int8`: NVIDIA Canary 180M Flash, English/German/Spanish/French, switches to
    the Assist pipeline's language per request (154 MB download, ~430 MB RAM).
- The Wyoming `info` event lists each variant's real languages, so Home Assistant offers
  the engine in non-English pipelines.
- Transcripts report the language used instead of always `en`.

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
