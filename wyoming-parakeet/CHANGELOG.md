# Changelog

## 0.7.1

- New option `clean_transcript` (default on): `cohere-nano-int8` leaves out fillers such as "uh".
  Off keeps them. Checked on a generated clip: on gives "35 degrees", off gives "uh, 35 degrees".
- The licence of each model is shown in the **Model** option description (English and German;
  Home Assistant shows these as plain text, so copy the URL) and in a per-model table in the
  Documentation tab, where the links are clickable. The licence is also logged when a model
  download starts.

## 0.7.0

- New variant `cohere-nano-int8`: Cohere Transcribe 2.0 Nano (8-bit),
  14 languages, using the Assist pipeline's language (needs sherpa-onnx 2.0.4). Weights
  come from Hugging Face, pinned to a commit and verified per file by SHA-256. No
  timestamps; audio is decoded in 30 s pieces. `tdt-int8` remains the Pi 4 default.
- The Wyoming program attribution now reads "k2-fsa sherpa-onnx" (the model's own vendor
  is listed per model).
- Model install check for file-set variants now requires every file at its exact size, so an
  incomplete directory is downloaded again; stale `.files-*`, `.extract-*` and `.download-*`
  leftovers from an interrupted download are removed before a new one starts.
- Added `LICENSE` (MIT) and `THIRD_PARTY_NOTICES.md`, which links the licence and notice
  file of every model, runtime library and optional model; the Cohere `LICENSE` and
  `NOTICE.md` are downloaded next to the model.
- Model files that are not a single archive are now supported by the downloader; they are
  staged and only installed once every file has verified.

## 0.6.3

- A VAD detector acquired while a connection is cancelled is returned to the pool.
- A decode that is only queued behind another connection is cancelled on disconnect,
  releasing its audio and detector at once; a decode already running is left alone.
- One `slow_client_seconds` value now drives both slow-stream limits internally, and
  the logs and startup line report the configured value.
- Documented: audio that arrives before a stream is detected as slow counts towards the
  limit, so a transcript can exceed `slow_client_seconds`.

## 0.6.2

- `slow_client_seconds` defaults to 3 seconds and sets both the received-audio
  limit and delivery gap for detected slow streams. A short limit can truncate speech.
- Avoid starting a queued decode after its connection closes.

## 0.6.1

- New option `slow_client` (**off by default**): compatibility for devices that upload far
  slower than real time. Each command is measured; only a stream arriving below `0.5x` real
  time is treated as slow, and it is then ended 8 s after the client stops sending audio
  (what arrived is transcribed). A normal device behaves exactly as before. It cannot make
  such a device faster. No wall-clock deadline runs before slow delivery has been measured,
  and "no speech" is still judged on audio that arrived, so a pause before speaking can
  never be answered with an empty transcript.
- `max_seconds` now transcribes the audio that arrived instead of returning an empty
  transcript. The cap is enforced by truncating to `max_seconds` of whole frames, so a
  single oversized chunk cannot grow the buffer or the streaming feed past it; what
  arrived is decoded. The warning reads `audio reached max_seconds=…; transcribing what
  arrived`. This applies with or without `slow_client`.
- The transcript log line shows the arrival rate: `transcript (3.1s audio in 20.1s wall,
  0.15x, decode 854 ms, RTF 0.28, pipeline language en): …`. The wall figure is frozen
  before the decode, so decode latency does not skew it.
- Silence is no longer reported as a noisy or quiet microphone (`0 dB` SNR by
  construction), and the misleading "try a higher `vad_threshold`" hint for quiet speech
  is gone. A recording with no audible speech logs one line saying so.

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
