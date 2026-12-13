# Handoff: Wyoming Parakeet ASR add-on

Updated 2026-12-13. Repo: `/home/dennis/ha-parakeet-stt`, remote
`https://github.com/pommersche11b-netizen/ha-pi-asr` (branch `main`). The user's Raspberry Pi 4
(HAOS) installs the add-on from that GitHub repo, so a change reaches the Pi only after a push.

## Current state

- **Pushed:** v0.6.0 (`78cf658`, diagnostics, recordings, `vad_threshold`) and the audio guard
  (`28a2ff5`) are on GitHub; `origin/main` = `28a2ff5` as of 2026-12-13. The Pi is still running
  0.4.x/0.5.0 with VAD on, which works well ("crazy fast", "works really well"), so the next step
  is updating it.
- Hermes worker built 0.6.0; the lead reviewed every changed file, ran the tests and the container
  check (results below). **Nothing of 0.6.0 has run on the Pi yet.**
- Two small review fixes on top of Hermes' work in `recordings.py`: the file-name regex now ends
  in `\Z` (a trailing newline is rejected), the delete POST accepts only the exact path `delete`,
  and the page escapes the recording length.

## Verified for v0.6.0 (2026-12-13)

- `uv run --no-sync pytest -q -m "not integration"` from `wyoming-parakeet/` → **93 passed**.
- From the repo root (the model dir is relative to the cwd):
  `uv run --no-sync pytest -q -m integration -k transcribes` → **6 passed**;
  `-k vad_ends` → **4 passed**. A single full `pytest` run is still SIGKILLed by the host's
  memory limit; that is environmental (the integration tests keep their recognizers loaded).
- `ruff check .`, `ruff format --check .`, `scripts/check_addon_config.py`, `bash -n run.sh`,
  and all three YAML files pass.
- Container (`wyoming-parakeet:dev` rebuilt from 0.6.0): a real command logged
  `stream: 7.4s audio in 0.1s wall (122.15x real time)…`, `level: speech -18 dBFS, noise floor
  -72 dBFS, SNR 53 dB, …` and the correct transcript; the WAV plus JSON sidecar appeared in
  `/share/parakeet-debug`. From inside the container (127.0.0.1) `/` listed it, `/files/<name>`
  returned `audio/wav`, `all.zip` contained the WAV and sidecar, `/files/..%2Fx.wav` gave 404,
  and POST `/delete` emptied the directory. A request from the host IP got **403**, so the page
  really is ingress/localhost only. With `debug_recordings: 0` a restart deleted an existing
  recording and logged `recordings: off, … is empty`.

## Next steps

1. Push 0.6.0 when the user says so.
2. Then tell the user how to use it:
   - set `debug_recordings: 20`;
   - say the same phrase on the phone and on the tablet;
   - open **Open Web UI** or the *Parakeet* sidebar panel to listen and download;
   - set it back to 0 afterwards, which deletes the recordings.
3. Not verified yet: nothing of 0.6.0 has run on the Pi. The ingress page and the recordings
   write to `/share` are the parts most worth watching in the Pi's Log tab on first use.

Why v0.6.0 exists: the user's older Samsung tablet works badly while the phone works. Wyoming does
not say which device is speaking, so the add-on now logs, per command:
- `stream:`: arrival rate against real time, chunk count and longest gap; this catches a
  throttling client such as the Companion App wake-word upload bug;
- `level:`: speech and noise level in dBFS, SNR, clipping and DC offset, with warnings;

and it can keep the last N commands as WAV files for download. `vad_threshold` helps hissy
microphones.

## Standing instructions from the user

- **Use Hermes worker to build features**, every time (memory `feedback-hermes-builds`). Lead
  writes the spec, Hermes implements, lead reviews, tests and pushes when asked. Command:
  `cd ~/ha-parakeet-stt && hermes -m worker --provider moa -z "$(cat notes/<prompt>.md)"`, in the
  background.
  - Gotcha: the client often fails with "Gateway disconnected; turn outcome is unknown" while
    Hermes **keeps working on its server**. Don't resend. Watch file timestamps or the report file,
    or resume with `--resume <session-id>` (from `hermes sessions list`).
- Commit and push only when asked (each feature so far was pushed on request).
- Write English and German translations for every option (`translations/en.yaml`,
  `translations/de.yaml`).
- `tdt-int8` is the default and recommended model for the Pi 4. `nemotron-int8` is labelled too
  slow for a Pi 4.

## Version history

| Version | What |
|---|---|
| 0.1.0 | Parakeet TDT-CTC 110M via sherpa-onnx, Wyoming ASR, HA add-on, discovery |
| 0.2.0 | `parakeet-v3-int8` (25 languages, auto-detected) and `canary-int8` (en/de/es/fr) |
| 0.3.0 | Server-side Silero VAD (`requires_external_vad: false`), `vad_silence_seconds`; reviewed by Gemini Neon and GPT-6.3 Astra |
| 0.3.1 | VAD on by default; docs for "port 10300 already in use" (a leftover STT add-on) |
| 0.3.2 | Download and unpack progress every 5 % with MB/s; single-pass unpack; discovery waits however long the download takes |
| 0.4.0 | Voice lock (CAM++ speaker verification, enrolled from the next N commands, profile in `/data/models/voice_profile.json`); decode timing in the log |
| 0.5.0 | `nemotron-int8` (Nemotron Speech Streaming 0.6B, 560 ms chunks, decodes while you speak; about 17x the compute of `tdt-int8`) |
| 0.6.0 | `debug_recordings` WAV recorder + ingress download page, per-command `stream:`/`level:` diagnostics, `vad_threshold` (pushed 2026-12-13) |

## Key facts and measurements

- Pi 4 downloads at about 1.5 MB/s. First start: about 1½ min for `tdt-int8`, about 6 min for
  `parakeet-v3-int8`.
- Compute per second of audio on the x86 dev box: `tdt-int8` 0.013 s, `parakeet-v3-int8` 0.04 s,
  `nemotron-int8` 0.22 s.
- Voice lock: same speaker scored 0.69–0.88, different speakers 0.32 or lower; threshold 0.5. The
  voice lock is not yet tried on the Pi.
- Home Assistant does not forward `vad_sensitivity` to Wyoming STT. Older Home Assistant builds
  had the satellite STT_VAD_END issue (#178614, fixed October 2026).
- Model cache for tests: `.cache/models` (`tdt`, `ctc`, `v3`, `canary`, `nemotron-560ms`,
  `silero_vad.onnx`, `spk.onnx`).
- `ref/` holds read-only reference clones (gitignored); don't edit them.
- Not resolved: the user's Assist reply mentioned one empty transcript; not looked into.

## Files

- Add-on: `wyoming-parakeet/` (`config.yaml`, `run.sh`, `Dockerfile`, `DOCS.md`, `CHANGELOG.md`,
  `translations/`).
- Package: `wyoming-parakeet/wyoming_parakeet/`:
  - `models.py`: variants, recognizers, streaming;
  - `handler.py`: Wyoming events, VAD, voice lock, diagnostics;
  - `vad.py`, `voicelock.py`, `download.py`, `progress.py`, `diag.py`, `recordings.py`;
  - `__main__.py`: CLI.
- Notes: `notes/` (Hermes prompts and reports, benchmarks). `notes/hermes-*.log` files are scratch.
