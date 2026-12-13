# Task: finish v0.6.0 "diagnostics + recordings + vad_threshold" for the Wyoming Parakeet add-on

Project: /home/dennis/ha-parakeet-stt (Home Assistant add-on in `wyoming-parakeet/`).
Venv: `/home/dennis/ha-parakeet-stt/.venv` (run tests with `cd /home/dennis/ha-parakeet-stt && uv run --no-sync pytest -q`, lint with `.venv/bin/ruff check . && .venv/bin/ruff format .`).

Rules:
- Only write inside /home/dennis/ha-parakeet-stt (never ref/). Do not touch ~/.hermes, ~/.t3, ~/t3-aura, or any container you did not start.
- Do NOT git commit or push. Leave changes in the working tree.
- Do NOT add an audio "cleanup" / filtering / normalisation feature (the user explicitly declined it).
- Keep the existing code style (type hints, short comments only where needed).

## Already written (read these first, keep their design)

- `wyoming_parakeet/diag.py`: `ArrivalStats` (per-stream chunk arrival: `chunk(seconds)`, `received_seconds`, `longest_gap`, `wall_seconds()`), `diagnose(samples, rate, arrival) -> Diagnosis` with `stream_line()`, `level_line()`, `warnings()`, `tag()`.
- `wyoming_parakeet/recordings.py`: `Recorder(directory, keep)` (save WAV + JSON sidecar, prune to `keep`, `clear()`, `zip_bytes()`), and `serve_web(recorder, port)`, a stdlib `ThreadingHTTPServer` page listing recordings with audio players, per-file download, "Download all (zip)", and "Delete all". Access is allowed only from HA ingress (172.30.32.2) and localhost.
- `wyoming_parakeet/handler.py`: already wired. `ParakeetAsrHandler(..., recorder=Recorder | None)`; every decoded command logs the stream and level lines (plus warnings) and is saved via the recorder with outcome ok/empty/rejected.

## Remaining work

1. **`vad_threshold`**: `vad.py` uses the constant `SPEECH_THRESHOLD = 0.5`. Add a `threshold` parameter to `VadPool.__init__` (default `SPEECH_THRESHOLD`) used in `_build`. CLI `--vad-threshold` (float; validate 0.05–0.95 when `--vad`). Add-on option `vad_threshold: 0.5`, schema `float(0.1,0.95)`. Include it in the "listening on …" log.
2. **CLI/main wiring** (`__main__.py`):
   - `--debug-recordings N` (int, default 0, validate 0–500).
   - `--debug-dir` (default `/share/parakeet-debug`).
   - `--web-port` (int, default 0 meaning off).
   - Build `Recorder(debug_dir, N)` always when `--web-port` > 0 or N > 0. N = 0 must still call `clear()`, which the Recorder constructor already does.
   - Pass `recorder=` through `serve()` into `functools.partial(ParakeetAsrHandler, ...)`.
   - Start `serve_web(recorder, web_port)` when web_port > 0.
   - If the debug dir cannot be created, log an error and continue without recordings; never crash.
3. **Add-on config** (`config.yaml`):
   - Options and schema: `debug_recordings: 0` with schema `int(0,500)`, and `vad_threshold`.
   - `map: - share:rw`.
   - `ingress: true`, `ingress_port: 8099`, `panel_icon: mdi:waveform`, `panel_title: Parakeet`.
   - Version `0.6.0`, and the same in `wyoming_parakeet/__init__.py`.
4. **`run.sh`**: read `debug_recordings` (default 0) and `vad_threshold` (default 0.5). Pass `--vad-threshold` inside the VAD args. Always pass `--debug-recordings`, `--debug-dir /share/parakeet-debug` and `--web-port 8099`. Add them to the startup echo line.
5. **Translations** (`translations/en.yaml`, `translations/de.yaml`): name and description for `vad_threshold` and `debug_recordings`, matching the existing tone.
   - `debug_recordings`: "Keep the last N commands as WAV files for troubleshooting; download them from Open Web UI. 0 = off and deletes them. Recordings are raw room audio."
   - `vad_threshold`: "How sure Silero must be that someone is speaking (0.1–0.95). Raise it (0.6–0.7) for noisy or hissy microphones that never seem to stop talking."
6. **Tests** (new `tests/test_diag.py`, `tests/test_recordings.py`, plus additions to existing tests):
   - `diagnose`: a sine at -20 dBFS over a -60 dBFS noise floor gives speech ≈ -23 dBFS (RMS of a sine), noise ≈ -60, SNR > 30, and no warnings when arrival is real time. Slow arrival (received 3 s over 12 s wall, using a fake clock) produces the "real time" warning. Clipping, DC offset and quiet-speech warnings each trigger.
   - `Recorder`: save 3 with keep=2, and only the newest 2 remain with their sidecars. `clear()` empties. `keep=0` on construction deletes existing files. `resolve()` rejects `../x.wav` and unknown names. `zip_bytes()` contains the wav and json.
   - Web: start `serve_web` on a free port. GET `/` lists the file. GET `/files/<name>` returns `audio/wav`. GET `/files/../../etc/passwd` returns 404. POST `/delete` empties the directory.
   - Handler: with a Recorder in tmp_path, one utterance saves one wav with outcome `ok`. A voice-lock rejection saves outcome `rejected` (see the existing voice-lock handler test for how to fake embeddings).
   - `VadPool` passes the threshold through (monkeypatch or inspect the built config).
7. **Docs** (`DOCS.md`):
   - New option rows for `vad_threshold` and `debug_recordings`.
   - A new section "## Diagnosing a device that works badly" covering:
     - The `stream:` and `level:` log lines, what each warning means, and what to do:
       - slow arrival: update the Companion App; compare the wake word with the mic button;
       - low SNR or high noise floor: raise `vad_threshold`, move the device closer, or enable noise suppression in a browser client;
       - clipping: lower the mic gain;
       - gap: Wi-Fi or a sleeping device.
     - How to compare two devices: set `debug_recordings: 20`, say the same phrase on both, open **Open Web UI** (or the *Parakeet* sidebar panel), and listen or download. Files are also in `/share/parakeet-debug` (Samba or SSH add-on).
     - A privacy note: raw room audio; set it back to 0, which deletes everything.
     - That Wyoming does not tell the add-on which device spoke, so compare by time.
   - Extend the "Reading the log" section with the two new lines.
   - Add a 0.6.0 CHANGELOG entry and a README bullet.
8. **Port**: in `config.yaml`, keep `ports: 10300/tcp: 10300` as it is.

## Definition of done

- `uv run --no-sync pytest -q` all green (currently 84 + new) and `ruff check` clean.
- `docker build -t wyoming-parakeet:dev wyoming-parakeet` succeeds.
- Write a short report to `notes/REPORT-0.6.0.md`: files changed, test count, and any deviation.
