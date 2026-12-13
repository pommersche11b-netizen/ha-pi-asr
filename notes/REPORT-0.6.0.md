# REPORT 0.6.0 — diagnostics + recordings + vad_threshold

Date: 2026-12-12
Working tree only: nothing committed, nothing pushed.

## What shipped

1. `vad_threshold`: `VadPool(..., threshold=SPEECH_THRESHOLD)` used in `_build()`;
   `--vad-threshold` (float, validated 0.05–0.95 when `--vad`); add-on option
   `vad_threshold: 0.5` / schema `float(0.1,0.95)`; the value is in the
   `listening on …` line as `vad=on, 0.7s silence, threshold 0.6`.
2. CLI/main wiring: `--debug-recordings N` (0–500), `--debug-dir`
   (default `/share/parakeet-debug`), `--web-port` (default 0 = off). A `Recorder`
   is built when N > 0 or web_port > 0 (so N = 0 still empties the directory), it is
   passed through `serve()` into the handler partial, and `serve_web()` starts when
   web_port > 0. An unusable debug directory logs an error and the ASR server keeps
   running without recordings.
3. Add-on config: version 0.6.0 (also `wyoming_parakeet/__init__.py`), `map: - share:rw`,
   `ingress: true`, `ingress_port: 8099`, `panel_icon: mdi:waveform`,
   `panel_title: Parakeet`, options/schema for `vad_threshold` and `debug_recordings`.
   `ports: 10300/tcp: 10300` unchanged.
4. `run.sh`: reads `debug_recordings` (default 0) and `vad_threshold` (default 0.5),
   passes `--vad-threshold` inside the VAD args and always passes
   `--debug-recordings`, `--debug-dir /share/parakeet-debug`, `--web-port 8099`;
   startup echo line extended.
5. Translations EN/DE for both new options, matching the existing tone.
6. Tests: new `tests/test_diag.py` (7), `tests/test_recordings.py` (8), two recorder
   tests in `test_handler.py`, two threshold/parser tests in `test_vad.py`.
7. Docs: option rows, extended "Reading the log", new section
   "Diagnosing a device that works badly" (warning table, comparing two devices,
   privacy note, "Wyoming does not say which device spoke"), CHANGELOG 0.6.0 entry,
   README bullet.

## Files changed

Modified (tracked):

```
README.md
scripts/check_addon_config.py
wyoming-parakeet/CHANGELOG.md
wyoming-parakeet/DOCS.md
wyoming-parakeet/config.yaml
wyoming-parakeet/run.sh
wyoming-parakeet/tests/test_handler.py
wyoming-parakeet/tests/test_vad.py
wyoming-parakeet/translations/de.yaml
wyoming-parakeet/translations/en.yaml
wyoming-parakeet/wyoming_parakeet/__init__.py
wyoming-parakeet/wyoming_parakeet/__main__.py
wyoming-parakeet/wyoming_parakeet/handler.py
wyoming-parakeet/wyoming_parakeet/vad.py
```

New (untracked): `wyoming_parakeet/diag.py`, `wyoming_parakeet/recordings.py`,
`tests/test_diag.py`, `tests/test_recordings.py`.

## Test results (real output)

- `uv run --no-sync pytest -q -m "not integration"` → **93 passed, 10 deselected** (1.5 s).
- Integration, run in two groups (the DoD command in one process dies, see below):
  - `-k transcribes` → **6 passed** (12.1 s)
  - `-k vad_ends` → **4 passed** (10.8 s)
  - the four VAD cases also each pass individually (`[0.7-2048-1]`, `[1.5-2048-1]`,
    `[0.7-None-1]`, `[1.5-2048-8]`).
- Total collected: **103 tests** (was 84).

`ruff check .` → All checks passed. `ruff format --check .` → 29 files already formatted.
`scripts/check_addon_config.py wyoming-parakeet/config.yaml` → OK.
`bash -n wyoming-parakeet/run.sh` → OK. EN/DE/config YAML all parse (12 keys each).

Docker: `docker build -t wyoming-parakeet:dev wyoming-parakeet` succeeded
(sha256:59b97520ee9f…, 285 MB).

## Deviations / notes

1. **Full single-process `pytest -q` is SIGKILLed (exit 137) on this box, always at the
   same point** (58 unit tests + 9th integration test), while every test passes in
   groups. Cause is environment, not the code: the integration tests never free the
   ~0.4–1 GB recognizers they load, and this host has ~4.6 GB available with no swap
   (other tenants hold ~11 GB). Verified: collection order maps dot 67 to the last
   VAD case, that case passes alone and inside its group, and the memory watcher showed
   availability dropping to 2.2 GB before the kill. It is the same case that flaked at
   baseline before any of this work.
2. `scripts/check_addon_config.py`: added `ingress_port` to its `OPTIONAL` allow-list.
   The required `ingress_port` key is a valid HA add-on key; the local checker
   rejected it as unknown.
3. `--web-port` is validated 0–65535 (the task only defined 0 = off), and `serve_web`
   failures (e.g. port taken) are logged and do not stop the ASR server. Same policy as
   the required "debug dir unusable" rule.
4. ruff format reformatted the pre-existing `diag.py` and fixed two line lengths plus
   the import order in `handler.py`; no behavioural change.
5. The startup echo line also prints `debug_dir=/share/parakeet-debug`, and main logs one
   `recordings: keeping the last N …` (or `off, … is empty`) line at startup.
6. Threshold ranges differ on purpose, per the task: CLI validates 0.05–0.95, add-on
   schema says `float(0.1,0.95)`.
7. No audio cleanup/filtering/normalisation was added.
