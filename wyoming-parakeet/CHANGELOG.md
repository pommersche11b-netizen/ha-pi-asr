# Changelog

## 0.18.0

- New model `cohere-2b-q4km`: the larger Cohere Transcribe 2.0 (2B), 1.4 GB. It made the fewest
  mistakes in our tests, but takes about 3 times as long as `cohere-nano-q4km` and needs about
  1.5 GB of memory, so it is meant for a faster machine than a Pi 4. Everything that works with
  the small Cohere models works with it. The log warns when the machine has less than 4 GB.
- New model `tinyasr`: Telegram TinyASR for English, German, French, Spanish, Italian,
  Portuguese, Russian and Ukrainian. Very fast and small (about 50 MB of memory per language
  group), but less accurate than the Cohere models. It uses the pipeline's language.
  `early_decode` and `section_decode` are not available for it.
- Neither has been timed on a Raspberry Pi 4 yet. `tdt-int8` stays the default.
- Docs: `early_decode`, `section_decode` and three of the small Cohere models have run on a real
  Pi 4; the text still said they had not.

## 0.17.1

- Near silence no longer reaches the speech model, which could invent a word from it. Audio
  that never gets louder than -60 dBFS now gives an empty transcript (before: -70 dBFS).
- When a device opens a recording but sends no audio, the log now says so in one clear
  warning, with what to check: microphone permission, app and network on that device.

## 0.17.0

- The small Cohere models (`cohere-nano-q4km`, `-q4ks`, `-q3km`, `-q3ks`, `-q2k`) answer sooner
  after the system had dropped the model from memory. Linux may do that when it needs the memory
  while the add-on is idle; the next command then waited for the SD card. The add-on now reads the
  missing parts back while you speak. Nothing is held in memory for it and there is no new option.
  A line in the log says when it happened.

## 0.16.0

- New option `section_overlap_seconds` (0 to 3, default 0 = off): with `section_decode`
  on, each section after the first also hears the last seconds of speech of the previous
  section, and the words heard twice are removed when the texts are joined. Off keeps the
  previous behaviour exactly. It removes most false full stops at section boundaries; it does
  not change the number of wrong words. Each repeat adds a little decode time.

## 0.15.0

- New option `resume_listening` (off by default): when the end of speech is detected, the
  command stays open while the text is decoded. If speech resumes before the transcript is
  sent, the command continues instead of ending at the detected pause. Home Assistant keeps
  the microphone on until the text arrives, so speech in that window used to be lost. No
  added wait when you do not speak again; `early_decode` and `section_decode` work with it.
  Needs `vad` and is ignored for streaming models. Not yet measured on a real Pi 4.

## 0.14.0

- Five new options tune the pauses of `early_decode` and `section_decode`, independent of the main
  VAD settings. Their defaults keep the previous behaviour exactly:
  - `early_pause_seconds` (0.2 to 3, default 0.3): silence that starts an early decode. `early_threshold`
    (0.1 to 0.95, unset by default): Silero threshold of the early pause, following `vad_threshold` when
    unset.
  - `section_min_seconds` (1 to 60, default 4), `section_pause_seconds` (0.2 to 5, default 0.5) and
    `section_soft_seconds` (1 to 300, default 8) set the shortest speech and pause that keep a section,
    and the section length from which any early pause is enough.
  - Lowering `early_pause_seconds` starts sooner but wastes more starts. Lowering the section values
    makes the wait shorter but adds false full stops and less context. A higher `early_threshold`
    finds pauses in noise more easily but may treat soft words as a pause; the text stays safe because
    resumed speech is decoded and the tail check still runs.
  - If `section_pause_seconds` is below `early_pause_seconds`, the early pause is what counts and the
    startup log says so. If `section_soft_seconds` is at or below `section_min_seconds`, any early
    pause ends a section from the minimum length on. The startup log reports the effective values.

## 0.13.0

- New option `section_decode` (off by default), an extension of `early_decode`: when a pause
  of at least 0.5 s follows at least 4 s of speech, the early decode is kept as a finished
  section and only the audio after it is decoded later. Once a section is 8 s long, a pause
  of about 0.3 s is enough. For longer dictation. Needs
  `early_decode`, a `vad_silence_seconds` above 0.6 (best with 1 or more) and one of the
  small Cohere models. A section can set a full stop in the middle of a sentence.
  On a PC, 100 dictations of two read FLEURS sentences with `cohere-nano-q3km` had word
  errors German 5.70 % in sections vs 5.34 % whole (5 words more of 1387), English 5.76 %
  vs 5.81 %. Not yet measured on a real Pi 4.
- The transcript log line adds the number of kept sections, e.g. `2 sections done while
  you spoke`; decode time, decoded seconds and speed use the sums over all pieces.

## 0.12.1

- `early_decode`: a click or bump shortly after a pause no longer throws away the early text.
  When the normal decode keeps a little more sound than the early start covered, a second,
  more sensitive voice check now decides whether that sound is speech: soft words still fall
  back to the normal decode, while most clicks and bumps keep the early result. In 224 test
  commands with soft words, knocks and room noise the text was the same with and without it.
- The log now says why an early start was discarded, for example
  `1 early start discarded (you talked on)` or
  `3 early starts discarded (2x you talked on, sound after the pause may be speech)`.

## 0.12.0

- New option `early_decode` (off by default): with voice activity detection and one of the
  small transcribe.cpp Cohere models (`cohere-nano-q4km`, `cohere-nano-q4ks`,
  `cohere-nano-q3km`, `cohere-nano-q3ks`, `cohere-nano-q2k`), decoding starts at the first
  pause of 0.3 s instead of waiting for `vad_silence_seconds`. If you talk on, the decode is
  cancelled; if the command ends there, its result is used. Saves up to
  `vad_silence_seconds - 0.3` s per command and costs extra CPU time whenever you pause
  mid-sentence. The early text is used only if it covers all the speech the normal decode
  would hear; accuracy does not change. With 1.0 s of silence
  it gained about 0.6 s on a PC imitating a Pi 4; not yet measured on a real Pi 4.

## 0.11.1

- Speed overview of all models in the *Model* setting and in the documentation: decode times
  measured again on one PC, plus the first real Pi 4 times for `tdt-int8` and
  three Cohere files, and the memory of `cohere-nano-q3km` on a Pi 4. Older speed factors that did
  not match are corrected: `parakeet-v3-int8` is about 3x `tdt-int8` (was 1.6x), `canary-int8`
  5.5x (was 2.6x), `cohere-nano-int8` 2.5x (was 4x), `nemotron-int8` 9x (was 17x). On a PC the
  small Cohere files are as fast as `cohere-nano-int8` or slightly faster.
- Word lists cost much more on a Pi 4 than documented: `tdt-int8` took about 2.5 times as long
  with them (the old "about 50 %" was measured on a PC). The setting, the Words page and the
  documentation now say so.
- The documentation shows what word lists do for `cohere-nano-q3km`: a small gain at no cost.
  No other changes.

## 0.11.0

- Three smaller Cohere GGUF variants: `cohere-nano-q3km`, `cohere-nano-q3ks` and
  `cohere-nano-q2k` (community conversion calibrated on English only, same repository,
  pinned revision and Apache-2.0 licence as `cohere-nano-q4ks`). On 140 FLEURS clips
  (70 en / 70 de) the word error rate was 4.6 / 3.9 % (`q4km`), 4.5 / 3.9 % (`q4ks`),
  4.7 / 3.7 % (`q3km`), 4.8 / 3.9 % (`q3ks`) and 4.9 / 4.4 % (`q2k`); int8 was
  4.6 / 4.4 %. Peak memory with a 4-second command on a PC was 403, 377, 350, 324 and
  298 MB (int8 about 610 MB). The smaller files save memory, not time; `q2k` is the
  smallest, slightly slower and slightly less accurate; none was timed on a real Pi 4.
- The Docker image now replaces `libtranscribe.so` inside the `transcribe-cpp-native`
  0.6.0 wheel with a rebuilt library from upstream commit
  `fcdf11ce393741db1bf7a84c9d3b6d74c6684866` that accepts Q2_K and Q3_K weights (the
  official 0.6.0 library rejects them although ggml supports them). Patch, builds and
  rebuild script are in `native/transcribe-cpp/`. Loading `cohere-nano-q3km`,
  `cohere-nano-q3ks` or `cohere-nano-q2k` with an unpatched library now fails with an
  error naming the variant and pointing at that folder.
- Cohere models now cut long pauses before the decode when `vad` is off or
  `vad_silence_seconds` is above 1.8 s: pauses longer than 1.8 s are shortened to 0.5 s
  after the speech and 0.5 s before the next speech; quiet words outside the detected
  speech stay. Recordings, diagnosis and voice lock still use the full audio. Measured
  on synthetic silence and noise about a quarter of the audio was removed and WER was
  roughly unchanged. If commands get cut off at a pause mid-sentence, raise
  `vad_silence_seconds` to about 1 to 1.2; the answer then comes that much later.
  Defaults do not change.

## 0.10.0

- Two new variants, `cohere-nano-q4km` and `cohere-nano-q4ks`: Cohere Transcribe 2.0 Nano
  as 4-bit GGUF files, run by transcribe.cpp instead of sherpa-onnx. Same 14 languages,
  `clean_transcript` and spelling fixes as `cohere-nano-int8`, less memory (on a PC with a
  4-second command: 360 and 340 MB instead of about 610 MB). Accuracy on 140 FLEURS
  clips (en/de) is within noise of int8. On a PC they decode about as fast as int8; in
  Pi 4 emulation they took about twice as long (not yet timed on a real Pi 4).
  `cohere-nano-q4ks` is a community conversion calibrated on English only.
- New dependency `transcribe-cpp==0.6.0` (MIT), loaded only when a GGUF variant is used.
  Other models never touch it. The Docker image drops the bundled Vulkan module (never used).
- Resampling for models that only accept 16 kHz (windowed-sinc low-pass before
  downsampling) in `audio.py`.
- The "Words" page's spelling-fixes-only note now covers the GGUF variants; word lists
  never boost them, as for `cohere-nano-int8`.

## 0.9.1

- Each `transcript` log line now shows the decode time per second of audio, the average since the
  start, and whether word lists are on (with the number of words and the strength). Switch
  `word_lists` off and on and compare the averages to see what it costs on your device.
- Fix: `turn all of the lights on` was changed to `turn all off the lights on`.
- Command fixes no longer change numbers such as `245` to `to 45`: that also hit real values
  like `set brightness 255` or `room 212`. The documentation has a prompt text that lets
  your assistant sort these out. `timer 420 minutes` is still repaired, for a new timer only.
- Fix: sentences such as `the cat likes off` were changed to `lights off`.
- Everyday words that sound like a listed name are kept, also in other languages: `dieser`
  no longer becomes `Deezer`, `böse` `Bose`, `Dachböden` `Dachboden` or `hitting` `heating`.
- Fix: `in the bedroom set the lights to 50` became `dim the bedroom set the lights to 50`, and
  `turn in the bedroom light off` became `turn on`; a few more over-eager command fixes are gone.
- Fix: a word with an unusual slash or colon (such as `AC／DC`) could disable boosting
  for the whole list on `parakeet-v3-int8` and `nemotron-int8`.
- Fix: `nemotron-int8` could be set up for one voice satellite while still decoding for another.
- Fix: a listed `straße` now also replaces `strasse`; accents sent as separate characters work.
- **Words** page: tabs are accepted, long lists of skipped lines are shortened, phones no longer
  autocorrect your names, and a failed model is not shown as still loading.
- Fix: a very long transcript could keep the command fixes busy for seconds.

## 0.9.0

- New option `word_lists` (default on): list names the model gets wrong, brands, people or
  rooms, on a new **Words** page under **Open Web UI**. Changes apply to the next command
  without a restart; the page works while the model is loading and on a phone.
- New checkbox **Fix common mistakes in English commands** on the **Words** page (on by
  default): repairs English commands from the words around them, for example
  `Tim the lights to 20` -> `Dim the lights to 20`, `turn of the lights` ->
  `turn off the lights` and `timer 420 minutes` -> `timer for 20 minutes`. Numbers
  that could be meant, such as 15 or 50, are never changed. English only.
- The **Words** page has a short how-to, and the
  Recordings page links to it. Word list fixes keep the case of correct lowercase entries
  (`Turn on` stays) and capitalise a fix at the start; the English home preset has more
  room and device words.
- Listed words boost the decoder on TDT and streaming models (`tdt-int8`, `parakeet-v3-int8`,
  `nemotron-int8`); every model gets spelling fixes in the transcript. Pick a strength
  (Low/Normal/High); aliases (`Jellyfin = jelly fin`) are used for fixes.
- Presets for smart home and media names (on), English home words and German home words
  (off), plus your own text with line-numbered problems and a list of words the current
  model cannot boost. Settings live in `/data/words.json`; turning `word_lists` off disables
  the feature (faster decoding) while the page still allows editing.
- In tests with synthetic voices, `tdt-int8` got 42 of 75 difficult names right instead of 20,
  `parakeet-v3-int8` 46 of 75 instead of 32 (German: 35 of 45 instead of 19). Word errors in 80
  normal clips did not increase. `nemotron-int8` rose from 30 to 42, with slightly more errors
  in normal speech (2.0 to 2.4 %).
- With the first two presets and command fixes on, 287 of 348 spoken test commands (synthetic voices) came out
  fully right with `tdt-int8` instead of 232, and 296 instead of 257 with `parakeet-v3-int8`.
  None of 1,089 ordinary sentences was changed. Some rules were written from these tests, so
  expect a smaller gain at home.
- Decoding takes longer with word lists: about 50 % for `tdt-int8` and 20-30 % for
  `parakeet-v3-int8` on a PC (not measured on a Pi). Switch `word_lists` off to undo that.

## 0.8.0

**Faster**
- Silence before and after the detected speech is trimmed before batch decoding, so the
  model decodes less audio. Diagnosis, recordings and voice lock still see the full buffer.
- Streams without detected speech that are practically silent (below -70 dBFS) are
  skipped instead of decoded; their outcome is `silence`.
- `num_threads` now accepts 1 to 16 (default stays 4, which is right for a Pi 4).

**More reliable**
- Every stream, also with `vad` or `slow_client` off, is ended after 10 s without audio and
  answered with what arrived, so a stuck connection no longer holds a satellite.
- Slow-client detection is reversible (enter below 0.5x, leave at 0.7x) and ignores one
  isolated stall, so a single network hiccup is not treated as throttling.
- A slow stream without detected speech is decoded after 10 s of wall time instead of
  waiting up to 30 s; quiet speech below the VAD threshold can still be transcribed.
- Invalid audio formats are rejected immediately with one empty transcript instead of
  buffering garbage.
- A queued decode is cancelled when its client disconnects before it starts.
- Discovery moves into the service: it waits for the Wyoming listener, retries up to 5
  times, logs once and never logs the token. `curl` is no longer needed.
- Archives count as installed only with `tokens.txt` and a non-empty `.onnx`; leftover
  `.vad-*` and `.speaker-*` temp files are cleaned on every start.
- Voice lock no longer fails on commands too short for an embedding; the speaker check is
  then treated as unverifiable.

**Page and settings**
- "Open Web UI" now shows a status page immediately, including during the first model
  download (phase, version, variant, VAD settings). The Supervisor watchdog uses `/health`,
  which only fails if the running service stops answering its heartbeat.
- The recordings page supports HTTP Range requests (playback works on iPhone/iPad Safari),
  HEAD, streamed downloads and a streamed `all.zip` in a temporary file, and explains in one
  sentence how to turn recordings on when they are off. It is usable on a phone and in dark
  mode.
- New option descriptions and German wording, including tips for `vad_threshold`,
  `vad_silence_seconds` and `slow_client_seconds`; `log_level` now has a description.

**Fixes**
- Digital silence (noise gate or muted microphone) no longer produces "-200 dBFS" and
  absurd SNR values: with more than 10% digital silence the noise floor and SNR are
  shown as n/a, quiet levels are floored at -96 dBFS and the `level:` line reports the share
  of digital silence.
- Slow-delivery warnings are now worded as device or network, not a certain cause.
- Empty results for no speech and silence are logged and saved with outcomes `no_speech`
  and `silence`, and labelled on the recordings page.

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
