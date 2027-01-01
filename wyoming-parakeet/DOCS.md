# Wyoming Parakeet ASR

Local speech-to-text for Home Assistant. Runs NVIDIA **Parakeet** or **Canary** or Cohere **Transcribe** models
on the CPU through sherpa-onnx (and transcribe.cpp for the Cohere GGUF models) and speaks the **Wyoming** protocol, exactly like the
`moonshine-onnx` service, so Assist pipelines can use either.

## Options

| Option | Type | Default | Meaning |
|---|---|---|---|
| `variant` | see [Models](#models) | `tdt-int8` | Which model to run. |
| `clean_transcript` | bool | `true` | Only for the Cohere models (`cohere-nano-int8`, the five `cohere-nano-*` GGUF files and `cohere-2b-q4km`): leave out fillers such as "uh" (Cohere's *clean* mode). Off keeps them (*verbatim*). Repeated words stay either way. Other models ignore it. |
| `word_lists` | bool | `true` | Names the model gets wrong (brands, people, rooms), edited under **Open Web UI** → **Words**; boosted while decoding and fixed in the transcript. Makes decoding slower: on a Pi 4 `tdt-int8` took about 2.5 times as long; on a PC about 50 % more, 20-30 % with `parakeet-v3-int8`. See [Word lists](#word-lists). |
| `num_threads` | int 1–16 | `4` | CPU threads for the model (sherpa-onnx or transcribe.cpp). 4 is right for a Pi 4; lower it if Home Assistant gets starved. |
| `max_seconds` | int 5–300 | `30` | Longest accepted utterance, counted in **audio** seconds. At 0.2x real time a 30 s cap is 150 s of wall time. When it is reached, what arrived is transcribed. |
| `vad` | bool | `true` | Detect the end of speech in this add-on instead of in Home Assistant. See [Voice activity detection](#voice-activity-detection). |
| `vad_silence_seconds` | float 0.1–5 | `0.7` | With `vad` on: seconds of silence that end a command. Raise to about 1.0 if commands get cut off in pauses. |
| `vad_threshold` | float 0.1–0.95 | `0.5` | With `vad` on: how sure Silero must be that someone is speaking. Raise it for a noisy or hissy microphone. Values above about 0.6 can miss soft words and cut commands off. |
| `early_decode` | bool | `false` | With `vad` on and a Cohere GGUF model (`cohere-nano-*` or `cohere-2b-q4km`): start decoding at the first `early_pause_seconds` pause (default 0.3 s), saving up to `vad_silence_seconds - early_pause_seconds` s per command. See [Early decode](#early-decode). |
| `section_decode` | bool | `false` | With `early_decode` on: keep pauses of at least `section_pause_seconds` (default 0.5 s) after at least `section_min_seconds` (default 4 s) of speech as finished sections and decode only the rest later. See [Section decode](#section-decode). |
| `early_pause_seconds` | float 0.2–3 | `0.3` | With `early_decode` on: seconds of silence that start the early decode. Lower starts sooner but throws away more starts; raise it for fewer wasted starts. |
| `early_threshold` | float 0.1–0.95, empty = auto | unset (follows `vad_threshold`) | With `early_decode` on: Silero threshold of the early pause. Higher finds pauses in noise more easily but may treat soft words as a pause; the text stays safe (resumed speech is decoded, the tail check still runs). |
| `section_min_seconds` | float 1–60 | `4` | With `section_decode` on: shortest speech before a pause keeps a section. Lower means shorter sections and more false full stops. |
| `section_pause_seconds` | float 0.2–5 | `0.5` | With `section_decode` on: shortest pause that keeps a section. Lower makes the wait shorter but adds false full stops. |
| `section_soft_seconds` | float 1–300 | `8` | With `section_decode` on: section length from which any early pause keeps a section. Lower finishes sections sooner but with less context. |
| `section_overlap_seconds` | float 0–3 | `0` | With `section_decode` on: seconds of the previous section's speech that each later section hears again; words heard twice are removed when the texts are joined. 0 = off. |
| `resume_listening` | bool | `false` | With `vad` on: keep listening while the detected end is decoded; if you speak again before the text is sent, the command goes on. See [Resume listening](#resume-listening). |
| `slow_client` | bool | `false` | With `vad` on: enable fallback limits only for streams detected as slow. |
| `slow_client_seconds` | int 1–120 | `3` | Only while a stream is slow: transcribe after this many received audio seconds or this many wall seconds without a chunk. Longer commands may be cut short. |
| `voice_lock` | bool | `false` | Only transcribe your voice. See [Voice lock](#voice-lock). |
| `voice_lock_samples` | int 1–20 | `3` | How many of your next commands are used to learn your voice. |
| `voice_lock_threshold` | float 0.05–0.95 | `0.5` | Minimum similarity to your voice. Higher is stricter. |
| `voice_lock_reset` | bool | `false` | Forget the learned voice at the next start and learn it again. Switch off afterwards. |
| `debug_recordings` | int 0–500 | `0` | Keep the last N commands as WAV files for troubleshooting; download them from **Open Web UI**. 0 = off and deletes them. See [Diagnosing a device that works badly](#diagnosing-a-device-that-works-badly). |
| `log_level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Log verbosity. `DEBUG` logs every Wyoming event. |

## Models

| `variant` | Languages | Download | RAM | Notes |
|---|---|---|---|---|
| `tdt-int8` | English | 108 MB | ~320 MB | **Default, recommended for a Pi 4.** Fastest with punctuation and capitals. |
| `ctc-int8` | English | 104 MB | ~320 MB | A little faster, plainer output. |
| `tdt-fp32`, `ctc-fp32` | English | ~450 MB | more | Full precision; rarely worth it on a Pi. |
| `parakeet-v3-int8` | 25 European languages | 487 MB | ~920 MB | Detects the spoken language itself. About 3x slower than `tdt-int8` on a PC. |
| `canary-int8` | English, German, Spanish, French | 154 MB | ~430 MB | Uses the Assist pipeline's language. About 5.5x slower than `tdt-int8` on a PC. |
| `cohere-nano-int8` | 14 languages (see below) | 518 MB | ~610 MB | Cohere Transcribe 2.0 Nano, 8-bit. Uses the Assist pipeline's language. About 2.5x slower than `tdt-int8` on a PC. |
| `cohere-nano-q4km` | 14 languages (see below) | 335 MB | 403 MB | The same model as a 4-bit GGUF file, run by transcribe.cpp instead of sherpa-onnx. Less memory than `cohere-nano-int8` (see below). |
| `cohere-nano-q4ks` | 14 languages (see below) | 307 MB | 377 MB | The same model as a smaller 4-bit GGUF file (community conversion, calibrated on English only). Uses transcribe.cpp. |
| `cohere-nano-q3km` | 14 languages (see below) | 279 MB | 350 MB | The same model as a 3-bit GGUF file (community conversion, calibrated on English only). Uses transcribe.cpp. |
| `cohere-nano-q3ks` | 14 languages (see below) | 252 MB | 324 MB | The same model as a smaller 3-bit GGUF file (community conversion, calibrated on English only). Uses transcribe.cpp. |
| `cohere-nano-q2k` | 14 languages (see below) | 224 MB | 298 MB | The same model as a 2-bit GGUF file, the smallest variant (community conversion, calibrated on English only). Slightly less accurate. Uses transcribe.cpp. |
| `cohere-2b-q4km` | 14 languages (see below) | 1.4 GB | ~1.5 GB (PC) | Cohere Transcribe 2.0 (2B) as a 4-bit GGUF file, run by transcribe.cpp. Uses the pipeline's language. About 3x slower than `cohere-nano-q4km` on a PC; meant for a faster machine than a Pi 4. Not timed on a Pi 4. |
| `tinyasr` | 8 languages (see below) | 100 MB (gzip) | ~50 MB per loaded language pack (PC) | Telegram TinyASR, a Rust library called through its C API. Uses the pipeline's language (no detection). Not timed on a Pi 4. |
| `nemotron-int8` | English | 464 MB | ~950 MB | Streaming: transcribes while you speak. About 9x the compute of `tdt-int8`; **too slow for a Pi 4** (see below). |

### Speed

Decode time on a PC (server CPU, 4 threads, word lists off), median of repeated runs. Differences of
0.02 to 0.03 s are noise.

| `variant` | 4 s of audio | 12 s of audio | Compared with `tdt-int8` (4 s) |
|---|---|---|---|
| `ctc-fp32` | 0.04 s | 0.12 s | slightly faster |
| `ctc-int8` | 0.05 s | 0.13 s | slightly faster |
| `tdt-int8` (default) | 0.06 s | 0.17 s | – |
| `tdt-fp32` | 0.07 s | 0.16 s | about the same |
| `cohere-nano-q4km` | 0.13 s | 0.32 s | about 2x |
| `cohere-nano-q4ks` | 0.14 s | 0.33 s | about 2.5x |
| `cohere-nano-q2k` | 0.14 s | 0.35 s | about 2.5x |
| `cohere-nano-q3ks` | 0.15 s | 0.37 s | about 2.5x |
| `cohere-nano-int8` | 0.15 s | 0.41 s | about 2.5x |
| `cohere-nano-q3km` | 0.17 s | 0.33 s | about 3x |
| `parakeet-v3-int8` | 0.18 s | 0.45 s | about 3x |
| `canary-int8` | 0.33 s | 1.1 s | about 5.5x |
| `nemotron-int8` | 0.57 s | 1.6 s | about 9x, spread over the time you speak |

Word error rate and decode time per second of audio on a PC (100 FLEURS clips each for English and
German, 4 threads; `cohere-2b-q4km`: 60 clips). Only these numbers were measured; neither
`tinyasr` nor `cohere-2b-q4km` has been timed on a Raspberry Pi 4.

| `variant` | Word error, English | Word error, German | ms per second of audio (PC) |
|---|---|---|---|
| `tinyasr` | 7.3 % | 7.6 % | 10 |
| `tdt-int8` | 8.1 % | English only | 12 |
| `cohere-nano-q4km` | 4.3 % | 3.8 % | 25 |
| `parakeet-v3-int8` | not run | 8.0 % | 35 |
| `cohere-2b-q4km` | 3.5 % | 3.0 % | 77 |

`cohere-2b-q4km` takes about 3 times as long as `cohere-nano-q4km`, so it is meant for a faster
machine than a Pi 4. Memory on the PC: `tinyasr` about 50 MB per loaded language pack;
`cohere-2b-q4km` about 1.5 GB.

Short commands are harder than long sentences. Of 30 spoken by computer voices (15 commands, two
voices per language), this many came back word for word. One German voice was poor, so compare the
models, not the languages:

| `variant` | English, quiet | English, noisy | German, quiet | German, noisy |
|---|---|---|---|---|
| `cohere-2b-q4km` | 30 | 30 | 21 | 20 |
| `cohere-nano-q4km` | 30 | 29 | 18 | 16 |
| `tdt-int8` | 26 | 26 | – | – |
| `tinyasr` | 26 | 22 | 14 | 13 |

Decode time on a real Raspberry Pi 4 (4 threads, median, from one user's log):

| `variant` | Per second of audio | Commands |
|---|---|---|
| `tdt-int8`, word lists off | 0.27 s | 218 |
| `tdt-int8`, word lists on | 0.70 s | 7 |
| `cohere-nano-q3km` (word lists make no difference) | 0.92 s | 10 |
| `cohere-nano-q4km` | 0.78 s | 1 |
| `cohere-nano-q2k` | 0.75 s | 1 |

So a 3.5 second command takes about 0.9 s with `tdt-int8` and word lists off. Rows with few
commands are rough, and the Cohere time also depends on how many words are said. Other models,
including `tinyasr` and `cohere-2b-q4km`, have not been timed on a Pi 4. The PC
factors are only a rough guide there, because the two CPUs differ: in Pi 4 emulation the Cohere
GGUF files took about twice as long as `cohere-nano-int8`, while on the PC they are as fast or
faster. The log line of every command shows your own numbers (`decode … ms`,
`… ms per audio second`).

Memory of `cohere-nano-q3km` as Home Assistant showed it on the same Pi 4 (4 GB), word lists off:
1.4 % after a fresh start, 2.2 % after a 3 second command and 3.0 % after a 12 second one. On a PC
it levelled off after about 20 commands. Home Assistant can also count files that Linux keeps
cached, so the same settings can show a few percent more after another restart.

**When the system needs the memory.** The Cohere GGUF models (`cohere-nano-q4km`, `-q4ks`, `-q3km`,
`-q3ks`, `-q2k` and `cohere-2b-q4km`) are not copied into the add-on's own memory: Linux keeps the model file cached and
may drop it when something else needs the memory. The next command then has to read it from disk
again. The add-on notices this when a command starts and reads the missing parts back while you
speak, unless there is too little free memory for them. On a PC with a disk slowed to about 38 MB/s, like an SD card, the answer to a 4 s command came
7.5 s after its end without this, and 3.6 s with it (0.1 s when nothing had been dropped).
Not yet measured on a real Pi 4. The log shows it when it happens (see
[Reading the log](#reading-the-log)).

Licence of each model (read it before the first download; the add-on's **Configuration** tab
shows the same URLs as plain text under *Model*, which Home Assistant does not make
clickable, and the log prints them when a download starts):

| `variant` | Licence | Text |
|---|---|---|
| `tdt-*`, `ctc-*`, `parakeet-v3-int8`, `canary-int8` | CC-BY-4.0 | <https://creativecommons.org/licenses/by/4.0/legalcode> |
| `nemotron-int8` | NVIDIA Open Model License | <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/> |
| `cohere-nano-int8` | Apache-2.0 | <https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/LICENSE> and <https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/NOTICE.md> |
| `cohere-nano-q4km` | Apache-2.0 | <https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/blob/e964315c3683c5c767418452ccce0819f455ac11/README.md> |
| `cohere-nano-q4ks` | Apache-2.0 | <https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md> |
| `cohere-nano-q3km` | Apache-2.0 | <https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md> |
| `cohere-nano-q3ks` | Apache-2.0 | <https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md> |
| `cohere-nano-q2k` | Apache-2.0 | <https://huggingface.co/stridell/cohere-transcribe-2.0-nano-calibrated-GGUF/blob/d2566ed5d4be81ac640858cef226563ffde21699/README.md> |
| `cohere-2b-q4km` | Apache-2.0 | <https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/blob/c5ee570b152bafdede71a08da15a10526d889209/README.md> |
| `tinyasr` | Apache-2.0 | <https://github.com/dkaraush/tinyasr/blob/82df8aaa266baacd80f54f80459028dd24e55b31/LICENSE> |

`parakeet-v3-int8` languages: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian,
Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish,
Portuguese, Romanian, Slovak, Slovenian, Spanish, Swedish, Russian, Ukrainian.

**`cohere-nano-int8`** (Cohere Transcribe 2.0 Nano, 8-bit, Apache-2.0) covers
Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish and Vietnamese. It is told the pipeline's language and does not detect
it; an unsupported pipeline language falls back to English. There are no timestamps and
audio longer than 30 s is decoded in 30 s pieces. Text keeps punctuation and
capitals. With `clean_transcript` on (the default) fillers such as "uh" are left out. The files are a community conversion for sherpa-onnx
([Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8](https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8)) pinned
to one commit and checked file by file against SHA-256 on download. On an x86 desktop it
decodes 4 s of speech in about 0.15 s, about 2.5x the time of `tdt-int8`; `tdt-int8` stays
the recommended Pi 4 default.

**Which Cohere version?** `cohere-nano-int8` and the five GGUF variants (`cohere-nano-q4km`,
`cohere-nano-q4ks`, `cohere-nano-q3km`, `cohere-nano-q3ks`, `cohere-nano-q2k`) are the same
model (Cohere Transcribe 2.0 Nano, same 14 languages, same `clean_transcript` behaviour);
only the quantisation and the engine differ. On 140 FLEURS clips (70 English, 70 German) the
word error rate was 4.6 % / 4.4 % for `cohere-nano-int8`, 4.6 % / 3.9 % for `cohere-nano-q4km`,
4.5 % / 3.9 % for `cohere-nano-q4ks`, 4.7 % / 3.7 % for `cohere-nano-q3km`, 4.8 % / 3.9 % for
`cohere-nano-q3ks` and 4.9 % / 4.4 % for `cohere-nano-q2k`; those differences are within
noise, so accuracy does not decide between them. Peak process memory on a PC with a 4-second
command was about 610 MB for `cohere-nano-int8`, 403 MB for `cohere-nano-q4km`, 377 MB for
`cohere-nano-q4ks`, 350 MB for `cohere-nano-q3km`, 324 MB for `cohere-nano-q3ks` and 298 MB
for `cohere-nano-q2k`; with 30 seconds of speech the earlier measurements were 970, 600 and
570 MB for int8, q4km and q4ks. On a PC the GGUF files decode as fast as
int8 or slightly faster (see [Speed](#speed)). Emulating a Pi 4 CPU, they took about twice as
long as int8; q3ks was slightly slower than q4km and q2k slower still. On a real Pi 4 the
smaller files have run: `cohere-nano-q4km` took 0.78 s, `cohere-nano-q2k` 0.75 s and
`cohere-nano-q3km` 0.92 s per second of audio (see [Speed](#speed)); `cohere-nano-q4ks` and
`cohere-nano-q3ks` have not been timed there. `cohere-nano-q2k` is the smallest and slightly
less accurate. The GGUF files are downloaded as single files and run through transcribe.cpp
(instead of sherpa-onnx); `cohere-nano-q4km` is the transcribe.cpp authors' own conversion, the
other four a community conversion calibrated on English only. All are Apache-2.0.

**`cohere-2b-q4km`** is the larger Cohere Transcribe 2.0 (2B) model, also Apache-2.0 and using
the same 14 languages and pipeline language as `cohere-nano-int8`. The download is the 1.4 GB
`cohere-transcribe-2.0-Q4_K_M.gguf` file, run by transcribe.cpp; on a PC it used about 1.5 GB of
memory, had word errors of 3.5 % English and 3.0 % German, and took 77 ms per second of audio
with 4 threads. That is about 3 times as long as `cohere-nano-q4km`, so `cohere-2b-q4km` is meant
for a faster machine than a Pi 4. It has not been timed on a Raspberry Pi 4. Early decode, section
decode, pause cutting and `clean_transcript` work as for the nano GGUF models. Licence and model
card: [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
converted by the transcribe.cpp authors
([handy-computer/cohere-transcribe-2.0-gguf](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/tree/c5ee570b152bafdede71a08da15a10526d889209)).

**`tinyasr`** is Telegram TinyASR (Apache-2.0, Rust library called through its C API) for English,
German, French, Spanish, Italian, Portuguese, Russian and Ukrainian. It needs the pipeline
language (it does not detect the language): en/ru/uk share one pack, fr/de another and es/it/pt a
third; the English pack is loaded at startup and another pack is loaded on first use (~50 MB
each; memory on a PC about 50 MB per loaded pack). On a PC it had word errors of 7.3 % English
and 7.6 % German and took 10 ms per second of audio with 4 threads. Limits: it needs the pipeline
language, noise and rare names are weaker, and the library is only weeks old. Word list fixes
apply, but there is no context biasing, and `early_decode`/`section_decode` cannot cancel a
running decode, so they are not available for it. It has not been timed on a Raspberry Pi 4.
Source: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr/tree/82df8aaa266baacd80f54f80459028dd24e55b31),
models from
[TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR/tree/688bb321efd4609a4ff1378647faba0a6ce4e48e).

**`nemotron-int8`** (NVIDIA Nemotron Speech Streaming 0.6B, 560 ms chunks) decodes each
half second of audio as it arrives, so the transcript is ready about 0.15 s after you stop
talking, however long the command was. That only helps if the CPU keeps up with real time.
Measured on an x86 desktop CPU it uses 0.22 s of compute per second of audio, against
0.013 s for `tdt-int8` and 0.04 s for `parakeet-v3-int8`. A Pi 4 is roughly 8–10 times
slower, so there it would fall behind and answer *later* than `tdt-int8`. Use it on an x86
machine or a Pi 5; on a Pi 4, `tdt-int8` with `vad` on is faster. The log shows whether
it keeps up: `decode … ms after speech + … ms while speaking, RTF …`, where an RTF above
1.0 means it is falling behind. There is no smaller Nemotron streaming model.

Home Assistant only offers a speech-to-text engine for pipelines whose language it
supports, so after switching `variant`, reload the Wyoming integration entry for
`parakeet-onnx` (*Settings → Devices & services → Wyoming Protocol → ⋮ → Reload*) so
it picks up the new language list.

## Voice activity detection

On by default (since 0.3.1). With `vad: false`, Home Assistant detects when you stop talking
and then sends the audio.

With `vad: true` the add-on does it instead, with Silero VAD:

- It tells Home Assistant it handles end-of-speech itself (`requires_external_vad: false`), so
  Home Assistant stops running its own detection for this engine.
- While you speak it sends the Wyoming events `voice-started` and `voice-stopped` (with
  millisecond timestamps), so any Wyoming client can follow along.
- After `vad_silence_seconds` of silence it transcribes and returns the text right away. Like
  Home Assistant's own detection, a command lasts at least one second, so a short pause right
  after the first word does not cut it off.
- If a stream sends no audio for 10 seconds (from the client or the network), it is
  answered with what arrived, so a stuck connection does not hold a satellite. With `slow_client` on, a slow stream also uses `slow_client_seconds` while it
  is slow.
- If a device opens a recording but sends no audio at all, the transcript is empty and the log
  warns `the device opened a recording but sent no audio`. Check the microphone permission, the
  app and the network on that device; the speech model was not used.
- A slow stream in which no speech was detected is decoded once 10 seconds of wall time
  have passed and at least 2 seconds of audio arrived, rather than waiting longer for
  audio that may still contain quiet speech.
- If nobody starts speaking within 8 seconds of *audio*, it returns an empty result. Only audio
  that has arrived is counted, so a slow upload can never cut speech that is still in flight.
- A satellite's *Finished speaking detection* setting, if Home Assistant passes it on, overrides
  the silence length: *relaxed* = 1.25 s, *aggressive* = 0.25 s, *default* = your
  `vad_silence_seconds`.

**What it cannot hear.** The endpointer only reports speech that Silero scores above
`vad_threshold`. A whisper, a voice from across the room, or a muffled `mhm` can stay under it
for the whole command: no `voice-started` is sent, and the audio-time no-speech deadline above
ends the command with an empty result. That is a detection limit, not a timeout to tune around.
Lowering `vad_threshold` makes it hear more, but also more of the room; raising it above about
0.6 can miss soft words and cut commands off. The `level:` line in the
log shows what the microphone actually delivered, so compare it with the threshold before
changing anything.

`slow_client` (default `false`) requires `vad` and measures delivery per command. A stream is
detected as slow below `0.5x` real time and stays slow until it recovers to `0.7x` or faster;
one isolated stall is not counted as throttling. While a stream is slow, `slow_client_seconds`
(default 3) sets both a limit on received audio seconds and a wall-clock gap between chunks.
Either ends the command and transcribes what arrived. Detection takes time, so the audio limit
can be exceeded before the stream is identified as slow; short streams might never be
identified.

These fallbacks are not silence detection and cannot speed up delivery. They can cut off a
long command or one delayed by a network stall; increase the setting if that happens. The
separate `max_seconds` safety cap still applies to every stream.

**Silence trimming.** When the VAD detected a stop, the batch decode gets only the speech part
with a short margin before and after it, so less audio has to be decoded. A soft word is kept
even if it scored below the threshold, and at least one second is always decoded. The
diagnosis, recording and voice-lock check still use the full buffer. Streaming models and
streams without VAD are not trimmed. When it trims, the transcript log adds `decoded X.Xs`.
A stream with no VAD-detected speech whose loudest frame is below -60 dBFS is not decoded at
all: the outcome is `silence` and the transcript is empty. The log warning
`no audible speech` uses the same level.

**Long pauses (Cohere).** Cohere's decoder gets slower with longer audio, so for the
Cohere GGUF models (`cohere-nano-*` and `cohere-2b-q4km`) the add-on also cuts long pauses before the decode. This runs when `vad`
is off, or when `vad_silence_seconds` is above 1.8 s. Silero VAD finds the speech; pauses
longer than 1.8 s are shortened to 0.5 s after the speech and 0.5 s before the next speech.
Shorter pauses stay, and quiet words outside the detected speech are kept with the same
margin. The recording, diagnosis and voice lock still use the full audio. When it cuts, the
transcript log adds `decoded X.Xs`. If commands get cut off at a pause in the middle of a
sentence, raise `vad_silence_seconds` to about 1 to 1.2; the answer then comes that much
later. Defaults do not change: with `vad` on and the default 0.7 s, Cohere audio is not cut
this way.

The small Silero model (0.6 MB) is downloaded once into `/data/models`.

After switching `vad` on or off, reload the Wyoming integration entry for `parakeet-onnx`
(*Settings → Devices & services → Wyoming Protocol → ⋮ → Reload*) so Home Assistant picks up the
change.

**Older Home Assistant versions:** before the fix for
[home-assistant/core#178614](https://github.com/home-assistant/core/issues/178614) (closed October
2026), Home Assistant did not tell satellites that speech had ended when the speech-to-text engine
detected it. If your satellite keeps listening after the reply, update Home Assistant or set `vad`
back to `false`.

### Early decode

`early_decode` (default `false`) starts transcribing at your first short pause (`early_pause_seconds`,
default 0.3 s) instead of after the full `vad_silence_seconds`. If you talk on, the early start is
cancelled and thrown away. If the command ends there, its text is used, and the answer comes up to
`vad_silence_seconds` minus `early_pause_seconds` sooner: up to 0.4 s with the defaults (0.7 s and
0.3 s), up to 0.7 s with `vad_silence_seconds` 1.0. A command that decodes faster than that saves only
its decode time.

- It needs `vad` and a Cohere GGUF model: `cohere-nano-q4km`, `-q4ks`, `-q3km`, `-q3ks`,
  `-q2k` or `cohere-2b-q4km`. The other models cannot stop a decode once it runs. With any
  other setup the log says why it stays off.
- It does not change the accuracy. The same model runs, and the early text is used only if it
  covers everything the normal decode would have heard; otherwise the command is decoded as usual.
  If the pause is followed by a sound that the normal decode keeps, a second, more sensitive
  voice check decides whether it is speech: soft words fall back to the normal decode, while
  most clicks and bumps no longer throw the early text away.
- Every pause in the middle of a sentence costs extra CPU time. After you talk on, the cancelled
  decode can keep running for up to about 60 % of its time, because the first part of a Cohere
  decode cannot be interrupted. A second satellite may have to wait for that too.
- It is skipped when the silence is `early_pause_seconds` plus 0.1 s or shorter (0.4 s or shorter by
  default), as with *aggressive* on a satellite.
- The transcript log shows `started early, saved 690 ms`, or a discarded start with its reason:
  `1 early start discarded (you talked on)`, `3 early starts discarded (2x you talked on, sound
  after the pause may be speech)`. The reasons are `you talked on`, `sound after the pause may be
  speech`, `speech began earlier`, `another command needed the CPU`, `no time to start`, `early
  decode failed` and `the command ended without a detected pause`.

Early decode has run on a real Pi 4 and works; no timing figures are recorded here. On a PC with a workload imitating a Pi 4 (`cohere-nano-q3km`,
1.0 s of silence), answers came about 0.6 s sooner on average, with the same text. The gain is a
little below the `saved` figure in the log because voice detection and the early start share the CPU.

Tuning:

- Lower `early_pause_seconds`: the early start happens sooner, but more of those starts are wasted
  work when you pause mid-sentence.
- Raise `early_pause_seconds`: fewer wasted starts, but a smaller head start. It must stay more than
  0.1 s below `vad_silence_seconds`.
- Raise `early_threshold`: pauses are found more easily in noise, but soft words may be taken for a
  pause. The text stays safe: resumed speech is decoded, and the tail check still runs. Leave it
  unset to follow `vad_threshold`.
- Lower `early_threshold`: soft words count as speech, but pauses can be missed in a noisy room.

### Section decode

`section_decode` (default `false`) extends `early_decode`. When you pause for at least
`section_pause_seconds` (default 0.5 s) after at least `section_min_seconds` (default 4 s) of speech,
the early decode is kept as a finished section of the command instead of being thrown away, and only
the audio after that pause is decoded later. This helps longer dictation: the text before the pause
is already done while you keep talking. It needs `early_decode` on, a Cohere GGUF model
(`cohere-nano-*` or `cohere-2b-q4km`) and
`vad_silence_seconds` above the effective section pause plus 0.1 s (above 0.6 s with the defaults).
With a `vad_silence_seconds` at or below that, the log says why it stays off.

- It only helps if you pause between the effective section pause and `vad_silence_seconds`. Once a
  section is `section_soft_seconds` long (default 8 s), any early pause is enough. If
  `section_pause_seconds` is lower than `early_pause_seconds`, the early pause is what counts: the
  startup log says so instead of failing. If `section_soft_seconds` is at or below
  `section_min_seconds`, any early pause ends a section from the minimum length on. The effective
  section pause is the larger of `section_pause_seconds` and `early_pause_seconds`. Other short
  pauses are treated as before by `early_decode`, and the pause that ends the command has to be
  longer than `vad_silence_seconds`, so a setting of 1 s or more works best.
- `max_seconds` (default 30) still ends the command.
- Short commands that never reach a kept pause are unaffected.
- A section boundary can put a full stop in the middle of a sentence. The model sees each
  section separately, so a sentence that spans a pause may be split there. With
  `section_overlap_seconds` above 0 (up to 3 s), each section after the first hears the
  last seconds of speech of the one before, and the words heard twice are removed when
  the texts are joined. That removes most of these full stops. On a PC, 90 dictations of two
  read FLEURS sentences (German and English, `cohere-nano-q4km`, `section_min_seconds` 2 and
  `section_pause_seconds` 0.3) had 220 full stops inside the text without overlap, 129 with 1 s
  and 126 when decoded whole. Wrong words stayed the same within chance (222 without, 216 with
  1 s, of 4067). An overlap of 0.5 s removed fewer full stops, and 1.5 or 2 s were no better
  than 1 s. Each section then decodes about 1.3 s more audio, estimated at 1 s on a Pi 4.
- Word-list fixes run per section.
- A second satellite may have to wait for a section; sections are decoded in order.
- It does not change accuracy much. On a PC, 100 dictations of two read FLEURS sentences
  with `cohere-nano-q3km` had word errors of 5.70 % in sections vs 5.34 % whole for German
  (5 words more of 1387), and 5.76 % vs 5.81 % for English.
- The transcript log shows how many sections were used, for example
  `2 sections done while you spoke` (or `1 section done while you spoke`). Decode time,
  decoded seconds and speed are the sums over all pieces.

Section decode has run on a real Pi 4 and works; no timing figures are recorded here. With decoding slowed to 0.8 s per second of audio on a PC and
1 s of silence, 14 English dictations of two sentences were answered 6.3 s after the end on
average instead of 15.7 s with `early_decode` alone.

Tuning:

- Lower `section_pause_seconds`, `section_min_seconds` or `section_soft_seconds`: sections finish
  sooner and the wait at the end is shorter, but there are more false full stops and less context
  for the model.
- Raise them: fewer and longer sections, more context, but more is left to decode when you stop.
- Raise `early_threshold`: pauses are found more easily in noise, but a section may then end inside a
  softly spoken word. No audio is lost, but that word can come out wrong.
- Set `section_overlap_seconds` to 1 if false full stops at section boundaries bother you. It costs
  a little speed, so keep 0 for the fastest answer. If the model hears a repeated word very
  differently the second time, both versions stay in the text.

### Resume listening

`resume_listening` (default `false`) keeps the command open while the detected end is decoded.
Home Assistant keeps the microphone on until our transcript arrives. The window is therefore the
time the decode takes: seconds on a Pi 4 with `cohere-nano`, a fraction of a second for `tdt-int8`.
If you speak again in that window, the command goes on as if the end had not been detected. If you
do not, the transcript goes out as soon as the text is ready, with no added wait.

- A television or other people can extend a command; `max_seconds` still caps it.
- Speech needs about 0.25 s to be recognized, so a word begun just before the text goes out is still lost.
- It costs slightly more CPU while decoding. It works best with `early_decode` and `section_decode`.
- With `early_decode` on, a longer `vad_silence_seconds` (for example 1.5) costs little as long as
  decoding takes longer than the silence. Home Assistant ignores partial transcripts, so sending
  the first part earlier would end the command.
- Not yet measured on a real Pi 4.

## Voice lock

With `voice_lock: true` the add-on only transcribes the voice it has learned. Commands in
other voices (a visitor, the TV, a podcast) get an empty transcript, so Assist does nothing.

1. Switch on `voice_lock` and restart the add-on. It downloads a 28 MB speaker model once.
2. Speak your next `voice_lock_samples` commands (default 3) yourself, each at least one
   second long. They are transcribed normally and used to learn your voice. The log shows
   `voice lock: enrolment sample 1/3 recorded` … `enrolment complete`.
3. From then on every command is compared with your voice first. Commands below the
   threshold are dropped before they are transcribed:

   ```
   transcript (2.8s audio, decode 410 ms, RTF 0.15, pipeline language de, voice 0.74 ok in 140 ms): Licht an
   voice lock: rejected 3.1s command (similarity 0.21 < 0.50, 150 ms); sending empty transcript
   ```

Tuning, from the scores in the log:

- **Your own commands get rejected**: lower `voice_lock_threshold` (try 0.4), or set
  `voice_lock_reset: true`, restart, and enrol again from where you usually speak. Then set
  `voice_lock_reset` back to `false`, or every restart forgets your voice again.
- **Other voices get through**: raise `voice_lock_threshold` (try 0.6).

In tests, two clips of the same speaker scored 0.7–0.9 and different speakers 0.3 or lower.
Your scores depend on the microphone and the room.

Limits:

- It learns **one** voice. Everyone whose commands should work would have to enrol as one
  blended profile, which makes it weaker. Leave it off in a shared household.
- It filters audio, not intent. A recording of your voice would pass. It is a filter
  against accidental commands, not a security feature.
- The profile is stored in the add-on's `/data/models/voice_profile.json` and never leaves
  the device.

## Word lists

With `word_lists` on (the default) you can list names the model gets wrong (brands, people,
room names) on the **Words** page (**Open Web UI** → **Words**, or the sidebar panel
*Parakeet*). Changes apply to the **next command**, without a restart. They are used in two
ways: the decoder is boosted towards them for `tdt-*`, `parakeet-v3-int8` and `nemotron-int8`
(transducer and streaming models), and the spelling is fixed in the finished transcript for
every model, including `ctc-*`, `canary-int8`, `cohere-nano-int8`, `cohere-nano-q4km`,
`cohere-nano-q4ks`, `cohere-nano-q3km`, `cohere-nano-q3ks`, `cohere-nano-q2k` and
`cohere-2b-q4km`, plus `tinyasr`. Those
non-boosting models get spelling fixes only; choose `tdt-int8` or
`parakeet-v3-int8` for full effect.
Turning `word_lists` off disables both (faster decoding); the page still lets you
edit and save the list.

Format, one entry per line (`#` starts a comment, blank lines are ignored):

```
Jellyfin
Jellyfin = jelly fin, jellifant
Philips Hue = phillips hue, phillips hugh
```

- The left side is the spelling that should appear; everything after `=` lists what the
  model wrongly writes, separated by commas. Matching ignores case and surrounding
  punctuation, and uses whole words only (a plural or possessive is not a match).
- Up to 500 entries; at most 60 characters per word or alias; a word needs at least two
  letters. `/`, `:`, `@`, `#`, `<`, `>`, `=` and control characters are rejected inside
  words or aliases (`/` and ` :` are sherpa hotword syntax). Bad lines are listed on the page
  with their line number; valid lines are still saved.
- Two kinds of match are used: an exact (case-insensitive) word or alias match first, then a
  sound-key match (for keys of length 4 or more for a single word, 7 or more when the tokens
  are joined). A key shared by two different listed words is not used at all. Everyday words
  are left out of the presets on purpose so ordinary phrases are not rewritten.
- Presets: **Smart home and media names** (on by default, 65 words), **Home words, English**
  (off), **Home words, German** (off). The presets themselves are fixed; to change one of
  their entries, add the same word with your own `=` forms to your list.
- Aliases are only used for spelling fixes; the decoder is boosted with the listed words
  themselves.
- Some words cannot be boosted by a particular model because a character is missing from
  its token set (accents, hyphens or digits, for example). An accent-stripped form
  (`ß` becomes `ss`) is tried automatically; anything still left out is listed on the
  **Words** page and still gets spelling fixes.
- Strength sets the decoder score per word (higher scores above these made the model invent
  list words in our tests):

  | Strength | Transducer (`tdt`, `parakeet-v3`) | Streaming (`nemotron`) |
  |---|---|---|
  | Low | 2.0 | 1.0 |
  | Normal | 3.0 | 1.5 |
  | High | 4.0 | 2.0 |

  **High** finds more names but may write one that was not said.

Tips:

- Start with the names you actually hear wrong in the log, then add one alias per misheard
  form. The log shows each change as `word list: 'old' -> 'new'`.
- Use `=` when the model keeps mishearing a name in a particular way.
- The startup log reports `word lists: on, N words, strength normal, M not boosted by this
  model`; the page lists words that could not be boosted and any problems from the last
  saved list.
- In tests with synthetic voices, `tdt-int8` got 42 of 75 difficult names right instead of 20,
  `parakeet-v3-int8` 46 of 75 instead of 32 (German: 35 of 45 instead of 19), without more
  errors in 80 normal clips. `nemotron-int8` rose from 30 to 42, with slightly more errors in
  normal speech. Your microphone and room will differ.
- `cohere-nano-q3km` only gets the fixes afterwards. In the same kind of test the default lists
  raised difficult names from 34 to 43 of 75 and fully right English commands from 295 to 309 of
  348 (314 with **Home words, English**), mostly `Tim the lights` -> `Dim the lights`. Normal speech
  did not change. The fixes take less than 0.1 ms per command on a PC and no measurable memory.
- Boosting makes decoding slower: on a PC about 50 % for `tdt-int8` (39 to 58 ms per
  command) and 20-30 % for `parakeet-v3-int8`. On a Pi 4 it costs far more: `tdt-int8` went from
  about 270 to about 700 ms per second of audio (only 7 commands with lists on). If answers feel slow, switch
  `word_lists` off and restart.

## Command fixes

With word lists on, English commands also get small repairs that use only the words
around the unclear one (on by default; switch **Fix common mistakes in English commands**
off on the **Words** page to disable them). They run after the word list spelling fixes and
only for English: when the pipeline language is missing or starts with `en` (`en`, `en-US`,
`en_GB`), or for English-only models such as `tdt-int8`, `ctc-int8` and `nemotron-int8`.
The log shows a changed transcript on the same `word list: 'old' -> 'new'` line.

| What is fixed | Example | What is never changed, and why |
|---|---|---|
| `of` after turn/switch, or at the end after lights | `turn of the lights` -> `turn off the lights`, `turn it of` -> `turn it off`, `the lights of` -> `the lights off` | `turn of the century` (no device in the sentence), `turn up the volume` and `turn it up` (`up` is never touched) |
| `an`/`and`/`in` after turn/switch | `turn an the lights` -> `turn on the lights`, `turn it in` -> `turn it on` | `in the kitchen lights are on` (not a command start) |
| `him`, `turned`, `switched` | `turn him on` -> `turn it on`, `switched on the lights` -> `switch on the lights` | `turned on a dime` (no device, not the end of the command) |
| `tim`, `him`, `dem`, `din`, `bim`, `gim`, `gin`, `then`, `in`, `bin`, `ben` before a light and a value | `Tim the lights to 20` -> `Dim the lights to 20` | `then the lights went out` and `in the kitchen lights are on` (no value follows) |
| `said`, `tet`, `fit`, `cut`, `bet` setting a device or timer | `said the volume to 30` -> `set the volume to 30`, `tet a timer` -> `set a timer` | `he said the volume was low` (not a command start and no value) |
| `likes`/`lice`/`lied`, `ceiling right`, `whole` before lights | `the likes to 20` -> `the lights to 20`, `ceiling right on` -> `ceiling light on`, `whole lights` -> `hall lights` | `a whole lot of light` (word is not directly before a light), `all lights off` (already right, and `all` is never `hall`), `certain lights off` (not a curtain command), `put it on the table right now` (`right` is not followed by on/off, a value or the end) |
| Room words that sound like other rooms | `kitchens lights` -> `kitchen lights`, `bass lights` -> `bath lights`, `bet room` -> `bedroom`, `kits room` -> `kids room` | `bad room` (it can mean bedroom or bathroom), `path lights` (a real garden device), `take the chicken off`, `bedroom`/`bathroom` (never swapped), `kids room` (already right), `chicken recipe` (no light or on/off follows) |
| Curtains, heating and volume | `clothes certain` -> `close curtain`, `eating to 21` -> `heating to 21`, `william up` -> `volume up` | `close certain windows` (the word does not end the command or come before a value) |
| Media, queue and whole commands | `plate some music` -> `play some music`, `add milk to the cue` -> `add milk to the queue`, `Paws.` -> `Pause.` | `play Blade Runner` and `blade runner` (not a misheard `play` + media word), `add milk to the list` (not `to the q/cue/cute`), `unmute`, `and mute`, `on mute`, `what is the mood` (only whole single-word utterances are changed), `John Lennon` |
| A new timer with a glued `for` | `timer 420 minutes` -> `timer for 20 minutes` | `set a timer for 420 minutes` (`for` is already there), `cancel the timer 415 minutes left`, and every other number: `15`/`50`, `13`–`19`/`30`–`90`, `25`, `245` |

### Let your assistant ask back

Apart from that timer, numbers stay as heard. "Volume to 45" can arrive as `volume 245`, but
only the assistant knows that 245 is impossible for this device, and a level or timer that sounds
odd can still be the one you meant. With a conversation agent, add an instruction such as:
"When I set a timer or a level, repeat the number back first if it could be heard as 13 to
19 or 30 to 90, as 15 instead of 50, or as 25 instead of 'to 5'. If 'all lights' and 'hall
lights', or 'bedroom' and 'bathroom', could be confused, ask which one I mean before
acting."

## First start and model changes

The first start, and every change of `variant`, downloads and unpacks the model into
`/data/models`. Later starts reuse it and take seconds. While that runs, the add-on is not
listening yet: the Wyoming integration shows *"Failed setup, will retry"* and the
`parakeet-onnx` entity shows *"no longer being provided"*. Both clear by themselves when
the model is ready. **Open Web UI** already works during the download and shows the current
phase (for example `preparing model tdt-int8`) plus version, model variant and VAD settings.
The Supervisor watchdog uses `/health`, which stays fine during the download and only asks
the Supervisor to restart the add-on if the running service stops responding later.
Don't restart the add-on or delete anything in the meantime; a restart starts the download
again.

Measured on a Raspberry Pi 4 (about 1.5 MB/s download):

| Variant | Download | Time to ready |
|---|---|---|
| `tdt-int8` | 103 MB | about 1½ minutes |
| `canary-int8` | 147 MB | about 2–3 minutes (estimate) |
| `cohere-nano-int8` | 494 MB | about 6 minutes (estimate) |
| `cohere-nano-q4km` | 319 MB | about 4 minutes (estimate) |
| `cohere-nano-q4ks` | 293 MB | about 3–4 minutes (estimate) |
| `cohere-nano-q3km` | 266 MB | about 3 minutes (estimate) |
| `cohere-nano-q3ks` | 240 MB | about 3 minutes (estimate) |
| `cohere-nano-q2k` | 214 MB | about 2–3 minutes (estimate) |
| `cohere-2b-q4km` | 1.4 GB | about 15 minutes (estimate) |
| `tinyasr` | 96 MB (gzip) | about 1–2 minutes (estimate) |
| `parakeet-v3-int8` | 465 MB | about 6 minutes |

The **Log** tab shows progress every 5 % (and at least every 30 s), with the current and
average speed and the time remaining (example, numbers vary):

```
download parakeet-v3-int8  35% (162.7/464.6 MB) 1.52 MB/s now, 1.48 MB/s avg, eta 3m24s
download parakeet-v3-int8 complete: 464.6 MB in 5m14s (1.48 MB/s avg)
download parakeet-v3-int8: SHA-256 verified
unpack parakeet-v3-int8  50% (232.3/464.6 MB) 4.10 MB/s now, 4.05 MB/s avg, eta 57s
unpack parakeet-v3-int8: 6 files, 640.2 MB on disk
listening on tcp://0.0.0.0:10300 (variant=parakeet-v3-int8, vad=on, 0.7s silence)
```

How to read it:

- **"now" speed drops to near 0** for a minute or more: the network stalled. A download
  that gets no data for 60 s fails with an error in the log, and Home Assistant restarts the
  add-on, which starts the download again.
- **`listening on …`** means it is ready. Home Assistant reconnects within a minute; reload
  the Wyoming integration if you don't want to wait. The discovery record is posted once
  the listener is up; failures are logged once and never fatal.

## Port

`10300/tcp` — the standard Wyoming ASR port, same as the Moonshine add-on. If you run
both, change one of them (they cannot share the port). The `moonshine-onnx` add-on has
its own port option; set this add-on to something like `10301` in that case and point the
Wyoming integration at it.

## Data

Everything lives under `/data`:

```
/data/models/<archive-stem>/     the extracted model (encoder/decoder/joiner or model.onnx, tokens.txt)
/data/models/cohere-transcribe-2.0-nano-int8/   the Cohere int8 file set (ONNX files, tokens.txt, LICENSE, NOTICE.md)
/data/models/cohere-transcribe-2.0-nano-q4km/   the Cohere 4-bit GGUF model file (Q4_K_M)
/data/models/cohere-transcribe-2.0-nano-q4ks/   the Cohere 4-bit GGUF model file (calibrated Q4_K_S)
/data/models/cohere-transcribe-2.0-nano-q3km/   the Cohere 3-bit GGUF model file (calibrated Q3_K_M)
/data/models/cohere-transcribe-2.0-nano-q3ks/   the Cohere 3-bit GGUF model file (calibrated Q3_K_S)
/data/models/cohere-transcribe-2.0-nano-q2k/    the Cohere 2-bit GGUF model file (calibrated Q2_K)
/data/words.json                 word list settings and user entries (presets, strength, raw text)
```

The model is downloaded once on first start (104–518 MB depending on `variant`), verified against a
pinned SHA-256 (per file for the Cohere variants), and extracted atomically. If the hash does not match, the download is
deleted and the add-on exits non-zero rather than running with a corrupt model. Changing
`variant` downloads the other archive; switching back reuses the existing copy.

## Licences and notices

The add-on's code is MIT ([`LICENSE`](https://github.com/pommersche11b-netizen/ha-pi-asr/blob/main/LICENSE)).
Every model, runtime library, licence and notice file is listed with links in
[`THIRD_PARTY_NOTICES.md`](https://github.com/pommersche11b-netizen/ha-pi-asr/blob/main/wyoming-parakeet/THIRD_PARTY_NOTICES.md);
a copy is also in the image at `/app/THIRD_PARTY_NOTICES.md`.

## Discovery

Discovery is posted by the service itself once its Wyoming listener accepts connections
(so it also works after a long first download) and needs `SUPERVISOR_TOKEN`; without the
token one info line is logged and nothing is posted. The POST goes to
`http://supervisor/discovery` with up to 5 attempts and backoff; it uses a 10 s timeout and
is never fatal. Success or final failure is logged once, and the token is never logged. If
it fails, add the integration manually with your HA host and port 10300.

## Reading the log

Every command logs three lines (since 0.6.0): how the audio arrived, what it sounds
like, and the transcript:

```
stream: 2.8s audio in 2.9s wall (0.97x real time), 43 chunks, longest gap 0.08s
level: speech -24 dBFS, noise floor -58 dBFS, SNR 34 dB, clipped 0.0%, DC offset 0.001
transcript (2.8s audio in 2.9s wall, 0.97x, decode 410 ms, 146 ms per audio second (average 151 over 12), RTF 0.15, tdt-int8, word lists on (65 words, strength normal), pipeline language de): Licht an
```

- **stream**: audio length, how long it took to arrive, the number of chunks and the
  longest pause between two of them.
- **level**: loudness of the speech and of the room noise, their difference (SNR), the
  share of clipped samples and the DC offset. If more than about 10% of frames are
  exactly zero (a noise gate or a muted microphone), it says so, e.g.
  `level: speech -24 dBFS, noise floor n/a, SNR n/a, clipped 0.0%, DC offset 0.001, 42% digital silence (noise gate?)`.
  The noise floor cannot be measured then, because the device removed it. Very quiet audio is floored
  at -96 dBFS instead of reporting impossible -200 dBFS values. See
  [Diagnosing a device that works badly](#diagnosing-a-device-that-works-badly).
- **audio in … wall, …x**: length of the command after voice activity detection cut it,
  how long it took the device to upload, and those two as a factor. `0.15x` means one
  second of speech took about 6.7 s to arrive; a healthy device is near `1.0x`.
- **decode**: time spent transcribing. When silence was trimmed before the batch decode,
  the line adds `, decoded X.Xs` for the trimmed length that was actually decoded.
  **RTF** is decode time divided by the full audio length:
  0.15 means a 2.8 s command took 0.42 s.
- **ms per audio second**: decode time per second of audio that was really decoded, so short
  and long commands can be compared, with the average since the start.
- **word lists**: off, or on with the number of words and the strength. `fixes only` means the
  model cannot be boosted. To see what the setting costs on your machine, say about ten
  commands with **Word lists** on, switch it off, restart, say them again, and compare the two
  averages.
- **pipeline language**: the language set on the Assist pipeline. `parakeet-v3-int8`
  detects the spoken language itself, so `en` here does not mean German was heard as
  English. `canary-int8` uses this language, and the English-only models ignore it.
- **voice**: with the voice lock on, the similarity score and how long the check took.
- **outcome**: the recording sidecar and the page show `ok`, `empty`, `rejected`,
  `no_speech` or `silence`, so a missing transcript can be explained later.
- **word list**: when a spelling fix changes the transcript, one line is logged as
  `word list: 'old' -> 'new'`. The startup log says whether word lists are on and how many
  words this model cannot boost.
- **the system had dropped the model from memory**: Linux needed the memory and the model (one of the
  Cohere GGUF models) had to be read from disk again, for example
  `read 268 of 268 MB back from disk in 7.0 s`. That command may take longer. If you see it often,
  the device is short of memory: stop add-ons you do not need, or choose a smaller model.
  Less than 8 MB is not logged.

`max_seconds` counts **audio** seconds, not wall time. A `max_seconds: 30` cap on a
device uploading at `0.2x` is 150 s of wall time, which is why that cap now transcribes
what arrived instead of returning nothing.

## Diagnosing a device that works badly

Every command now leaves a `stream:` line, a `level:` line and, when something is wrong,
one warning per finding. The warning names the cause and what to try:

| Warning | What it means | What to do |
|---|---|---|
| `the device or network delivers audio slower than it is recorded (0.30x real time …)` | The device or network delivers audio slower than it is recorded. The command was still decoded, but late. | Update the Home Assistant Companion App (or the satellite firmware) on that device. Compare it with another trigger: if the wake word is slow too, it is the device; if only the mic button is slow, it is the app's upload path. |
| `low signal-to-noise ratio (11 dB)` / `high noise floor (-38 dBFS)` | Hiss, hum or room noise is as loud as the voice. Silero VAD hears speech all the time, so commands end late or the transcript is garbage. | Raise `vad_threshold` (0.6–0.7), move the device closer to where you speak, or, in a browser client, switch on noise suppression. |
| `N% of samples clipped` | The microphone preamp is overdriven; peaks are flattened and the words are distorted. | Lower the microphone gain on that device. |
| `DC offset 0.043` | A constant bias in the samples, typical of a faulty capture path. | Usually a hardware or driver bug on the satellite; nothing in this add-on can fix it. |
| `2.4s gap between audio chunks` | The client stopped sending mid-command. | Wi-Fi coverage at that spot, or a device that went to sleep. Check the router before the add-on. |
| `quiet speech (-47 dBFS)` | The voice is far below the noise the VAD reacts to. | Speak closer, or raise the microphone gain. |
| `no audible speech (-96 dBFS)` | The recording holds no signal at all (or every frame is digital zero). | Nothing to transcribe: the client sent silence, a noise gate/suppressor is active, or the microphone is muted. |

### Comparing two devices

Wyoming does not tell the add-on which device spoke, so match recordings by time.

1. Set `debug_recordings: 20` and restart the add-on.
2. Say the same phrase on device A, then on device B.
3. Open the page (**Open Web UI**, sidebar panel *Parakeet*; it also shows the service
   status while the model is still loading). Play the files directly in the browser,
   including on iPhone/iPad (Safari gets HTTP Range requests so the audio player works), or
   click *Download all (zip)*. They are also in `/share/parakeet-debug` (via the Samba or SSH
   add-on).
4. Compare `level:` and `stream:` in the table next to each player: the device with the
   lower SNR, the higher noise floor or the slower arrival is the culprit.

If `debug_recordings` is 0 the page hides the table and the download/delete buttons and
explains how to turn recordings on (*Configuration → Keep recordings for troubleshooting →
restart*).

**Privacy:** the recordings are raw room audio, including what was said around the
command. Set `debug_recordings` back to `0` when you are done: the add-on deletes all
files at the next start. Deleting them in the web page empties the folder immediately.

## Troubleshooting

### Commands are cut off or come back empty

Try these in order, changing one thing at a time:

1. Look at the `stream:` and `level:` lines (or the recording outcome) to see whether the
   command was cut short, had no speech detected (`no_speech`), was very quiet/digital
   silence (`silence`), or was rejected by the voice lock (`rejected`).
2. Raise `vad_silence_seconds` to about 1.0 if the transcript stops mid-sentence after a
   pause.
3. Lower `vad_threshold` (toward 0.4–0.5) if soft words or whole quiet commands were missed;
   values above about 0.6 can miss soft words and cut commands off.
4. Turn off `slow_client` (or raise `slow_client_seconds`) if a slow network or device is
   cutting commands short. It only applies while a stream is slow; a healthy stream is
   unaffected by it.
5. If the log shows a slow upload (`0.15x` etc.) or long gaps, check Wi-Fi and the device,
   and turn off any aggressive noise suppression.
6. If only your own voice never works with `voice_lock` on, lower `voice_lock_threshold` or
   re-learn your voice with `voice_lock_reset`.

Other entries:

- **"Wyoming Protocol" shows no `parakeet-onnx`**: check the log tab for the model
  download; the service only announces itself after the model loads. Then add the
  integration manually (host = HA host IP, port 10300).
- **First command is slow, later ones fast**: expected once; the add-on decodes one second
  of silence at startup to warm the ONNX graph.
- **Empty transcripts**: the audio was empty, the audio width or format was invalid, the
  decode failed (see the log), the voice lock rejected the speaker, or the stream was
  digital silence. Hitting `max_seconds` no longer gives an empty transcript: what arrived
  is decoded. An empty result is logged with its outcome (`no_speech`, `silence`,
  `rejected`).
- **Out of memory on a Pi with 1 GB**: use `variant: ctc-int8` and `num_threads: 2`.
  `parakeet-v3-int8` needs about 1 GB on its own; use a 4 GB Pi or `canary-int8`.
- **Wrong language**: `tdt-*` and `ctc-*` are English-only. Use `parakeet-v3-int8`,
  `canary-int8`, `cohere-2b-q4km`, `tinyasr` or one of the `cohere-nano` models
  (`cohere-nano-int8`, `cohere-nano-q4km`, `cohere-nano-q4ks`, `cohere-nano-q3km`,
  `cohere-nano-q3ks`, `cohere-nano-q2k`), then reload
  the integration (see [Models](#models)).
- **Commands get cut off mid-sentence with `vad` on**: raise `vad_silence_seconds` (try 1.0);
  see [Commands are cut off or come back empty](#commands-are-cut-off-or-come-back-empty).
- **Waits too long after you stop talking with `vad` on**: lower `vad_silence_seconds`.
- **Web page says "status: preparing model …"**: the model is still downloading; the page
  stays available, and the add-on announces itself to Home Assistant once it is ready.
- **`parakeet-onnx` missing from a non-English pipeline**: the integration still has the
  old language list; reload it.
- **"Cannot start app … because port 10300 is already in use"** (often right after an
  update or reinstall): another Wyoming STT add-on still holds host port 10300 — usually
  Moonshine, or an older copy of this add-on. Disabling `moonshine-onnx` in the Wyoming
  integration does **not** stop its add-on. Fix one of:
  1. *Settings → Add-ons →* the other STT add-on → **Stop** (and turn off *Start on boot*),
     then start this one.
  2. Or give this add-on another host port: *Configuration → Network* → `10301`.
     Home Assistant itself talks to the add-on over the internal network, so the host port
     only matters for clients outside Home Assistant.
  While the add-on is down, the Wyoming integration shows *"Failed setup, will retry:
  Unable to connect to …-wyoming-parakeet:10300"* and the `parakeet-onnx` entity shows
  *"no longer being provided"*. Both clear by themselves once the add-on is running again
  (or reload the integration). Do not delete the entity or integration.
