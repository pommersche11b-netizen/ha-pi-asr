# Wyoming Parakeet ASR

Local speech-to-text for Home Assistant. Runs NVIDIA **Parakeet** or **Canary** or Cohere **Transcribe** models
on the CPU through sherpa-onnx and speaks the **Wyoming** protocol, exactly like the
`moonshine-onnx` service, so Assist pipelines can use either.

## Options

| Option | Type | Default | Meaning |
|---|---|---|---|
| `variant` | see [Models](#models) | `tdt-int8` | Which model to run. |
| `clean_transcript` | bool | `true` | Only for `cohere-nano-int8`: leave out fillers such as "uh" (Cohere's *clean* mode). Off keeps them (*verbatim*). Repeated words stay either way. Other models ignore it. |
| `num_threads` | int 1–4 | `4` | sherpa-onnx CPU threads. Use 4 on a Pi 4; lower it if Home Assistant gets starved. |
| `max_seconds` | int 5–120 | `30` | Longest accepted utterance, counted in **audio** seconds. At 0.2x real time a 30 s cap is 150 s of wall time. When it is reached, what arrived is transcribed. |
| `vad` | bool | `true` | Detect the end of speech in this add-on instead of in Home Assistant. See [Voice activity detection](#voice-activity-detection). |
| `vad_silence_seconds` | float 0.1–5 | `0.7` | With `vad` on: seconds of silence that end a command. |
| `vad_threshold` | float 0.1–0.95 | `0.5` | With `vad` on: how sure Silero must be that someone is speaking. Raise it for a noisy or hissy microphone. |
| `slow_client` | bool | `false` | With `vad` on: enable fallback limits only for streams detected as slow. |
| `slow_client_seconds` | int 1–120 | `3` | For a detected slow stream, transcribe after this many received audio seconds or this many wall seconds without a chunk. Longer commands may be cut short. |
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
| `parakeet-v3-int8` | 25 European languages | 487 MB | ~920 MB | Detects the spoken language itself. About 1.6x slower than `tdt-int8`. |
| `canary-int8` | English, German, Spanish, French | 154 MB | ~430 MB | Uses the Assist pipeline's language. About 2.6x slower than `tdt-int8`. |
| `cohere-nano-int8` | 14 languages (see below) | 518 MB | ~600 MB | Cohere Transcribe 2.0 Nano, 8-bit. Uses the Assist pipeline's language. About 4x slower than `tdt-int8` on x86 (not yet measured on a Pi 4). |
| `nemotron-int8` | English | 464 MB | ~950 MB | Streaming: transcribes while you speak. About 17x the compute of `tdt-int8`; **too slow for a Pi 4** (see below). |

Licence of each model (read it before the first download; the add-on's **Configuration** tab
shows the same URLs as plain text under *Model*, which Home Assistant does not make
clickable, and the log prints them when a download starts):

| `variant` | Licence | Text |
|---|---|---|
| `tdt-*`, `ctc-*`, `parakeet-v3-int8`, `canary-int8` | CC-BY-4.0 | <https://creativecommons.org/licenses/by/4.0/legalcode> |
| `nemotron-int8` | NVIDIA Open Model License | <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/> |
| `cohere-nano-int8` | Apache-2.0 | <https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/LICENSE> and <https://huggingface.co/Sporer/sherpa-onnx-cohere-transcribe-2.0-nano-int8/blob/9bff1a1247b6d156ed361deecbebbc644faeba79/NOTICE.md> |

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
decodes 3.8 s of speech in about 0.2 s, about 4x the compute of `tdt-int8`; `tdt-int8` stays
the recommended Pi 4 default.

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
- If nobody starts speaking within 8 seconds of *audio*, it returns an empty result. Only audio
  that has arrived is counted, so a slow upload can never cut speech that is still in flight.
  (With `slow_client` on, a stream detected as slow is transcribed earlier if `slow_client_seconds`
  is below 8.)
- A satellite's *Finished speaking detection* setting, if Home Assistant passes it on, overrides
  the silence length: *relaxed* = 1.25 s, *aggressive* = 0.25 s, *default* = your
  `vad_silence_seconds`.

**What it cannot hear.** The endpointer only reports speech that Silero scores above
`vad_threshold`. A whisper, a voice from across the room, or a muffled `mhm` can stay under it
for the whole command: no `voice-started` is sent, and the audio-time no-speech deadline above
ends the command with an empty result. That is a detection limit, not a timeout to tune around.
Lowering `vad_threshold` makes it hear more, but also more of the room. The `level:` line in the
log shows what the microphone actually delivered, so compare it with the threshold before
changing anything. Nothing in this add-on can tell that a stream contains speech that never
crossed the threshold; with `slow_client` on, a detected slow stream is still transcribed once
`slow_client_seconds` is reached (if that comes before the 8 second no-speech deadline),
whether or not speech was heard.

`slow_client` (default `false`) requires `vad` and measures delivery per command. Once a
stream is detected below `0.5x` real time, `slow_client_seconds` (default 3) sets both a
limit on received audio seconds and a wall-clock gap between chunks. Either ends the command
and transcribes what arrived. Detection takes time, so the audio limit can be exceeded before
the stream is identified as slow; short streams might never be identified.

These fallbacks are not silence detection and cannot speed up delivery. They can cut off a
long command or one delayed by a network stall; increase the setting if that happens. The
separate `max_seconds` safety cap still applies to every stream.

The small Silero model (0.6 MB) is downloaded once into `/data/models`.

After switching `vad` on or off, reload the Wyoming integration entry for `parakeet-onnx`
(*Settings → Devices & services → Wyoming Protocol → ⋮ → Reload*) so Home Assistant picks up the
change.

**Older Home Assistant versions:** before the fix for
[home-assistant/core#178614](https://github.com/home-assistant/core/issues/178614) (closed October
2026), Home Assistant did not tell satellites that speech had ended when the speech-to-text engine
detected it. If your satellite keeps listening after the reply, update Home Assistant or set `vad`
back to `false`.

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

## First start and model changes

The first start, and every change of `variant`, downloads and unpacks the model into
`/data/models`. Later starts reuse it and take seconds. While that runs, the add-on is not
listening yet: the Wyoming integration shows *"Failed setup, will retry"* and the
`parakeet-onnx` entity shows *"no longer being provided"*. Both clear by themselves when
the model is ready. Don't restart the add-on or delete anything in the meantime;
a restart starts the download again.

Measured on a Raspberry Pi 4 (about 1.5 MB/s download):

| Variant | Download | Time to ready |
|---|---|---|
| `tdt-int8` | 103 MB | about 1½ minutes |
| `canary-int8` | 147 MB | about 2–3 minutes (estimate) |
| `cohere-nano-int8` | 494 MB | about 6 minutes (estimate) |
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
- **"waiting for the model to load before announcing to Home Assistant"** every minute is
  normal during a long download. The add-on announces itself as soon as it listens.
- **`listening on …`** means it is ready. Home Assistant reconnects within a minute; reload
  the Wyoming integration if you don't want to wait.

## Port

`10300/tcp` — the standard Wyoming ASR port, same as the Moonshine add-on. If you run
both, change one of them (they cannot share the port). The `moonshine-onnx` add-on has
its own port option; set this add-on to something like `10301` in that case and point the
Wyoming integration at it.

## Data

Everything lives under `/data`:

```
/data/models/<archive-stem>/     the extracted model (encoder/decoder/joiner or model.onnx, tokens.txt)
```

The model is downloaded once on first start (108–518 MB depending on `variant`), verified against a
pinned SHA-256 (per file for the Cohere variants), and extracted atomically. If the hash does not match, the download is
deleted and the add-on exits non-zero rather than running with a corrupt model. Changing
`variant` downloads the other archive; switching back reuses the existing copy.

## Licences and notices

The add-on's code is MIT ([`LICENSE`](https://github.com/pommersche11b-netizen/ha-pi-asr/blob/main/LICENSE)).
Every model, runtime library, licence and notice file is listed with links in
[`THIRD_PARTY_NOTICES.md`](https://github.com/pommersche11b-netizen/ha-pi-asr/blob/main/wyoming-parakeet/THIRD_PARTY_NOTICES.md);
a copy is also in the image at `/app/THIRD_PARTY_NOTICES.md`.

## Discovery

When the supervisor token is available the add-on posts a Wyoming discovery record
(`tcp://<container-hostname>:10300`) so Home Assistant offers it automatically. If that
post fails it is logged and ignored: add the integration manually with your HA host and
port 10300.

## Reading the log

Every command logs three lines (since 0.6.0): how the audio arrived, what it sounds
like, and the transcript:

```
stream: 2.8s audio in 2.9s wall (0.97x real time), 43 chunks, longest gap 0.08s
level: speech -24 dBFS, noise floor -58 dBFS, SNR 34 dB, clipped 0.0%, DC offset 0.001
transcript (2.8s audio in 2.9s wall, 0.97x, decode 410 ms, RTF 0.15, pipeline language de): Licht an
```

- **stream**: audio length, how long it took to arrive, the number of chunks and the
  longest pause between two of them.
- **level**: loudness of the speech and of the room noise, their difference (SNR), the
  share of clipped samples and the DC offset. See
  [Diagnosing a device that works badly](#diagnosing-a-device-that-works-badly).
- **audio in … wall, …x**: length of the command after voice activity detection cut it,
  how long it took the device to upload, and those two as a factor. `0.15x` means one
  second of speech took about 6.7 s to arrive; a healthy device is near `1.0x`.
- **decode**: time spent transcribing. **RTF** is decode time divided by audio length:
  0.15 means a 2.8 s command took 0.42 s.
- **pipeline language**: the language set on the Assist pipeline. `parakeet-v3-int8`
  detects the spoken language itself, so `en` here does not mean German was heard as
  English. `canary-int8` uses this language, and the English-only models ignore it.
- **voice**: with the voice lock on, the similarity score and how long the check took.

`max_seconds` counts **audio** seconds, not wall time. A `max_seconds: 30` cap on a
device uploading at `0.2x` is 150 s of wall time, which is why that cap now transcribes
what arrived instead of returning nothing.

## Diagnosing a device that works badly

Every command now leaves a `stream:` line, a `level:` line and, when something is wrong,
one warning per finding. The warning names the cause and what to try:

| Warning | What it means | What to do |
|---|---|---|
| `audio arrived at 0.30x real time` | The device uploaded its recording slower than it was recorded. The command was still decoded, but late. | Update the Home Assistant Companion App (or the satellite firmware) on that device. Compare it with another trigger: if the wake word is slow too, it is the device; if only the mic button is slow, it is the app's upload path. |
| `low signal-to-noise ratio (11 dB)` / `high noise floor (-38 dBFS)` | Hiss, hum or room noise is as loud as the voice. Silero VAD hears speech all the time, so commands end late or the transcript is garbage. | Raise `vad_threshold` (0.6–0.7), move the device closer to where you speak, or, in a browser client, switch on noise suppression. |
| `N% of samples clipped` | The microphone preamp is overdriven; peaks are flattened and the words are distorted. | Lower the microphone gain on that device. |
| `DC offset 0.043` | A constant bias in the samples, typical of a faulty capture path. | Usually a hardware or driver bug on the satellite; nothing in this add-on can fix it. |
| `2.4s gap between audio chunks` | The client stopped sending mid-command. | Wi-Fi coverage at that spot, or a device that went to sleep. Check the router before the add-on. |
| `quiet speech (-47 dBFS)` | The voice is far below the noise the VAD reacts to. | Speak closer, or raise the microphone gain. |
| `no audible speech (-200 dBFS)` | The recording holds no signal at all. | Nothing to transcribe: the client sent silence, or the microphone is muted. |

### Comparing two devices

Wyoming does not tell the add-on which device spoke, so match recordings by time.

1. Set `debug_recordings: 20` and restart the add-on.
2. Say the same phrase on device A, then on device B.
3. Open **Open Web UI** (sidebar panel *Parakeet*) and play the two files, or click
   *Download all (zip)*. They are also in `/share/parakeet-debug` (via the Samba or SSH
   add-on).
4. Compare `level:` and `stream:` in the table next to each player: the device with the
   lower SNR, the higher noise floor or the slower arrival is the culprit.

**Privacy:** the recordings are raw room audio, including what was said around the
command. Set `debug_recordings` back to `0` when you are done: the add-on deletes all
files at the next start. Deleting them in the web page empties the folder immediately.

## Troubleshooting

- **"Wyoming Protocol" shows no `parakeet-onnx`**: check the log tab for the model
  download; the service only announces itself after the model loads. Then add the
  integration manually (host = HA host IP, port 10300).
- **First command is slow, later ones fast**: expected once; the add-on decodes one second
  of silence at startup to warm the ONNX graph.
- **Empty transcripts**: the audio was empty, the audio width was not 16-bit PCM, the decode
  failed (see the log), or the voice lock rejected the speaker. Hitting `max_seconds` no
  longer gives an empty transcript: what arrived is decoded. Empty audio always returns an
  empty transcript, which Assist treats as "nothing heard".
- **Out of memory on a Pi with 1 GB**: use `variant: ctc-int8` and `num_threads: 2`.
  `parakeet-v3-int8` needs about 1 GB on its own; use a 4 GB Pi or `canary-int8`.
- **Wrong language**: `tdt-*` and `ctc-*` are English-only. Use `parakeet-v3-int8`,
  `canary-int8` or `cohere-nano-int8`, then reload the integration (see [Models](#models)).
- **Commands get cut off mid-sentence with `vad` on**: raise `vad_silence_seconds` (try 1.0).
- **Waits too long after you stop talking with `vad` on**: lower `vad_silence_seconds`.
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
