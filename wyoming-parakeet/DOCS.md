# Wyoming Parakeet ASR

Local speech-to-text for Home Assistant. Runs NVIDIA **Parakeet** or **Canary** models
on the CPU through sherpa-onnx and speaks the **Wyoming** protocol, exactly like the
`moonshine-onnx` service, so Assist pipelines can use either.

## Options

| Option | Type | Default | Meaning |
|---|---|---|---|
| `variant` | see [Models](#models) | `tdt-int8` | Which model to run. |
| `num_threads` | int 1–4 | `4` | sherpa-onnx CPU threads. Use 4 on a Pi 4; lower it if Home Assistant gets starved. |
| `max_seconds` | int 5–120 | `30` | Longest accepted utterance. Anything longer returns an empty transcript instead of blocking the CPU. |
| `vad` | bool | `true` | Detect the end of speech in this add-on instead of in Home Assistant. See [Voice activity detection](#voice-activity-detection). |
| `vad_silence_seconds` | float 0.1–5 | `0.7` | With `vad` on: seconds of silence that end a command. |
| `voice_lock` | bool | `false` | Only transcribe your voice. See [Voice lock](#voice-lock). |
| `voice_lock_samples` | int 1–20 | `3` | How many of your next commands are used to learn your voice. |
| `voice_lock_threshold` | float 0.05–0.95 | `0.5` | Minimum similarity to your voice. Higher is stricter. |
| `voice_lock_reset` | bool | `false` | Forget the learned voice at the next start and learn it again. Switch off afterwards. |
| `log_level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Log verbosity. `DEBUG` logs every Wyoming event. |

## Models

| `variant` | Languages | Download | RAM | Notes |
|---|---|---|---|---|
| `tdt-int8` | English | 108 MB | ~320 MB | **Default, recommended for a Pi 4.** Fastest with punctuation and capitals. |
| `ctc-int8` | English | 104 MB | ~320 MB | A little faster, plainer output. |
| `tdt-fp32`, `ctc-fp32` | English | ~450 MB | more | Full precision; rarely worth it on a Pi. |
| `parakeet-v3-int8` | 25 European languages | 487 MB | ~920 MB | Detects the spoken language itself. About 1.6x slower than `tdt-int8`. |
| `canary-int8` | English, German, Spanish, French | 154 MB | ~430 MB | Uses the Assist pipeline's language. About 2.6x slower than `tdt-int8`. |
| `nemotron-int8` | English | 464 MB | ~950 MB | Streaming: transcribes while you speak. About 17x the compute of `tdt-int8`; **too slow for a Pi 4** (see below). |

`parakeet-v3-int8` languages: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian,
Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish,
Portuguese, Romanian, Slovak, Slovenian, Spanish, Swedish, Russian, Ukrainian.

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
- If nobody starts speaking within 8 seconds, it returns an empty result.
- A satellite's *Finished speaking detection* setting, if Home Assistant passes it on, overrides
  the silence length: *relaxed* = 1.25 s, *aggressive* = 0.25 s, *default* = your
  `vad_silence_seconds`.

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

The model is downloaded once on first start (108–487 MB depending on `variant`), verified against a
pinned SHA-256, and extracted atomically. If the hash does not match, the download is
deleted and the add-on exits non-zero rather than running with a corrupt model. Changing
`variant` downloads the other archive; switching back reuses the existing copy.

## Discovery

When the supervisor token is available the add-on posts a Wyoming discovery record
(`tcp://<container-hostname>:10300`) so Home Assistant offers it automatically. If that
post fails it is logged and ignored: add the integration manually with your HA host and
port 10300.

## Reading the log

Every command logs one line:

```
transcript (2.8s audio, decode 410 ms, RTF 0.15, pipeline language de): Licht an
```

- **audio**: length of the command after voice activity detection cut it.
- **decode**: time spent transcribing. **RTF** is decode time divided by audio length:
  0.15 means a 2.8 s command took 0.42 s.
- **pipeline language**: the language set on the Assist pipeline. `parakeet-v3-int8`
  detects the spoken language itself, so `en` here does not mean German was heard as
  English. `canary-int8` uses this language, and the English-only models ignore it.
- **voice**: with the voice lock on, the similarity score and how long the check took.

## Troubleshooting

- **"Wyoming Protocol" shows no `parakeet-onnx`**: check the log tab for the model
  download; the service only announces itself after the model loads. Then add the
  integration manually (host = HA host IP, port 10300).
- **First command is slow, later ones fast**: expected once; the add-on decodes one second
  of silence at startup to warm the ONNX graph.
- **Empty transcripts**: the utterance was over `max_seconds`, the audio width was not
  16-bit PCM, or the decode failed (see the log). Empty audio always returns an empty
  transcript, which Assist treats as "nothing heard".
- **Out of memory on a Pi with 1 GB**: use `variant: ctc-int8` and `num_threads: 2`.
  `parakeet-v3-int8` needs about 1 GB on its own; use a 4 GB Pi or `canary-int8`.
- **Wrong language**: `tdt-*` and `ctc-*` are English-only. Use `parakeet-v3-int8` or
  `canary-int8`, then reload the integration (see [Models](#models)).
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
