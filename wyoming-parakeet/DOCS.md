# Wyoming Parakeet ASR

Local English speech-to-text for Home Assistant. Runs NVIDIA **Parakeet TDT-CTC 110M**
on the CPU through sherpa-onnx and speaks the **Wyoming** protocol, exactly like the
`moonshine-onnx` service, so Assist pipelines can use either.

## Options

| Option | Type | Default | Meaning |
|---|---|---|---|
| `variant` | `tdt-int8`, `ctc-int8`, `tdt-fp32`, `ctc-fp32` | `tdt-int8` | Model precision and decoder head. int8 is 4x smaller and the right default on a Pi; TDT adds punctuation and capitalisation, CTC is ~1.5x faster and plainer. |
| `num_threads` | int 1–4 | `4` | sherpa-onnx CPU threads. Use 4 on a Pi 4; lower it if Home Assistant gets starved. |
| `max_seconds` | int 5–120 | `30` | Longest accepted utterance. Anything longer returns an empty transcript instead of blocking the CPU. |
| `log_level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | `INFO` | Log verbosity. `DEBUG` logs every Wyoming event. |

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

The model is downloaded once on first start (108 MB for `tdt-int8`), verified against a
pinned SHA-256, and extracted atomically. If the hash does not match, the download is
deleted and the add-on exits non-zero rather than running with a corrupt model. Changing
`variant` downloads the other archive; switching back reuses the existing copy.

## Discovery

When the supervisor token is available the add-on posts a Wyoming discovery record
(`tcp://<container-hostname>:10300`) so Home Assistant offers it automatically. If that
post fails it is logged and ignored: add the integration manually with your HA host and
port 10300.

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
- **Wrong language**: the 110M model is English-only.
