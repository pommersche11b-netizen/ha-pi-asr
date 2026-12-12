# x86 benchmark — Parakeet TDT-CTC 110M via sherpa-onnx

Measured on the dev box (NOT the Pi). Pi numbers must be produced by the user with
`scripts/bench.py` (see notes/REPORT.md).

## Environment

| Item | Value |
|---|---|
| CPU | 8 logical cores, x86_64 |
| RAM | 15 GB total |
| Python | 3.11.15 |
| sherpa-onnx | 2.0.4 (int8 ONNX, CPU provider) |
| numpy | 2.4.6 |
| Threads | 4 (`--num-threads 4`, matching the Pi's 4 cores) |
| Runs | 3 per clip, best-of-3 reported, 1 warm-up decode excluded |
| Precision | int8 weights (fp32 archives not downloaded) |

Command:

```
.venv/bin/python scripts/bench.py --model-dir .cache/models --all --threads 4 --runs 3 --pretty
```

## Results

### tdt-int8 (default)

| Clip | Audio | Decode (best) | Decode (mean) | RTF |
|---|---|---|---|---|
| `0.wav` (Phoebe/portrait) | 7.435 s | 0.159 s | 0.177 s | 0.021 |
| `en-english.wav` ("I love you.") | 0.993 s | 0.060 s | 0.072 s | 0.060 |

Load (model → ready): **0.998 s**. Warm-up decode: 0.05 s.
Peak RSS (process, incl. model load): **324 MB**.

### ctc-int8

| Clip | Audio | Decode (best) | Decode (mean) | RTF |
|---|---|---|---|---|
| `0.wav` | 7.435 s | 0.100 s | 0.125 s | 0.013 |
| `1.wav` ("I love you") | 0.993 s | 0.027 s | 0.028 s | 0.027 |

Load: **1.035 s**. Warm-up: 0.035 s. Peak RSS: **320 MB**.

### fp32 variants

`tdt-fp32` / `ctc-fp32` archives were not downloaded (453 MB / 434 MB vs the 108/104 MB
int8 pair, which SPEC marks as default). `bench.py` reports them as `missing`; the code
path is exercised by the fp32/int8 glob preference unit test.

## Reading these numbers

- RTF 0.021 means 7.4 s of audio decodes in 0.16 s → ~47x realtime on x86. The 4 s
  Assist command target (< 1.5 s, RTF ≤ 0.35) has enormous headroom here; the Pi 4 is
  roughly 20-40x slower per core than this box, so RTF on the Pi is the number that
  matters. The Pi gate is RTF ≤ 0.35.
- CTC is ~1.5x faster than TDT here and produced identical text on `0.wav`, at the cost
  of no punctuation/capitalisation in general (the `1.wav` clip shows "I love you" with
  no full stop, where TDT emits "I love you.").
- RSS ~320 MB at load is well under the 500 MB target; the Pi number will be similar
  since int8 weights are ~110 MB and the ONNX arena dominates.
- Threads matter: these runs used 4 threads, matching the add-on default and the Pi 4.
