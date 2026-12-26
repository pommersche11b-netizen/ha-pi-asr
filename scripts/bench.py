"""Benchmark the Parakeet variants: load time, RTF per clip, peak RSS.

Runs one variant per process (RSS is process-wide, so variants must not share a
process).  Prints a JSON object; with ``--all`` it spawns one child per variant.

    python scripts/bench.py --model-dir .cache/models --variant tdt-int8 --runs 3
    python scripts/bench.py --model-dir .cache/models --all
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

VARIANTS = ["tdt-int8", "ctc-int8", "tdt-fp32", "ctc-fp32"]


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def rss_peak_mb() -> float:
    # ru_maxrss is KiB on Linux, bytes on macOS.
    divisor = 1024 * 1024 if platform.system() == "Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def bench_variant(variant: str, model_dir: Path, runs: int, threads: int) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "wyoming-parakeet"))
    from wyoming_parakeet.download import _is_ready
    from wyoming_parakeet.models import get_variant, load_recognizer, model_path

    path = model_path(model_dir, variant)
    if not _is_ready(path, get_variant(variant)):
        return {"variant": variant, "status": "missing", "path": str(path)}

    clips = sorted(path.glob("test_wavs/*.wav"))
    load_start = time.perf_counter()
    transcriber = load_recognizer(path, variant, num_threads=threads)
    load_seconds = time.perf_counter() - load_start

    # warm-up (graph init), measured separately and excluded from the numbers
    warmup_start = time.perf_counter()
    transcriber.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    warmup_seconds = time.perf_counter() - warmup_start

    results = []
    for clip in clips:
        samples, rate = read_wav(clip)
        durations = []
        text = ""
        for _ in range(runs):
            start = time.perf_counter()
            text = transcriber.transcribe(samples, rate)
            durations.append(time.perf_counter() - start)
        audio_seconds = len(samples) / rate
        best = min(durations)
        results.append(
            {
                "clip": clip.name,
                "audio_seconds": round(audio_seconds, 3),
                "decode_seconds_best": round(best, 4),
                "decode_seconds_mean": round(sum(durations) / len(durations), 4),
                "rtf": round(best / audio_seconds, 4) if audio_seconds else None,
                "runs": runs,
                "text": text,
            }
        )

    return {
        "variant": variant,
        "status": "ok",
        "threads": threads,
        "load_seconds": round(load_seconds, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "rss_peak_mb": round(rss_peak_mb(), 1),
        "clips": results,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Parakeet variants: load time, RTF per clip, peak RSS."
    )
    parser.add_argument("--model-dir", type=Path, default=Path(".cache/models"))
    parser.add_argument("--variant", choices=VARIANTS, default="tdt-int8")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--all", action="store_true", help="bench every present variant"
    )
    parser.add_argument("--pretty", action="store_true", help="indent the JSON")
    args = parser.parse_args(argv)

    if args.all:
        reports = []
        for variant in VARIANTS:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model-dir",
                    str(args.model_dir),
                    "--variant",
                    variant,
                    "--threads",
                    str(args.threads),
                    "--runs",
                    str(args.runs),
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                reports.append(
                    {
                        "variant": variant,
                        "status": "error",
                        "stderr": proc.stderr[-500:],
                    }
                )
                continue
            reports.append(json.loads(proc.stdout))
    else:
        reports = [bench_variant(args.variant, args.model_dir, args.runs, args.threads)]

    print(json.dumps(reports, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
