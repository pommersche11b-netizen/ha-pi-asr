"""Send a WAV file to a running Wyoming ASR server and print the transcript.

Usage:
    python scripts/smoke_client.py --host 127.0.0.1 --port 10300 audio.wav
    python scripts/smoke_client.py --host 127.0.0.1 --port 10300 --describe
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from pathlib import Path

import numpy as np
from wyoming.asr import Transcribe
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.event import Event

CHUNK_SECONDS = 0.5


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV as float32 mono plus its sample rate."""
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        width = wav.getsampwidth()
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())

    if width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    return samples, rate


async def describe(client: AsyncTcpClient) -> Event | None:
    await client.write_event(Event("describe", {}))
    while True:
        event = await client.read_event()
        if event is None:
            return None
        if event.type == "info":
            return event


async def transcribe(
    client: AsyncTcpClient,
    samples: np.ndarray,
    rate: int,
    timeout: float = 120.0,
    language: str = "en",
) -> str:
    """Push one utterance and return the transcript text."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    chunk_bytes = max(1, int(CHUNK_SECONDS * rate)) * 2

    await client.write_event(Transcribe(language=language).event())
    await client.write_event(AudioStart(rate=rate, width=2, channels=1).event())
    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        await client.write_event(
            AudioChunk(audio=chunk, rate=rate, width=2, channels=1).event()
        )
    await client.write_event(AudioStop().event())

    while True:
        event = await asyncio.wait_for(client.read_event(), timeout=timeout)
        if event is None:
            raise RuntimeError("server closed the connection before replying")
        if event.type == "transcript":
            return str(event.data.get("text", ""))


async def run(args: argparse.Namespace) -> int:
    client = AsyncTcpClient(host=args.host, port=args.port, connect_timeout=10.0)
    await client.connect()
    try:
        if args.describe:
            info = await describe(client)
            if info is None:
                print("no info event received", file=sys.stderr)
                return 1
            program = info.data["asr"][0]
            print(f"program: {program['name']} {program['version']}")
            for model in program["models"]:
                print(f"  model: {model['name']} languages={model['languages']}")
            if args.wav is None:
                return 0

        if args.wav is None:
            print("no WAV given; nothing to transcribe", file=sys.stderr)
            return 2

        samples, rate = read_wav(Path(args.wav))
        text = await transcribe(client, samples, rate, timeout=args.timeout)
        if args.json:
            print(f'{{"text": {text!r}, "seconds": {len(samples) / rate:.3f}}}')
        else:
            print(text)
        return 0 if text else 1
    finally:
        await client.disconnect()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Send a WAV file to a running Wyoming ASR server and print the transcript."
        )
    )
    parser.add_argument("wav", nargs="?", help="16-bit PCM WAV to transcribe")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10300)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--describe", action="store_true", help="also print the info event"
    )
    parser.add_argument("--json", action="store_true", help="print a JSON object")
    return asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
