"""Integration tests: a real recognizer behind a real Wyoming TCP server.

Skipped unless the model directory is present (or WYOMING_PARAKEET_MODEL_DIR
points at one).  Run with:

    .venv/bin/python -m pytest -m integration -q
"""

from __future__ import annotations

import asyncio
import socket
from pathlib import Path

import numpy as np
import pytest
from wyoming.client import AsyncTcpClient
from wyoming.event import Event

from wyoming_parakeet.__main__ import serve
from wyoming_parakeet.models import load_recognizer, model_display_name, model_path

MODEL_DIR = Path(
    __import__("os").environ.get("WYOMING_PARAKEET_MODEL_DIR", ".cache/models")
)

pytestmark = pytest.mark.integration

#: Words we expect to hear in test_wavs/0.wav of both int8 archives.
EXPECTED_WORDS = ("phoebe", "portrait")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate()
        assert wav.getsampwidth() == 2
        channels = wav.getnchannels()
        raw = wav.readframes(wav.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def _model_ready(variant: str) -> bool:
    path = model_path(MODEL_DIR, variant)
    return (path / "tokens.txt").is_file()


@pytest.mark.parametrize(
    ("variant", "wav", "language", "expected_words"),
    [
        ("tdt-int8", "0.wav", "en", EXPECTED_WORDS),
        ("ctc-int8", "0.wav", "en", EXPECTED_WORDS),
        ("parakeet-v3-int8", "de.wav", "de", ("wurst",)),
        ("canary-int8", "de.wav", "de", ("wurst",)),
        ("canary-int8", "en.wav", "en", ("country",)),
    ],
)
async def test_server_transcribes_test_wav(
    variant: str, wav: str, language: str, expected_words: tuple[str, ...]
) -> None:
    if not _model_ready(variant):
        pytest.skip(f"model {variant} not present under {MODEL_DIR}")

    path = model_path(MODEL_DIR, variant)
    transcriber = load_recognizer(path, variant, num_threads=2)
    port = _free_port()

    server_task = asyncio.create_task(
        serve(f"tcp://127.0.0.1:{port}", transcriber, max_seconds=30.0, variant=variant)
    )
    await asyncio.sleep(0.2)  # let the listener bind before connecting

    try:
        client = AsyncTcpClient(host="127.0.0.1", port=port, connect_timeout=10.0)
        await client.connect()
        try:
            # describe -> info
            await client.write_event(Event("describe", {}))
            info = await asyncio.wait_for(client.read_event(), timeout=10)
            assert info is not None and info.type == "info"
            assert info.data["asr"][0]["name"] == "parakeet-onnx"
            model = info.data["asr"][0]["models"][0]
            assert model["name"] == model_display_name(variant)
            assert language in model["languages"]

            # transcribe the bundled test WAV
            samples, rate = _read_wav(path / "test_wavs" / wav)
            from scripts.smoke_client import transcribe

            text = await transcribe(
                client, samples, rate, timeout=120, language=language
            )
        finally:
            await client.disconnect()
    finally:
        server_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server_task

    lowered = text.lower()
    assert text.strip(), f"empty transcript for {variant}"
    assert any(word in lowered for word in expected_words), text
