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
from wyoming_parakeet.download import _is_ready
from wyoming_parakeet.models import (
    get_variant,
    load_recognizer,
    model_display_name,
    model_path,
)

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
    return _is_ready(path, get_variant(variant))


#: Sibling installs whose ``test_wavs`` the GGUF variants reuse, nearest first.
_CLIP_DIRS = (
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
    "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8",
)


def _test_wav(variant: str, wav: str) -> Path:
    """A test clip, falling back to the Parakeet v3 / TDT installs.

    The GGUF file sets ship no ``test_wavs``; their en and de clips live in the
    installed sherpa-onnx model directories.
    """
    own = model_path(MODEL_DIR, variant) / "test_wavs" / wav
    if own.is_file():
        return own
    for name in _CLIP_DIRS:
        candidate = MODEL_DIR / name / "test_wavs" / wav
        if candidate.is_file():
            return candidate
    return own


@pytest.mark.parametrize(
    ("variant", "wav", "language", "expected_words"),
    [
        ("tdt-int8", "0.wav", "en", EXPECTED_WORDS),
        ("ctc-int8", "0.wav", "en", EXPECTED_WORDS),
        ("parakeet-v3-int8", "de.wav", "de", ("wurst",)),
        ("canary-int8", "de.wav", "de", ("wurst",)),
        ("canary-int8", "en.wav", "en", ("country",)),
        ("nemotron-int8", "0.wav", "en", ("nightfall", "lamps")),
        ("cohere-nano-q4km", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-nano-q4km", "de.wav", "de", ("wurst",)),
        ("cohere-nano-q4ks", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-nano-q4ks", "de.wav", "de", ("wurst",)),
        ("cohere-nano-q3km", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-nano-q3km", "de.wav", "de", ("wurst",)),
        ("cohere-nano-q3ks", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-nano-q3ks", "de.wav", "de", ("wurst",)),
        ("cohere-nano-q2k", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-nano-q2k", "de.wav", "de", ("wurst",)),
        ("cohere-2b-q4km", "0.wav", "en", EXPECTED_WORDS),
        ("cohere-2b-q4km", "de.wav", "de", ("wurst",)),
        ("tinyasr", "0.wav", "en", EXPECTED_WORDS),
        ("tinyasr", "de.wav", "de", ("wurst",)),
    ],
)
async def test_server_transcribes_test_wav(
    variant: str, wav: str, language: str, expected_words: tuple[str, ...]
) -> None:
    if not _model_ready(variant):
        pytest.skip(f"model {variant} not present under {MODEL_DIR}")
    clip = _test_wav(variant, wav)
    if not clip.is_file():
        pytest.skip(f"test clip {wav} not present under {MODEL_DIR}")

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
            samples, rate = _read_wav(clip)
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


@pytest.mark.parametrize(
    ("silence_seconds", "chunk_bytes", "repeats"),
    [
        (0.7, 2048, 1),  # Home Assistant's 64 ms chunks
        (1.5, 2048, 1),
        (0.7, None, 1),  # everything in one chunk
        (1.5, 2048, 8),  # ~22 s command with short pauses: past sherpa's 20 s default
    ],
)
async def test_server_vad_ends_stream_without_audio_stop(
    silence_seconds: float, chunk_bytes: int | None, repeats: int
) -> None:
    from wyoming.asr import Transcribe
    from wyoming.audio import AudioChunk, AudioStart

    from wyoming_parakeet.vad import VAD_FILE, VadPool

    variant = "parakeet-v3-int8"
    vad_model = MODEL_DIR / VAD_FILE
    if not (_model_ready(variant) and vad_model.is_file()):
        pytest.skip(f"{variant} or {VAD_FILE} not present under {MODEL_DIR}")

    path = model_path(MODEL_DIR, variant)
    transcriber = load_recognizer(path, variant, num_threads=2)
    pool = VadPool(vad_model, silence_seconds)
    port = _free_port()
    server_task = asyncio.create_task(
        serve(
            f"tcp://127.0.0.1:{port}",
            transcriber,
            max_seconds=30.0,
            variant=variant,
            vad_pool=pool,
        )
    )
    await asyncio.sleep(0.2)

    samples, rate = _read_wav(path / "test_wavs" / "de.wav")
    n = int(len(samples) * 16000 / rate)
    speech = np.interp(
        np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples
    )
    pause = np.zeros(int(16000 * 0.3))
    spoken = np.concatenate([np.concatenate([speech, pause]) for _ in range(repeats)])
    spoken = spoken[: spoken.size - pause.size]
    audio = np.concatenate([np.zeros(8000), spoken, np.zeros(16000 * 3)])
    pcm = (audio * 32767).astype(np.int16).tobytes()

    try:
        client = AsyncTcpClient(host="127.0.0.1", port=port, connect_timeout=10.0)
        await client.connect()
        try:
            await client.write_event(Event("describe", {}))
            info = await asyncio.wait_for(client.read_event(), timeout=10)
            assert info.data["asr"][0]["requires_external_vad"] is False

            await client.write_event(Transcribe(language="de").event())
            await client.write_event(
                AudioStart(rate=16000, width=2, channels=1).event()
            )
            step = chunk_bytes or len(pcm)
            for offset in range(0, len(pcm), step):
                await client.write_event(
                    AudioChunk(
                        audio=pcm[offset : offset + step],
                        rate=16000,
                        width=2,
                        channels=1,
                    ).event()
                )
            # Deliberately no audio-stop: the server must end the command itself.
            events = []
            while not events or events[-1].type != "transcript":
                event = await asyncio.wait_for(client.read_event(), timeout=60)
                assert event is not None
                events.append(event)
        finally:
            await client.disconnect()
    finally:
        server_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await server_task

    assert [e.type for e in events] == ["voice-started", "voice-stopped", "transcript"]
    speech_end_ms = 500 + len(spoken) * 1000 / 16000
    stopped_ms = events[1].data["timestamp"]
    assert speech_end_ms < stopped_ms < speech_end_ms + silence_seconds * 1000 + 500
    assert "wurst" in events[2].data["text"].lower()
