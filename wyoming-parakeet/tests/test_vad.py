"""Server-side VAD: sensitivity mapping, endpointer transitions, handler flow."""

from __future__ import annotations

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet.handler import ParakeetAsrHandler, build_info
from wyoming_parakeet.vad import Endpointer, VadPool, silence_for


class ScriptedDetector:
    """Says "speech" for chunks whose first sample is non-zero."""

    def __init__(self) -> None:
        self.speaking = False

    def reset(self) -> None:
        self.speaking = False

    def accept_waveform(self, samples: np.ndarray) -> None:
        self.speaking = bool(samples[0] != 0)

    def is_speech_detected(self) -> bool:
        return self.speaking

    def empty(self) -> bool:
        return True


class FakePool(VadPool):
    def __init__(self, silence_seconds: float = 0.7) -> None:
        super().__init__(model="unused", silence_seconds=silence_seconds)
        self.requested: list[float | None] = []
        self.released = 0

    def _build(self, silence_seconds: float) -> Endpointer:
        return Endpointer(ScriptedDetector(), silence_seconds)

    def acquire(self, silence_seconds: float | None = None) -> Endpointer:
        self.requested.append(silence_seconds)
        return super().acquire(silence_seconds)

    def release(self, endpointer: Endpointer) -> None:
        self.released += 1
        super().release(endpointer)


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, int]] = []

    def transcribe(self, samples, rate, language=None) -> str:
        self.calls.append((samples, rate))
        return "licht an"


class Recorder(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


CHUNK = 1024  # samples per chunk, like Home Assistant (64 ms at 16 kHz)


def _pcm(speech: bool, chunks: int = 1, rate: int = 16000) -> bytes:
    samples = int(CHUNK * chunks * rate / 16000)
    return np.full(samples, 1000 if speech else 0, dtype=np.int16).tobytes()


def _chunk(speech: bool, chunks: int = 1, timestamp: int | None = None) -> Event:
    return AudioChunk(
        audio=_pcm(speech, chunks), rate=16000, width=2, channels=1, timestamp=timestamp
    ).event()


async def _start(handler: ParakeetAsrHandler, data: dict | None = None) -> None:
    await handler.handle_event(Event("transcribe", data or {"language": "de"}))
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())


def _handler(fake=None, **kwargs) -> Recorder:
    kwargs.setdefault("vad_pool", FakePool())
    return Recorder(object(), object(), fake or FakeTranscriber(), **kwargs)


def test_silence_for_maps_home_assistant_levels() -> None:
    assert silence_for(None, 0.9) == 0.9
    assert silence_for("default", 0.9) == 0.9
    assert silence_for("relaxed", 0.9) == 1.25
    assert silence_for("aggressive", 0.9) == 0.25
    # Never inverted against a user's own setting.
    assert silence_for("relaxed", 2.0) == 2.0
    assert silence_for("aggressive", 0.1) == 0.1


async def test_reused_connection_releases_detector_and_resets_sensitivity() -> None:
    pool = FakePool(silence_seconds=0.9)
    handler = _handler(vad_pool=pool)
    await _start(handler, {"language": "de", "vad_sensitivity": "relaxed"})
    # Abandoned stream: a new transcribe arrives without audio-stop.
    await handler.handle_event(Event("transcribe", {}))
    assert pool.released == 1
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    for _ in range(20):
        await handler.handle_event(_chunk(True))
    await handler.handle_event(_chunk(False))
    # Bare audio-start after the answer: default silence, not the old "relaxed".
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    assert pool.requested == [1.25, 0.9, None]


async def test_unreadable_width_still_ends_at_max_seconds() -> None:
    handler = _handler(max_seconds=0.2)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=16000, width=1, channels=1).event())
    for _ in range(8):
        await handler.handle_event(
            AudioChunk(audio=b"\x80" * 1024, rate=16000, width=1, channels=1).event()
        )
    assert [e.type for e in handler.sent] == ["transcript"]


async def test_audio_start_timestamp_is_the_fallback_clock() -> None:
    handler = _handler()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1, timestamp=5_000).event()
    )
    await handler.handle_event(_chunk(True))
    assert handler.sent[0].data["timestamp"] == 5_032


def test_info_advertises_vad_only_when_enabled() -> None:
    off = build_info("x", "tdt-int8").event().data["asr"][0]
    on = build_info("x", "tdt-int8", vad=True).event().data["asr"][0]
    assert off["requires_external_vad"] is True
    assert on["requires_external_vad"] is False


async def test_describe_reports_vad_from_handler() -> None:
    handler = _handler()
    await handler.handle_event(Event("describe", {}))
    assert handler.sent[0].data["asr"][0]["requires_external_vad"] is False


async def test_vad_sends_events_and_early_transcript() -> None:
    pool, fake = FakePool(), FakeTranscriber()
    handler = _handler(fake, vad_pool=pool, variant="canary-int8")
    await _start(handler)

    await handler.handle_event(_chunk(False, 2))
    for _ in range(20):
        await handler.handle_event(_chunk(True))
    await handler.handle_event(_chunk(False))

    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert handler.sent[0].data["timestamp"] == 160  # first speech window ends
    assert handler.sent[1].data["timestamp"] == 1440  # first silent window ends
    assert handler.sent[2].data == {"text": "licht an", "language": "de"}

    # Late audio and the client's audio-stop must not produce a second reply.
    await handler.handle_event(_chunk(True))
    await handler.handle_event(Event("audio-stop", {}))
    assert len(handler.sent) == 3
    assert len(fake.calls) == 1
    assert pool.released == 1


async def test_pause_inside_minimum_command_does_not_end_it() -> None:
    handler = _handler()
    await _start(handler)
    for _ in range(4):  # 0.26 s of speech
        await handler.handle_event(_chunk(True))
    for _ in range(3):  # short pause, still inside the 1 s minimum
        await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent] == ["voice-started"]

    for _ in range(4):  # speech resumes: same command, no second voice-started
        await handler.handle_event(_chunk(True))
    for _ in range(8):
        await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]


async def test_one_large_chunk_is_split_and_decoded_up_to_the_end() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)
    await _start(handler)
    # 1.5 s speech, 1 s silence, then more "speech" that must not be decoded.
    audio = _pcm(True, 24) + _pcm(False, 16) + _pcm(True, 16)
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    stopped_ms = handler.sent[1].data["timestamp"]
    (samples, rate) = fake.calls[0]
    assert rate == 16000
    assert samples.size == stopped_ms * 16


async def test_partial_frames_carry_over_between_chunks() -> None:
    handler = _handler()
    await _start(handler)
    audio = _pcm(True, 20) + _pcm(False, 2)
    pieces = [audio[i : i + 1001] for i in range(0, len(audio), 1001)]  # odd sizes
    for piece in pieces:
        await handler.handle_event(
            AudioChunk(audio=piece, rate=16000, width=2, channels=1).event()
        )
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert handler.sent[0].data["timestamp"] == 32  # first window, not misaligned


async def test_timestamps_follow_the_client_audio_clock() -> None:
    handler = _handler()
    await _start(handler)
    await handler.handle_event(_chunk(True, timestamp=10_000))
    assert handler.sent[0].type == "voice-started"
    assert handler.sent[0].data["timestamp"] == 10_032


async def test_non_16k_audio_is_resampled_for_vad() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=8000, width=2, channels=1).event())
    for speech, chunks in ((True, 20), (False, 2)):
        await handler.handle_event(
            AudioChunk(
                audio=_pcm(speech, chunks, rate=8000), rate=8000, width=2, channels=1
            ).event()
        )
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert fake.calls[0][1] == 8000


async def test_no_speech_times_out_at_exactly_the_limit() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, no_speech_seconds=0.256)
    await _start(handler)
    for _ in range(3):
        await handler.handle_event(_chunk(False))
    assert handler.sent == []
    await handler.handle_event(_chunk(False))  # reaches exactly 0.256 s
    assert [e.type for e in handler.sent] == ["transcript"]
    assert handler.sent[0].data["text"] == ""
    assert fake.calls == []


async def test_max_seconds_answers_and_closes_voice() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, max_seconds=0.5)
    await _start(handler)
    for _ in range(10):
        await handler.handle_event(_chunk(True))
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert handler.sent[2].data["text"] == ""


async def test_vad_sensitivity_picks_silence_duration() -> None:
    pool = FakePool(silence_seconds=0.9)
    handler = _handler(vad_pool=pool)
    await _start(handler, {"language": "de", "vad_sensitivity": "relaxed"})
    await _start(handler, {"language": "de"})
    assert pool.requested == [1.25, 0.9]


def test_pool_keeps_at_most_two_idle_detectors() -> None:
    pool = FakePool()
    held = [pool.acquire() for _ in range(4)]
    for endpointer in held:
        pool.release(endpointer)
    assert len(pool._idle[0.7]) == VadPool.MAX_IDLE


def _fake_sherpa(monkeypatch) -> dict:
    """Stand-in for sherpa_onnx that records the config VadPool builds."""
    import sys
    import types
    from pathlib import Path

    captured: dict = {}

    class Config:
        def __init__(self) -> None:
            self.silero_vad = types.SimpleNamespace()
            self.sample_rate = 0
            self.num_threads = 0

    class Detector:
        def __init__(self, config, buffer_size_in_seconds: float) -> None:
            captured["config"] = config

        def reset(self) -> None:
            pass

    module = types.ModuleType("sherpa_onnx")
    setattr(module, "VadModelConfig", Config)
    setattr(module, "VoiceActivityDetector", Detector)
    monkeypatch.setitem(sys.modules, "sherpa_onnx", module)
    captured["model"] = Path("unused")
    return captured


def test_pool_passes_the_threshold_to_silero(monkeypatch) -> None:
    from wyoming_parakeet.vad import SPEECH_THRESHOLD

    captured = _fake_sherpa(monkeypatch)
    model = captured["model"]

    VadPool(model=model, silence_seconds=0.7).acquire()
    assert captured["config"].silero_vad.threshold == SPEECH_THRESHOLD

    VadPool(model=model, silence_seconds=0.7, threshold=0.7).acquire()
    assert captured["config"].silero_vad.threshold == 0.7


def test_parser_reads_the_vad_threshold() -> None:
    from wyoming_parakeet.__main__ import build_parser

    args = build_parser().parse_args(
        ["--model-dir", "/tmp/m", "--vad", "--vad-threshold", "0.65"]
    )
    assert args.vad_threshold == 0.65


async def test_without_vad_nothing_changes() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, vad_pool=None)
    await _start(handler)
    await handler.handle_event(_chunk(True, 20))
    await handler.handle_event(_chunk(False, 20))
    assert handler.sent == []
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent] == ["transcript"]


@pytest.mark.parametrize("flag", [["--vad"], ["--no-vad"]])
def test_parser_vad_flags(flag: list[str]) -> None:
    from wyoming_parakeet.__main__ import build_parser

    args = build_parser().parse_args(
        ["--model-dir", "/tmp/m", *flag, "--vad-silence-seconds", "1.5"]
    )
    assert args.vad is (flag == ["--vad"])
    assert args.vad_silence_seconds == 1.5
