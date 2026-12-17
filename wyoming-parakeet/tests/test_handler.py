"""Handler units: info shape, buffering, limits, error paths, reuse of a connection."""

from __future__ import annotations

import asyncio
import logging

import numpy as np
import pytest
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet.__main__ import build_parser
from wyoming_parakeet.handler import ParakeetAsrHandler, build_info


class FakeTranscriber:
    """Records calls and returns canned text (or raises)."""

    def __init__(
        self, text: str = "hello world", error: Exception | None = None
    ) -> None:
        self.text = text
        self.error = error
        self.calls: list[tuple[np.ndarray, int]] = []
        self.languages: list[str | None] = []

    def transcribe(
        self, samples: np.ndarray, rate: int, language: str | None = None
    ) -> str:
        self.calls.append((samples, rate))
        self.languages.append(language)
        if self.error is not None:
            raise self.error
        return self.text


class Recorder(ParakeetAsrHandler):
    """Handler that captures written events instead of a socket."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


def _handler(transcriber: FakeTranscriber | None = None, **kwargs) -> Recorder:
    return Recorder(object(), object(), transcriber or FakeTranscriber(), **kwargs)


def _pcm(seconds: float, rate: int = 16000, width: int = 2, channels: int = 1) -> bytes:
    frames = int(seconds * rate) * channels
    return np.zeros(frames, dtype=np.int16).tobytes() * (width // 2)


def _start(rate: int = 16000, width: int = 2, channels: int = 1) -> Event:
    return AudioStart(rate=rate, width=width, channels=channels).event()


def _chunk(payload: bytes) -> Event:
    return AudioChunk(audio=payload, rate=16000, width=2, channels=1).event()


async def _utterance(handler: ParakeetAsrHandler, seconds: float = 0.5) -> None:
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(seconds)))
    await handler.handle_event(Event("audio-stop", {}))


# --------------------------------------------------------------------- info


def test_build_info_shape() -> None:
    info = build_info("0.1.0", "tdt-int8").event()
    assert info.type == "info"
    program = info.data["asr"][0]
    assert program["name"] == "parakeet-onnx"
    assert program["description"].startswith("Parakeet")
    assert program["installed"] is True
    assert program["version"] == "0.1.0"
    assert program["supports_transcript_streaming"] is False
    assert program["attribution"]["url"] == "https://github.com/k2-fsa/sherpa-onnx"

    model = program["models"][0]
    assert model["name"] == "parakeet-tdt_ctc-110m-tdt-int8"
    assert model["languages"] == ["en"]
    assert model["version"] == "36000"
    assert model["installed"] is True


async def test_describe_writes_info() -> None:
    handler = _handler(variant="ctc-int8")
    assert await handler.handle_event(Event("describe", {})) is True
    assert len(handler.sent) == 1
    assert handler.sent[0].type == "info"
    assert handler.sent[0].data["asr"][0]["models"][0]["name"].endswith("ctc-int8")


# ------------------------------------------------------------- transcribe flow


async def test_full_flow_transcribes_one_utterance() -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake)

    await _utterance(handler, seconds=1.0)

    assert len(handler.sent) == 1
    transcript = handler.sent[0]
    assert transcript.type == "transcript"
    assert transcript.data["text"] == "hello world"
    assert transcript.data["language"] == "en"

    assert len(fake.calls) == 1
    samples, rate = fake.calls[0]
    assert rate == 16000
    assert samples.dtype == np.float32
    assert samples.shape == (16000,)


def test_build_info_lists_multilingual_languages() -> None:
    v3 = build_info("0.2.0", "parakeet-v3-int8").event().data["asr"][0]["models"][0]
    assert v3["name"] == "parakeet-tdt-0.6b-v3-int8"
    assert len(v3["languages"]) == 25
    assert {"en", "de", "fr", "es", "pl", "uk"} <= set(v3["languages"])

    canary = build_info("0.2.0", "canary-int8").event().data["asr"][0]["models"][0]
    assert canary["name"] == "canary-180m-flash-int8"
    assert canary["languages"] == ["en", "de", "es", "fr"]

    cohere = build_info("0.2.0", "cohere-nano-int8").event().data["asr"][0]["models"][0]
    assert cohere["name"] == "cohere-transcribe-2.0-nano-int8"
    assert cohere["attribution"]["name"] == "Cohere Labs"
    assert len(cohere["languages"]) == 14


@pytest.mark.parametrize(
    ("variant", "requested", "expected"),
    [
        ("canary-int8", "de", "de"),
        ("canary-int8", "de-DE", "de"),
        ("canary-int8", "nl", "en"),
        ("parakeet-v3-int8", "pl", "pl"),
        ("tdt-int8", "de", "en"),
        ("cohere-nano-int8", "ja", "ja"),
        ("cohere-nano-int8", "ru", "en"),
    ],
)
async def test_requested_language_reaches_transcriber_and_transcript(
    variant: str, requested: str, expected: str
) -> None:
    fake = FakeTranscriber("ok")
    handler = _handler(fake, variant=variant)

    await handler.handle_event(Event("transcribe", {"language": requested}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.25)))
    await handler.handle_event(Event("audio-stop", {}))

    assert fake.languages == [expected]
    assert handler.sent[-1].data["language"] == expected


async def test_english_model_reports_en_for_other_languages() -> None:
    fake = FakeTranscriber("ok")
    handler = _handler(fake)

    await handler.handle_event(
        Event("transcribe", {"name": "something-else", "language": "de"})
    )
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.25)))
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == "ok"
    assert handler.sent[-1].data["language"] == "en"


async def test_empty_audio_yields_empty_transcript() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)

    await handler.handle_event(_start())
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []


async def test_too_long_audio_transcribes_what_arrived() -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, max_seconds=0.5)

    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.4)))
    await handler.handle_event(_chunk(_pcm(0.4)))  # now 0.8 s > 0.5 s
    assert handler._too_long is True

    # The cap is enforced by truncation: neither the buffer nor the decode may
    # grow past max_seconds, even when a chunk would overshoot it.
    assert len(handler._pcm) == 16000  # 0.5 s of 16 kHz 16-bit mono
    buffered = len(handler._pcm)
    await handler.handle_event(_chunk(_pcm(0.4)))  # ignored once flagged
    assert len(handler._pcm) == buffered

    await handler.handle_event(Event("audio-stop", {}))
    assert handler.sent[-1].data["text"] == "hello world"
    assert len(fake.calls) == 1
    assert fake.calls[0][0].shape == (8000,)  # exactly max_seconds, not 0.8 s


async def test_chunk_before_start_is_ignored() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)

    assert await handler.handle_event(_chunk(_pcm(0.5))) is True
    await handler.handle_event(_start())
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []


async def test_second_utterance_on_same_connection() -> None:
    fake = FakeTranscriber("again")
    handler = _handler(fake)

    await _utterance(handler, seconds=0.5)
    await _utterance(handler, seconds=0.25)

    assert len(handler.sent) == 2
    assert all(ev.data["text"] == "again" for ev in handler.sent)
    assert len(fake.calls) == 2
    assert fake.calls[0][0].shape == (8000,)
    assert fake.calls[1][0].shape == (4000,)


async def test_unsupported_width_yields_empty_transcript(caplog) -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)

    with caplog.at_level(logging.ERROR):
        await handler.handle_event(_start(width=1))
        await handler.handle_event(_chunk(b"\x00" * 512))
        await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []
    assert any("cannot convert PCM" in record.message for record in caplog.records)


async def test_transcriber_failure_does_not_kill_connection() -> None:
    fake = FakeTranscriber(error=RuntimeError("boom"))
    handler = _handler(fake)

    await _utterance(handler, seconds=0.25)

    assert handler.sent[-1].data["text"] == ""
    # The connection survives: a second request still gets a reply.
    fake.error = None
    await _utterance(handler, seconds=0.25)
    assert handler.sent[-1].data["text"] == "hello world"


async def test_unknown_event_type_is_ignored() -> None:
    handler = _handler()
    assert await handler.handle_event(Event("ping", {})) is True
    assert handler.sent == []


# ------------------------------------------------------------------- recorder


def _sidecar(path) -> dict:
    import json

    return json.loads(path.with_suffix(".json").read_text())


async def test_recorder_saves_one_wav_with_the_outcome(tmp_path) -> None:
    from wyoming_parakeet.recordings import Recorder

    recorder = Recorder(tmp_path / "rec", keep=5)
    handler = _handler(FakeTranscriber("hello world"), recorder=recorder)

    await _utterance(handler, seconds=1.0)

    files = recorder.files()
    assert len(files) == 1
    meta = _sidecar(files[0])
    assert meta["outcome"] == "ok"
    assert meta["text"] == "hello world"
    assert meta["seconds"] == 1.0
    assert meta["stream"].startswith("stream:")
    assert meta["level"].startswith("level:")


async def test_recorder_marks_a_voice_lock_rejection(tmp_path) -> None:
    from wyoming_parakeet.recordings import Recorder
    from wyoming_parakeet.voicelock import VoiceLock

    # The "audio" is the embedding itself, so every command is a stranger here.
    lock = VoiceLock(
        tmp_path / "profile.json",
        samples=1,
        threshold=0.5,
        embed=lambda audio, rate: np.array([0.0, 1.0], dtype=np.float32),
    )
    assert lock.enrol(np.array([1.0, 0.0], dtype=np.float32), seconds=2.0)

    recorder = Recorder(tmp_path / "rec", keep=5)
    fake = FakeTranscriber("must not be reached")
    handler = _handler(fake, voice_lock=lock, recorder=recorder)

    await _utterance(handler, seconds=1.5)

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []
    files = recorder.files()
    assert len(files) == 1
    assert _sidecar(files[0])["outcome"] == "rejected"


async def test_lock_serialises_decodes() -> None:
    class Slow(FakeTranscriber):
        concurrent = 0
        peak = 0

        def transcribe(self, samples, rate, language=None):
            Slow.concurrent += 1
            Slow.peak = max(Slow.peak, Slow.concurrent)
            try:
                import time

                time.sleep(0.05)
                return super().transcribe(samples, rate)
            finally:
                Slow.concurrent -= 1

    fake = Slow("serialised")
    lock = asyncio.Lock()
    first = _handler(fake, lock=lock)
    second = _handler(fake, lock=lock)

    await asyncio.gather(_utterance(first, 0.25), _utterance(second, 0.25))

    assert Slow.peak == 1
    assert first.sent[-1].data["text"] == "serialised"
    assert second.sent[-1].data["text"] == "serialised"


# ------------------------------------------------------------------------ CLI


def test_parser_defaults() -> None:
    args = build_parser().parse_args(["--model-dir", "/tmp/models"])
    assert args.uri == "tcp://0.0.0.0:10300"
    assert args.variant == "tdt-int8"
    assert args.num_threads == 4
    assert args.max_seconds == 30.0
    assert args.download is True


def test_parser_disable_download_and_variant() -> None:
    args = build_parser().parse_args(
        [
            "--model-dir",
            "/data/models",
            "--variant",
            "ctc-fp32",
            "--no-download",
            "--max-seconds",
            "12",
        ]
    )
    assert args.variant == "ctc-fp32"
    assert args.download is False
    assert args.max_seconds == 12.0


def test_split_uri() -> None:
    from wyoming_parakeet.__main__ import _split_uri

    assert _split_uri("tcp://0.0.0.0:10300") == ("0.0.0.0", 10300)
    with pytest.raises(ValueError, match="tcp://"):
        _split_uri("udp://example:1")


def test_transcript_event_type_is_wyoming_transcript() -> None:
    assert Transcript(text="x", language="en").event().type == "transcript"


async def test_voice_lock_enrols_then_blocks_other_voices(tmp_path) -> None:
    from wyoming_parakeet.voicelock import VoiceLock

    voices = iter([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [0.95, 0.05]])
    lock = VoiceLock(
        tmp_path / "profile.json",
        samples=2,
        threshold=0.5,
        embed=lambda audio, rate: np.array(next(voices)),
    )
    fake = FakeTranscriber("turn on the light")
    handler = _handler(fake, voice_lock=lock)

    texts = []
    for _ in range(4):
        await _utterance(handler, seconds=1.5)
        texts.append(handler.sent[-1].data["text"])

    # Two enrolment commands, a stranger (blocked before decoding), then me.
    assert texts == ["turn on the light", "turn on the light", "", "turn on the light"]
    assert len(fake.calls) == 3
    assert lock.enrolled


class FakeStreaming(FakeTranscriber):
    """Streaming transcriber: records what was fed before the end of speech."""

    def __init__(self) -> None:
        super().__init__("streamed text")
        self.fed: list[int] = []
        self.finished = 0

    def start_stream(self):
        outer = self

        class Session:
            def accept(self, samples: np.ndarray, rate: int) -> None:
                outer.fed.append(len(samples))

            def finish(self) -> str:
                outer.finished += 1
                return outer.text

        return Session()


async def test_cap_crossing_chunk_reaches_the_streaming_recognizer() -> None:
    # The chunk that crosses max_seconds is part of what arrived, so it has to
    # be decoded while speaking as well; otherwise the streaming transcript
    # silently loses its tail.  Only the part inside the cap is fed, and it is
    # fed frame-aligned.
    fake = FakeStreaming()
    handler = _handler(fake, max_seconds=0.1)  # 1600 samples; 64 ms chunks
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.064)))
    assert handler._too_long is False
    await handler.handle_event(_chunk(_pcm(0.064)))  # crosses the cap
    assert handler._too_long is True
    await handler.handle_event(_chunk(_pcm(0.064)))  # ignored
    await handler.handle_event(Event("audio-stop", {}))

    assert fake.fed == [1024, 576]  # 1024 + the 576 samples inside the cap
    assert handler.sent[-1].data["text"] == "streamed text"
    assert fake.calls == []  # no batch decode


async def test_streaming_model_is_fed_per_chunk_and_finished_once() -> None:
    fake = FakeStreaming()
    handler = _handler(fake)

    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    for _ in range(3):
        await handler.handle_event(_chunk(_pcm(0.064)))
    await handler.handle_event(_chunk(b"\x00"))  # half a frame is carried over
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == "streamed text"
    assert fake.fed == [1024, 1024, 1024]
    assert fake.finished == 1
    assert fake.calls == []  # no batch decode
