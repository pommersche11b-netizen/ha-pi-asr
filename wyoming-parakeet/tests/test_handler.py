"""Handler units: info shape, buffering, limits, error paths, reuse of a connection."""

from __future__ import annotations

import asyncio
import logging
import threading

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


def _pcm(
    seconds: float,
    rate: int = 16000,
    width: int = 2,
    channels: int = 1,
    amplitude: int = 1000,
) -> bytes:
    frames = int(seconds * rate) * channels
    return np.full(frames, amplitude, dtype=np.int16).tobytes() * (width // 2)


def _start(rate: int = 16000, width: int = 2, channels: int = 1) -> Event:
    return AudioStart(rate=rate, width=width, channels=channels).event()


def _chunk(payload: bytes) -> Event:
    return AudioChunk(audio=payload, rate=16000, width=2, channels=1).event()


async def _utterance(
    handler: ParakeetAsrHandler,
    seconds: float = 0.5,
    amplitude: int = 1000,
) -> None:
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(seconds, amplitude=amplitude)))
    await handler.handle_event(Event("audio-stop", {}))


async def _wait_for_saves(handler: ParakeetAsrHandler) -> None:
    while handler._saves:
        await asyncio.gather(*list(handler._saves))


async def _wait_for_transcript(handler: ParakeetAsrHandler, timeout: float = 1.0):
    async with asyncio.timeout(timeout):
        while not any(event.type == "transcript" for event in handler.sent):
            await asyncio.sleep(0.005)
    return [event for event in handler.sent if event.type == "transcript"]


class CaptureRecorder:
    """Records saves in memory instead of writing WAV files."""

    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def save(self, samples, rate, diagnosis, text, outcome) -> None:
        self.saved.append((samples, rate, diagnosis, text, outcome))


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

    with caplog.at_level(logging.WARNING):
        await handler.handle_event(_start(width=1))
        # Invalid format answers at once: chunks and audio-stop are ignored.
        await handler.handle_event(_chunk(_pcm(0.25)))
        await handler.handle_event(Event("audio-stop", {}))

    events = [event for event in handler.sent if event.type == "transcript"]
    assert len(events) == 1
    assert events[0].data["text"] == ""
    assert fake.calls == []
    assert any("width=1" in record.message for record in caplog.records)

    # The connection survives and the next command works.
    await _utterance(handler, seconds=0.25)
    assert handler.sent[-1].data["text"] == "hello world"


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
    await _wait_for_saves(handler)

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
    await _wait_for_saves(handler)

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

    assert fake.fed == [1600]  # batched until audio-stop flushes the leftover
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
    assert fake.fed == [3072]
    assert fake.finished == 1
    assert fake.calls == []  # no batch decode


# --------------------------------------------------------------- audio path A1


async def test_idle_guard_ends_a_stream_with_no_audio(caplog) -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, vad_pool=None, idle_seconds=0.03)

    with caplog.at_level(logging.INFO):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(_start())
        transcripts = await _wait_for_transcript(handler)

    assert len(transcripts) == 1
    assert transcripts[0].data["text"] == ""
    assert fake.calls == []
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "sent no audio" in record.message
    ]
    assert len(warnings) == 1
    assert "the speech model was not used" in warnings[0].message
    assert "ending the stream with what arrived" not in caplog.text
    assert "from a slow client" not in caplog.text
    assert handler._delivery is None


async def test_idle_guard_decodes_the_audio_that_arrived() -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, vad_pool=None, idle_seconds=0.03)

    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.064)))
    transcripts = await _wait_for_transcript(handler)

    assert transcripts[0].data["text"] == "hello world"
    assert len(fake.calls) == 1
    assert handler._delivery is None


async def test_zero_byte_chunk_is_not_a_sign_of_life() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, vad_pool=None, idle_seconds=0.5)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.064)))

    seq_before = handler._guard_seq
    timer_before = handler._delivery
    assert timer_before is not None
    await handler.handle_event(_chunk(b""))
    assert handler._guard_seq == seq_before
    assert handler._delivery is timer_before
    await handler.disconnect()


async def test_capped_stream_without_vad_waits_for_audio_stop_or_idle_guard() -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, vad_pool=None, max_seconds=0.064, idle_seconds=0.03)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.064)))  # fills the cap exactly
    await handler.handle_event(_chunk(_pcm(0.064)))  # no room: capped
    assert handler._too_long is True
    assert handler.sent == []  # no VAD means it waits for audio-stop...

    transcripts = await _wait_for_transcript(handler)  # ...but not forever
    assert transcripts[0].data["text"] == "hello world"


# ------------------------------------------------------------------ skip/trim


async def test_silence_below_threshold_skips_the_decode(caplog) -> None:
    fake = FakeTranscriber("must not be reached")
    recorder = CaptureRecorder()
    handler = _handler(fake, vad_pool=None, recorder=recorder)

    with caplog.at_level(logging.INFO):
        await _utterance(handler, seconds=0.25, amplitude=0)
        await _wait_for_saves(handler)

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []
    assert recorder.saved[0][4] == "silence"
    assert "skipping decode" in caplog.text


def _near_silence(seconds: float = 0.11, amplitude: int = 13) -> bytes:
    """One 20 ms frame around -68 dBFS, the rest digital zeros (Pi log case)."""
    samples = np.zeros(int(seconds * 16000), dtype=np.int16)
    samples[: int(0.02 * 16000)] = amplitude
    return samples.tobytes()


async def test_near_silence_with_one_quiet_frame_skips_the_decode(caplog) -> None:
    fake = FakeTranscriber("MM")
    recorder = CaptureRecorder()
    handler = _handler(fake, vad_pool=None, recorder=recorder)

    with caplog.at_level(logging.INFO):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(_start())
        await handler.handle_event(_chunk(_near_silence()))
        await handler.handle_event(Event("audio-stop", {}))
        await _wait_for_saves(handler)

    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []
    assert recorder.saved[0][4] == "silence"
    assert "no audible speech" in caplog.text
    assert "skipping decode" in caplog.text


async def test_quiet_but_audible_audio_is_still_decoded() -> None:
    fake = FakeTranscriber("quiet words")
    handler = _handler(fake, vad_pool=None)
    samples = np.full(int(0.25 * 16000), 104, dtype=np.int16).tobytes()  # -50 dBFS

    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(samples))
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == "quiet words"
    assert len(fake.calls) == 1


async def test_zero_audio_audio_stop_warns_once_and_returns_empty(caplog) -> None:
    fake = FakeTranscriber("must not be reached")
    handler = _handler(fake, vad_pool=None)

    with caplog.at_level(logging.INFO):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(_start())
        await handler.handle_event(Event("audio-stop", {}))

    transcripts = [event for event in handler.sent if event.type == "transcript"]
    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and "sent no audio" in record.message
    ]
    assert len(transcripts) == 1
    assert transcripts[0].data["text"] == ""
    assert fake.calls == []
    assert len(warnings) == 1
    assert "waited 0." in warnings[0].message  # the real wait, not the timeout
    assert "the speech model was not used" in warnings[0].message
    assert "ending the stream with what arrived" not in caplog.text


async def test_normal_stream_does_not_warn_about_missing_audio(caplog) -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, vad_pool=None)

    with caplog.at_level(logging.WARNING):
        await _utterance(handler, seconds=0.25)

    assert handler.sent[-1].data["text"] == "hello world"
    assert "sent no audio" not in caplog.text


async def test_stray_audio_stop_does_not_warn_about_missing_audio(caplog) -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, vad_pool=None)

    with caplog.at_level(logging.WARNING):
        await handler.handle_event(Event("audio-stop", {}))

    assert "sent no audio" not in caplog.text
    assert fake.calls == []


async def test_timeout_racing_a_chunk_does_not_warn(caplog) -> None:
    fake = FakeTranscriber("arrived in time")
    handler = _handler(fake, vad_pool=None, idle_seconds=10.0)

    with caplog.at_level(logging.WARNING):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(_start())
        # The timer fires while the buffer is still empty, then a chunk wins
        # the race before the answer task acquires the connection lock.
        handler._delivery_fired(handler._stream_id, handler._guard_seq)
        await handler.handle_event(_chunk(_pcm(0.25)))
        await asyncio.sleep(0)
        await handler.handle_event(Event("audio-stop", {}))

    assert "sent no audio" not in caplog.text
    assert handler.sent[-1].data["text"] == "arrived in time"


async def test_streaming_sessions_skip_the_silence_check() -> None:
    fake = FakeStreaming()
    handler = _handler(fake, vad_pool=None)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    for _ in range(3):
        await handler.handle_event(_chunk(_pcm(0.064, amplitude=0)))
    await handler.handle_event(Event("audio-stop", {}))

    assert handler.sent[-1].data["text"] == "streamed text"
    assert fake.fed == [3072]


# ------------------------------------------------------------------- saving A9


class BlockingRecorder:
    def __init__(self) -> None:
        import threading

        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls: list[tuple] = []
        self.first = True

    def save(self, samples, rate, diagnosis, text, outcome) -> None:
        block = self.first
        self.first = False
        if block:
            self.entered.set()
            self.release.wait(timeout=5)
        self.calls.append((len(samples), text, outcome))


async def test_recording_is_saved_after_transcript_and_next_command_runs() -> None:
    recorder = BlockingRecorder()
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, vad_pool=None, recorder=recorder)

    await _utterance(handler, seconds=0.25)
    assert handler.sent[-1].type == "transcript"
    assert await asyncio.to_thread(recorder.entered.wait, 2)
    assert recorder.calls == []

    # The connection can start the next command while the first save blocks.
    await _utterance(handler, seconds=0.25)
    assert [e.type for e in handler.sent].count("transcript") == 2

    recorder.release.set()
    await _wait_for_saves(handler)
    assert len(recorder.calls) == 2


async def test_disconnect_does_not_cancel_a_recording_save() -> None:
    recorder = BlockingRecorder()
    handler = _handler(FakeTranscriber("hello world"), vad_pool=None, recorder=recorder)

    await _utterance(handler, seconds=0.25)
    assert await asyncio.to_thread(recorder.entered.wait, 2)
    await handler.disconnect()
    recorder.release.set()
    await _wait_for_saves(handler)

    assert len(recorder.calls) == 1


async def test_recording_is_still_saved_when_the_write_failed() -> None:
    class FailingWrite(Recorder):
        async def write_event(self, event: Event) -> None:
            if event.type == "transcript":
                raise ConnectionError("client went away")
            await super().write_event(event)

    recorder = CaptureRecorder()
    handler = FailingWrite(
        object(), object(), FakeTranscriber("hello world"), recorder=recorder
    )
    with pytest.raises(ConnectionError):
        await _utterance(handler, seconds=0.25)
    await _wait_for_saves(handler)

    assert len(recorder.saved) == 1
    assert recorder.saved[0][3] == "hello world"
    assert recorder.saved[0][4] == "ok"


async def test_recording_save_exception_is_logged(caplog) -> None:
    class BrokenRecorder(CaptureRecorder):
        def save(self, samples, rate, diagnosis, text, outcome) -> None:
            raise RuntimeError("disk gone")

    handler = _handler(
        FakeTranscriber("hello world"), vad_pool=None, recorder=BrokenRecorder()
    )
    with caplog.at_level(logging.ERROR):
        await _utterance(handler, seconds=0.25)
        await _wait_for_saves(handler)

    assert handler.sent[-1].data["text"] == "hello world"
    assert "could not save recording" in caplog.text


# --------------------------------------------------------------- voice lock A12


async def test_voice_lock_treats_a_missing_voiceprint_as_unverifiable(
    tmp_path,
) -> None:
    from wyoming_parakeet.voicelock import VoiceLock

    embedding = {"value": np.array([1.0, 0.0], dtype=np.float32)}
    lock = VoiceLock(
        tmp_path / "profile.json",
        samples=1,
        threshold=0.5,
        embed=lambda audio, rate: embedding["value"],
    )
    assert lock.enrol(np.array([1.0, 0.0], dtype=np.float32), seconds=2.0)

    # Enrolled, but too little audio for a voiceprint: reject, do not decode.
    embedding["value"] = []
    fake = FakeTranscriber("must not be reached")
    handler = _handler(fake, vad_pool=None, voice_lock=lock)
    await _utterance(handler, seconds=1.5)
    assert handler.sent[-1].data["text"] == ""
    assert fake.calls == []

    # Enrolling, but unverifiable: transcribe, do not enrol.
    empty_embedding = {"value": []}
    lock2 = VoiceLock(
        tmp_path / "profile2.json",
        samples=1,
        threshold=0.5,
        embed=lambda audio, rate: empty_embedding["value"],
    )
    fake2 = FakeTranscriber("hello world")
    handler2 = _handler(fake2, vad_pool=None, voice_lock=lock2)
    await _utterance(handler2, seconds=1.5)
    assert handler2.sent[-1].data["text"] == "hello world"
    assert not lock2.enrolled


async def test_voice_lock_save_error_keeps_the_transcript(
    tmp_path, monkeypatch, caplog
) -> None:
    from wyoming_parakeet.voicelock import VoiceLock

    lock = VoiceLock(
        tmp_path / "profile.json",
        samples=1,
        threshold=0.5,
        embed=lambda audio, rate: np.array([1.0, 0.0], dtype=np.float32),
    )

    def fail() -> None:
        raise OSError("read-only filesystem")

    monkeypatch.setattr(lock, "_save", fail)
    handler = _handler(FakeTranscriber("hello world"), vad_pool=None, voice_lock=lock)
    with caplog.at_level(logging.ERROR):
        await _utterance(handler, seconds=1.5)

    assert handler.sent[-1].data["text"] == "hello world"
    assert lock.enrolled
    assert "could not save voice profile" in caplog.text


# ----------------------------------------------------------- streaming batch A13


async def test_streaming_leftover_is_flushed_before_finish() -> None:
    fake = FakeStreaming()
    handler = _handler(fake, vad_pool=None)

    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.064)))
    await handler.handle_event(_chunk(_pcm(0.064)))
    assert fake.fed == []  # 128 ms is still below the 160 ms batch
    await handler.handle_event(Event("audio-stop", {}))

    assert fake.fed == [2048]
    assert fake.finished == 1
    assert handler.sent[-1].data["text"] == "streamed text"


async def test_streaming_waiting_for_the_lock_is_not_decode_time() -> None:
    fake = FakeStreaming()
    lock = asyncio.Lock()
    handler = _handler(fake, vad_pool=None, lock=lock)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(_start())

    async with lock:
        feeding = asyncio.ensure_future(
            handler.handle_event(_chunk(_pcm(0.064 * 3)))  # one 192 ms batch
        )
        async with asyncio.timeout(2):
            while not (handler._workers and lock._waiters):
                await asyncio.sleep(0)
        await asyncio.sleep(0.12)  # the worker waits for the lock this whole time
    await feeding

    assert fake.fed == [3072]
    assert handler._stream_seconds < 0.05
    await handler.handle_event(Event("audio-stop", {}))


# --------------------------------------------------------- timestamp/lang A14


async def test_requested_language_does_not_leak_into_the_next_audio_start() -> None:
    fake = FakeTranscriber("hello world")
    handler = _handler(fake, vad_pool=None, variant="canary-int8")

    await handler.handle_event(Event("transcribe", {"language": "de"}))
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.25)))
    await handler.handle_event(Event("audio-stop", {}))
    assert handler.sent[-1].data["language"] == "de"

    # Bare audio-start (no transcribe event) uses the variant default.
    await handler.handle_event(_start())
    await handler.handle_event(_chunk(_pcm(0.25)))
    await handler.handle_event(Event("audio-stop", {}))
    assert handler.sent[-1].data["language"] == "en"
    assert fake.languages == ["de", "en"]


async def test_timer_decode_keeps_its_recording_when_the_client_leaves() -> None:
    entered, release = threading.Event(), threading.Event()

    class Blocking(FakeTranscriber):
        def transcribe(self, samples, rate, language=None) -> str:
            entered.set()
            release.wait(5)
            return "late"

    recorder = CaptureRecorder()
    handler = _handler(Blocking(), vad_pool=None, recorder=recorder, idle_seconds=0.02)
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=b"\x10\x20" * 3200, rate=16000, width=2, channels=1).event()
    )
    assert await asyncio.to_thread(entered.wait, 2)
    await handler.disconnect()
    release.set()
    await asyncio.gather(*handler._workers, return_exceptions=True)
    await asyncio.sleep(0)
    await _wait_for_saves(handler)
    assert [saved[3] for saved in recorder.saved] == ["late"]
    assert "transcript" not in [e.type for e in handler.sent]
