"""Server-side VAD: sensitivity mapping, endpointer transitions, handler flow."""

from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event, async_read_event, async_write_event

from wyoming_parakeet import handler as handler_module
from wyoming_parakeet.diag import ArrivalStats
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
        self.queue: asyncio.Queue[Event] = asyncio.Queue()

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)
        self.queue.put_nowait(event)


class SlowWriter(Recorder):
    """A writer that yields on every event and can hold one event open.

    A real ``StreamWriter.drain()`` suspends, and that suspension is where the
    timer races live.  ``gate`` blocks the next write until the test releases it,
    so the race is deterministic instead of a sleep.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def write_event(self, event: Event) -> None:
        await asyncio.sleep(0)  # a genuine suspension point, like drain()
        if self.gate is not None:
            gate, self.gate = self.gate, None
            self.entered.set()
            await gate.wait()
        await super().write_event(event)


class BlockingTranscriber(FakeTranscriber):
    """A decode that suspends until the test releases it (it runs in a thread)."""

    def __init__(self) -> None:
        super().__init__()
        import threading

        self.entered = threading.Event()
        self.release = threading.Event()

    def transcribe(self, samples, rate, language=None) -> str:
        self.entered.set()
        self.release.wait(timeout=10)
        return super().transcribe(samples, rate)


async def _wait_in_thread(event) -> None:
    """Wait for a ``threading.Event`` without blocking the event loop."""
    task = asyncio.ensure_future(asyncio.to_thread(event.wait, 10))
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5)
    finally:
        task.cancel()


async def _wait_until_unlocked(lock: asyncio.Lock, timeout: float = 2.0) -> None:
    """Wait for a lock to be released, without a wall-clock sleep."""
    async with asyncio.timeout(timeout):
        while lock.locked():
            await asyncio.sleep(0)


CHUNK = 1024  # samples per chunk, like Home Assistant (64 ms at 16 kHz)


def _drain(handler: ParakeetAsrHandler) -> list[str]:
    """Pop the events written so far, so a later wait only sees new ones."""
    types = []
    while not handler.queue.empty():
        types.append(handler.queue.get_nowait().type)
    return types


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


async def test_unreadable_width_is_rejected_at_audio_start() -> None:
    # Invalid formats answer at once with an empty transcript; chunks are ignored.
    handler = _handler(max_seconds=0.2)
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=16000, width=1, channels=1).event())
    assert [e.type for e in handler.sent] == ["transcript"]
    assert handler.sent[0].data["text"] == ""
    for _ in range(8):
        await handler.handle_event(
            AudioChunk(audio=b"\x80" * 1024, rate=16000, width=1, channels=1).event()
        )
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent] == ["transcript"]


async def test_audio_start_timestamp_is_the_fallback_clock() -> None:
    handler = _handler()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1, timestamp=5_000).event()
    )
    await handler.handle_event(_chunk(True))
    assert handler.sent[0].data["timestamp"] == 5_032


async def test_chunk_timestamp_zero_is_a_real_timestamp() -> None:
    handler = _handler()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(
        AudioStart(rate=16000, width=2, channels=1, timestamp=5_000).event()
    )
    await handler.handle_event(_chunk(True, timestamp=0))
    assert handler.sent[0].type == "voice-started"
    assert handler.sent[0].data["timestamp"] == 32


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
    # Trimmed after the VAD stop: speech_end = stop - 0.7 s silence = 0.868 s,
    # plus the 0.3 s tail pad -> 1.168 s decoded.
    assert samples.size == int(0.868 * 16000) + int(0.3 * 16000)
    assert samples.size < stopped_ms * 16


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
    # The cap transcribes what arrived instead of sending nothing back.
    assert handler.sent[2].data["text"] == "licht an"
    assert len(fake.calls) == 1
    assert [e.type for e in handler.sent if e.type == "transcript"] == ["transcript"]


async def test_cap_with_vad_answers_once_and_closes_voice() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake, max_seconds=0.5)
    await _start(handler)

    await handler.handle_event(_chunk(True, 5))  # 0.32 s: voice-started
    assert [e.type for e in handler.sent] == ["voice-started"]
    await handler.handle_event(_chunk(True, 5))  # 0.64 s > 0.5 s cap
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert handler.sent[2].data["text"] == "licht an"
    # The capped audio is still audio the detector has to score: its position is
    # what voice-stopped reports.  Leaving it out would end the event at 320 ms
    # while 500 ms were transcribed.  480 ms is the last complete 512-sample
    # window of the kept audio.
    assert handler.sent[1].data["timestamp"] == 480

    # Further audio and the client's own audio-stop must not add a reply.
    await handler.handle_event(_chunk(True))
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 1
    assert len(fake.calls) == 1


async def test_cap_keeps_whole_frames_when_chunks_are_odd_sized() -> None:
    # 0.1 s at 16 kHz / 16-bit mono is 1600 samples = 3200 bytes.  A 1001-byte
    # chunk does not divide a frame, so a naive "frames left" computation keeps
    # one byte too few and leaves the buffer ending mid-sample.
    fake = FakeTranscriber()
    handler = _handler(fake, max_seconds=0.1, vad_pool=None)
    await _start(handler)
    for _ in range(3):
        await handler.handle_event(
            AudioChunk(audio=b"\x08" * 1001, rate=16000, width=2, channels=1).event()
        )
    assert handler._too_long is False
    await handler.handle_event(
        AudioChunk(audio=b"\x08" * 1001, rate=16000, width=2, channels=1).event()
    )

    assert handler._too_long is True
    assert len(handler._pcm) == 3200  # exactly the cap, not 3199
    assert len(handler._pcm) % 2 == 0  # a whole number of samples

    await handler.handle_event(Event("audio-stop", {}))
    samples, _rate = fake.calls[0]
    assert samples.size == 1600


async def test_cap_without_vad_freezes_arrival_and_ignores_later_chunks(
    monkeypatch,
) -> None:
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, max_seconds=0.064, vad_pool=None)  # one 64 ms chunk
    await _start(handler)
    clock.now += 0.1
    await handler.handle_event(_chunk(True))  # fills the cap exactly: not capped yet
    assert handler._too_long is False

    clock.now += 0.5
    await handler.handle_event(_chunk(True))  # no room: the cap is reached
    assert handler._too_long is True

    arrival = handler._arrival
    frozen = arrival.wall_seconds()
    assert arrival.frozen_wall is not None

    # Chunks past the cap are discarded: they must not stretch the wall time or
    # count as further arrival for this command.
    clock.now += 5.0
    await handler.handle_event(_chunk(True))
    assert arrival.wall_seconds() == frozen
    assert arrival.chunks == 1
    assert arrival.received_seconds == 0.064

    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 1


async def test_discarded_full_chunk_is_not_counted_as_arrival(monkeypatch) -> None:
    # A chunk that arrives when the buffer is already full keeps zero bytes; it
    # must not be counted as a chunk of this command (that would inflate the
    # chunk count and the reported gap).
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, max_seconds=0.064, vad_pool=None)  # 1024 samples
    await _start(handler)
    clock.now += 0.1
    await handler.handle_event(_chunk(True))
    assert handler._too_long is False
    assert handler._arrival.chunks == 1

    clock.now += 0.1
    await handler.handle_event(_chunk(True))  # no room left: nothing is kept
    assert handler._too_long is True
    assert handler._arrival.chunks == 1  # not 2
    assert handler._arrival.received_seconds == 0.064


class FakeClock:
    """A hand-advanced monotonic clock for arrival-rate tests."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _gap(monkeypatch, seconds: float) -> None:
    """Shorten only the wall-clock gap so a timer fires in milliseconds."""
    monkeypatch.setattr(ParakeetAsrHandler, "_gap_seconds", lambda self: seconds)


def _slow_clock(monkeypatch) -> FakeClock:
    """Give the handler's ArrivalStats a clock the test controls."""
    clock = FakeClock()
    monkeypatch.setattr(
        handler_module, "ArrivalStats", lambda: ArrivalStats(clock=clock)
    )
    return clock


async def _feed_slow(
    handler: ParakeetAsrHandler, clock: FakeClock, chunks: int = 8
) -> None:
    """64 ms of audio every 0.4 s of wall time: about 0.16x real time."""
    for _ in range(chunks):
        clock.now += 0.4
        await handler.handle_event(_chunk(True))


def test_slow_delivery_constants() -> None:
    # Tests elsewhere patch the window down; keep the shipped values covered.
    assert handler_module.SLOW_CLIENT_SECONDS == 3.0
    assert handler_module.SLOW_FACTOR == 0.5
    assert handler_module.SLOW_DETECT_SECONDS == 1.5


async def test_slow_delivery_is_detected_from_the_arrival_rate(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    assert handler._slow is True
    assert handler._delivery is not None


async def test_slow_audio_limit_transcribes_received_audio(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True, slow_client_seconds=1.0)
    await _start(handler)
    await _feed_slow(handler, clock, chunks=16)
    assert "transcript" in _drain(handler)
    assert fake.calls


async def test_slow_limit_truncates_oversized_chunk(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True, slow_client_seconds=1.0)
    await _start(handler)
    await _feed_slow(handler, clock, chunks=8)
    assert handler._slow
    for _ in range(20):
        clock.now += 0.4
        await handler.handle_event(_chunk(True))
        if fake.calls:
            break
    assert len(fake.calls) == 1
    assert len(fake.calls[0][0]) == 16000
    await handler.handle_event(_chunk(True))
    await handler.handle_event(Event("audio-stop", {}))
    assert len(fake.calls) == 1


async def test_disabled_slow_client_ignores_limit(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=False, slow_client_seconds=1.0)
    await _start(handler)
    await _feed_slow(handler, clock, chunks=20)
    assert not handler._slow
    assert "transcript" not in _drain(handler)


async def test_slow_audio_limit_does_not_apply_to_realtime(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True, slow_client_seconds=1.0)
    await _start(handler)
    for _ in range(20):
        clock.now += 0.064
        await handler.handle_event(_chunk(True))
    assert handler._slow is False
    assert "transcript" not in _drain(handler)


async def test_realtime_delivery_is_not_slow(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True)
    await _start(handler)
    for _ in range(30):
        clock.now += 0.064  # one chunk of audio per chunk of wall time
        await handler.handle_event(_chunk(True))
    assert handler._slow is False
    # Not marked slow: the armed timer uses the idle limit, not the slow one.
    assert handler._gap_seconds() == handler_module.IDLE_SECONDS


async def test_detection_waits_for_enough_wall_time(monkeypatch) -> None:
    # Two throttled chunks are not enough: Home Assistant's pre-roll burst
    # must not switch the stream into slow mode.
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock, chunks=2)
    assert handler._arrival.wall_seconds() < handler_module.SLOW_DETECT_SECONDS
    assert handler._slow is False
    assert handler._gap_seconds() == handler_module.IDLE_SECONDS


async def test_slow_stream_that_stops_sending_is_ended(monkeypatch) -> None:
    # Test-only override so the guard fires in ~50 ms instead of 3 s.
    _gap(monkeypatch, 0.05)
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    assert _drain(handler) == ["voice-started"]

    first = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    second = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    assert [first.type, second.type] == ["voice-stopped", "transcript"]
    assert second.data["text"] == "licht an"
    # No audio-stop was needed, and voice-stopped sits at the audio position.
    assert first.data["timestamp"] == 8 * CHUNK * 1000 // 16000
    assert [e.type for e in handler.sent].count("transcript") == 1
    assert handler._delivery is None


async def test_delayed_chunk_during_speech_does_not_end_the_stream(monkeypatch) -> None:
    # A slow chunk is a sign of life: one late chunk, inside the gap bound,
    # must not be mistaken for silence and cut the utterance.
    _gap(monkeypatch, 1.0)
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)

    # Real wait, but far below the 1 s bound, so a firing guard is a bug.
    await asyncio.sleep(0.2)
    clock.now += 0.4
    await handler.handle_event(_chunk(True))
    await asyncio.sleep(0.2)
    assert [e.type for e in handler.sent].count("transcript") == 0
    assert [e.type for e in handler.sent].count("voice-stopped") == 0

    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 1


async def test_silent_start_keeps_the_idle_guard_armed_but_not_in_a_slow_mark() -> None:
    # The idle guard is armed for every stream, so a silent stream now has a
    # finite (10 s default) wall bound, not a slow-client bound.
    fake = FakeTranscriber()
    handler = _handler(fake, no_speech_seconds=0.2, slow_client=True)
    await _start(handler)  # audio-start only; the client sends nothing yet

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(handler.queue.get(), timeout=0.3)
    assert handler._delivery is not None
    assert handler._slow is False
    assert handler._gap_seconds() == handler_module.IDLE_SECONDS

    # The words arrive late, which is the whole point: they must still be heard.
    await handler.handle_event(_chunk(True))
    assert [e.type for e in handler.sent] == ["voice-started"]
    assert fake.calls == []


async def test_stale_guard_from_a_previous_stream_cannot_answer_the_next(
    monkeypatch,
) -> None:
    # A callback that was already scheduled when the connection reuses the
    # handler must not answer the stream that replaced it.
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    stale = handler._stream_id  # the stream the guard belonged to

    await _start(handler)  # a new command on the same connection
    sent_before = len(handler.sent)
    _drain(handler)
    handler._delivery_fired(stale, handler._guard_seq)
    await asyncio.sleep(0)

    assert len(handler.sent) == sent_before  # no transcript for the new stream
    assert fake.calls == []


async def test_guard_callback_that_lost_its_arm_cannot_answer(monkeypatch) -> None:
    # The gap timer is re-armed on every chunk. A callback that was already
    # queued when the next chunk arrived must see its own generation, not the
    # fresh one, and stay silent even though the stream is still current.
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    stale_stream, stale_seq = handler._stream_id, handler._guard_seq

    clock.now += 0.4
    await handler.handle_event(_chunk(True))  # re-arms the guard
    assert handler._guard_seq != stale_seq  # the re-arm invalidated the old seq
    sent_before = len(handler.sent)
    _drain(handler)

    handler._delivery_fired(stale_stream, stale_seq)
    await asyncio.sleep(0)

    assert len(handler.sent) == sent_before  # nothing answered
    assert fake.calls == []
    # The fresh guard is still armed for the live stream.
    assert handler._delivery is not None


async def test_no_speech_still_times_out_in_audio_time(monkeypatch) -> None:
    # The audio-time bound is the safe one: it only counts audio that arrived.
    fake = FakeTranscriber()
    handler = _handler(fake, no_speech_seconds=0.256)
    await _start(handler)
    for _ in range(4):
        await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent] == ["transcript"]
    assert handler.sent[0].data["text"] == ""
    assert fake.calls == []


async def test_finished_stream_leaves_no_timer_behind(monkeypatch) -> None:
    _gap(monkeypatch, 0.05)
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 1

    # The guard window is 0.05 s; 0.2 s is well past it, so a leaked timer would
    # produce a second transcript here.  This wait has to be real wall time.
    _drain(handler)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(handler.queue.get(), timeout=0.2)
    assert [e.type for e in handler.sent].count("transcript") == 1


async def test_disconnect_cancels_the_guard(monkeypatch) -> None:
    _gap(monkeypatch, 0.05)
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    assert handler._delivery is not None
    await handler.disconnect()

    assert handler._delivery is None
    _drain(handler)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(handler.queue.get(), timeout=0.15)


async def test_connection_reuse_after_a_timed_out_answer(monkeypatch) -> None:
    # After the guard answers, the same connection must serve the next command:
    # no leftover answered flag, timer, PCM or endpointer may survive.
    _gap(monkeypatch, 0.02)
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    pool = FakePool()
    handler = _handler(fake, vad_pool=pool, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    _drain(handler)  # voice-started, written while the chunks were fed

    first = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    second = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    assert [first.type, second.type] == ["voice-stopped", "transcript"]

    _drain(handler)
    await _start(handler)
    for _ in range(4):
        clock.now += 0.064
        await handler.handle_event(_chunk(True))
    for _ in range(16):
        clock.now += 0.064
        await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent][-1] == "transcript"
    assert [e.type for e in handler.sent].count("transcript") == 2
    assert handler._delivery is None
    assert handler._answered is True


# ------------------------------------------------------------------- races


class BlockingStreaming(FakeTranscriber):
    """A streaming model whose per-chunk decode suspends in a worker thread."""

    def __init__(self) -> None:
        super().__init__()
        import threading

        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.fed: list[int] = []

    def start_stream(self):
        outer = self

        class Session:
            def accept(self, samples, rate) -> None:
                if outer.block:
                    outer.entered.set()
                    outer.release.wait(timeout=10)
                outer.fed.append(len(samples))

            def finish(self) -> str:
                return "streamed text"

        return Session()


async def test_chunk_cancels_the_gap_timer_before_any_await(monkeypatch) -> None:
    # The guard must be dead the moment a chunk is accepted: the streaming decode
    # below suspends for as long as the test likes, and the timer must not fire
    # into that window and answer audio that has already arrived.
    _gap(monkeypatch, 0.02)
    clock = _slow_clock(monkeypatch)
    fake = BlockingStreaming()
    handler = _handler(fake, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    assert handler._slow is True

    stale_seq = handler._guard_seq
    fake.block = True
    feeding = asyncio.ensure_future(handler.handle_event(_chunk(True)))
    await _wait_in_thread(fake.entered)
    assert handler._delivery is None  # cancelled before the decode suspended
    assert handler._guard_seq != stale_seq

    # A callback that was already queued for the old arm must stay silent, and
    # must not clobber the handle the next chunk will arm.
    handler._delivery_fired(handler._stream_id, stale_seq)
    await asyncio.sleep(0.05)  # well past the 0.02 s window
    assert [e.type for e in handler.sent].count("transcript") == 0

    fake.block = False
    fake.release.set()
    await feeding
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 1


async def test_new_command_waits_for_an_in_flight_decode(monkeypatch) -> None:
    # The decode of stream 1 is suspended when stream 2's `transcribe` arrives.
    # Stream 2 must not be reset and answered underneath it: its events queue
    # behind the lock, and stream 1's transcript goes out first.
    fake = BlockingTranscriber()
    handler = _handler(fake, vad_pool=None)
    await _start(handler)
    await handler.handle_event(_chunk(True, 4))

    first = asyncio.ensure_future(handler.handle_event(Event("audio-stop", {})))
    await _wait_in_thread(fake.entered)

    second = asyncio.ensure_future(_start(handler))
    for _ in range(10):
        await asyncio.sleep(0)
    assert not second.done()  # serialised behind stream 1's decode
    assert not first.done()

    fake.release.set()
    await asyncio.gather(first, second)
    # Stream 1's reply is complete before stream 2 exists.
    assert [e.type for e in handler.sent] == ["transcript"]
    assert handler.sent[0].data["text"] == "licht an"
    assert handler._answered is False  # the fresh stream is not marked answered

    await handler.handle_event(_chunk(True, 2))
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 2


async def test_old_decode_result_cannot_reach_the_next_stream(caplog) -> None:
    # A decode that finishes after the client sent a new audio-start must not
    # answer that new stream, and must not raise inside a background task.
    fake = BlockingTranscriber()
    handler = _handler(fake, vad_pool=None)
    await _start(handler)
    await handler.handle_event(_chunk(True, 4))

    answering = asyncio.ensure_future(handler.handle_event(Event("audio-stop", {})))
    await _wait_in_thread(fake.entered)
    # Both queue behind the lock the in-flight answer holds.
    queued = asyncio.ensure_future(_start(handler))
    for _ in range(10):
        await asyncio.sleep(0)
    assert not queued.done()

    fake.release.set()
    await asyncio.gather(answering, queued)
    stream_two = handler._stream_id

    # One transcript, for stream 1; stream 2 starts clean.
    assert [e.type for e in handler.sent] == ["transcript"]
    assert handler._answered is False
    assert handler._pcm == bytearray()
    _drain(handler)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(handler.queue.get(), timeout=0.1)
    assert not any(record.levelname == "ERROR" for record in caplog.records)

    await handler.handle_event(_chunk(True, 2))
    await handler.handle_event(Event("audio-stop", {}))
    assert [e.type for e in handler.sent].count("transcript") == 2
    assert stream_two == handler._stream_id - 1  # stream 2 was answered as itself


async def test_disconnect_during_a_decode_writes_nothing_and_leaves_no_task(
    caplog,
) -> None:
    fake = BlockingTranscriber()
    handler = _handler(fake, vad_pool=None)
    await _start(handler)
    await handler.handle_event(_chunk(True, 4))

    answering = asyncio.ensure_future(handler.handle_event(Event("audio-stop", {})))
    await _wait_in_thread(fake.entered)
    await handler.disconnect()
    # disconnect must not wait for the worker thread: the answer is still parked
    # inside the decoder here, so reaching this line is the proof.
    assert handler._workers, "the decode must still be in flight"
    assert handler._lock.locked()
    fake.release.set()

    await asyncio.gather(answering, return_exceptions=True)
    await _wait_until_unlocked(handler._lock)
    assert handler._tasks == set()
    assert handler._workers == set()
    assert [e.type for e in handler.sent] == []
    assert not any(record.levelname == "ERROR" for record in caplog.records)


async def test_disconnect_during_a_timer_decode_keeps_the_shared_lock(
    monkeypatch,
) -> None:
    # The guard fires by itself (a real call_later, not a hand-called callback),
    # starts the decode in a worker thread, and the connection dies there.  The
    # shared decode lock must stay held until that thread returns: releasing it
    # at the cancellation would let the next connection decode concurrently on
    # the same recognizer.
    _gap(monkeypatch, 0.02)
    clock = _slow_clock(monkeypatch)
    fake = BlockingTranscriber()
    lock = asyncio.Lock()
    handler = _handler(fake, lock=lock, slow_client=True)
    await _start(handler)
    await _feed_slow(handler, clock)
    _drain(handler)

    await _wait_in_thread(fake.entered)  # the timer fired and is decoding
    assert handler._workers

    await handler.disconnect()
    assert lock.locked(), "the lock must survive the cancelled awaiter"

    # Another command on another connection queues behind it.
    other = _handler(FakeTranscriber(), lock=lock, vad_pool=None)
    await _start(other)
    await other.handle_event(_chunk(True, 4))
    queued = asyncio.ensure_future(other.handle_event(Event("audio-stop", {})))
    for _ in range(20):
        await asyncio.sleep(0)
    assert not queued.done()

    fake.release.set()
    await asyncio.wait_for(queued, timeout=2.0)
    await _wait_until_unlocked(lock)
    assert [e.type for e in other.sent] == ["transcript"]
    assert other.sent[0].data["text"] == "licht an"
    # The dead connection got no transcript at all, before or after release.
    assert [e.type for e in handler.sent].count("transcript") == 0


async def test_decode_waits_for_the_worker_thread_before_the_next_one_starts(
    caplog,
) -> None:
    # Serialisation regression: one decode must never overlap another, even when
    # the first one's awaiter is cancelled.  The lock is what the recognizer
    # relies on (sherpa-onnx is not reentrant).
    fake = BlockingTranscriber()
    lock = asyncio.Lock()
    first = _handler(fake, lock=lock, vad_pool=None)
    second = _handler(fake, lock=lock, vad_pool=None)
    for handler in (first, second):
        await _start(handler)
        await handler.handle_event(_chunk(True, 4))

    answering = asyncio.ensure_future(first.handle_event(Event("audio-stop", {})))
    await _wait_in_thread(fake.entered)
    await first.disconnect()  # cancels the awaiter, not the decode

    # The second connection must not enter transcribe() while the first thread
    # is still in there; BlockingTranscriber.release is only set at the end.
    other = asyncio.ensure_future(second.handle_event(Event("audio-stop", {})))
    for _ in range(20):
        await asyncio.sleep(0)
    assert not other.done()

    fake.release.set()
    await asyncio.gather(answering, other, return_exceptions=True)
    await _wait_until_unlocked(lock)
    assert [e.type for e in second.sent] == ["transcript"]
    assert not any(record.levelname == "ERROR" for record in caplog.records)


async def test_disconnect_while_a_timer_write_is_suspended(caplog, monkeypatch) -> None:
    # The guard fires and starts writing voice-stopped; the connection then
    # closes.  The write must not complete after the socket is gone, and the
    # cancelled task must not be reported as an error.
    _gap(monkeypatch, 0.02)
    clock = _slow_clock(monkeypatch)
    handler = SlowWriter(
        object(), object(), FakeTranscriber(), vad_pool=FakePool(), slow_client=True
    )
    await _start(handler)
    await _feed_slow(handler, clock)

    gate = asyncio.Event()
    handler.gate = gate
    # Let the guard fire and reach its suspended write.
    await asyncio.wait_for(handler.entered.wait(), timeout=2.0)
    assert handler.entered.is_set()

    await handler.disconnect()
    gate.set()
    await asyncio.gather(*list(handler._tasks), return_exceptions=True)

    assert handler._tasks == set()
    # No transcript, and no unhandled-exception log from the cancelled task.
    assert [e.type for e in handler.sent].count("transcript") == 0
    assert not any(record.levelname == "ERROR" for record in caplog.records)


async def test_slow_client_off_still_uses_the_idle_guard(monkeypatch) -> None:
    # The idle guard applies to every stream; slow_client off only means the
    # stream is never marked slow and has no slow audio cap.
    _gap(monkeypatch, 0.05)
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, no_speech_seconds=10.0)  # slow_client defaults off
    await _start(handler)
    await _feed_slow(handler, clock)
    assert _drain(handler) == ["voice-started"]
    assert handler._slow is False
    assert handler._delivery is not None

    # The guard's window is 0.05 s; it answers with what arrived.
    first = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    second = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    assert [first.type, second.type] == ["voice-stopped", "transcript"]
    assert second.data["text"] == "licht an"
    assert [e.type for e in handler.sent].count("transcript") == 1

    # A silent client (audio-start, no chunks) is ended with an empty transcript.
    _drain(handler)
    await _start(handler)
    transcript = await asyncio.wait_for(handler.queue.get(), timeout=2.0)
    assert transcript.type == "transcript"
    assert transcript.data["text"] == ""


def test_parser_reads_the_slow_client_flag() -> None:
    from wyoming_parakeet.__main__ import build_parser

    assert build_parser().parse_args(["--model-dir", "/tmp/m"]).slow_client is False
    args = build_parser().parse_args(["--model-dir", "/tmp/m", "--slow-client"])
    assert args.slow_client is True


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


async def test_configured_value_drives_the_gap_timer(monkeypatch) -> None:
    # No patching: 0.6 s of configured limit is both the audio cap (0.51 s of
    # audio arrives, so it is not reached) and the real wall-clock gap.
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True, slow_client_seconds=0.6)
    await _start(handler)
    await _feed_slow(handler, clock)
    assert handler._slow is True
    assert "transcript" not in _drain(handler)
    async with asyncio.timeout(1.5):
        while not fake.calls:
            await asyncio.sleep(0.02)
    assert len(fake.calls) == 1


async def test_max_seconds_wins_below_the_slow_limit(monkeypatch) -> None:
    # 10 chunks (0.64 s) is past slow detection (4 chunks) but far below 3 s.
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(
        fake, slow_client=True, slow_client_seconds=3.0, max_seconds=0.64
    )
    await _start(handler)
    await _feed_slow(handler, clock, chunks=5)
    assert handler._slow is True
    await _feed_slow(handler, clock, chunks=7)
    assert len(fake.calls) == 1
    assert len(fake.calls[0][0]) == 10240
    assert [e.type for e in handler.sent].count("transcript") == 1


class BlockingAcquirePool(FakePool):
    def __init__(self) -> None:
        super().__init__()
        import threading

        self.entered = threading.Event()
        self.proceed = threading.Event()

    def acquire(self, silence_seconds=None):
        self.entered.set()
        self.proceed.wait(timeout=10)
        return super().acquire(silence_seconds)


async def test_cancelled_vad_acquire_returns_the_detector() -> None:
    pool = BlockingAcquirePool()
    handler = _handler(vad_pool=pool)
    await handler.handle_event(Event("transcribe", {"language": "de"}))
    start = asyncio.ensure_future(
        handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    )
    await _wait_in_thread(pool.entered)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    pool.proceed.set()
    async with asyncio.timeout(3):
        while pool.released < 1:
            await asyncio.sleep(0.01)
    assert pool.released == 1


async def test_queued_decode_is_cancelled_on_disconnect() -> None:
    lock = asyncio.Lock()
    fake = FakeTranscriber()
    handler = _handler(fake, lock=lock)
    await _start(handler)
    await handler.handle_event(_chunk(True))
    async with lock:  # another connection is decoding
        stop = asyncio.ensure_future(handler.handle_event(Event("audio-stop", {})))
        async with asyncio.timeout(2):
            while not (handler._workers and lock._waiters):
                await asyncio.sleep(0)
        assert not handler._running
        await handler.disconnect()
        await asyncio.wait({stop}, timeout=2)
    assert stop.done()
    assert fake.calls == []
    assert not handler._workers
    assert "transcript" not in [e.type for e in handler.sent]


async def test_queued_streaming_feed_releases_detector_on_disconnect() -> None:
    lock = asyncio.Lock()
    pool = FakePool()
    fake = BlockingStreaming()
    handler = _handler(fake, lock=lock, vad_pool=pool)
    await _start(handler)
    async with lock:
        # 3 batches = 192 ms, enough for the 160 ms streaming batch.
        feed = asyncio.ensure_future(handler.handle_event(_chunk(True, chunks=3)))
        async with asyncio.timeout(2):
            while not (handler._workers and lock._waiters):
                await asyncio.sleep(0)
        assert pool.released == 0
        await handler.disconnect()
        await asyncio.wait({feed}, timeout=2)
    assert pool.released == 1
    assert not handler._workers
    assert fake.fed == []


def test_slow_client_seconds_cli() -> None:
    from wyoming_parakeet.__main__ import build_parser, main

    assert build_parser().parse_args(["--model-dir", "/m"]).slow_client_seconds == 3.0
    args = build_parser().parse_args(
        ["--model-dir", "/m", "--slow-client-seconds", "5"]
    )
    assert args.slow_client_seconds == 5.0
    for bad in ("0", "121", "nan", "-1"):
        assert main(["--model-dir", "/m", "--slow-client-seconds", bad]) == 2


# --------------------------------------------------------------- A2 / A3 / A4


async def test_isolated_stall_does_not_mark_the_stream_slow(monkeypatch) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True)
    await _start(handler)
    for index in range(20):
        clock.now += 3.0 if index == 8 else 0.064
        await handler.handle_event(_chunk(True))
    assert handler._slow is False
    assert handler._gap_seconds() == handler_module.IDLE_SECONDS


async def test_slow_detection_is_reversible(monkeypatch, caplog) -> None:
    clock = _slow_clock(monkeypatch)
    handler = _handler(slow_client=True, slow_client_seconds=60.0)
    await _start(handler)
    await _feed_slow(handler, clock, chunks=8)
    assert handler._slow is True

    with caplog.at_level(logging.INFO):
        for _ in range(100):
            clock.now += 0.064
            await handler.handle_event(_chunk(True))
            if not handler._slow:
                break
    assert handler._slow is False
    assert "leaving slow mode" in caplog.text
    assert handler._gap_seconds() == handler_module.IDLE_SECONDS


async def test_slow_stream_without_detected_speech_is_transcribed(
    monkeypatch,
) -> None:
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True, slow_client_seconds=60.0)
    await _start(handler)
    # Loud audio whose first window sample is zero: the VAD script does not
    # hear speech, but it is not digital silence either, so it must be decoded.
    samples = np.full(CHUNK, 1000, dtype=np.int16)
    samples[::512] = 0
    missed = AudioChunk(
        audio=samples.tobytes(), rate=16000, width=2, channels=1
    ).event()
    for _ in range(31):
        clock.now += 0.4
        await handler.handle_event(missed)
    assert "transcript" not in [e.type for e in handler.sent]
    assert fake.calls == []

    clock.now += 0.4
    await handler.handle_event(missed)
    assert [e.type for e in handler.sent].count("transcript") == 1
    assert len(fake.calls) == 1


async def test_slow_no_speech_limit_does_not_fire_when_speech_was_heard(
    monkeypatch,
) -> None:
    clock = _slow_clock(monkeypatch)
    fake = FakeTranscriber()
    handler = _handler(fake, slow_client=True, slow_client_seconds=60.0)
    await _start(handler)
    for _ in range(40):
        clock.now += 0.4
        await handler.handle_event(_chunk(True))
    assert handler._slow is True
    assert "transcript" not in [e.type for e in handler.sent]
    assert fake.calls == []


async def test_queued_disconnected_client_never_decodes() -> None:
    fake = BlockingTranscriber()
    lock = asyncio.Lock()
    handlers: list[Recorder] = []

    async def callback(reader, writer) -> None:
        handler = ParakeetAsrHandler(
            reader,
            writer,
            fake,
            max_seconds=30.0,
            variant="tdt-int8",
            lock=lock,
        )
        handlers.append(handler)
        try:
            await handler.run()
        except asyncio.CancelledError:
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(callback, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    events = [
        Event("transcribe", {}),
        AudioStart(rate=16000, width=2, channels=1).event(),
        _chunk(True, chunks=4),
        Event("audio-stop", {}),
    ]
    try:
        first_r, first_w = await asyncio.open_connection("127.0.0.1", port)
        for event in events:
            await async_write_event(event, first_w)
        await _wait_in_thread(fake.entered)

        _, second_w = await asyncio.open_connection("127.0.0.1", port)
        for event in events:
            await async_write_event(event, second_w)
        async with asyncio.timeout(2):
            while not (len(handlers) >= 2 and handlers[1]._workers and lock._waiters):
                await asyncio.sleep(0)

        second_w.close()
        await second_w.wait_closed()
        async with asyncio.timeout(2):
            while not handlers[1].reader.at_eof():
                await asyncio.sleep(0)

        fake.release.set()
        reply = await asyncio.wait_for(async_read_event(first_r), timeout=2)
        assert reply is not None and reply.type == "transcript"
        assert reply.data["text"] == "licht an"
        async with asyncio.timeout(2):
            while handlers[1]._workers:
                await asyncio.sleep(0)
        assert len(fake.calls) == 1
        first_w.close()
        await first_w.wait_closed()
    finally:
        fake.release.set()
        server.close()
        await server.wait_closed()


# --------------------------------------------------------------- A5 validation


class StreamingSpy(FakeTranscriber):
    def __init__(self) -> None:
        super().__init__()
        self.started = 0

    def start_stream(self):
        self.started += 1

        class Session:
            def accept(self, samples, rate) -> None:
                pass

            def finish(self) -> str:
                return "streamed"

        return Session()


@pytest.mark.parametrize(
    "fmt",
    [(7999, 2, 1), (96001, 2, 1), (16000, 3, 1), (16000, 2, 9)],
)
async def test_invalid_audio_start_answers_once_without_a_detector(fmt, caplog) -> None:
    rate, width, channels = fmt
    pool, spy = FakePool(), StreamingSpy()
    handler = _handler(spy, vad_pool=pool)
    with caplog.at_level(logging.WARNING):
        await handler.handle_event(Event("transcribe", {}))
        await handler.handle_event(
            AudioStart(rate=rate, width=width, channels=channels).event()
        )
        assert [e.type for e in handler.sent] == ["transcript"]
        assert handler.sent[0].data["text"] == ""
        assert pool.requested == []
        assert spy.started == 0

        await handler.handle_event(_chunk(True))
        await handler.handle_event(Event("audio-stop", {}))
        assert [e.type for e in handler.sent] == ["transcript"]

        warning = " ".join(record.message for record in caplog.records)
        assert f"rate={rate}" in warning
        assert f"width={width}" in warning
        assert f"channels={channels}" in warning

    # The next command on the connection still works.
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    assert pool.requested == [0.7]
    assert spy.started == 1
    await handler.disconnect()


async def test_zero_format_fields_use_defaults() -> None:
    handler = _handler()
    await handler.handle_event(Event("transcribe", {}))
    await handler.handle_event(AudioStart(rate=0, width=0, channels=0).event())
    assert (handler._rate, handler._width, handler._channels) == (16000, 2, 1)
    await handler.disconnect()


# --------------------------------------------------------------- A6 / A10 paths


def test_endpointer_exposes_speech_start_and_end_seconds() -> None:
    endpointer = Endpointer(ScriptedDetector(), 0.7)
    silenced = np.zeros(CHUNK, dtype=np.float32)
    speech = np.full(CHUNK, 1000, dtype=np.float32)
    events = []
    for chunk in [silenced, silenced, *([speech] * 20), silenced]:
        events.extend(endpointer.process(chunk))
    assert [e.kind for e in events] == ["started", "stopped"]
    assert endpointer.speech_start_seconds == pytest.approx(0.0)
    assert endpointer.speech_end_seconds == pytest.approx(0.74)


async def test_min_command_counts_from_true_speech_start() -> None:
    handler = _handler()
    await _start(handler)
    await handler.handle_event(_chunk(True))
    for _ in range(14):
        await handler.handle_event(_chunk(False))
    assert "transcript" not in [e.type for e in handler.sent]
    await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent][-1] == "transcript"


class CaptureRecorder:
    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def save(self, samples, rate, diagnosis, text, outcome) -> None:
        self.saved.append((samples, rate, diagnosis, text, outcome))


async def _settle_saves(handler: ParakeetAsrHandler) -> None:
    while handler._saves:
        await asyncio.gather(*list(handler._saves))


async def test_trim_feeds_transcriber_but_recording_and_voice_lock_get_full_audio(
    tmp_path, caplog
) -> None:
    from wyoming_parakeet.voicelock import VoiceLock

    pool, fake = FakePool(), FakeTranscriber()
    recorder = CaptureRecorder()
    embedded: list[int] = []
    lock = VoiceLock(
        tmp_path / "profile.json",
        samples=1,
        threshold=0.5,
        embed=lambda audio, rate: (
            embedded.append(len(audio)) or np.array([1.0, 0.0], dtype=np.float32)
        ),
    )
    handler = _handler(fake, vad_pool=pool, voice_lock=lock, recorder=recorder)
    await _start(handler)
    with caplog.at_level(logging.INFO):
        await handler.handle_event(_chunk(False, 2))
        for _ in range(20):
            await handler.handle_event(_chunk(True))
        await handler.handle_event(_chunk(False))
    assert [e.type for e in handler.sent] == [
        "voice-started",
        "voice-stopped",
        "transcript",
    ]
    assert handler.sent[2].data["text"] == "licht an"
    await _settle_saves(handler)

    full = 23040  # 2 silent + 20 speech + the first silent window
    trimmed = 16640  # speech_end 0.74 s plus the 0.3 s tail pad
    assert fake.calls[0][0].size == trimmed
    assert fake.calls[0][0].flags["C_CONTIGUOUS"]
    assert embedded == [full]
    assert recorder.saved[0][0].size == full
    assert ", decoded 1.0s" in caplog.text


async def test_streaming_sessions_are_not_trimmed() -> None:
    fake = BlockingStreaming()
    handler = _handler(fake, vad_pool=FakePool())
    await _start(handler)
    await handler.handle_event(_chunk(False, 2))
    for _ in range(20):
        await handler.handle_event(_chunk(True))
    await handler.handle_event(_chunk(False))

    assert handler.sent[-1].data["text"] == "streamed text"
    assert fake.calls == []
    assert sum(fake.fed) == 23 * CHUNK


async def test_quiet_speech_heard_by_vad_is_still_decoded() -> None:
    fake = FakeTranscriber()
    handler = _handler(fake)
    await _start(handler)
    quiet = np.ones(CHUNK, dtype=np.int16).tobytes()  # about -90 dBFS
    await handler.handle_event(
        AudioChunk(audio=quiet, rate=16000, width=2, channels=1).event()
    )
    for _ in range(16):
        await handler.handle_event(_chunk(False))
    assert handler.sent[-1].type == "transcript"
    assert len(fake.calls) == 1


# --------------------------------------------------------------- A8 no-speech


async def test_no_speech_path_diagnoses_saves_and_does_not_wait_for_decode_lock(
    monkeypatch, caplog
) -> None:
    pool, fake = FakePool(), FakeTranscriber()
    recorder = CaptureRecorder()
    lock = asyncio.Lock()
    handler = _handler(
        fake,
        vad_pool=pool,
        recorder=recorder,
        lock=lock,
        no_speech_seconds=0.256,
    )
    on_main_thread: list[bool] = []
    original = handler_module.diagnose

    def checking(*args, **kwargs):
        on_main_thread.append(threading.current_thread() is threading.main_thread())
        return original(*args, **kwargs)

    monkeypatch.setattr(handler_module, "diagnose", checking)

    await _start(handler)
    with caplog.at_level(logging.INFO):
        async with lock:  # another connection is decoding
            for _ in range(4):
                await handler.handle_event(_chunk(False))
        assert handler.sent[-1].type == "transcript"
        assert handler.sent[-1].data["text"] == ""
    await _settle_saves(handler)

    assert fake.calls == []
    assert "no speech in" in caplog.text
    assert "stream:" in caplog.text
    assert "level:" in caplog.text
    assert "no audible speech" in caplog.text
    assert recorder.saved[0][4] == "no_speech"
    assert on_main_thread and not any(on_main_thread)


@pytest.mark.parametrize("restart", ["transcribe", "audio-start"])
async def test_a_new_command_closes_an_open_voice_started(restart) -> None:
    handler = _handler()
    await _start(handler)
    await handler.handle_event(_chunk(True, 4))
    assert [e.type for e in handler.sent] == ["voice-started"]
    event = (
        Event("transcribe", {})
        if restart == "transcribe"
        else AudioStart(rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(event)
    assert [e.type for e in handler.sent] == ["voice-started", "voice-stopped"]
    await handler.disconnect()
