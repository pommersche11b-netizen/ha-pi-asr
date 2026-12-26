"""Section decode: kept pauses, contiguous boundaries, finish and startup."""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet import __main__ as main_module
from wyoming_parakeet.early import (
    SECTION_MIN_SECONDS,
    SECTION_OVERLAP_SECONDS,
    SECTION_PAUSE_SECONDS,
    SECTION_SOFT_SECONDS,
    EarlyDecoder,
    SectionSettings,
)
from wyoming_parakeet.handler import ParakeetAsrHandler, _join_overlaps
from wyoming_parakeet.vad import (
    EARLY_SILENCE_SECONDS,
    MIN_SPEECH_SECONDS,
    WINDOW,
    Endpointer,
    PauseWatcher,
    VadPool,
)

RATE = 16000
CHUNK = 1024  # 64 ms at 16 kHz, two Silero windows
SILENCE = 0
SPEECH = 3000


class Aborted(Exception):
    pass


class HoldDetector:
    """Threshold detector that holds speech for N silent windows."""

    def __init__(self, threshold: float = 0.02, hold_windows: int = 1) -> None:
        self.threshold = threshold
        self.hold_windows = max(1, hold_windows)
        self.reset()

    def reset(self) -> None:
        self._speaking = False
        self._silence = 0

    def accept_waveform(self, samples: np.ndarray) -> None:
        speech = bool(samples.size and np.max(np.abs(samples)) > self.threshold)
        if speech:
            self._speaking = True
            self._silence = 0
        elif self._speaking:
            self._silence += 1
            if self._silence >= self.hold_windows:
                self._speaking = False
                self._silence = 0

    def is_speech_detected(self) -> bool:
        return self._speaking

    def empty(self) -> bool:
        return True


class OnsetDetector(HoldDetector):
    """Watcher detector that also holds speech onset for the minimum speech."""

    def __init__(
        self,
        threshold: float = 0.02,
        hold_seconds: float = EARLY_SILENCE_SECONDS,
    ) -> None:
        super().__init__(threshold, hold_windows=round(hold_seconds * RATE / WINDOW))
        self.speech_hold = max(1, round(MIN_SPEECH_SECONDS * RATE / WINDOW))

    def reset(self) -> None:
        super().reset()
        self._speech = 0

    def accept_waveform(self, samples: np.ndarray) -> None:
        speech = bool(samples.size and np.max(np.abs(samples)) > self.threshold)
        if speech:
            self._silence = 0
            if self._speaking:
                self._speech = 0
                return
            self._speech += 1
            if self._speech >= self.speech_hold:
                self._speaking = True
                self._speech = 0
        else:
            self._speech = 0
            if self._speaking:
                self._silence += 1
                if self._silence >= self.hold_windows:
                    self._speaking = False
                    self._silence = 0


class SectionPool(VadPool):
    def __init__(
        self,
        silence_seconds: float = 1.0,
        *,
        threshold: float = 0.02,
        early_pause_seconds: float = EARLY_SILENCE_SECONDS,
    ) -> None:
        super().__init__(
            model="unused",
            silence_seconds=silence_seconds,
            early_pause_seconds=early_pause_seconds,
        )
        self.tail_calls: list[tuple[int, int]] = []
        self.threshold = threshold

    def may_hold_speech(self, samples, rate) -> bool:
        self.tail_calls.append((int(samples.size), int(rate)))
        return False

    def _build(self, silence_seconds: float) -> Endpointer:
        hold = round(silence_seconds * RATE / WINDOW)
        return Endpointer(
            HoldDetector(threshold=self.threshold, hold_windows=hold),
            silence_seconds,
        )

    def _build_watcher(self) -> PauseWatcher:
        return PauseWatcher(
            OnsetDetector(self.threshold, hold_seconds=self.early_pause_seconds)
        )


class SectionTranscriber:
    def __init__(
        self,
        texts: list[str] | None = None,
        *,
        fail_at: int | None = None,
        block_at: int | None = None,
    ) -> None:
        self.texts = texts or ["one", "two", "three", "four", "five", "six"]
        self.fail_at = fail_at
        self.block_at = block_at
        self.calls: list[tuple[np.ndarray, int]] = []
        self.cancel_calls = 0
        self.started = threading.Event()
        self.release = threading.Event()
        self._cancel = threading.Event()
        self._wake = threading.Event()

    def cancel(self) -> None:
        self.cancel_calls += 1
        self._cancel.set()
        self._wake.set()

    def allow(self) -> None:
        self.release.set()
        self._wake.set()

    def transcribe(self, samples, rate, language=None) -> str:
        index = len(self.calls)
        self.calls.append((samples.copy(), rate))
        self._cancel.clear()
        self.started.set()
        if index == self.fail_at:
            raise RuntimeError("boom")
        if index == self.block_at:
            while not self.release.is_set():
                if self._cancel.is_set():
                    raise Aborted("aborted")
                self._wake.wait(5.0)
                self._wake.clear()
            if self._cancel.is_set():
                raise Aborted("aborted")
        return self.texts[min(index, len(self.texts) - 1)]


class Recorder(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


def _handler(
    transcriber: SectionTranscriber | None = None,
    *,
    pool: SectionPool | None = None,
    lock: asyncio.Lock | None = None,
    decoder: EarlyDecoder | None = None,
    section: bool = True,
    **kwargs,
) -> Recorder:
    transcriber = transcriber or SectionTranscriber()
    lock = lock or asyncio.Lock()
    decoder = decoder or EarlyDecoder(transcriber, lock)
    kwargs.setdefault("variant", "cohere-nano-q3km")
    return Recorder(
        object(),
        object(),
        transcriber,
        lock=lock,
        vad_pool=pool if pool is not None else SectionPool(),
        early_decoder=decoder,
        section_decode=section,
        **kwargs,
    )


def _pcm(
    amplitude: int,
    *,
    frames: int = CHUNK,
    width: int = 2,
    channels: int = 1,
    rate: int = RATE,
) -> bytes:
    if width == 4:
        values = np.full(frames * channels, amplitude, dtype=np.int32)
        return values.tobytes()
    values = np.full(frames * channels, amplitude, dtype=np.int16)
    return values.tobytes()


def _chunk(
    amplitude: int,
    *,
    frames: int = CHUNK,
    width: int = 2,
    channels: int = 1,
    rate: int = RATE,
) -> Event:
    return AudioChunk(
        audio=_pcm(
            amplitude,
            frames=frames,
            width=width,
            channels=channels,
            rate=rate,
        ),
        rate=rate,
        width=width,
        channels=channels,
    ).event()


async def _begin(
    handler: ParakeetAsrHandler,
    *,
    rate: int = RATE,
    width: int = 2,
    channels: int = 1,
) -> None:
    await handler.handle_event(Event("transcribe", {"language": "en"}))
    await handler.handle_event(
        AudioStart(rate=rate, width=width, channels=channels).event()
    )


async def _feed(
    handler: ParakeetAsrHandler,
    amplitude: int,
    chunks: int,
    **kwargs,
) -> None:
    for _ in range(chunks):
        await handler.handle_event(_chunk(amplitude, **kwargs))


async def _wait_thread(event: threading.Event, timeout: float = 5.0) -> None:
    task = asyncio.ensure_future(asyncio.to_thread(event.wait, timeout))
    try:
        await asyncio.wait_for(task, timeout=timeout + 1)
    finally:
        if not task.done():
            task.cancel()


async def _wait_until(predicate, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0)


def _transcripts(handler: Recorder) -> list[str]:
    return [event.data["text"] for event in handler.sent if event.type == "transcript"]


RAMP_SPEECH_BASE = 8_000_000
RAMP_THRESHOLD = 0.002


def _ramp_chunk(index: int, speech: bool) -> Event:
    start = index * CHUNK
    values = np.arange(start, start + CHUNK, dtype=np.int64)
    if speech:
        values = values + RAMP_SPEECH_BASE
    return AudioChunk(
        audio=values.astype(np.int32).tobytes(),
        rate=RATE,
        width=4,
        channels=1,
    ).event()


async def _feed_ramp(handler, start_chunk: int, speech: bool, chunks: int) -> None:
    for index in range(start_chunk, start_chunk + chunks):
        await handler.handle_event(_ramp_chunk(index, speech))


def _ramp_range(samples: np.ndarray) -> tuple[int, int]:
    values = np.rint(samples.astype(np.float64) * 2147483648.0).astype(np.int64)
    indices = np.where(
        values >= RAMP_SPEECH_BASE // 2, values - RAMP_SPEECH_BASE, values
    )
    assert indices.size > 0
    assert np.array_equal(indices, np.arange(indices[0], indices[0] + indices.size))
    return int(indices[0]), int(indices[-1]) + 1


async def _first_section(handler, transcriber) -> object:
    await _begin(handler, width=4)
    await _feed_ramp(handler, 0, True, 64)
    await _feed_ramp(handler, 64, False, 8)
    await _wait_until(
        lambda: (
            handler._early_attempt is not None
            and handler._early_attempt.section_end == 70_656
        )
    )
    attempt = handler._early_attempt
    await _wait_until(lambda: attempt.task is not None and attempt.task.done())
    await _feed_ramp(handler, 72, True, 64)
    assert len(handler._early_sections) == 1
    return handler._early_sections[0]


def _fake_attempt(*, speech_end: float, section_start: float, paused_ms: int):
    return SimpleNamespace(
        cancelled=threading.Event(),
        reason=None,
        task=None,
        paused_ms=paused_ms,
        speech_end_seconds=speech_end,
        section_start_seconds=section_start,
        committed=False,
        section_end=int((speech_end + 0.3) * RATE),
        result=None,
    )


# ------------------------------------------------------------- thresholds


def test_keep_section_thresholds_and_rejections() -> None:
    handler = _handler(section=True)
    handler._rate = RATE

    def attempt(length: float, **changes):
        # The watcher reports a pause 0.3 s after the speech ended.
        end = 1.0 + length
        made = _fake_attempt(
            speech_end=end, section_start=1.0, paused_ms=round(end * 1000) + 300
        )
        for name, value in changes.items():
            setattr(made, name, value)
        return made

    def keep(made, pause_ms: int) -> bool:
        # Resumed speech is reported 0.25 s after its onset.
        handler._early_attempt = made
        onset = round(made.speech_end_seconds * 1000) + pause_ms
        return handler._keep_section(made, onset + 250)

    assert keep(attempt(SECTION_MIN_SECONDS - 0.001), 700) is False
    at = attempt(SECTION_MIN_SECONDS)
    assert keep(at, 500) is True
    assert at.committed is True
    assert handler._early_sections == [at]
    assert handler._section_boundary == at.section_end
    assert handler._attempts_since_section == 0

    assert keep(attempt(5.0), 499) is False
    # A long section may also end at a shorter pause.
    assert keep(attempt(SECTION_SOFT_SECONDS - 0.001), 350) is False
    assert keep(attempt(SECTION_SOFT_SECONDS), 350) is True

    # A large chunk put resumed speech into the snapshot: never cut there.
    late = attempt(5.0)
    late.section_end = int((late.speech_end_seconds + 0.75) * RATE)
    assert keep(late, 700) is False
    assert keep(late, 750) is True

    cancelled = attempt(5.0)
    cancelled.cancelled.set()
    assert keep(cancelled, 700) is False
    assert keep(attempt(5.0, reason="early decode failed"), 700) is False
    done = SimpleNamespace(done=lambda: True)
    assert keep(attempt(5.0, task=done), 700) is False
    handler._section_decode = False
    assert keep(attempt(5.0), 700) is False


def test_section_settings_defaults_match_constants() -> None:
    settings = SectionSettings()
    assert settings.min_seconds == SECTION_MIN_SECONDS == 4.0
    assert settings.pause_seconds == SECTION_PAUSE_SECONDS == 0.5
    assert settings.soft_seconds == SECTION_SOFT_SECONDS == 8.0
    assert settings.overlap_seconds == SECTION_OVERLAP_SECONDS == 0.0
    assert settings.effective_pause_seconds(EARLY_SILENCE_SECONDS) == 0.5
    assert settings.effective_pause_seconds(0.9) == 0.9


def test_keep_section_uses_configured_thresholds_and_early_pause() -> None:
    handler = _handler(
        section=True,
        pool=SectionPool(early_pause_seconds=0.2),
        section_settings=SectionSettings(
            min_seconds=2.0, pause_seconds=0.8, soft_seconds=10.0
        ),
    )
    handler._rate = RATE

    def attempt(length: float):
        # The watcher reports a pause 0.2 s after the speech ended.
        end = 1.0 + length
        made = _fake_attempt(
            speech_end=end,
            section_start=1.0,
            paused_ms=round(end * 1000) + 200,
        )
        made.section_end = int((end + 0.2) * RATE)
        return made

    def keep(made, pause_ms: int) -> bool:
        handler._early_attempt = made
        onset = round(made.speech_end_seconds * 1000) + pause_ms
        return handler._keep_section(made, onset + 250)

    assert keep(attempt(2.0 - 0.001), 900) is False
    assert keep(attempt(2.0), 799) is False
    assert keep(attempt(2.0), 800) is True
    assert keep(attempt(10.0 - 0.001), 200) is False
    assert keep(attempt(10.0), 200) is True


def test_keep_section_soft_at_or_below_min_accepts_any_pause() -> None:
    handler = _handler(
        section=True,
        section_settings=SectionSettings(
            min_seconds=4.0, pause_seconds=2.0, soft_seconds=3.0
        ),
    )
    handler._rate = RATE

    def attempt(length: float):
        end = 1.0 + length
        return _fake_attempt(
            speech_end=end,
            section_start=1.0,
            paused_ms=round(end * 1000) + 300,
        )

    def keep(made, pause_ms: int) -> bool:
        handler._early_attempt = made
        onset = round(made.speech_end_seconds * 1000) + pause_ms
        return handler._keep_section(made, onset + 250)

    assert keep(attempt(4.0 - 0.001), 300) is False
    assert keep(attempt(4.0), 300) is True


def test_keep_section_section_pause_below_early_pause_uses_early_pause() -> None:
    handler = _handler(
        section=True,
        pool=SectionPool(early_pause_seconds=0.6),
        section_settings=SectionSettings(
            min_seconds=4.0, pause_seconds=0.3, soft_seconds=8.0
        ),
    )
    handler._rate = RATE
    end = 6.0
    made = _fake_attempt(
        speech_end=end, section_start=1.0, paused_ms=round(end * 1000) + 600
    )
    handler._early_attempt = made
    onset = round(end * 1000) + 599
    assert handler._keep_section(made, onset + 250) is False
    onset = round(end * 1000) + 600
    assert handler._keep_section(made, onset + 250) is True


async def test_pause_and_resume_in_one_chunk_starts_no_attempt() -> None:
    fake = SectionTranscriber()
    handler = _handler(fake)
    await _begin(handler)
    await _feed(handler, SPEECH, 8)
    # One audio-chunk event containing a full pause and a resume: the watcher
    # reports both at once, and the handler must not start an attempt.
    payload = b"".join(
        [
            _pcm(SILENCE, frames=5 * CHUNK),
            _pcm(SPEECH, frames=4 * CHUNK),
        ]
    )
    await handler.handle_event(
        AudioChunk(audio=payload, rate=RATE, width=2, channels=1).event()
    )
    assert handler._early_attempt is None
    assert handler._early_attempts == []
    await handler.handle_event(Event("audio-stop", {}))


# ----------------------------------------------------------- event driven


async def test_two_sections_joined_in_order(caplog) -> None:
    fake = SectionTranscriber(texts=["one", "two", "three"])
    handler = _handler(fake)
    with caplog.at_level(logging.INFO):
        await _begin(handler)
        await _feed(handler, SPEECH, 64)  # 4.096 s
        await _feed(handler, SILENCE, 8)  # pause -> section 0 attempt
        await _feed(handler, SPEECH, 64)  # resume keeps section 0
        await _feed(handler, SILENCE, 8)  # pause -> section 1 attempt
        await _feed(handler, SPEECH, 64)  # resume keeps section 1
        await _feed(handler, SPEECH, 16)
        await _feed(handler, SILENCE, 16)  # endpointer stops the command

    assert _transcripts(handler) == ["one two three"]
    assert len(fake.calls) == 3
    assert "2 sections done while you spoke" in caplog.text
    assert "early start discarded" not in caplog.text
    # Every piece was decoded on the full buffer plus sections sums.
    assert "decoded" in caplog.text
    assert "decode " in caplog.text


async def test_single_section_log_is_singular(caplog) -> None:
    fake = SectionTranscriber(texts=["one", "tail"])
    handler = _handler(fake)
    with caplog.at_level(logging.INFO):
        await _begin(handler)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 64)  # keep section 0
        await _feed(handler, SPEECH, 20)
        await handler.handle_event(Event("audio-stop", {}))

    assert _transcripts(handler) == ["one tail"]
    messages = [record.getMessage() for record in caplog.records]
    assert any("1 section done while you spoke" in m for m in messages)
    assert not any("1 sections done" in m for m in messages)


async def test_ramp_id_signal_decodes_every_speech_sample_once() -> None:
    # Width 4 samples carry their absolute sample index; 3,000,000 keeps the
    # values above the audible floor and below float32's exact-integer limit.
    base = 3_000_000

    def make_chunk(chunk_index: int, speech: bool) -> bytes:
        if speech:
            start = chunk_index * CHUNK
            values = base + np.arange(start, start + CHUNK, dtype=np.int64)
            return values.astype(np.int32).tobytes()
        return np.zeros(CHUNK, dtype=np.int32).tobytes()

    fake = SectionTranscriber(texts=["one", "two", "three"])
    handler = _handler(fake, pool=SectionPool(threshold=0.0005))
    await _begin(handler, width=4)

    chunk_speech = [False] * 180
    for chunk_index in range(180):
        if 0 <= chunk_index < 64 or 72 <= chunk_index < 136 or 144 <= chunk_index < 164:
            chunk_speech[chunk_index] = True

    for chunk_index in range(180):
        await handler.handle_event(
            AudioChunk(
                audio=make_chunk(chunk_index, chunk_speech[chunk_index]),
                rate=RATE,
                width=4,
                channels=1,
            ).event()
        )

    assert _transcripts(handler) == ["one two three"]
    decoded_ids = []
    for samples, _rate in fake.calls:
        values = np.rint(samples.astype(np.float64) * 2**31).astype(np.int64)
        nonzero = values[values > 0]
        decoded_ids.extend((nonzero - base).tolist())
    expected = []
    for chunk_index in range(180):
        if chunk_speech[chunk_index]:
            expected.extend(range(chunk_index * CHUNK, (chunk_index + 1) * CHUNK))
    assert decoded_ids == expected


async def test_queued_section_runs_after_running_section() -> None:
    fake = SectionTranscriber(texts=["one", "two", "three"], block_at=0)
    handler = _handler(fake)
    await _begin(handler)
    await _feed(handler, SPEECH, 64)
    await _feed(handler, SILENCE, 8)
    await _wait_thread(fake.started)
    await _feed(handler, SPEECH, 64)  # resume: keep section 0 (running)
    assert len(handler._early_sections) == 1
    await _feed(handler, SILENCE, 8)  # pause: section 1 queued behind it
    await _feed(handler, SPEECH, 4)  # resume keeps section 1 while queued
    assert len(handler._early_sections) == 2
    queued = handler._early_sections[1]
    assert queued.committed is True
    assert not queued.holds_lock
    fake.allow()
    await handler.handle_event(Event("audio-stop", {}))

    assert _transcripts(handler) == ["one two three"]
    assert len(fake.calls) == 3


async def test_failed_middle_section_decodes_from_its_start(caplog) -> None:
    fake = SectionTranscriber(texts=["one", "x", "rest"], fail_at=1)
    handler = _handler(fake)
    with caplog.at_level(logging.INFO):
        await _begin(handler)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 20)
        await _feed(handler, SILENCE, 16)

    assert _transcripts(handler) == ["one rest"]
    assert "early decode failed" in caplog.text
    assert "earlier section failed" in caplog.text
    assert "1 section done while you spoke" in caplog.text
    # The tail is one normal decode starting at the failed section's boundary.
    assert len(fake.calls) >= 3
    assert fake.calls[-1][0].size > 100 * CHUNK


async def test_failed_first_section_decodes_whole_audio(caplog) -> None:
    fake = SectionTranscriber(texts=["x", "whole"], fail_at=0)
    handler = _handler(fake)
    with caplog.at_level(logging.INFO):
        await _begin(handler)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SPEECH, 20)
        await handler.handle_event(Event("audio-stop", {}))

    assert _transcripts(handler) == ["whole"]
    assert "early decode failed" in caplog.text
    assert "section done while you spoke" not in caplog.text
    # The final normal decode gets almost the whole buffer.
    assert fake.calls[-1][0].size > 60 * CHUNK


async def test_last_attempt_used_vs_rest_decoded_normally(caplog) -> None:
    fake_used = SectionTranscriber(texts=["one", "two"])
    used_handler = _handler(fake_used)
    with caplog.at_level(logging.INFO):
        await _begin(used_handler)
        await _feed(used_handler, SPEECH, 64)
        await _feed(used_handler, SILENCE, 8)
        await _feed(used_handler, SPEECH, 64)  # keep section 0
        await _feed(used_handler, SILENCE, 8)  # tail attempt
        await _feed(used_handler, SILENCE, 8)  # endpointer stop
    assert _transcripts(used_handler) == ["one two"]
    assert len(fake_used.calls) == 2
    assert "started early, saved" in caplog.text
    assert "1 section done while you spoke" in caplog.text

    caplog.clear()
    fake_normal = SectionTranscriber(texts=["one", "two"])
    normal_handler = _handler(fake_normal)
    with caplog.at_level(logging.INFO):
        await _begin(normal_handler)
        await _feed(normal_handler, SPEECH, 64)
        await _feed(normal_handler, SILENCE, 8)
        await _feed(normal_handler, SPEECH, 64)  # keep section 0
        await _feed(normal_handler, SPEECH, 20)
        await normal_handler.handle_event(Event("audio-stop", {}))
    assert _transcripts(normal_handler) == ["one two"]
    assert len(fake_normal.calls) == 2
    assert "started early, saved" not in caplog.text
    assert "1 section done while you spoke" in caplog.text


async def test_max_seconds_and_audio_stop_end_commands() -> None:
    fake = SectionTranscriber(texts=["one", "rest"])
    handler = _handler(fake, max_seconds=6.0)
    await _begin(handler)
    await _feed(handler, SPEECH, 64)
    await _feed(handler, SILENCE, 8)
    for _ in range(40):
        await handler.handle_event(_chunk(SPEECH))
    assert _transcripts(handler) == ["one rest"]

    # audio-stop ends while the speaker is still talking, without a pause.
    fake2 = SectionTranscriber(texts=["one", "rest"])
    handler2 = _handler(fake2)
    await _begin(handler2)
    await _feed(handler2, SPEECH, 64)
    await _feed(handler2, SILENCE, 8)
    await _feed(handler2, SPEECH, 64)
    await handler2.handle_event(Event("audio-stop", {}))
    assert _transcripts(handler2) == ["one rest"]


async def test_disconnect_cancels_running_and_queued_sections() -> None:
    fake = SectionTranscriber(texts=["one", "two"], block_at=0)
    lock = asyncio.Lock()
    handler = _handler(fake, lock=lock)
    loop = asyncio.get_running_loop()
    errors: list[dict] = []
    old_handler = loop.get_exception_handler()

    def capture(loop, context) -> None:
        errors.append(context)

    loop.set_exception_handler(capture)
    try:
        await _begin(handler)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _wait_thread(fake.started)
        await _feed(handler, SPEECH, 64)  # keep section 0, still running
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 4)  # keep section 1 while queued
        assert len(handler._early_sections) == 2
        running, queued = handler._early_sections
        await handler.disconnect()
        assert running.cancelled.is_set()
        assert queued.cancelled.is_set()
        assert fake.cancel_calls >= 1
        fake.allow()
        await _wait_until(lambda: not lock.locked())
        await asyncio.sleep(0.05)
        assert len(fake.calls) == 1
        assert "transcript" not in [event.type for event in handler.sent]
    finally:
        loop.set_exception_handler(old_handler)
    assert not [e for e in errors if "never retrieved" in str(e)]


async def test_second_connection_waits_and_gets_its_own_text() -> None:
    fake = SectionTranscriber(texts=["one", "second", "restA"], block_at=0)
    lock = asyncio.Lock()
    first = _handler(fake, lock=lock)
    decoder = first._early_decoder
    second = _handler(
        fake,
        pool=SectionPool(),
        lock=lock,
        decoder=decoder,
        section=False,
    )
    await _begin(first)
    await _feed(first, SPEECH, 64)
    await _feed(first, SILENCE, 8)
    await _wait_thread(fake.started)
    await _feed(first, SPEECH, 64)  # keep first section 0 while running
    section = first._early_sections[0]

    await _begin(second)
    await _feed(second, SPEECH, 20)
    await _feed(second, SILENCE, 6)
    # B's speculative early start must be refused while A owns the lock with
    # a committed section.
    assert second._early_attempt is None

    answer = asyncio.ensure_future(_feed(second, SILENCE, 10))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not answer.done()
    assert fake.cancel_calls == 0
    assert not section.cancelled.is_set()
    fake.allow()
    await answer
    assert _transcripts(second) == ["second"]

    await first.handle_event(Event("audio-stop", {}))
    assert _transcripts(first) == ["one restA"]


async def test_stereo_48khz_input_sections(caplog) -> None:
    # 48 kHz stereo chunks of 64 ms: 3072 frames per channel = 6144 frames.
    rate = 48000
    frames = 3072
    fake = SectionTranscriber(texts=["one", "two"])
    handler = _handler(fake)
    await _begin(handler, rate=rate, width=2, channels=2)

    def stereo(amplitude: int) -> Event:
        values = np.full(frames * 2, amplitude, dtype=np.int16)
        return AudioChunk(
            audio=values.tobytes(), rate=rate, width=2, channels=2
        ).event()

    with caplog.at_level(logging.INFO):
        for _ in range(64):
            await handler.handle_event(stereo(SPEECH))
        for _ in range(8):
            await handler.handle_event(stereo(SILENCE))
        for _ in range(64):
            await handler.handle_event(stereo(SPEECH))
        for _ in range(20):
            await handler.handle_event(stereo(SPEECH))
        await handler.handle_event(Event("audio-stop", {}))

    assert _transcripts(handler) == ["one two"]
    assert "1 section done while you spoke" in caplog.text
    assert all(rate == 48000 for _samples, rate in fake.calls)


async def test_section_decode_off_matches_normal_logs(caplog) -> None:
    fake = SectionTranscriber(texts=["normal"])
    handler = _handler(fake, section=False)
    with caplog.at_level(logging.INFO):
        await _begin(handler)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SILENCE, 8)
        await _feed(handler, SPEECH, 64)
        await _feed(handler, SPEECH, 16)
        await handler.handle_event(Event("audio-stop", {}))

    assert _transcripts(handler) == ["normal"]
    assert "section done while you spoke" not in caplog.text
    assert "1 early start discarded (you talked on)" in caplog.text
    # No kept sections on this path; the cancelled attempt never ran.
    assert handler._early_sections == []
    assert len(fake.calls) == 1


# --------------------------------------------------------------- overlap


class FailSecondTranscriber(SectionTranscriber):
    def __init__(self) -> None:
        super().__init__(texts=["one", "two", "rest"])
        self.fail_release = threading.Event()

    def transcribe(self, samples, rate, language=None) -> str:
        if len(self.calls) == 1:
            self.calls.append((samples.copy(), rate))
            self._cancel.clear()
            self.started.set()
            self.fail_release.wait(5.0)
            raise RuntimeError("boom")
        return super().transcribe(samples, rate, language)


def _overlap_handler(transcriber, overlap: float):
    return _handler(
        transcriber,
        pool=SectionPool(threshold=RAMP_THRESHOLD),
        section_settings=SectionSettings(
            min_seconds=4.0,
            pause_seconds=0.5,
            soft_seconds=8.0,
            overlap_seconds=overlap,
        ),
    )


@pytest.mark.asyncio
async def test_overlap_early_piece_range_and_boundary_unchanged() -> None:
    fake = SectionTranscriber(texts=["one", "two", "three", "four"])
    handler = _overlap_handler(fake, 1.0)
    prev = await _first_section(handler, fake)
    assert _ramp_range(fake.calls[0][0]) == (0, 70_656)
    await _feed_ramp(handler, 136, False, 8)
    await _wait_until(
        lambda: (
            handler._early_attempt is not None
            and handler._early_attempt.section_end == 144_384
        )
    )
    attempt = handler._early_attempt
    await _wait_until(lambda: attempt.task is not None and attempt.task.done())
    assert prev.base_sample == 0
    assert prev.section_end == 70_656
    assert attempt.base_sample == prev.section_end == 70_656
    assert attempt.section_end == 144_384
    assert attempt.lead_samples == 21_312
    assert attempt.section_start_seconds == pytest.approx(70_656 / RATE)
    assert _ramp_range(fake.calls[1][0]) == (49_344, 144_384)
    await _feed_ramp(handler, 144, True, 64)
    await handler.handle_event(Event("audio-stop", {}))
    assert _transcripts(handler)


@pytest.mark.asyncio
async def test_overlap_zero_passes_exact_old_ranges() -> None:
    fake = SectionTranscriber(texts=["one", "two", "three", "four"])
    handler = _overlap_handler(fake, 0.0)
    await _first_section(handler, fake)
    assert _ramp_range(fake.calls[0][0]) == (0, 70_656)
    await _feed_ramp(handler, 136, False, 8)
    await _wait_until(
        lambda: (
            handler._early_attempt is not None
            and handler._early_attempt.section_end == 144_384
        )
    )
    attempt = handler._early_attempt
    await _wait_until(lambda: attempt.task is not None and attempt.task.done())
    assert attempt.lead_samples == 0
    assert attempt.base_sample == 70_656
    assert _ramp_range(fake.calls[1][0]) == (70_656, 144_384)
    await _feed_ramp(handler, 144, True, 64)
    await handler.handle_event(Event("audio-stop", {}))


@pytest.mark.asyncio
async def test_overlap_plain_tail_decode_range() -> None:
    fake = SectionTranscriber(texts=["one", "two"])
    handler = _overlap_handler(fake, 1.0)
    await _first_section(handler, fake)
    await _feed_ramp(handler, 136, True, 20)
    await handler.handle_event(Event("audio-stop", {}))
    assert len(fake.calls) == 2
    assert _ramp_range(fake.calls[1][0]) == (49_344, 156 * CHUNK)
    assert _transcripts(handler) == ["one two"]


@pytest.mark.asyncio
async def test_overlap_failed_section_tail_uses_last_used_section() -> None:
    fake = FailSecondTranscriber()
    handler = _overlap_handler(fake, 1.0)
    prev = await _first_section(handler, fake)
    await _feed_ramp(handler, 136, False, 8)
    await _wait_until(lambda: len(fake.calls) == 2)
    await _feed_ramp(handler, 144, True, 64)
    assert len(handler._early_sections) == 2
    failed = handler._early_sections[1]
    assert failed.base_sample == prev.section_end == 70_656
    fake.fail_release.set()
    await _wait_until(lambda: failed.task is not None and failed.task.done())
    await _feed_ramp(handler, 208, True, 20)
    await handler.handle_event(Event("audio-stop", {}))
    assert _transcripts(handler) == ["one rest"]
    assert _ramp_range(fake.calls[-1][0]) == (49_344, 228 * CHUNK)


@pytest.mark.asyncio
async def test_overlap_final_attempt_range() -> None:
    fake = SectionTranscriber(texts=["one", "two"])
    handler = _overlap_handler(fake, 1.0)
    prev = await _first_section(handler, fake)
    endpointer = SimpleNamespace(speech_start_seconds=0.0, speech_end_seconds=None)
    stop_bytes = len(handler._pcm)
    attempt = handler._start_final_attempt(endpointer, stop_bytes, 4, None, None)
    await _wait_until(lambda: attempt.task is not None and attempt.task.done())
    assert attempt.base_sample == prev.section_end == 70_656
    assert attempt.lead_samples == 21_312
    assert attempt.section_end == 136 * CHUNK
    assert _ramp_range(fake.calls[1][0]) == (49_344, 136 * CHUNK)


@pytest.mark.asyncio
async def test_overlap_final_attempt_clipped_to_stop_bytes() -> None:
    fake = SectionTranscriber(texts=["one", "two"])
    handler = _overlap_handler(fake, 1.0)
    await _first_section(handler, fake)
    endpointer = SimpleNamespace(speech_start_seconds=0.0, speech_end_seconds=None)
    stop_samples = 60_000
    attempt = handler._start_final_attempt(endpointer, stop_samples * 4, 4, None, None)
    await _wait_until(lambda: attempt.task is not None and attempt.task.done())
    assert attempt.base_sample == stop_samples
    assert attempt.lead_samples == stop_samples - 49_344
    assert _ramp_range(fake.calls[1][0]) == (49_344, stop_samples)


def test_section_lead_clamps_and_returns_zero() -> None:
    handler = _handler(section=True)
    handler._rate = RATE
    handler._sections = SectionSettings(overlap_seconds=3.0)
    prev = SimpleNamespace(
        speech_end_seconds=1.2, base_sample=5_000, section_end=20_000
    )
    assert handler._section_lead(prev) == 15_000
    assert handler._section_lead(prev, boundary=8_000) == 3_000
    assert handler._section_lead(prev, boundary=4_000) == 0
    handler._sections = SectionSettings(overlap_seconds=0.0)
    assert handler._section_lead(prev) == 0
    handler._sections = SectionSettings(overlap_seconds=1.0)
    assert handler._section_lead(None) == 0
    no_end = SimpleNamespace(speech_end_seconds=None, base_sample=0, section_end=20_000)
    assert handler._section_lead(no_end) == 0


def test_join_overlaps_appends_plainly_after_empty_piece() -> None:
    pieces = [
        ("turn on the kitchen light", 0),
        ("", 0),
        ("the kitchen light please", 16_000),
    ]
    assert (
        _join_overlaps(pieces, RATE)
        == "turn on the kitchen light the kitchen light please"
    )
    assert (
        _join_overlaps(
            [("turn on the kitchen light", 0), ("the kitchen light please", 16_000)],
            RATE,
        )
        == "turn on the kitchen light please"
    )


# --------------------------------------------------------------- startup


def test_cli_section_decode_flag_default_and_toggle() -> None:
    parser = main_module.build_parser()
    assert parser.parse_args(["--model-dir", "/m"]).section_decode is False
    assert (
        parser.parse_args(["--model-dir", "/m", "--section-decode"]).section_decode
        is True
    )
    assert (
        parser.parse_args(
            ["--model-dir", "/m", "--section-decode", "--no-section-decode"]
        ).section_decode
        is False
    )


def test_cli_pause_options_defaults_ranges_and_rejections() -> None:
    parser = main_module.build_parser()
    defaults = parser.parse_args(["--model-dir", "/m"])
    assert defaults.early_pause_seconds == EARLY_SILENCE_SECONDS == 0.3
    assert defaults.early_threshold is None
    assert defaults.section_min_seconds == SECTION_MIN_SECONDS == 4.0
    assert defaults.section_pause_seconds == SECTION_PAUSE_SECONDS == 0.5
    assert defaults.section_soft_seconds == SECTION_SOFT_SECONDS == 8.0
    assert defaults.section_overlap_seconds == SECTION_OVERLAP_SECONDS == 0.0

    low = parser.parse_args(
        [
            "--model-dir",
            "/m",
            "--early-pause-seconds",
            "0.2",
            "--early-threshold",
            "0.1",
            "--section-min-seconds",
            "1",
            "--section-pause-seconds",
            "0.2",
            "--section-soft-seconds",
            "1",
            "--section-overlap-seconds",
            "0",
        ]
    )
    assert low.section_overlap_seconds == 0.0
    assert low.early_pause_seconds == 0.2
    assert low.early_threshold == 0.1
    assert low.section_min_seconds == 1.0
    assert low.section_pause_seconds == 0.2
    assert low.section_soft_seconds == 1.0

    high = parser.parse_args(
        [
            "--model-dir",
            "/m",
            "--early-pause-seconds",
            "3",
            "--early-threshold",
            "0.95",
            "--section-min-seconds",
            "60",
            "--section-pause-seconds",
            "5",
            "--section-soft-seconds",
            "300",
            "--section-overlap-seconds",
            "3",
        ]
    )
    assert high.section_overlap_seconds == 3.0
    assert high.early_pause_seconds == 3.0
    assert high.early_threshold == 0.95
    assert high.section_min_seconds == 60.0
    assert high.section_pause_seconds == 5.0
    assert high.section_soft_seconds == 300.0

    for flag, raw in [
        ("--early-pause-seconds", "0.19"),
        ("--early-pause-seconds", "3.01"),
        ("--early-pause-seconds", "nan"),
        ("--early-pause-seconds", "inf"),
        ("--early-threshold", "0.09"),
        ("--early-threshold", "0.96"),
        ("--early-threshold", "nan"),
        ("--early-threshold", "-inf"),
        ("--section-min-seconds", "0.99"),
        ("--section-min-seconds", "60.01"),
        ("--section-min-seconds", "nan"),
        ("--section-pause-seconds", "0.19"),
        ("--section-pause-seconds", "5.01"),
        ("--section-pause-seconds", "inf"),
        ("--section-soft-seconds", "0.99"),
        ("--section-soft-seconds", "300.01"),
        ("--section-soft-seconds", "inf"),
        ("--section-overlap-seconds", "-0.01"),
        ("--section-overlap-seconds", "3.01"),
        ("--section-overlap-seconds", "nan"),
        ("--section-overlap-seconds", "inf"),
    ]:
        with pytest.raises(SystemExit) as info:
            parser.parse_args(["--model-dir", "/m", flag, raw])
        assert info.value.code == 2


def _patch_main(monkeypatch, transcriber_cls) -> None:
    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer",
        lambda *a, **k: transcriber_cls(),
    )
    monkeypatch.setattr("wyoming_parakeet.download.ensure_model", lambda *a, **k: None)
    monkeypatch.setattr(
        "wyoming_parakeet.vad.ensure_vad_model",
        lambda *a, **k: "/m/silero_vad.onnx",
    )

    class DummyPool:
        def __init__(self, *args, **kwargs) -> None:
            self.silence_seconds = 0.7
            self.threshold = 0.5

        def acquire(self, silence_seconds=None):
            return object()

        def release(self, *args) -> None:
            pass

    monkeypatch.setattr(main_module, "VadPool", DummyPool)
    monkeypatch.setattr(main_module, "warm_up", lambda trans: None)

    async def fake_serve(*args, **kwargs):
        return None

    monkeypatch.setattr(main_module, "serve", fake_serve)


def test_main_warns_and_disables_section_decode(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    cases = [
        (
            [
                "--model-dir",
                "/m",
                "--vad",
                "--early-decode",
                "--vad-silence-seconds",
                "1.0",
                "--section-decode",
            ],
            "early decode is off",
        ),
        (
            ["--model-dir", "/m", "--vad", "--section-decode"],
            "early decode is off",
        ),
        (
            [
                "--model-dir",
                "/m",
                "--vad",
                "--early-decode",
                "--vad-silence-seconds",
                "0.6",
                "--section-decode",
            ],
            "vad-silence-seconds",
        ),
    ]
    # First case has early decode effective, so use it only with vad + model.
    cases[0] = (
        [
            "--model-dir",
            "/m",
            "--vad",
            "--early-decode",
            "--variant",
            "cohere-nano-q3km",
            "--vad-silence-seconds",
            "0.5",
            "--section-decode",
        ],
        "vad-silence-seconds",
    )
    for argv, expected in cases:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert main_module.main(argv) == 0
        assert expected in caplog.text
        assert "section decode: on" not in caplog.text


def test_main_logs_active_section_decode(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--section-decode",
                    "--vad-silence-seconds",
                    "1.0",
                    "--variant",
                    "cohere-nano-q3km",
                ]
            )
            == 0
        )
    expected_info = (
        "section decode: on (keeps sections of at least 4 s at pauses "
        "of at least 0.5 s; from 8 s on at any short pause)"
    )
    assert expected_info in caplog.text
    assert "each repeats the last" not in caplog.text


def test_main_logs_section_overlap_only_when_enabled(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--section-decode",
                    "--variant",
                    "cohere-nano-q3km",
                    "--vad-silence-seconds",
                    "1.0",
                    "--section-overlap-seconds",
                    "1.5",
                ]
            )
            == 0
        )
    assert (
        "section decode: on (keeps sections of at least 4 s at pauses "
        "of at least 0.5 s; from 8 s on at any short pause, each repeats "
        "the last 1.5 s of the one before)"
    ) in caplog.text


def test_main_logs_configured_pause_values(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--section-decode",
                    "--variant",
                    "cohere-nano-q3km",
                    "--vad-silence-seconds",
                    "2.0",
                    "--early-pause-seconds",
                    "0.4",
                    "--early-threshold",
                    "0.6",
                    "--section-min-seconds",
                    "2",
                    "--section-pause-seconds",
                    "0.6",
                    "--section-soft-seconds",
                    "6",
                ]
            )
            == 0
        )
    assert (
        "early decode: on (starts after 0.4 s of silence, up to 1.6 s sooner); "
        "threshold 0.6 (early_threshold)"
    ) in caplog.text
    assert (
        "section decode: on (keeps sections of at least 2 s at pauses "
        "of at least 0.6 s; from 6 s on at any short pause)"
    ) in caplog.text


def test_main_early_threshold_unset_follows_vad_threshold(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--variant",
                    "cohere-nano-q3km",
                    "--vad-silence-seconds",
                    "1.0",
                    "--vad-threshold",
                    "0.65",
                ]
            )
            == 0
        )
    assert "threshold 0.65 (vad_threshold)" in caplog.text


def test_main_section_pause_below_early_pause_logs_info(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--section-decode",
                    "--variant",
                    "cohere-nano-q3km",
                    "--vad-silence-seconds",
                    "1.0",
                    "--early-pause-seconds",
                    "0.5",
                    "--section-pause-seconds",
                    "0.3",
                ]
            )
            == 0
        )
    assert (
        "section pause of 0.3 s is shorter than the early pause of 0.5 s; "
        "the early pause is what counts"
    ) in caplog.text
    assert (
        "section decode: on (keeps sections of at least 4 s at pauses "
        "of at least 0.5 s; from 8 s on at any short pause)"
    ) in caplog.text
    assert "--section-decode has no effect" not in caplog.text


def test_main_section_soft_at_or_below_min_logs_any_pause(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--section-decode",
                    "--variant",
                    "cohere-nano-q3km",
                    "--vad-silence-seconds",
                    "1.0",
                    "--section-min-seconds",
                    "5",
                    "--section-soft-seconds",
                    "5",
                ]
            )
            == 0
        )
    assert (
        "section decode: on (keeps sections of at least 5 s at any early pause "
        "from 0.5 s on)"
    ) in caplog.text


def test_main_section_warns_with_custom_pause_and_tolerance(
    monkeypatch, caplog
) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    for silence, expected in [
        ("0.7", "raise it above 0.7"),
        ("0.6", "raise it above 0.7"),
    ]:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert (
                main_module.main(
                    [
                        "--model-dir",
                        "/m",
                        "--vad",
                        "--early-decode",
                        "--section-decode",
                        "--variant",
                        "cohere-nano-q3km",
                        "--vad-silence-seconds",
                        silence,
                        "--section-pause-seconds",
                        "0.6",
                    ]
                )
                == 0
            )
        assert "--section-decode has no effect" in caplog.text
        assert expected in caplog.text
        assert "section decode: on" not in caplog.text


def test_main_passes_early_and_section_settings(monkeypatch) -> None:
    class Model:
        def cancel(self):
            pass

    _patch_main(monkeypatch, Model)
    pool_kwargs: dict[str, object] = {}

    class DummyPool:
        def __init__(self, *args, **kwargs) -> None:
            pool_kwargs.update(kwargs)
            self.silence_seconds = 0.7
            self.threshold = 0.5

        def acquire(self, silence_seconds=None):
            return object()

        def release(self, *args) -> None:
            pass

    monkeypatch.setattr(main_module, "VadPool", DummyPool)
    serve_kwargs: dict[str, object] = {}

    async def capture(*args, **kwargs):
        serve_kwargs.update(kwargs)

    monkeypatch.setattr(main_module, "serve", capture)
    assert (
        main_module.main(
            [
                "--model-dir",
                "/m",
                "--vad",
                "--early-decode",
                "--section-decode",
                "--variant",
                "cohere-nano-q3km",
                "--vad-silence-seconds",
                "1.5",
                "--early-pause-seconds",
                "0.5",
                "--early-threshold",
                "0.7",
                "--section-min-seconds",
                "3",
                "--section-pause-seconds",
                "0.8",
                "--section-soft-seconds",
                "9",
                "--section-overlap-seconds",
                "1.5",
            ]
        )
        == 0
    )
    assert pool_kwargs["early_pause_seconds"] == 0.5
    assert pool_kwargs["early_threshold"] == 0.7
    assert pool_kwargs["threshold"] == 0.5
    assert serve_kwargs["section_settings"] == SectionSettings(3.0, 0.8, 9.0, 1.5)
    assert serve_kwargs["early_decode"] is True
    assert serve_kwargs["section_decode"] is True
