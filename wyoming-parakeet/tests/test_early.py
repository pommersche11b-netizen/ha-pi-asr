"""Early decode: watcher, coordinator, handler wiring and startup."""

from __future__ import annotations

import asyncio
import logging
import threading

import numpy as np
import pytest
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event

from wyoming_parakeet import __main__ as main_module
from wyoming_parakeet import early as early_module
from wyoming_parakeet.early import EarlyDecoder
from wyoming_parakeet.handler import ParakeetAsrHandler
from wyoming_parakeet.vad import (
    EARLY_SILENCE_SECONDS,
    SPEECH_THRESHOLD,
    Endpointer,
    PauseWatcher,
    VadPool,
)

RATE = 16000
CHUNK = 1024  # 64 ms at 16 kHz, two Silero windows


class Aborted(Exception):
    pass


class HoldDetector:
    """Threshold detector that holds speech for N silent windows.

    Silero's min_silence works this way: the endpointer's detector holds for
    ``vad_silence_seconds`` and the watcher's for ``EARLY_SILENCE_SECONDS``.
    """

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


class FakePool(VadPool):
    def __init__(
        self,
        silence_seconds: float = 1.0,
        *,
        watcher_threshold: float = 0.02,
        early_pause_seconds: float = EARLY_SILENCE_SECONDS,
        early_threshold: float | None = None,
    ) -> None:
        super().__init__(
            model="unused",
            silence_seconds=silence_seconds,
            early_pause_seconds=early_pause_seconds,
            early_threshold=early_threshold,
        )
        self.watcher_acquires = 0
        self.watcher_releases = 0
        self.watcher_threshold = watcher_threshold
        self.tail_calls: list[tuple[int, int]] = []
        self.tail_speech = False
        self.tail_error: Exception | None = None
        self.tail_gate: threading.Event | None = None
        self.tail_entered = threading.Event()

    def may_hold_speech(self, samples, rate) -> bool:
        self.tail_calls.append((int(samples.size), int(rate)))
        if self.tail_error is not None:
            raise self.tail_error
        if self.tail_gate is not None:
            self.tail_entered.set()
            self.tail_gate.wait(timeout=10)
        return self.tail_speech

    def _build(self, silence_seconds: float) -> Endpointer:
        hold = round(silence_seconds / 0.032)
        return Endpointer(HoldDetector(hold_windows=hold), silence_seconds)

    def _build_watcher(self) -> PauseWatcher:
        return PauseWatcher(
            HoldDetector(
                threshold=self.watcher_threshold,
                hold_windows=max(1, round(self.early_pause_seconds / 0.032)),
            )
        )

    def acquire_watcher(self) -> PauseWatcher:
        self.watcher_acquires += 1
        return super().acquire_watcher()

    def release_watcher(self, watcher: PauseWatcher) -> None:
        self.watcher_releases += 1
        super().release_watcher(watcher)


class TailRecordingDetector:
    """Tail detector fake: speech when any sample in a window is non-zero."""

    def __init__(self) -> None:
        self.reset_calls = 0
        self.windows: list[np.ndarray] = []
        self.queued = False
        self._speech = False

    def reset(self) -> None:
        self.reset_calls += 1
        self._speech = False

    def accept_waveform(self, samples: np.ndarray) -> None:
        self.windows.append(samples.copy())
        self._speech = bool(samples.any())

    def is_speech_detected(self) -> bool:
        return self._speech

    def empty(self) -> bool:
        return not self.queued


class TailPool(VadPool):
    def __init__(self, detector: TailRecordingDetector | None = None) -> None:
        super().__init__(model="unused", silence_seconds=0.7)
        self.detector = detector or TailRecordingDetector()
        self.made: list[tuple[float, float | None, float | None]] = []

    def _make_detector(
        self,
        silence_seconds: float,
        *,
        threshold: float | None = None,
        min_speech_seconds: float | None = None,
    ):
        self.made.append((silence_seconds, threshold, min_speech_seconds))
        return self.detector


class BrokenTailPool(VadPool):
    def __init__(self) -> None:
        super().__init__(model="unused", silence_seconds=0.7)
        self.builds = 0

    def _make_detector(self, *args, **kwargs):
        self.builds += 1
        raise RuntimeError("no detector")


class FakeEarlyTranscriber:
    def __init__(
        self,
        text: str = "hello",
        *,
        block_first: bool = False,
        first_error: Exception | None = None,
        texts: list[str] | None = None,
    ) -> None:
        self.text = text
        self.texts = texts
        self.block_first = block_first
        self.first_error = first_error
        self.calls: list[tuple[np.ndarray, int]] = []
        self.languages: list[str | None] = []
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
        self.languages.append(language)
        # transcribe.cpp's run() clears the cancel flag when it starts.
        self._cancel.clear()
        self.started.set()
        if index == 0 and self.first_error is not None:
            raise self.first_error
        if index == 0 and self.block_first:
            while not self.release.is_set():
                if self._cancel.is_set():
                    raise Aborted("aborted")
                self._wake.wait(5.0)
                self._wake.clear()
            if self._cancel.is_set():
                raise Aborted("aborted")
        if self.texts is not None:
            return self.texts[min(index, len(self.texts) - 1)]
        return self.text


class Recorder(ParakeetAsrHandler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sent: list[Event] = []

    async def write_event(self, event: Event) -> None:
        self.sent.append(event)


class CaptureRecorder:
    def __init__(self) -> None:
        self.saved: list[tuple] = []

    def save(self, samples, rate, diagnosis, text, outcome) -> None:
        self.saved.append((samples, rate, diagnosis, text, outcome))


def _handler(
    transcriber: FakeEarlyTranscriber | None = None,
    *,
    pool: FakePool | None = None,
    lock: asyncio.Lock | None = None,
    early: bool = True,
    decoder: EarlyDecoder | None = None,
    **kwargs,
) -> Recorder:
    transcriber = transcriber or FakeEarlyTranscriber()
    lock = lock or asyncio.Lock()
    if decoder is None and early:
        decoder = EarlyDecoder(transcriber, lock)
    if not early:
        decoder = None
    return Recorder(
        object(),
        object(),
        transcriber,
        lock=lock,
        vad_pool=pool if pool is not None else FakePool(),
        early_decoder=decoder,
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
    if width == 2:
        values = np.full(frames * channels, amplitude, dtype=np.int16)
        return values.tobytes()
    values = np.full(frames * channels, amplitude, dtype=np.int32)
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
        audio=_pcm(amplitude, frames=frames, width=width, channels=channels, rate=rate),
        rate=rate,
        width=width,
        channels=channels,
    ).event()


def _combined_chunk(parts: list[tuple[int, int]]) -> Event:
    """One audio-chunk event holding several (amplitude, chunk count) parts."""
    payload = b"".join(
        _pcm(amplitude, frames=CHUNK) * count for amplitude, count in parts
    )
    return AudioChunk(audio=payload, rate=RATE, width=2, channels=1).event()


async def _begin(
    handler: ParakeetAsrHandler,
    *,
    rate: int = RATE,
    width: int = 2,
    channels: int = 1,
    language: str = "en",
    sensitivity: str | None = None,
) -> None:
    data = {"language": language}
    if sensitivity is not None:
        data["vad_sensitivity"] = sensitivity
    await handler.handle_event(Event("transcribe", data))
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


# ---------------------------------------------------------------- used result


async def test_used_early_result_transcribes_once_and_logs_saved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber("early text")
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    with caplog.at_level(logging.DEBUG):
        await _begin(handler)
        await _feed(handler, 3000, 10)  # speech
        await _feed(handler, 0, 6)  # pause 0.384 s -> early attempt starts
        await _wait_until(lambda: bool(fake.calls))
        await _feed(handler, 0, 12)  # enough for the 1.0 s endpointer

    assert len(fake.calls) == 1
    assert _transcripts(handler) == ["early text"]
    assert "started early, saved" in caplog.text
    assert "early start discarded" not in caplog.text
    assert pool.tail_calls == []
    assert pool.watcher_acquires == 1
    assert pool.watcher_releases == 1


async def test_resume_cancels_and_final_decode_gets_all_audio(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber("final", block_first=True)
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_thread(fake.started)
        await _feed(handler, 3000, 10)  # resumed
        fake.allow()
        await _feed(handler, 0, 6)  # pause starts the second early attempt
        await _wait_until(lambda: len(fake.calls) >= 2)
        await _feed(handler, 0, 10)  # endpointer stops
        await handler.handle_event(Event("audio-stop", {}))

    assert [e.type for e in handler.sent].count("transcript") == 1
    assert _transcripts(handler) == ["final"]
    # The final call decodes the full trimmed audio, not just the first pause.
    assert len(fake.calls) >= 2
    assert fake.calls[-1][0].size > fake.calls[0][0].size
    assert "1 early start discarded (you talked on)" in caplog.text


async def test_blip_extending_end_makes_attempt_unusable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber(texts=["early", "normal"])
    # Blip is loud enough for the endpointer but below the watcher's threshold,
    # so it moves speech_end without counting as talking on.
    pool = FakePool(silence_seconds=1.0, watcher_threshold=0.05)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        # A short speech blip after the pause, then silence to the real end, in
        # one block: the endpointer stops there, so no new attempt may start.
        await handler.handle_event(_combined_chunk([(1000, 3), (0, 20)]))

    assert _transcripts(handler) == ["normal"]
    assert len(fake.calls) == 2  # discarded attempt + normal decode
    assert pool.tail_calls == []
    assert "sound after the pause may be speech" in caplog.text


async def test_click_in_tail_uses_early_text() -> None:
    fake = FakeEarlyTranscriber("early text")
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_until(lambda: bool(fake.calls))
    # One quiet frame (below the detector threshold) is audible to trim_silence.
    await _feed(handler, 200, 1)
    await _feed(handler, 0, 16)

    assert _transcripts(handler) == ["early text"]
    assert len(fake.calls) == 1
    assert len(pool.tail_calls) == 1


async def test_soft_speech_in_tail_is_not_used(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber(texts=["early", "normal"])
    pool = FakePool(silence_seconds=1.0)
    pool.tail_speech = True
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        # Quiet audible sound (below the detector threshold) is kept by trim_silence.
        await _feed(handler, 200, 6)
        await _feed(handler, 0, 16)

    assert _transcripts(handler) == ["normal"]
    assert len(fake.calls) == 2
    assert len(pool.tail_calls) == 1
    assert fake.calls[-1][0].size > fake.calls[0][0].size
    assert "sound after the pause may be speech" in caplog.text


async def test_tail_checker_exception_falls_back_to_normal_decode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber(texts=["early", "normal"])
    pool = FakePool(silence_seconds=1.0)
    pool.tail_error = RuntimeError("boom")
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        await _feed(handler, 200, 6)
        await _feed(handler, 0, 16)

    assert _transcripts(handler) == ["normal"]
    assert len(fake.calls) == 2
    assert len(pool.tail_calls) == 1
    assert "sound after the pause may be speech" in caplog.text


async def test_tail_check_not_run_when_end_is_covered() -> None:
    fake = FakeEarlyTranscriber("early text")
    pool = FakePool(silence_seconds=1.0)
    pool.tail_error = RuntimeError("must not run")
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")

    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_until(lambda: bool(fake.calls))
    await _feed(handler, 0, 12)

    assert _transcripts(handler) == ["early text"]
    assert len(fake.calls) == 1
    assert pool.tail_calls == []


async def test_preempted_during_tail_check(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber(texts=["early", "normal"], block_first=True)
    lock = asyncio.Lock()
    pool = FakePool(silence_seconds=1.0)
    pool.tail_gate = threading.Event()
    first = _handler(fake, pool=pool, lock=lock, variant="cohere-nano-q3km")
    second = _handler(
        FakeEarlyTranscriber("other"),
        pool=pool,
        lock=lock,
        decoder=first._early_decoder,
        variant="cohere-nano-q3km",
    )
    await _begin(first)
    with caplog.at_level(logging.INFO):
        await _feed(first, 3000, 10)
        await _feed(first, 0, 6)
        await _wait_thread(fake.started)
        attempt = first._early_attempt
        assert attempt is not None
        finish = asyncio.ensure_future(
            first.handle_event(_combined_chunk([(200, 1), (0, 20)]))
        )
        await _wait_thread(pool.tail_entered)
        waiter = asyncio.ensure_future(second._locked_thread(lambda: "second done"))
        await _wait_until(lambda: attempt.cancelled.is_set())
        assert attempt.reason == "another command needed the CPU"
        pool.tail_gate.set()
        assert await waiter == "second done"
        await finish

    assert attempt.reason == "another command needed the CPU"
    assert _transcripts(first) == ["normal"]
    assert "another command needed the CPU" in caplog.text


# ------------------------------------------------------------ failures/reset


async def test_aborted_and_other_exception_fall_back_to_normal_decode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    aborted = FakeEarlyTranscriber("normal", first_error=Aborted("x"))
    handler = _handler(aborted, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_thread(aborted.started)
    await _feed(handler, 0, 16)
    assert _transcripts(handler) == ["normal"]
    assert "early decode failed" not in caplog.text

    boom = FakeEarlyTranscriber("normal", first_error=RuntimeError("boom"))
    handler2 = _handler(boom, variant="cohere-nano-q3km")
    await _begin(handler2)
    await _feed(handler2, 3000, 10)
    await _feed(handler2, 0, 6)
    await _wait_thread(boom.started)
    with caplog.at_level(logging.INFO):
        await _feed(handler2, 0, 16)
    assert _transcripts(handler2) == ["normal"]
    assert caplog.text.count("early decode failed; decoding normally at the end") == 1
    assert "1 early start discarded (early decode failed)" in caplog.text


async def test_disconnect_during_attempt_keeps_lock_until_thread_ends() -> None:
    fake = FakeEarlyTranscriber("early", block_first=True)
    lock = asyncio.Lock()
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, lock=lock, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_thread(fake.started)
    attempt = handler._early_attempt
    assert attempt is not None
    await handler.disconnect()
    assert attempt.cancelled.is_set()
    # Lock stays held by the attempt until the worker thread returns.
    assert lock.locked()
    fake.allow()
    await _wait_until(lambda: not lock.locked())
    assert "transcript" not in [e.type for e in handler.sent]
    assert pool.watcher_acquires == pool.watcher_releases


async def test_new_audio_start_cancels_attempt() -> None:
    fake = FakeEarlyTranscriber("early", block_first=True)
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_thread(fake.started)
    attempt = handler._early_attempt
    assert attempt is not None
    await handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())
    assert attempt.cancelled.is_set()
    fake.allow()


async def test_second_connection_preempts_uncommitted_attempt() -> None:
    fake = FakeEarlyTranscriber("early", block_first=True)
    lock = asyncio.Lock()
    pool = FakePool(silence_seconds=1.0)
    first = _handler(fake, pool=pool, lock=lock, variant="cohere-nano-q3km")
    decoder = first._early_decoder
    second = _handler(
        FakeEarlyTranscriber("other"),
        pool=pool,
        lock=lock,
        decoder=decoder,
        variant="cohere-nano-q3km",
    )
    await _begin(first)
    await _feed(first, 3000, 10)
    await _feed(first, 0, 6)
    await _wait_thread(fake.started)
    attempt = first._early_attempt
    assert attempt is not None
    waiter = asyncio.ensure_future(second._locked_thread(lambda: "second done"))
    await _wait_until(lambda: fake.cancel_calls > 0)
    assert attempt.cancelled.is_set()
    fake.allow()
    assert await waiter == "second done"


async def test_committed_attempt_is_not_preempted() -> None:
    fake = FakeEarlyTranscriber("early text", block_first=True)
    lock = asyncio.Lock()
    pool = FakePool(silence_seconds=1.0)
    first = _handler(fake, pool=pool, lock=lock, variant="cohere-nano-q3km")
    decoder = first._early_decoder
    second = _handler(
        FakeEarlyTranscriber("other"),
        pool=pool,
        lock=lock,
        decoder=decoder,
        variant="cohere-nano-q3km",
    )
    await _begin(first)
    await _feed(first, 3000, 10)
    await _feed(first, 0, 6)
    await _wait_thread(fake.started)
    attempt = first._early_attempt
    assert attempt is not None
    # Let the endpointer finish; _finish commits and awaits the running attempt.
    answer = asyncio.ensure_future(_feed(first, 0, 16))
    await _wait_until(lambda: attempt.committed)
    waiter = asyncio.ensure_future(second._locked_thread(lambda: "second done"))
    await asyncio.sleep(0)
    assert fake.cancel_calls == 0
    assert not attempt.cancelled.is_set()
    fake.allow()
    await answer
    assert await waiter == "second done"
    assert _transcripts(first) == ["early text"]


async def test_attempts_are_capped_per_command() -> None:
    fake = FakeEarlyTranscriber("early")
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 5)
    for _ in range(8):
        await _feed(handler, 0, 5)  # pause
        await _feed(handler, 3000, 5)  # resume
    assert len(handler._early_attempts) == 5
    await _feed(handler, 0, 16)
    await handler.handle_event(Event("audio-stop", {}))


async def test_audio_stop_mid_pause_and_max_seconds_decode_normally(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber("normal")
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        await handler.handle_event(Event("audio-stop", {}))
    assert _transcripts(handler) == ["normal"]
    assert len(fake.calls) == 2
    assert (
        "1 early start discarded (the command ended without a detected pause)"
        in caplog.text
    )

    fake2 = FakeEarlyTranscriber("normal")
    handler2 = _handler(fake2, variant="cohere-nano-q3km", max_seconds=0.8)
    await _begin(handler2)
    with caplog.at_level(logging.INFO):
        await _feed(handler2, 3000, 8)
        await _feed(handler2, 0, 6)
        await _wait_until(lambda: bool(fake2.calls))
        await _feed(handler2, 3000, 4)  # hits max_seconds while an attempt exists
    assert _transcripts(handler2) == ["normal"]
    assert (
        "1 early start discarded (the command ended without a detected pause)"
        in caplog.text
    )


async def test_queued_attempt_at_end_says_no_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber("normal")
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)  # starts the task; no yield before the end
        await _feed(handler, 0, 16)
    assert _transcripts(handler) == ["normal"]
    assert "1 early start discarded (no time to start)" in caplog.text


async def test_start_not_covered_says_speech_began_earlier(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeEarlyTranscriber(texts=["early", "normal"])
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    with caplog.at_level(logging.INFO):
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        attempt = handler._early_attempt
        assert attempt is not None and attempt.range is not None
        attempt.range = (attempt.range[0] + RATE // 2, attempt.range[1])
        await _feed(handler, 0, 16)
    assert _transcripts(handler) == ["normal"]
    assert "1 early start discarded (speech began earlier)" in caplog.text


async def test_48k_stereo_tail_check_uses_early_text() -> None:
    fake = FakeEarlyTranscriber("early text")
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")
    kwargs = {"rate": 48000, "width": 2, "channels": 2, "frames": 3072}
    await _begin(handler, rate=48000, width=2, channels=2)
    await _feed(handler, 3000, 10, **kwargs)
    await _feed(handler, 0, 6, **kwargs)
    await _wait_until(lambda: bool(fake.calls))
    await _feed(handler, 200, 1, **kwargs)
    await _feed(handler, 0, 16, **kwargs)
    assert _transcripts(handler) == ["early text"]
    assert len(fake.calls) == 1
    assert len(pool.tail_calls) == 1
    assert pool.tail_calls[0][1] == 48000


async def test_aggressive_sensitivity_makes_no_attempt() -> None:
    fake = FakeEarlyTranscriber("hello")
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler, sensitivity="aggressive")
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 20)
    await handler.handle_event(Event("audio-stop", {}))
    assert handler._early_attempts == []
    assert len(fake.calls) == 1


async def test_custom_early_pause_starts_sooner_and_sets_speech_end() -> None:
    fake = FakeEarlyTranscriber("early text")
    pool = FakePool(silence_seconds=1.0, early_pause_seconds=0.2)
    handler = _handler(fake, pool=pool, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 4)  # 0.256 s: enough for 0.2 s, not for 0.3 s
    await _wait_until(lambda: bool(fake.calls))
    assert len(handler._early_attempts) == 1
    attempt = handler._early_attempts[0]
    assert attempt.paused_ms is not None
    assert attempt.speech_end_seconds == pytest.approx(attempt.paused_ms / 1000.0 - 0.2)

    fake_default = FakeEarlyTranscriber("early text")
    handler_default = _handler(
        fake_default, pool=FakePool(silence_seconds=1.0), variant="cohere-nano-q3km"
    )
    await _begin(handler_default)
    await _feed(handler_default, 3000, 10)
    await _feed(handler_default, 0, 4)
    assert handler_default._early_attempts == []
    assert fake_default.calls == []


async def test_per_command_silence_check_uses_early_pause() -> None:
    fake = FakeEarlyTranscriber("early")
    handler = _handler(
        fake,
        pool=FakePool(silence_seconds=0.4, early_pause_seconds=0.2),
        variant="cohere-nano-q3km",
    )
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 4)
    await _wait_until(lambda: bool(fake.calls))
    assert len(handler._early_attempts) == 1

    fake_blocked = FakeEarlyTranscriber("early")
    handler_blocked = _handler(
        fake_blocked,
        pool=FakePool(silence_seconds=0.4, early_pause_seconds=0.3),
        variant="cohere-nano-q3km",
    )
    await _begin(handler_blocked)
    await _feed(handler_blocked, 3000, 10)
    await _feed(handler_blocked, 0, 4)
    assert handler_blocked._early_attempts == []
    assert fake_blocked.calls == []


def test_vad_pool_early_pause_and_threshold_defaults() -> None:
    pool = FakePool(silence_seconds=1.0)
    assert pool.early_pause_seconds == EARLY_SILENCE_SECONDS == 0.3
    assert pool.threshold == SPEECH_THRESHOLD
    assert pool.early_threshold == SPEECH_THRESHOLD

    custom = FakePool(silence_seconds=1.0, early_pause_seconds=0.6, early_threshold=0.8)
    assert custom.early_pause_seconds == 0.6
    assert custom.threshold == SPEECH_THRESHOLD
    assert custom.early_threshold == 0.8


class RecordingPool(VadPool):
    def __init__(self, **kwargs) -> None:
        super().__init__(model="unused", silence_seconds=0.7, **kwargs)
        self.made: list[tuple[float, float | None, float | None]] = []

    def _make_detector(
        self,
        silence_seconds: float,
        *,
        threshold: float | None = None,
        min_speech_seconds: float | None = None,
    ):
        self.made.append((silence_seconds, threshold, min_speech_seconds))
        return TailRecordingDetector()


def test_vad_pool_watcher_uses_early_threshold_endpointer_keeps_vad_threshold() -> None:
    pool = RecordingPool(threshold=0.5, early_pause_seconds=0.6, early_threshold=0.8)
    pool.acquire()
    pool.acquire_watcher()
    # Endpointer keeps the main VAD threshold (None means pool.threshold).
    assert pool.made[-2] == (0.7, None, None)
    # The watcher uses the early pause and the early threshold.
    assert pool.made[-1] == (0.6, 0.8, None)
    # The tail check keeps its own sensitive threshold and 0.1 s silence.
    pool.may_hold_speech(np.ones(1024, dtype=np.float32), 16000)
    assert pool.made[-1] == (0.1, 0.2, 0.03)

    following = RecordingPool(threshold=0.55, early_pause_seconds=0.25)
    assert following.early_threshold == 0.55
    following.acquire()
    following.acquire_watcher()
    assert following.made[-2] == (0.7, None, None)
    assert following.made[-1] == (0.25, 0.55, None)


async def test_voice_lock_rejection_logs_no_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class RejectLock:
        def __init__(self) -> None:
            self.enrolled = True
            self.threshold = 0.5
            self.samples = 3
            self.enrolled_count = 1

        def embed(self, samples, rate):
            return np.zeros(4, dtype=np.float32)

        def score(self, embedding):
            return 0.0

        def enrol(self, embedding, seconds) -> None:
            pass

    fake = FakeEarlyTranscriber("secret early words")
    handler = _handler(
        fake,
        variant="cohere-nano-q3km",
        voice_lock=RejectLock(),
    )
    with caplog.at_level(logging.DEBUG):
        await _begin(handler)
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        await _feed(handler, 0, 16)
    assert _transcripts(handler) == [""]
    assert "secret early words" not in caplog.text


async def test_recording_saved_once_with_full_audio() -> None:
    fake = FakeEarlyTranscriber("early text")
    recorder = CaptureRecorder()
    handler = _handler(fake, variant="cohere-nano-q3km", recorder=recorder)
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_until(lambda: bool(fake.calls))
    await _feed(handler, 0, 16)
    while handler._saves:
        await asyncio.gather(*list(handler._saves))
    assert len(recorder.saved) == 1
    saved_samples = recorder.saved[0][0]
    # The final buffer is truncated at the detected stop (0.992 s of silence).
    assert saved_samples.size == 10 * CHUNK + 31 * 512


async def test_discarded_text_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeEarlyTranscriber(texts=["discard me", "final normal"])
    handler = _handler(fake, variant="cohere-nano-q3km")
    with caplog.at_level(logging.DEBUG):
        await _begin(handler)
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 6)
        await _wait_until(lambda: bool(fake.calls))
        await _feed(handler, 3000, 10)
        await _feed(handler, 0, 16)
    assert _transcripts(handler) == ["final normal"]
    assert "discard me" not in caplog.text


async def test_48k_stereo_and_32bit_input_work() -> None:
    for rate, width, channels, frames in (
        (48000, 2, 2, 3072),
        (16000, 4, 1, CHUNK),
    ):
        speech = 3000 if width == 2 else 3000 * 65536
        fake = FakeEarlyTranscriber("early text")
        handler = _handler(fake, variant="cohere-nano-q3km")
        await _begin(handler, rate=rate, width=width, channels=channels)
        await _feed(
            handler,
            speech,
            10,
            rate=rate,
            width=width,
            channels=channels,
            frames=frames,
        )
        await _feed(
            handler,
            0,
            6,
            rate=rate,
            width=width,
            channels=channels,
            frames=frames,
        )
        await _wait_until(lambda: bool(fake.calls))
        await _feed(
            handler,
            0,
            16,
            rate=rate,
            width=width,
            channels=channels,
            frames=frames,
        )
        assert _transcripts(handler) == ["early text"]


async def test_option_off_acquires_no_watcher() -> None:
    fake = FakeEarlyTranscriber("hello")
    pool = FakePool(silence_seconds=1.0)
    handler = _handler(fake, pool=pool, early=False)
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 20)
    await handler.handle_event(Event("audio-stop", {}))
    assert pool.watcher_acquires == 0
    assert pool.watcher_releases == 0
    assert len(fake.calls) == 1


async def test_cancelled_watcher_acquire_is_released() -> None:
    class BlockingPool(FakePool):
        def __init__(self) -> None:
            super().__init__()
            self.entered = threading.Event()
            self.proceed = threading.Event()

        def acquire(self, silence_seconds=None):
            self.entered.set()
            self.proceed.wait(timeout=10)
            return super().acquire(silence_seconds)

    pool = BlockingPool()
    handler = _handler(pool=pool, early=True)
    await handler.handle_event(Event("transcribe", {"language": "en"}))
    start = asyncio.ensure_future(
        handler.handle_event(AudioStart(rate=RATE, width=2, channels=1).event())
    )
    await _wait_thread(pool.entered)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start
    pool.proceed.set()
    await _wait_until(lambda: pool.watcher_releases == 1)
    assert pool.watcher_acquires == pool.watcher_releases


# --------------------------------------------------------------- cancellation


async def test_lost_cancel_is_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel before run() (lost) is repeated until the worker aborts."""
    monkeypatch.setattr(early_module, "CANCEL_RETRY_SECONDS", 0.01)
    run_ready = threading.Event()
    abort_on_retry = threading.Event()

    class LostCancelTranscriber(FakeEarlyTranscriber):
        def cancel(self) -> None:
            super().cancel()
            if run_ready.is_set():
                abort_on_retry.set()
                self._wake.set()

        def transcribe(self, samples, rate, language=None) -> str:
            self.calls.append((samples.copy(), rate))
            self.started.set()
            self._wake.wait(5.0)
            # run() starts and clears the earlier cancel.
            self._cancel.clear()
            run_ready.set()
            while not abort_on_retry.is_set():
                self._wake.wait(5.0)
                self._wake.clear()
            raise Aborted("cancelled")

    fake = LostCancelTranscriber()
    handler = _handler(fake, variant="cohere-nano-q3km")
    await _begin(handler)
    await _feed(handler, 3000, 10)
    await _feed(handler, 0, 6)
    await _wait_thread(fake.started)
    attempt = handler._early_attempt
    assert attempt is not None
    # Cancel while the worker is past its flag check but before run() starts.
    handler._early_decoder.cancel(attempt)
    await _wait_until(lambda: fake.cancel_calls >= 2)
    assert fake.cancel_calls >= 2


# ------------------------------------------------------------------- watcher


def test_pause_watcher_reports_pauses_and_resumes_any_number_of_times() -> None:
    watcher = PauseWatcher(HoldDetector(hold_windows=1))
    speech = np.full(512, 0.1, dtype=np.float32)
    quiet = np.zeros(512, dtype=np.float32)
    assert watcher.process(speech) == []
    paused = watcher.process(quiet)
    assert [e.kind for e in paused] == ["paused"]
    assert paused[0].timestamp_ms == 64
    resumed = watcher.process(speech)
    assert [e.kind for e in resumed] == ["resumed"]
    assert [e.kind for e in watcher.process(quiet)] == ["paused"]
    watcher.reset()
    assert watcher.process(quiet) == []


def test_pause_watcher_pool_reuses_and_caps() -> None:
    pool = FakePool()
    watchers = [pool.acquire_watcher() for _ in range(3)]
    assert pool.watcher_acquires == 3
    for watcher in watchers:
        pool.release_watcher(watcher)
    assert len(pool._idle_watchers) == VadPool.MAX_IDLE
    again = pool.acquire_watcher()
    assert again in watchers


# ------------------------------------------------------------------- startup


def test_cli_early_decode_flag_default_and_toggle() -> None:
    parser = main_module.build_parser()
    assert parser.parse_args(["--model-dir", "/m"]).early_decode is False
    assert (
        parser.parse_args(["--model-dir", "/m", "--early-decode"]).early_decode is True
    )
    assert (
        parser.parse_args(
            ["--model-dir", "/m", "--early-decode", "--no-early-decode"]
        ).early_decode
        is False
    )


def test_main_warns_and_disables_early_decode(monkeypatch, caplog) -> None:
    class Model:
        def transcribe(self, *args, **kwargs):
            return ""

    def fake_load(*args, **kwargs):
        return Model()

    def fake_serve(*args, **kwargs):
        async def run():
            return None

        return run()

    monkeypatch.setattr("wyoming_parakeet.models.load_recognizer", fake_load)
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
    monkeypatch.setattr(main_module, "serve", fake_serve)
    monkeypatch.setattr(main_module, "warm_up", lambda trans: None)

    cases = [
        (
            ["--model-dir", "/m", "--early-decode"],
            "--vad is off",
        ),
        (
            ["--model-dir", "/m", "--vad", "--early-decode"],
            "cannot cancel",
        ),
        (
            [
                "--model-dir",
                "/m",
                "--vad",
                "--early-decode",
                "--vad-silence-seconds",
                "0.4",
            ],
            "vad-silence-seconds",
        ),
    ]
    for argv, expected in cases:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert main_module.main(argv) == 0
        assert expected in caplog.text
        assert "early decode: on" not in caplog.text


def test_main_logs_active_early_decode(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

        def transcribe(self, *args, **kwargs):
            return ""

    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer", lambda *a, **k: Model()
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
    with caplog.at_level(logging.INFO):
        assert (
            main_module.main(
                [
                    "--model-dir",
                    "/m",
                    "--vad",
                    "--early-decode",
                    "--vad-silence-seconds",
                    "1.0",
                    "--variant",
                    "cohere-nano-q3km",
                ]
            )
            == 0
        )
    assert (
        "early decode: on (starts after 0.3 s of silence, up to 0.7 s sooner)"
        in caplog.text
    )
    assert "threshold 0.5 (vad_threshold)" in caplog.text


def test_main_warns_with_custom_early_pause_and_tolerance(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

        def transcribe(self, *args, **kwargs):
            return ""

    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer", lambda *a, **k: Model()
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
    cases = [
        ("0.6", "0.5", "raise it above 0.6"),
        # 0.8 <= 0.7 + 0.1 must count as too short despite float rounding.
        ("0.8", "0.7", "raise it above 0.8"),
    ]
    for silence, early_pause, expected in cases:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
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
                        silence,
                        "--early-pause-seconds",
                        early_pause,
                    ]
                )
                == 0
            )
        assert "vad-silence-seconds" in caplog.text
        assert expected in caplog.text
        assert "early decode: on" not in caplog.text


def test_main_logs_configured_early_pause_and_threshold(monkeypatch, caplog) -> None:
    class Model:
        def cancel(self):
            pass

        def transcribe(self, *args, **kwargs):
            return ""

    monkeypatch.setattr(
        "wyoming_parakeet.models.load_recognizer", lambda *a, **k: Model()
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
                    "2.0",
                    "--early-pause-seconds",
                    "0.5",
                    "--early-threshold",
                    "0.7",
                ]
            )
            == 0
        )
    assert (
        "early decode: on (starts after 0.5 s of silence, up to 1.5 s sooner); "
        "threshold 0.7 (early_threshold)"
    ) in caplog.text


# --------------------------------------------- tail detector and summary


def test_may_hold_speech_reuses_detector_resamples_and_pads() -> None:
    detector = TailRecordingDetector()
    pool = TailPool(detector)
    # 0.1 s at 48 kHz -> 1600 samples at 16 kHz -> 3 full windows + 64 padded.
    assert pool.may_hold_speech(np.zeros(4800, dtype=np.float32), 48000) is False
    assert pool.made == [(0.1, 0.2, 0.03)]
    assert detector.reset_calls == 2
    assert len(detector.windows) == 4
    assert all(window.size == 512 for window in detector.windows)
    assert not detector.windows[-1][64:].any()

    assert pool.may_hold_speech(np.ones(512, dtype=np.float32), 16000) is True
    assert pool.made == [(0.1, 0.2, 0.03)]
    assert detector.reset_calls == 4


def test_may_hold_speech_true_on_queued_segment() -> None:
    detector = TailRecordingDetector()
    detector.queued = True
    pool = TailPool(detector)
    assert pool.may_hold_speech(np.zeros(512, dtype=np.float32), 16000) is True


def test_may_hold_speech_exception_warns_once_and_returns_true(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = BrokenTailPool()
    with caplog.at_level(logging.WARNING):
        assert pool.may_hold_speech(np.ones(160, dtype=np.float32), 16000) is True
        assert pool.may_hold_speech(np.ones(160, dtype=np.float32), 16000) is True
    assert pool.builds == 2
    assert caplog.text.count("early tail check failed") == 1


def test_early_discard_summary_reasons_and_grouping() -> None:
    from types import SimpleNamespace

    from wyoming_parakeet.handler import _early_discard_summary

    reasons = [
        "you talked on",
        "sound after the pause may be speech",
        "speech began earlier",
        "another command needed the CPU",
        "no time to start",
        "early decode failed",
        "the command ended without a detected pause",
    ]
    for reason in reasons:
        attempts = [SimpleNamespace(reason=reason)]
        assert (
            _early_discard_summary(attempts, None)
            == f"1 early start discarded ({reason})"
        )
    attempts = [
        SimpleNamespace(reason="you talked on"),
        SimpleNamespace(reason="you talked on"),
        SimpleNamespace(reason="sound after the pause may be speech"),
    ]
    assert _early_discard_summary(attempts, None) == (
        "3 early starts discarded "
        "(2x you talked on, sound after the pause may be speech)"
    )
    used = SimpleNamespace(reason=None)
    attempts = [SimpleNamespace(reason="you talked on"), used]
    assert _early_discard_summary(attempts, used) == (
        "1 early start discarded (you talked on)"
    )


async def test_first_reason_wins_on_attempt() -> None:
    attempt = early_module.EarlyAttempt(
        owner=object(),
        decoder=None,
        pcm=b"",
        rate=RATE,
        width=2,
        channels=1,
        speech_start_seconds=0.0,
        speech_end_seconds=0.5,
        language="en",
        pause_cutter=None,
    )
    attempt.note_reason("you talked on")
    attempt.note_reason("another command needed the CPU")
    assert attempt.reason == "you talked on"


# --------------------------------------------------------------- integration


@pytest.mark.integration
async def test_real_cancel_then_normal_decode_on_same_session() -> None:
    from pathlib import Path

    from wyoming_parakeet.download import _is_ready
    from wyoming_parakeet.models import (
        get_variant,
        load_recognizer,
        model_path,
    )

    model_dir = Path(
        __import__("os").environ.get("WYOMING_PARAKEET_MODEL_DIR", ".cache/models")
    )
    variant = "cohere-nano-q3km"
    path = model_path(model_dir, variant)
    if not _is_ready(path, get_variant(variant)):
        pytest.skip(f"model {variant} not present under {model_dir}")
    clip_dir = model_dir / "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8"
    clip = clip_dir / "test_wavs" / "0.wav"
    if not clip.is_file():
        pytest.skip("test clip not present")
    import wave

    with wave.open(str(clip), "rb") as wav:
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    long_samples = np.concatenate([samples] * 8)

    transcriber = load_recognizer(path, variant, num_threads=2)
    expected = await asyncio.to_thread(transcriber.transcribe, samples, rate, "en")
    assert expected.strip()

    running = asyncio.create_task(
        asyncio.to_thread(transcriber.transcribe, long_samples, rate, "en")
    )
    await asyncio.sleep(0.05)
    while not running.done():
        transcriber.cancel()
        await asyncio.sleep(0.02)
    with pytest.raises(Exception) as info:
        await running
    assert type(info.value).__name__ == "Aborted"

    again = await asyncio.to_thread(transcriber.transcribe, samples, rate, "en")
    assert again == expected


@pytest.mark.integration
def test_real_silero_tail_check_ignores_click_and_flags_quiet_speech() -> None:
    from pathlib import Path

    from wyoming_parakeet.vad import VAD_FILE

    model_dir = Path(
        __import__("os").environ.get("WYOMING_PARAKEET_MODEL_DIR", ".cache/models")
    )
    model = model_dir / VAD_FILE
    if not model.is_file():
        pytest.skip(f"{VAD_FILE} not present under {model_dir}")
    clip_dir = model_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    clip = clip_dir / "test_wavs" / "en.wav"
    if not clip.is_file():
        pytest.skip("test clip not present")
    import wave

    with wave.open(str(clip), "rb") as wav:
        rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    speech = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(speech * speech)))
    quiet = speech * (10 ** (-36 / 20) / rms)
    pool = VadPool(model=model, silence_seconds=0.7)

    click = np.zeros(int(rate * 0.5), dtype=np.float32)
    click[int(rate * 0.1) : int(rate * 0.1) + int(rate * 0.01)] = 0.3
    assert pool.may_hold_speech(click, rate) is False
    assert pool.may_hold_speech(quiet, rate) is True
