"""Early decode: start transcribing at the first short pause in a command.

When the speaker pauses for ``EARLY_SILENCE_SECONDS`` the audio is probably
complete, so a background decode starts on the buffer so far.  If the speaker
talks on, the decode is cancelled and discarded; if the command ends there, the
result is used and the normal decode is skipped.  Only transcribers with a
``cancel()`` method (the transcribe.cpp GGUF models) support this.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass

import numpy as np

from .audio import pcm_to_float32
from .pauses import PauseCutter
from .protocols import Transcriber
from .trim import trim_silence

_LOGGER = logging.getLogger(__name__)

#: How often a lost cancel (issued before transcribe.cpp's run() began) is
#: repeated until the worker thread returns.
CANCEL_RETRY_SECONDS = 0.05
#: Coverage tolerance for the early attempt's sample range.
COVERAGE_TOLERANCE_SECONDS = 0.1
#: Audio before the attempt's end that is re-checked for speech.
TAIL_CHECK_SECONDS = 0.2

#: A paused early attempt is kept as a finished section of a longer command
#: when the speech since its section start is at least SECTION_MIN_SECONDS and
#: the real pause was at least SECTION_PAUSE_SECONDS.  From SECTION_SOFT_SECONDS
#: on, any detected pause will do.  Measured on 100 read dictations with
#: cohere-nano-q3km: word errors stayed within chance; cutting short sections at
#: 0.3 s pauses added false full stops.
SECTION_MIN_SECONDS = 4.0
SECTION_PAUSE_SECONDS = 0.5
SECTION_SOFT_SECONDS = 8.0
#: Seconds of the previous section's speech each later section repeats.
SECTION_OVERLAP_SECONDS = 0.0

#: Headroom the endpointer's silence needs over a pause length.
PAUSE_MARGIN_SECONDS = 0.1
#: Tolerance for comparing configured floats (0.7 vs 0.6 + 0.1).
FLOAT_TOLERANCE = 1e-9


def silence_too_short(silence_seconds: float, pause_seconds: float) -> bool:
    """Whether ``silence_seconds`` leaves too little room over ``pause_seconds``."""
    return silence_seconds <= pause_seconds + PAUSE_MARGIN_SECONDS + FLOAT_TOLERANCE


@dataclass(frozen=True)
class SectionSettings:
    """Section decode thresholds in seconds."""

    min_seconds: float = SECTION_MIN_SECONDS
    pause_seconds: float = SECTION_PAUSE_SECONDS
    soft_seconds: float = SECTION_SOFT_SECONDS
    overlap_seconds: float = SECTION_OVERLAP_SECONDS

    def effective_pause_seconds(self, early_pause_seconds: float) -> float:
        """A pause is detected no earlier than the early pause it waits for."""
        return max(self.pause_seconds, early_pause_seconds)


#: Why an early start was discarded.  The first reason set on an attempt wins.
REASON_TALKED_ON = "you talked on"
REASON_TAIL_SPEECH = "sound after the pause may be speech"
REASON_START_NOT_COVERED = "speech began earlier"
REASON_PREEMPTED = "another command needed the CPU"
REASON_NO_TIME = "no time to start"
REASON_FAILED = "early decode failed"
REASON_NO_PAUSE = "the command ended without a detected pause"
REASON_SECTION_FAILED = "an earlier section failed"


@dataclass
class EarlyResult:
    """Everything the early worker returned, including its timing."""

    text: str
    compute: float
    decoded: float


class EarlyAttempt:
    """One background decode started at a detected pause."""

    def __init__(
        self,
        *,
        owner: object,
        decoder: "EarlyDecoder",
        pcm: bytes,
        rate: int,
        width: int,
        channels: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        language: str,
        pause_cutter: PauseCutter | None,
        base_sample: int = 0,
        lead_samples: int = 0,
        trim_head: bool = True,
        trim_tail: bool = True,
        section_start_seconds: float | None = None,
        paused_ms: int | None = None,
        final: bool = False,
    ) -> None:
        self.owner = owner
        self.final = final
        self._decoder = decoder
        self._pcm = pcm
        self._rate = rate
        self._width = width
        self._channels = channels
        # Speech positions are absolute stream seconds; ``base_sample`` is the
        # section boundary and the pcm slice may start ``lead_samples`` before it.
        self._speech_start_seconds = speech_start_seconds
        self._speech_end_seconds = speech_end_seconds
        self._language = language
        self._pause_cutter = pause_cutter
        self.base_sample = base_sample
        self.lead_samples = lead_samples
        self._pcm_start = base_sample - lead_samples
        self._trim_head = trim_head
        self._trim_tail = trim_tail
        self.section_start_seconds = (
            section_start_seconds
            if section_start_seconds is not None
            else speech_start_seconds
        )
        self.paused_ms = paused_ms
        #: Absolute end of the pcm snapshot, known before the worker runs.
        #: Section mode keeps this as the next section's boundary and never
        #: trims the tail, so contiguous slices cover every sample once.
        frame = width * channels
        self.section_end = self._pcm_start + (len(pcm) // frame if frame > 0 else 0)
        #: Sample range of the buffer this attempt decodes (set by the worker).
        self.range: tuple[int, int] | None = None
        self.task: asyncio.Task | None = None
        self.cancelled = threading.Event()
        self.committed = False
        self.reason: str | None = None
        self.started_at: float | None = None
        self.result: EarlyResult | None = None
        self.holds_lock = False
        #: Handler-side: the stop end (in samples) this attempt was verified
        #: for, so the commit does not repeat the coverage checks.
        self.verified_for_end: int | None = None
        self._loop = asyncio.get_running_loop()
        self._range_ready: asyncio.Future[None] = self._loop.create_future()
        self._cancel_handle: asyncio.TimerHandle | None = None

    @property
    def start(self) -> int | None:
        return self.range[0] if self.range is not None else None

    @property
    def end(self) -> int | None:
        return self.range[1] if self.range is not None else None

    @property
    def speech_end_seconds(self) -> float | None:
        return self._speech_end_seconds

    def _mark_range_ready(self) -> None:
        if not self._range_ready.done():
            self._range_ready.set_result(None)

    async def wait_range_ready(self) -> None:
        await asyncio.shield(self._range_ready)

    def note_reason(self, reason: str | None) -> None:
        """Keep the first reason why this attempt was discarded."""
        if reason and self.reason is None:
            self.reason = reason

    def cancel(self, reason: str | None = None) -> None:
        self.note_reason(reason)
        self.worker_cancel()

    def worker_cancel(self) -> None:
        """Set the flag; callers on the event loop use ``EarlyDecoder.cancel``."""
        self.cancelled.set()

    def stop_cancel_timer(self) -> None:
        if self._cancel_handle is not None:
            self._cancel_handle.cancel()
            self._cancel_handle = None

    def _build_samples(
        self,
    ) -> tuple[np.ndarray, int, float | None, float | None]:
        """Prepare the audio; shared with the handler's normal decode path."""
        rate, width, channels = self._rate, self._width, self._channels
        samples = pcm_to_float32(self._pcm, width, channels)
        speech_start = (
            max(self._speech_start_seconds * rate - self._pcm_start, 0.0)
            if self._speech_start_seconds is not None
            else None
        )
        speech_end = (
            max(self._speech_end_seconds * rate - self._pcm_start, 0.0)
            if self._speech_end_seconds is not None
            else None
        )
        return samples, rate, speech_start, speech_end

    def _worker(self) -> None:
        if self.cancelled.is_set():
            self._loop.call_soon_threadsafe(self._mark_range_ready)
            return
        self.started_at = time.perf_counter()
        try:
            samples, rate, speech_start, speech_end = self._build_samples()
            prepared = prepare_audio(
                samples,
                rate,
                speech_start,
                speech_end,
                self._pause_cutter,
                trim_head=self._trim_head,
                trim_tail=self._trim_tail,
            )
            self.range = (
                self._pcm_start + prepared.start,
                self._pcm_start + prepared.end,
            )
        except Exception as err:  # noqa: BLE001 - never fail the command here
            self.note_reason(REASON_FAILED)
            self._loop.call_soon_threadsafe(self._mark_range_ready)
            self._log_failure(err)
            return
        self._loop.call_soon_threadsafe(self._mark_range_ready)
        if self.cancelled.is_set():
            return
        try:
            started = time.perf_counter()
            text = self._decoder._transcriber.transcribe(
                prepared.audio, rate, self._language
            ).strip()
            compute = time.perf_counter() - started
            decoded = len(prepared.audio) / rate if rate else 0.0
            self.result = EarlyResult(text, compute, decoded)
        except Exception as err:  # noqa: BLE001 - discard and decode normally
            self.note_reason(REASON_FAILED)
            self._log_failure(err)

    def _log_failure(self, err: Exception) -> None:
        if self.cancelled.is_set() or _is_aborted(err):
            return
        _LOGGER.warning(
            "early decode failed; decoding normally at the end", exc_info=err
        )


@dataclass
class PreparedAudio:
    """Trimmed, pause-cut audio and the buffer range it came from."""

    audio: np.ndarray
    start: int
    end: int


def prepare_audio(
    samples: np.ndarray,
    rate: int,
    speech_start: float | None,
    speech_end: float | None,
    pause_cutter: PauseCutter | None,
    *,
    trim_head: bool = True,
    trim_tail: bool = True,
) -> PreparedAudio:
    """Apply silence trimming and pause cutting exactly as the normal decode.

    Section mode turns off the tail trim (so audio up to the slice boundary is
    decoded here and never lost) and the head trim for slices after the first.
    """
    if trim_head or trim_tail:
        trimmed_start, trimmed_end = trim_silence(
            samples, rate, speech_start, speech_end
        )
        start = trimmed_start if trim_head else 0
        end = trimmed_end if trim_tail else len(samples)
    else:
        start, end = 0, len(samples)
    audio = samples
    if start > 0 or end < len(samples):
        audio = samples[start:end]
    if pause_cutter is not None:
        cut = pause_cutter.cut(audio, rate)
        if cut is not audio:
            audio = cut
    return PreparedAudio(audio, start, end)


def _is_aborted(error: BaseException) -> bool:
    return any(cls.__name__ == "Aborted" for cls in type(error).__mro__)


class EarlyDecoder:
    """Server-wide coordinator for early decode attempts."""

    def __init__(self, transcriber: Transcriber, lock: asyncio.Lock) -> None:
        self._transcriber = transcriber
        self._lock = lock
        self._attempts: set[EarlyAttempt] = set()
        self._holder: EarlyAttempt | None = None
        self._real_waiters = 0

    def _eligible(self, owner: object) -> bool:
        if self._real_waiters > 0:
            return False
        if not self._lock.locked():
            for attempt in self._attempts:
                if not attempt.cancelled.is_set() and not attempt.committed:
                    return False
                if attempt.committed and attempt.owner is not owner:
                    return False
            return True
        holder = self._holder
        if holder is not None and holder.owner is owner and holder.cancelled.is_set():
            return True
        # Section decode: queue the next section behind this command's own
        # kept sections; another connection must not start speculative work.
        live = [
            attempt
            for attempt in self._attempts
            if attempt.task is None or not attempt.task.done()
        ]
        if not live:
            return False
        return all(
            attempt.owner is owner and (attempt.committed or attempt.cancelled.is_set())
            for attempt in live
        )

    def start(
        self,
        *,
        owner: object,
        pcm: bytes,
        rate: int,
        width: int,
        channels: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        language: str,
        pause_cutter: PauseCutter | None,
        base_sample: int = 0,
        lead_samples: int = 0,
        trim_head: bool = True,
        trim_tail: bool = True,
        section_start_seconds: float | None = None,
        paused_ms: int | None = None,
    ) -> EarlyAttempt | None:
        if not self._eligible(owner):
            _LOGGER.debug("early decode not started: decode lock busy")
            return None
        attempt = self._make_attempt(
            owner=owner,
            pcm=pcm,
            rate=rate,
            width=width,
            channels=channels,
            speech_start_seconds=speech_start_seconds,
            speech_end_seconds=speech_end_seconds,
            language=language,
            pause_cutter=pause_cutter,
            base_sample=base_sample,
            lead_samples=lead_samples,
            trim_head=trim_head,
            trim_tail=trim_tail,
            section_start_seconds=section_start_seconds,
            paused_ms=paused_ms,
        )
        self._attempts.add(attempt)
        attempt.task = asyncio.get_running_loop().create_task(self._run(attempt))
        attempt.task.add_done_callback(lambda task: self._attempt_done(attempt, task))
        return attempt

    def _make_attempt(
        self,
        *,
        owner: object,
        pcm: bytes,
        rate: int,
        width: int,
        channels: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        language: str,
        pause_cutter: PauseCutter | None,
        base_sample: int,
        lead_samples: int = 0,
        trim_head: bool,
        trim_tail: bool,
        section_start_seconds: float | None,
        paused_ms: int | None,
        final: bool = False,
    ) -> EarlyAttempt:
        return EarlyAttempt(
            owner=owner,
            decoder=self,
            pcm=pcm,
            rate=rate,
            width=width,
            channels=channels,
            speech_start_seconds=speech_start_seconds,
            speech_end_seconds=speech_end_seconds,
            language=language,
            pause_cutter=pause_cutter,
            base_sample=base_sample,
            lead_samples=lead_samples,
            trim_head=trim_head,
            trim_tail=trim_tail,
            section_start_seconds=section_start_seconds,
            paused_ms=paused_ms,
            final=final,
        )

    def start_final(
        self,
        *,
        owner: object,
        pcm: bytes,
        rate: int,
        width: int,
        channels: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        language: str,
        pause_cutter: PauseCutter | None,
        base_sample: int = 0,
        lead_samples: int = 0,
        trim_head: bool = True,
        trim_tail: bool = True,
        section_start_seconds: float | None = None,
        paused_ms: int | None = None,
    ) -> EarlyAttempt:
        """Start the decode for a detected end: always runs, never skipped.

        No eligibility test and no attempt limit.  It is committed from the
        start, preempts uncommitted speculative attempts and counts as a real
        waiter (blocking new speculative starts) until it holds the lock or
        ends.  Transcribers without ``cancel()`` are fine: a cancelled one
        runs out and its result is ignored.
        """
        attempt = self._make_attempt(
            owner=owner,
            pcm=pcm,
            rate=rate,
            width=width,
            channels=channels,
            speech_start_seconds=speech_start_seconds,
            speech_end_seconds=speech_end_seconds,
            language=language,
            pause_cutter=pause_cutter,
            base_sample=base_sample,
            lead_samples=lead_samples,
            trim_head=trim_head,
            trim_tail=trim_tail,
            section_start_seconds=section_start_seconds,
            paused_ms=paused_ms,
            final=True,
        )
        attempt.committed = True
        self._attempts.add(attempt)
        self.begin_wait()
        try:
            self.preempt()
            attempt.task = asyncio.get_running_loop().create_task(self._run(attempt))
        except BaseException:
            self._attempts.discard(attempt)
            self.end_wait()
            raise
        attempt.task.add_done_callback(lambda task: self._attempt_done(attempt, task))
        return attempt

    async def _run(self, attempt: EarlyAttempt) -> None:
        counted = attempt.final
        try:
            try:
                async with self._lock:
                    if counted:
                        self.end_wait()
                        counted = False
                    if attempt.cancelled.is_set():
                        return
                    attempt.holds_lock = True
                    self._holder = attempt
                    try:
                        await asyncio.to_thread(attempt._worker)
                    finally:
                        attempt.stop_cancel_timer()
                        attempt.holds_lock = False
                        if self._holder is attempt:
                            self._holder = None
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001 - a broken attempt is discarded
                attempt.note_reason(REASON_FAILED)
                if not attempt.cancelled.is_set() and not _is_aborted(err):
                    _LOGGER.warning(
                        "early decode failed; decoding normally at the end",
                        exc_info=err,
                    )
                attempt.result = None
        finally:
            if counted:
                self.end_wait()

    def _attempt_done(self, attempt: EarlyAttempt, task: asyncio.Task) -> None:
        self._attempts.discard(attempt)
        attempt.stop_cancel_timer()
        if not task.cancelled():
            task.exception()  # retrieved here: the awaiter may be gone

    def cancel(self, attempt: EarlyAttempt | None, reason: str | None = None) -> None:
        """Idempotently abort an attempt (event-loop side)."""
        if attempt is None:
            return
        attempt.note_reason(reason)
        attempt.worker_cancel()
        task = attempt.task
        if task is None or task.done():
            attempt.stop_cancel_timer()
            return
        if not attempt.holds_lock:
            # Still queued: no worker runs; it sees the flag when it gets the lock.
            return
        self._call_cancel(attempt)
        self._schedule_cancel(attempt)

    def preempt(self) -> None:
        """Cancel every attempt that is not committed to being used."""
        for attempt in list(self._attempts):
            if not attempt.committed:
                self.cancel(attempt, REASON_PREEMPTED)

    def cancel_owner(self, owner: object, reason: str | None = None) -> None:
        """Cancel every attempt of this owner, kept sections included."""
        for attempt in list(self._attempts):
            if attempt.owner is owner:
                self.cancel(attempt, reason)

    def begin_wait(self) -> None:
        self._real_waiters += 1

    def end_wait(self) -> None:
        self._real_waiters -= 1

    def _call_cancel(self, attempt: EarlyAttempt) -> None:
        cancel = getattr(self._transcriber, "cancel", None)
        if not callable(cancel):
            return
        try:
            cancel()
        except Exception:  # noqa: BLE001 - retried until the worker ends
            _LOGGER.debug("transcriber cancel failed", exc_info=True)

    def _schedule_cancel(self, attempt: EarlyAttempt) -> None:
        if attempt._cancel_handle is not None:
            return
        if not callable(getattr(self._transcriber, "cancel", None)):
            return  # nothing to call: the worker runs out and its result is ignored
        attempt._cancel_handle = asyncio.get_running_loop().call_later(
            CANCEL_RETRY_SECONDS, self._retry_cancel, attempt
        )

    def _retry_cancel(self, attempt: EarlyAttempt) -> None:
        attempt._cancel_handle = None
        task = attempt.task
        if task is None or task.done() or not attempt.holds_lock:
            return
        self._call_cancel(attempt)
        if task is not None and not task.done() and attempt.holds_lock:
            self._schedule_cancel(attempt)
