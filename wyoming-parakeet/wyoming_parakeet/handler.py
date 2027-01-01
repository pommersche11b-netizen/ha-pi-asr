"""Wyoming protocol ASR handler that wraps the Parakeet recognizer.

One handler instance is created per TCP connection.  Audio is buffered between
``audio-start`` and ``audio-stop`` and decoded as one batch: Parakeet is a
non-streaming model.  End of speech comes either from the client (Home
Assistant's own VAD, then ``audio-stop``) or, with ``--vad``, from Silero VAD
here: ``voice-started`` / ``voice-stopped`` are sent and the transcript goes
out as soon as the speaker falls silent.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncEventHandler
from wyoming.vad import VoiceStarted, VoiceStopped

from . import __version__
from .audio import pcm_to_float32
from .diag import (
    NO_SIGNAL_DBFS,
    ArrivalStats,
    Diagnosis,
    diagnose,
    loudest_frame_dbfs,
)
from .early import (
    COVERAGE_TOLERANCE_SECONDS,
    REASON_FAILED,
    REASON_NO_PAUSE,
    REASON_NO_TIME,
    REASON_SECTION_FAILED,
    REASON_START_NOT_COVERED,
    REASON_TAIL_SPEECH,
    REASON_TALKED_ON,
    TAIL_CHECK_SECONDS,
    EarlyAttempt,
    EarlyDecoder,
    EarlyResult,
    SectionSettings,
    prepare_audio,
    silence_too_short,
)
from .join import join_overlapping
from .models import get_variant, model_display_name, resolve_language
from .pauses import PauseCutter
from .protocols import StreamSession, Transcriber
from .recordings import Recorder
from .status import DecodeSpeed
from .trim import TAIL_PAD_SECONDS, trim_silence
from .vad import (
    EARLY_SILENCE_SECONDS,
    MIN_SPEECH_SECONDS,
    VAD_SAMPLE_RATE,
    Endpointer,
    PauseWatcher,
    VadPool,
    silence_for,
)
from .voicelock import VoiceLock

_LOGGER = logging.getLogger(__name__)

PROGRAM_NAME = "parakeet-onnx"
PROGRAM_DESCRIPTION = "Parakeet / Canary / Cohere speech-to-text (sherpa-onnx)"


def _join_overlaps(pieces: list[tuple[str, int]], rate: int) -> str:
    """Join (text, lead_samples) pieces, dropping words repeated by the overlap."""
    text = ""
    previous_empty = False
    for part, lead in pieces:
        if not part:
            previous_empty = True
            continue
        if not text:
            text = part
        elif lead > 0 and not previous_empty:
            text = join_overlapping(text, part, lead / rate if rate else 0.0)
        else:
            text = f"{text} {part}"
        previous_empty = False
    return text


_PROGRAM_URL = "https://github.com/k2-fsa/sherpa-onnx"


def _early_discard_summary(
    attempts: list[EarlyAttempt],
    used: EarlyAttempt | set[EarlyAttempt] | list[EarlyAttempt] | None,
) -> str:
    """Log text for the early starts that were discarded in this command."""
    if used is None:
        skip: list[EarlyAttempt] = []
    elif isinstance(used, (set, frozenset, list, tuple)):
        skip = list(used)
    else:
        skip = [used]
    reasons = [
        attempt.reason or REASON_FAILED
        for attempt in attempts
        if all(attempt is not item for item in skip)
    ]
    if not reasons:
        return ""
    parts = [
        f"{count}x {reason}" if count > 1 else reason
        for reason, count in Counter(reasons).most_common()
    ]
    starts = "start" if len(reasons) == 1 else "starts"
    return f"{len(reasons)} early {starts} discarded ({', '.join(parts)})"


#: With server-side VAD, give up if nobody starts speaking within this many
#: seconds of *audio* that actually arrived.  Audio seconds, not wall time: a
#: throttled client must never have speech in flight cut off by a clock.
NO_SPEECH_SECONDS = 8.0

#: Slow-client compatibility (opt-in).  Audio seconds that arrive per wall
#: second; below this a stream counts as throttled.
SLOW_FACTOR = 0.5
#: Judge the arrival rate only after this much wall time, so Home Assistant's
#: short pre-roll burst cannot look like a slow client.
SLOW_DETECT_SECONDS = 1.5
#: Default for a detected slow stream: it ends after this many seconds of received
#: audio, or after this many wall seconds without a chunk.  One value for both.
SLOW_CLIENT_SECONDS = 3.0
#: Leave slow mode again once delivery recovers to this rate (hysteresis).
SLOW_RECOVER_FACTOR = 0.7
#: A slow stream with no detected speech is ended after this much wall time,
#: once at least the minimum audio arrived (quiet speech may still be there).
SLOW_NO_SPEECH_WALL = 10.0
SLOW_NO_SPEECH_AUDIO = 2.0
#: Every stream ends after this many wall seconds without a chunk.
IDLE_SECONDS = 10.0
#: Streaming models are fed in batches of at least this many seconds, so each
#: worker call has enough audio to be worth the hand-off.
STREAM_BATCH_SECONDS = 0.16


@dataclass
class _Result:
    """Outcome of one batch decode, kept until the recording is saved."""

    text: str
    outcome: str
    samples: np.ndarray | None = None
    rate: int = 0
    diagnosis: Diagnosis | None = None


@dataclass
class _Ending:
    """A detected end whose transcript is still being decoded.

    The command stays open: audio keeps arriving and the endpointer keeps
    scoring, so speech that comes back before the text is sent resumes the
    command instead.  The stop values are restored when the end is answered.
    """

    #: Bytes of ``_pcm`` up to the detected end.
    stop_bytes: int
    #: Endpointer stop position (VAD samples) to restore for voice-stopped.
    stopped_at: int | None
    #: ``perf_counter()`` at the stop (for the "saved" figure).
    wall: float
    #: Frozen copy of the arrival stats at the stop.
    arrival: ArrivalStats
    #: The attempt whose text answers this end.
    attempt: EarlyAttempt
    stream_id: int
    #: Watcher resumed time deferred while ending, if it fired first.
    watcher_resumed_ms: int | None = None


def build_info(
    version: str = __version__, variant: str = "tdt-int8", vad: bool = False
) -> Info:
    """Describe the service the way Home Assistant expects."""
    spec = get_variant(variant)
    return Info(
        asr=[
            AsrProgram(
                name=PROGRAM_NAME,
                description=PROGRAM_DESCRIPTION,
                attribution=Attribution(name="k2-fsa sherpa-onnx", url=_PROGRAM_URL),
                installed=True,
                version=version,
                models=[
                    AsrModel(
                        name=model_display_name(variant),
                        description=f"{spec.model_name} ({variant})",
                        attribution=Attribution(name=spec.vendor, url=spec.model_url),
                        installed=True,
                        languages=list(spec.languages),
                        version=spec.model_version,
                    )
                ],
                supports_transcript_streaming=False,
                requires_external_vad=not vad,
            )
        ]
    )


class ParakeetAsrHandler(AsyncEventHandler):
    """Buffer Wyoming audio, decode on ``audio-stop``, reply with a transcript."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        transcriber: Transcriber,
        *,
        max_seconds: float = 30.0,
        language: str = "en",
        variant: str = "tdt-int8",
        version: str = __version__,
        lock: asyncio.Lock | None = None,
        vad_pool: VadPool | None = None,
        pause_cutter: PauseCutter | None = None,
        no_speech_seconds: float = NO_SPEECH_SECONDS,
        voice_lock: VoiceLock | None = None,
        recorder: Recorder | None = None,
        slow_client: bool = False,
        slow_client_seconds: float | None = None,
        idle_seconds: float = IDLE_SECONDS,
        speed: DecodeSpeed | None = None,
        early_decoder: EarlyDecoder | None = None,
        section_decode: bool = False,
        section_settings: SectionSettings | None = None,
        resume_listening: bool = False,
        early_decode: bool | None = None,
    ) -> None:
        super().__init__(reader, writer)
        self._transcriber = transcriber
        self._early_decoder = early_decoder
        # Resume listening needs an EarlyDecoder for its final attempts even
        # when no speculative early decode is wanted.
        self._resume_listening = bool(resume_listening)
        if early_decode is None:
            early_enabled = early_decoder is not None
        else:
            early_enabled = bool(early_decode and early_decoder is not None)
        self._early_decode = early_enabled
        # Section decode extends early decode: keeps long early sections.
        self._section_decode = bool(
            section_decode and early_decoder is not None and early_enabled
        )
        self._sections = section_settings or SectionSettings()
        self._max_seconds = max_seconds
        self._language = language
        self._variant = variant
        self._version = version
        # Shared across every connection: one 4-thread decode at a time.
        self._lock = lock if lock is not None else asyncio.Lock()

        self._pcm = bytearray()
        self._rate = 0
        self._width = 2
        self._channels = 1
        self._have_format = False
        self._too_long = False
        self._requested_language: str | None = None

        self._speed = speed if speed is not None else DecodeSpeed()
        self._voice_lock = voice_lock
        self._recorder = recorder
        self._arrival = ArrivalStats()
        self._stream: StreamSession | None = None  # streaming models only
        self._stream_carry = b""
        self._stream_seconds = 0.0  # compute spent decoding while audio arrived
        self._vad_pool = vad_pool
        self._pause_cutter = pause_cutter
        self._no_speech_seconds = no_speech_seconds
        self._silence_seconds: float | None = None
        self._endpointer: Endpointer | None = None
        self._watcher: PauseWatcher | None = None
        self._early_attempt: EarlyAttempt | None = None
        self._early_attempts: list[EarlyAttempt] = []  # early attempts in this command
        # Kept sections of this command (early attempts that finished a piece).
        self._early_sections: list[EarlyAttempt] = []
        # Absolute sample boundary where the next section starts.
        self._section_boundary = 0
        self._attempts_since_section = 0
        self._answered = False
        self._ending: _Ending | None = None
        self._resumes = 0  # times speech went on after a detected end
        self._vad_carry = b""  # partial PCM frame left over from the last chunk
        self._clock_ms: int | None = None  # client timestamp of the first chunk
        self._start_ms: int | None = None  # audio-start timestamp, as a fallback
        # Wall time the current recording was opened; used to report how long a
        # recording with no audio waited before it was ended.
        self._opened_at: float | None = None
        # Whether this stream ever delivered audio bytes, even if a later trim
        # or cut left the buffer empty.
        self._received_audio = False
        self._delivery: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task[None]] = set()  # keeps guard tasks alive
        # Worker-thread calls (decode, streaming feed), queued or running.  A
        # worker thread cannot be interrupted, so a running one is never
        # cancelled: it keeps _lock until its thread returns, even when the
        # coroutine that awaited it was cancelled.  A queued one is cancelled
        # by disconnect().
        self._workers: set[asyncio.Task] = set()
        self._running: set[asyncio.Task] = set()  # workers inside their thread
        # Bumped by every _reset, so a timer that fired for an old stream cannot
        # answer the stream that replaced it.
        self._stream_id = 0
        # Bumped by every arm and cancel of the gap guard, so a callback that was
        # already queued when a chunk re-armed it cannot answer either.
        self._guard_seq = 0
        # The gap guard is opt-in: it ends a command for clients that stream far
        # below real time, and must not change it for everyone else.
        self._slow_client = slow_client
        self._slow_seconds = (
            slow_client_seconds
            if slow_client_seconds is not None
            else SLOW_CLIENT_SECONDS
        )
        self._slow = False  # this stream's audio has been seen to arrive slowly
        self._idle_seconds = idle_seconds
        # Background recording saves: kept alive across disconnect, never
        # cancelled, and never holding the decode lock.
        self._saves: set[asyncio.Task] = set()
        # One lock per connection.  handle_event holds it for a whole event, and
        # every timer callback takes it before touching state: a timer that fires
        # while an answer is waiting on a write or a decode can then never reset,
        # answer or buffer into the stream that followed.
        self._conn_lock = asyncio.Lock()
        self._closed = False
        if vad_pool is not None and slow_client:
            _LOGGER.debug(
                "slow client mode: streams below %.1fx real time end after "
                "%.1f s of audio or %.1f s without a chunk",
                SLOW_FACTOR,
                self._slow_seconds,
                self._slow_seconds,
            )

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    async def handle_event(self, event: Event) -> bool:
        async with self._conn_lock:
            try:
                return await self._handle_event(event)
            finally:
                if self._closed and not self._workers:
                    self._release_vad()

    async def _handle_event(self, event: Event) -> bool:
        if self._closed:
            return True
        if event.type == "describe":
            info_event = build_info(
                self._version, self._variant, vad=self._vad_pool is not None
            ).event()
            _LOGGER.debug("sending info: %s", info_event.data)
            await self.write_event(info_event)
            return True

        if event.type == "transcribe":
            if self._ending is not None:
                await self._answer_locked(None)
            await self._abandon_voice()
            self._reset()
            data = event.data or {}
            self._requested_language = data.get("language")
            self._answered = False
            if self._vad_pool is not None:
                self._silence_seconds = silence_for(
                    data.get("vad_sensitivity"), self._vad_pool.silence_seconds
                )
            _LOGGER.debug(
                "transcribe requested (language=%s)", self._requested_language
            )
            return True

        if event.type == "audio-start":
            audio_start = AudioStart.from_event(event)
            if self._ending is not None:
                await self._answer_locked(None)
            await self._abandon_voice()
            self._reset()
            rate = audio_start.rate or 16000
            width = audio_start.width or 2
            channels = audio_start.channels or 1
            self._answered = False
            if not (8000 <= rate <= 96000 and width in (2, 4) and 1 <= channels <= 8):
                _LOGGER.warning(
                    "unsupported audio format rate=%s width=%s channels=%s; "
                    "ending the stream with an empty transcript",
                    rate,
                    width,
                    channels,
                )
                # Buffer nothing and take no detector or stream session: the
                # stream is over before it began, and the next command works.
                await self._answer_locked("")
                return True
            self._rate = rate
            self._width = width
            self._channels = channels
            self._have_format = True
            self._opened_at = time.monotonic()
            self._start_ms = audio_start.timestamp
            prepare = getattr(self._transcriber, "prepare", None)
            if prepare is not None:
                try:
                    prepare()
                except Exception:  # noqa: BLE001 - must never affect the command
                    _LOGGER.debug("transcriber prepare failed", exc_info=True)
            start_stream = getattr(self._transcriber, "start_stream", None)
            if start_stream is not None:
                try:
                    self._stream = await self._run_worker(start_stream)
                except Exception:  # noqa: BLE001 - fall back to one decode at the end
                    _LOGGER.exception("no streaming session; decoding at the end")
                    self._stream = None
            await self._start_vad()
            if (self._rate, self._width, self._channels) != (16000, 2, 1):
                _LOGGER.warning(
                    "unusual audio format rate=%s width=%s channels=%s "
                    "(HA sends 16000/2/1)",
                    self._rate,
                    self._width,
                    self._channels,
                )
            self._arm_delivery_guard()
            return True

        if event.type == "audio-chunk":
            if self._too_long or self._answered:
                return True
            if not self._have_format:
                _LOGGER.debug("audio-chunk before audio-start; ignoring")
                return True

            chunk = AudioChunk.from_event(event)
            incoming = chunk.audio
            if not incoming:
                # A 0-byte chunk is not a sign of life: it must not cancel or
                # re-arm the idle guard.
                return True
            # A chunk is a sign of life: drop the gap timer before any await, so
            # it cannot fire for audio that has already arrived.
            self._cancel_delivery()
            frame_bytes = self._rate * self._width * self._channels
            limit = self._max_bytes()
            # Judged once per chunk: this chunk may itself end slow mode, but a
            # chunk cut at the slow limit has to be answered as such.
            slow_cap = self._slow
            if slow_cap:
                slow_limit = (
                    int(self._slow_seconds * self._rate) * self._width * self._channels
                )
                limit = min(limit, slow_limit)
            # Keep every byte that still fits.  The limit is a whole number of
            # frames, so a full buffer always ends on a sample boundary even when
            # the client's chunks do not (a 1001-byte chunk leaves half a frame).
            room = max(limit - len(self._pcm), 0)
            # Slice before the bytes reach the buffer or the stream, so an
            # oversized chunk can never grow either past the cap.
            audio = incoming[:room]
            capped = len(audio) < len(incoming)
            if capped:
                # Set before any await: the no-speech branch in _run_vad must not
                # replace the cap's "transcribe what arrived" with an empty answer.
                self._too_long = True
            kept_seconds = (
                (len(self._pcm) + len(audio)) / frame_bytes if frame_bytes else 0.0
            )

            if audio:
                # Only kept audio is arrival: a chunk that is entirely discarded
                # past the cap must not count as a chunk or start the clock.
                self._arrival.chunk(len(audio) / frame_bytes if frame_bytes else 0.0)
                self._observe_delivery()
                if self._clock_ms is None:
                    self._clock_ms = (
                        chunk.timestamp
                        if chunk.timestamp is not None
                        else (self._start_ms or 0)
                    )
                self._pcm.extend(audio)
                self._received_audio = True

                if self._stream is not None:
                    # Same (capped) audio as the buffer: the streaming decode must
                    # see exactly what the endpointer and the batch decode see.
                    await self._feed_stream(audio)
                if self._closed:
                    return True
                if self._endpointer is not None:
                    # The capped audio is still part of the command, so the
                    # detector has to score it before the stream ends.  Any
                    # voice-stopped it finds answers first and _answer_locked is
                    # idempotent, so this cannot produce a second transcript.
                    await self._run_vad(audio)

            if self._closed or self._answered:
                return True
            if capped and slow_cap and limit < self._max_bytes():
                _LOGGER.info(
                    "slow client reached %.1f audio seconds; transcribing",
                    self._slow_seconds,
                )
                await self._answer_locked(None)
                return True
            if capped:
                _LOGGER.warning(
                    "audio reached max_seconds=%s (%.2fs kept); %s",
                    self._max_seconds,
                    kept_seconds,
                    "transcribing what arrived"
                    if self._vad_pool is not None
                    else "the rest is ignored until audio-stop",
                )
                # Stop the wall clock at the cap: later chunks are discarded and
                # must not stretch the "in N s wall" of this command.
                self._arrival.freeze()
                if self._vad_pool is not None and not self._answered:
                    # The client may never send audio-stop; answer now.
                    await self._answer_locked(None)
                elif not self._answered:
                    # Without VAD the stream waits for audio-stop; the idle
                    # guard still ends it if that never comes.
                    self._arm_delivery_guard()
                return True

            if (
                self._slow
                and self._endpointer is not None
                and not self._endpointer.heard_speech
                and self._arrival.wall_seconds() >= SLOW_NO_SPEECH_WALL
                and self._arrival.received_seconds >= SLOW_NO_SPEECH_AUDIO
            ):
                _LOGGER.info(
                    "slow stream: no speech in %.1f s wall (%.1f s audio); "
                    "transcribing what arrived",
                    self._arrival.wall_seconds(),
                    self._arrival.received_seconds,
                )
                await self._answer_locked(None)
                return True
            if (
                self._slow
                and frame_bytes > 0
                and len(self._pcm) / frame_bytes >= self._slow_seconds
            ):
                _LOGGER.info(
                    "slow client reached %.1f audio seconds; transcribing",
                    self._slow_seconds,
                )
                await self._answer_locked(None)
                return True
            self._arm_delivery_guard()
            return True

        if event.type == "audio-stop":
            if self._answered:
                self._reset()
                return True
            await self._answer_locked(None)
            return True

        _LOGGER.debug("ignoring unsupported event type: %s", event.type)
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def disconnect(self) -> None:
        # Everything that could still write has to be stopped before the writer
        # is closed underneath us: the timers, then the answer tasks (which may
        # be mid-write), then anything the endpointer still holds.
        self._closed = True
        self._clear_ending(REASON_NO_PAUSE)
        self._cancel_early(REASON_NO_PAUSE)
        if self._early_decoder is not None:
            # Kept sections detached by a running _finish are still this
            # owner's work and must stop too.
            self._early_decoder.cancel_owner(self, REASON_NO_PAUSE)
        self._cancel_timers()
        for task in list(self._tasks):
            task.cancel()
        # A worker thread cannot be interrupted, and cancelling it would release
        # _lock while the thread is still decoding, so a running worker is left
        # alone (_closed stops every write it would make afterwards).  A worker
        # that is only queued on the lock has no thread yet and is cancelled.
        queued = self._workers - self._running
        for task in queued:
            task.cancel()
        if not self._workers - queued:
            async with self._conn_lock:
                self._release_vad()

    async def _emit(self, event: Event) -> bool:
        """Write one event unless the connection is gone; False means gone."""
        if self._closed:
            return False
        await self.write_event(event)
        return True

    async def _run_worker(self, call, *args, **kwargs):
        """Run a blocking decoder call in a thread that owns the shared lock.

        The lock is owned by a task of ours rather than by the calling coroutine:
        asyncio cannot interrupt a worker thread, so a cancellation at the await
        must not release the lock while the thread is still inside the
        recognizer.  The task is shielded here; only disconnect() cancels it,
        and only while it is still queued on the lock.
        """
        task = asyncio.ensure_future(self._locked_thread(call, *args, **kwargs))
        self._workers.add(task)
        task.add_done_callback(self._worker_done)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # The caller is gone but a running decode still finishes: keep its
            # recording, it is the one that explains the abandoned command.
            task.add_done_callback(self._save_abandoned)
            raise

    def _save_abandoned(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        result = task.result()
        if isinstance(result, _Result):
            self._schedule_save(result)

    async def _locked_thread(self, call, *args, **kwargs):
        early = self._early_decoder
        if early is not None:
            early.begin_wait()
            early.preempt()
        try:
            waited = self._lock.locked()
            async with self._lock:
                if self._closed:
                    raise asyncio.CancelledError
                if waited and self._client_gone():
                    _LOGGER.debug(
                        "client disconnected while waiting to decode; dropping"
                    )
                    raise asyncio.CancelledError
                task = asyncio.current_task()
                self._running.add(task)
                try:
                    return await asyncio.to_thread(call, *args, **kwargs)
                finally:
                    self._running.discard(task)
        finally:
            if early is not None:
                early.end_wait()

    def _client_gone(self) -> bool:
        """Best-effort check that a queued client already closed its socket."""
        reader = getattr(self, "reader", None)
        writer = getattr(self, "writer", None)
        at_eof = getattr(reader, "at_eof", None)
        if callable(at_eof) and at_eof():
            return True
        is_closing = getattr(writer, "is_closing", None)
        return bool(callable(is_closing) and is_closing())

    def _worker_done(self, task: asyncio.Task) -> None:
        self._workers.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved here: the awaiting coroutine may be gone
        # A disconnect that landed while this worker ran could not wait for the
        # connection lock; hand the detector back once nothing else is using it.
        if self._closed and not self._workers and not self._conn_lock.locked():
            self._release_vad()

    async def _answer(
        self,
        text: str | None,
        *,
        stream_id: int | None = None,
        guard_seq: int | None = None,
    ) -> None:
        """Take the connection for one answer and send it (timer-safe entry)."""
        async with self._conn_lock:
            await self._answer_locked(text, stream_id=stream_id, guard_seq=guard_seq)

    async def _answer_locked(
        self,
        text: str | None,
        *,
        stream_id: int | None = None,
        guard_seq: int | None = None,
    ) -> None:
        """Send the one transcript for this stream; ``None`` means decode now.

        Must be called with ``_conn_lock`` held.  ``stream_id`` and ``guard_seq``
        are passed by timer callbacks: a timer armed for an earlier stream, or
        for a guard that a chunk has since re-armed, must not answer.  The checks
        happen here, after the lock is held, because the timer may have fired
        while an earlier event was still yielding on a write or a decode.
        """
        if self._closed:
            # A disconnect may have landed while a worker was still running; the
            # detector must go back to the pool either way.
            self._release_vad()
            return
        if stream_id is not None and stream_id != self._stream_id:
            return
        if guard_seq is not None and guard_seq != self._guard_seq:
            return
        if self._answered:
            return
        self._answered = True
        self._cancel_timers()
        ending = self._ending
        ending_wall: float | None = None
        held_stop_ms: int | None = None
        if ending is not None:
            self._ending = None
            if text is None:
                # Restore the detected end: every path that answers while
                # ending (commit, audio-stop, max_seconds, idle guard) uses it.
                ending_wall = ending.wall
                if ending.stop_bytes < len(self._pcm):
                    del self._pcm[ending.stop_bytes :]
                if self._endpointer is not None:
                    self._endpointer.restore_stop(ending.stopped_at)
                self._arrival = ending.arrival
                held_stop_ms = (ending.stopped_at or 0) * 1000 // VAD_SAMPLE_RATE
            elif self._early_decoder is not None:
                self._early_decoder.cancel(ending.attempt, REASON_NO_PAUSE)
        if text is not None:
            self._cancel_early(REASON_NO_PAUSE)
        # Freeze before the first write or the decode: "in N s wall" must describe
        # how the audio arrived, not how long it then took to answer.
        self._arrival.freeze()
        endpointer = self._endpointer
        # Read these before the detector goes back to the pool (finally below).
        heard_speech = bool(endpointer is not None and endpointer.heard_speech)
        speech_start_seconds = (
            endpointer.speech_start_seconds if endpointer is not None else None
        )
        speech_end_seconds = (
            endpointer.speech_end_seconds if endpointer is not None else None
        )
        try:
            if held_stop_ms is not None:
                await self._emit(
                    VoiceStopped(timestamp=self._stamp(held_stop_ms)).event()
                )
            elif endpointer is not None and endpointer.in_voice:
                await self._emit(
                    VoiceStopped(
                        timestamp=self._stamp(int(endpointer.seconds * 1000))
                    ).event()
                )
        finally:
            # Whatever happens to the write, the detector must go back to the
            # pool: a closed socket must not also leak one endpointer per command.
            self._release_vad()
        if self._closed:
            self._reset()
            return
        self._silence_seconds = None  # a bare audio-start next uses the default
        language = resolve_language(self._variant, self._requested_language)
        self._requested_language = None  # do not leak it into the next stream
        result: _Result | None = None
        if text is None:
            result = await self._finish(
                language,
                speech_start_seconds=speech_start_seconds,
                speech_end_seconds=speech_end_seconds,
                heard_speech=heard_speech,
                ended_at=ending_wall,
            )
            text = result.text
        else:
            if text == "" and self._pcm:
                # An empty answer that still has audio gets the same diagnosis,
                # log lines and recording as a decoded one.
                result = await self._empty_audio_result()
            self._reset()
        if self._closed:
            if result is not None:
                self._schedule_save(result)
            return
        try:
            await self._emit(Transcript(text=text, language=language).event())
        finally:
            # Saved afterwards and off the lock: a slow disk or a failed write
            # must not hold up the answer or lose the recording.
            if result is not None:
                self._schedule_save(result)

    async def _abandon_voice(self) -> None:
        """Close an open voice-started when a new command replaces the stream."""
        endpointer = self._endpointer
        self._clear_ending(REASON_NO_PAUSE)
        self._cancel_early(REASON_NO_PAUSE)
        self._cancel_timers()
        try:
            if endpointer is not None and endpointer.in_voice:
                await self._emit(
                    VoiceStopped(
                        timestamp=self._stamp(int(endpointer.seconds * 1000))
                    ).event()
                )
        finally:
            self._release_vad()

    async def _start_vad(self) -> None:
        self._release_vad()
        if self._vad_pool is None:
            return
        if self._width not in (2, 4):
            _LOGGER.warning(
                "VAD cannot read %d-byte samples; only max_seconds ends this stream",
                self._width,
            )
            return
        want_watcher = self._early_decode and self._early_decoder is not None
        task = asyncio.ensure_future(
            asyncio.to_thread(
                self._acquire_vad,
                self._silence_seconds,
                want_watcher,
                self._resume_listening,
            )
        )
        try:
            self._endpointer, self._watcher = await asyncio.shield(task)
        except asyncio.CancelledError:
            # The thread cannot be stopped; hand its detectors back when it ends.
            task.add_done_callback(self._discard_acquired)
            raise

    def _acquire_vad(
        self, silence_seconds: float | None, want_watcher: bool, hold: bool
    ) -> tuple[Endpointer, PauseWatcher | None]:
        if hold:
            endpointer = self._vad_pool.acquire(silence_seconds, hold=True)
        else:
            endpointer = self._vad_pool.acquire(silence_seconds)
        if not want_watcher:
            return endpointer, None
        try:
            watcher = self._vad_pool.acquire_watcher()
        except BaseException:
            self._vad_pool.release(endpointer)
            raise
        return endpointer, watcher

    def _discard_acquired(self, task: asyncio.Future) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        if self._vad_pool is not None:
            endpointer, watcher = task.result()
            self._vad_pool.release(endpointer)
            if watcher is not None:
                self._vad_pool.release_watcher(watcher)

    def _release_vad(self) -> None:
        if self._endpointer is not None and self._vad_pool is not None:
            self._vad_pool.release(self._endpointer)
        if self._watcher is not None and self._vad_pool is not None:
            self._vad_pool.release_watcher(self._watcher)
        self._endpointer = None
        self._watcher = None

    def _cancel_early_attempt(self, reason: str) -> None:
        attempt = self._early_attempt
        self._early_attempt = None
        if attempt is not None and self._early_decoder is not None:
            self._early_decoder.cancel(attempt, reason)

    def _clear_ending(self, reason: str | None = None) -> None:
        ending = self._ending
        if ending is None:
            return
        self._ending = None
        if reason is not None and self._early_decoder is not None:
            self._early_decoder.cancel(ending.attempt, reason)

    def _cancel_early(self, reason: str) -> None:
        self._cancel_early_attempt(reason)
        sections = self._early_sections
        self._early_sections = []
        if self._early_decoder is not None:
            for section in sections:
                self._early_decoder.cancel(section, reason)

    def _cancel_timers(self) -> None:
        self._cancel_delivery()

    def _max_bytes(self) -> int:
        """Largest whole frame count allowed by ``max_seconds``, in bytes."""
        frame = self._width * self._channels
        if frame <= 0 or self._rate <= 0:
            return 0
        frames = int(self._max_seconds * self._rate)
        return max(frames, 0) * frame

    def _observe_delivery(self) -> None:
        """Track whether this stream's audio is arriving far below real time.

        Wyoming does not say which device is speaking, so the throttle has to be
        measured per stream: audio seconds received over wall seconds with the
        longest stall removed, so one isolated stall never counts as slow.  The
        state is reversible: below ``SLOW_FACTOR`` enters slow mode, at or above
        ``SLOW_RECOVER_FACTOR`` leaves it again.  Opt-in: off by default.
        """
        if not self._slow_client or self._endpointer is None:
            return
        arrival = self._arrival
        if arrival.chunks < 3:
            return
        wall = arrival.wall_seconds()
        if wall < SLOW_DETECT_SECONDS:
            return
        effective = wall - arrival.longest_gap
        if effective <= 0:
            return
        factor = arrival.received_seconds / effective
        if not self._slow:
            if factor >= SLOW_FACTOR:
                return
            self._slow = True
            _LOGGER.info(
                "slow audio delivery: %.2fx real time over %.1f s; the stream now "
                "ends after %.1f s of audio or a %.1f s gap without audio",
                factor,
                effective,
                self._slow_seconds,
                self._slow_seconds,
            )
        elif factor >= SLOW_RECOVER_FACTOR:
            self._slow = False
            _LOGGER.info(
                "audio delivery is back to %.2fx real time over %.1f s; leaving "
                "slow mode",
                factor,
                effective,
            )

    def _gap_seconds(self) -> float:
        """Wall seconds without a chunk that end the stream."""
        return self._slow_seconds if self._slow else self._idle_seconds

    def _arm_delivery_guard(self) -> None:
        """(Re)start the wall-clock bound on hearing nothing for this stream.

        Applies to every stream, with or without VAD, and with slow_client off:
        a stream whose client stops sending must end with what arrived instead
        of hanging forever.  A slow stream keeps its shorter limit.  A zero-byte
        chunk is not a sign of life and does not re-arm this.
        """
        if self._closed or self._answered:
            return
        self._cancel_delivery()
        self._guard_seq += 1
        seq = self._guard_seq
        self._delivery = asyncio.get_running_loop().call_later(
            self._gap_seconds(), self._delivery_fired, self._stream_id, seq
        )

    def _cancel_delivery(self) -> None:
        # Invalidating the sequence as well as the handle covers a callback that
        # was already queued on the loop when the chunk it raced arrived.
        self._guard_seq += 1
        if self._delivery is not None:
            self._delivery.cancel()
            self._delivery = None

    def _delivery_fired(self, stream_id: int, guard_seq: int) -> None:
        if guard_seq != self._guard_seq:
            # A chunk (or a reset) has cancelled and re-armed the guard since this
            # callback was queued.  It must not clear the live handle, let alone
            # answer the stream the new arm belongs to.
            return
        self._delivery = None
        if self._closed or self._answered:
            return
        if stream_id != self._stream_id:
            return
        if self._slow:
            _LOGGER.info(
                "no audio for %.1f s from a slow client; ending the stream with "
                "what arrived",
                self._gap_seconds(),
            )
        elif self._received_audio:
            # A stream that received no audio at all is explained once by
            # _finish, after the lock recheck; do not also log this.
            _LOGGER.info(
                "no audio for %.1f s; ending the stream with what arrived",
                self._gap_seconds(),
            )
        # End of stream, not an acoustic end of speech: the audio that arrived
        # is still transcribed, and only a matching voice-stopped closes an
        # open voice-started.  The recheck is repeated under the lock, because
        # this callback may have fired while an earlier event was still writing.
        self._spawn(self._answer(None, stream_id=stream_id, guard_seq=guard_seq))

    def _spawn(self, coro) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is None:
            return
        if isinstance(error, (ConnectionError, OSError)):
            # The socket closed under a timer's answer: expected on disconnect.
            _LOGGER.debug("answer abandoned: %s", error)
            return
        _LOGGER.error("background answer failed: %s", error, exc_info=error)

    async def _run_vad(self, audio: bytes) -> None:
        endpointer = self._endpointer
        assert endpointer is not None
        frame = self._width * self._channels
        data = self._vad_carry + audio
        usable = len(data) - (len(data) % frame)
        self._vad_carry = data[usable:]
        try:
            samples = pcm_to_float32(data[:usable], self._width, self._channels)
        except ValueError:
            return
        if self._rate != VAD_SAMPLE_RATE and samples.size:
            count = max(1, round(samples.size * VAD_SAMPLE_RATE / self._rate))
            samples = np.interp(
                np.linspace(0, samples.size - 1, count),
                np.arange(samples.size),
                samples,
            ).astype(np.float32)

        watch = []
        watcher = self._watcher
        if watcher is not None:
            watch = watcher.process(samples)
        vad_events = endpointer.process(samples)
        stopped_now = any(event.kind == "stopped" for event in vad_events)
        pending_pause: int | None = None
        for pause_event in watch:
            if pause_event.kind == "resumed":
                if self._ending is not None:
                    # While ending the endpointer alone decides.  Keep the
                    # watcher's resume time for _on_resumed if it comes back.
                    self._ending.watcher_resumed_ms = pause_event.timestamp_ms
                else:
                    self._on_resumed(pause_event.timestamp_ms)
                pending_pause = None
            elif pause_event.kind == "paused":
                if self._ending is not None:
                    # Deferred: never start an early attempt while ending.
                    continue
                pending_pause = pause_event.timestamp_ms
        if pending_pause is not None and not stopped_now and self._ending is None:
            self._maybe_start_early(endpointer, pending_pause)
        ignored_stop = False
        for index, vad_event in enumerate(vad_events):
            stamp = self._stamp(vad_event.timestamp_ms)
            if vad_event.kind == "started":
                if self._ending is None:
                    _LOGGER.debug("voice started at %d ms", stamp)
                    await self._emit(VoiceStarted(timestamp=stamp).event())
                continue
            if vad_event.kind == "resumed":
                if self._ending is not None:
                    self._handle_endpointer_resumed(vad_event.timestamp_ms)
                elif ignored_stop:
                    self._on_resumed(vad_event.timestamp_ms)
                    ignored_stop = False
                continue
            # A stop and a resume in one chunk is no end at all.
            if any(event.kind == "resumed" for event in vad_events[index + 1 :]):
                ignored_stop = True
                continue
            if (
                self._resume_listening
                and not self._slow
                and self._stream is None
                and await self._start_ending(endpointer, vad_event.timestamp_ms, frame)
            ):
                continue
            _LOGGER.debug("voice stopped at %d ms", stamp)
            await self._emit(VoiceStopped(timestamp=stamp).event())
            # Decode only up to the detected end, even if a big chunk ran past it.
            end = int(vad_event.timestamp_ms * self._rate / 1000) * frame
            del self._pcm[end:]
            await self._answer_locked(None)
            return
        # Audio seconds, not wall time: only audio that arrived is counted, so
        # this can never cut speech that is still in flight.  At the cap the
        # stream answers with what arrived instead, so this must not fire there.
        if (
            not self._too_long
            and not endpointer.heard_speech
            and endpointer.seconds >= self._no_speech_seconds
        ):
            _LOGGER.info(
                "no speech in %.1f s of audio; ending stream with an empty transcript",
                endpointer.seconds,
            )
            await self._answer_locked("")

    async def _start_ending(
        self, endpointer: Endpointer, timestamp_ms: int, frame: int
    ) -> bool:
        """Hold a detected end open while its text decodes.  True if set."""
        early = self._early_decoder
        if early is None:
            return False
        stop_bytes = int(timestamp_ms * self._rate / 1000) * frame
        if stop_bytes > len(self._pcm):
            stop_bytes = len(self._pcm)
        stopped_at = endpointer.stopped_at
        wall = time.perf_counter()
        frozen = replace(self._arrival)
        frozen.freeze()
        attempt = await self._ending_attempt(endpointer, stop_bytes, frame)
        if attempt is None:
            return True
        ending = _Ending(
            stop_bytes=stop_bytes,
            stopped_at=stopped_at,
            wall=wall,
            arrival=frozen,
            attempt=attempt,
            stream_id=self._stream_id,
        )
        self._ending = ending
        self._arm_ending_commit(ending)
        return True

    async def _ending_attempt(
        self, endpointer: Endpointer, stop_bytes: int, frame: int
    ) -> EarlyAttempt | None:
        """The attempt whose text answers this end; None after a disconnect."""
        speech_start_seconds = endpointer.speech_start_seconds
        speech_end_seconds = endpointer.speech_end_seconds
        stop_samples = stop_bytes // frame if frame else 0
        attempt = self._early_attempt
        if attempt is not None:
            reason: str | None
            if self._section_decode and attempt.base_sample != self._section_boundary:
                reason = REASON_NO_PAUSE
            else:
                pcm = bytes(self._pcm[:stop_bytes])
                try:
                    samples = pcm_to_float32(pcm, self._width, self._channels)
                except ValueError:
                    samples = np.zeros(0, dtype=np.float32)
                rate = self._rate
                speech_start = (
                    speech_start_seconds * rate
                    if speech_start_seconds is not None
                    else None
                )
                speech_end = (
                    speech_end_seconds * rate
                    if speech_end_seconds is not None
                    else None
                )
                if self._section_decode:
                    offset = attempt.base_sample
                    if offset < len(samples):
                        check_samples = samples[offset:]
                    else:
                        check_samples = samples[:0]
                    trim_head = offset == 0
                else:
                    offset = 0
                    check_samples = samples
                    trim_head = True
                reason = await self._early_check(
                    attempt,
                    check_samples,
                    rate,
                    speech_start_seconds,
                    speech_end_seconds,
                    speech_start,
                    speech_end,
                    offset=offset,
                    trim_head=trim_head,
                )
            if self._closed:
                return None
            if reason is None:
                attempt.committed = True
                attempt.verified_for_end = stop_samples
                return attempt
            self._cancel_early_attempt(reason)
        return self._start_final_attempt(
            endpointer,
            stop_bytes,
            frame,
            speech_start_seconds,
            speech_end_seconds,
        )

    def _section_lead(
        self, previous: EarlyAttempt | None, *, boundary: int | None = None
    ) -> int:
        """Samples of ``previous`` speech to repeat before ``boundary``."""
        overlap = self._sections.overlap_seconds
        rate = self._rate
        if overlap <= 0 or previous is None or rate <= 0:
            return 0
        speech_end = previous.speech_end_seconds
        if speech_end is None:
            return 0
        start = max(speech_end - overlap, previous.base_sample / rate, 0.0)
        end = previous.section_end
        if boundary is not None:
            end = min(end, boundary)
        return max(end - round(start * rate), 0)

    def _start_final_attempt(
        self,
        endpointer: Endpointer,
        stop_bytes: int,
        frame: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
    ) -> EarlyAttempt:
        early = self._early_decoder
        assert early is not None
        if speech_start_seconds is None:
            speech_start_seconds = endpointer.speech_start_seconds
        if speech_end_seconds is None:
            speech_end_seconds = endpointer.speech_end_seconds
        if self._section_decode:
            boundary = min(self._section_boundary * frame, stop_bytes)
            base_sample = boundary // frame if frame else 0
            previous = self._early_sections[-1] if self._early_sections else None
            lead = self._section_lead(previous, boundary=base_sample)
            pcm = bytes(self._pcm[(base_sample - lead) * frame : stop_bytes])
            trim_head = base_sample == 0
            section_start = (
                speech_start_seconds if base_sample == 0 else base_sample / self._rate
            )
        else:
            base_sample = 0
            lead = 0
            pcm = bytes(self._pcm[:stop_bytes])
            trim_head = True
            section_start = speech_start_seconds
        early_pause = self._early_pause_seconds()
        paused_ms = round((speech_end_seconds or 0.0) * 1000) + round(
            1000 * early_pause
        )
        attempt = early.start_final(
            owner=self,
            pcm=pcm,
            rate=self._rate,
            width=self._width,
            channels=self._channels,
            speech_start_seconds=speech_start_seconds,
            speech_end_seconds=speech_end_seconds,
            language=resolve_language(self._variant, self._requested_language),
            pause_cutter=self._pause_cutter,
            base_sample=base_sample,
            lead_samples=lead,
            trim_head=trim_head,
            trim_tail=True,
            section_start_seconds=section_start,
            paused_ms=paused_ms,
        )
        self._early_attempt = attempt
        self._early_attempts.append(attempt)
        return attempt

    def _arm_ending_commit(self, ending: _Ending) -> None:
        def finished(_task: asyncio.Task | None = None) -> None:
            if self._closed or self._ending is not ending:
                return
            if ending.stream_id != self._stream_id:
                return
            self._spawn(self._commit_ending(ending))

        task = ending.attempt.task
        if task is None or task.done():
            finished()
        else:
            task.add_done_callback(finished)

    async def _commit_ending(self, ending: _Ending) -> None:
        async with self._conn_lock:
            if self._closed or self._ending is not ending:
                return
            if ending.stream_id != self._stream_id:
                return
            await self._answer_locked(None)

    def _handle_endpointer_resumed(self, timestamp_ms: int) -> None:
        ending = self._ending
        if ending is None:
            return
        self._ending = None
        stop_ms = (
            ending.stopped_at * 1000 // VAD_SAMPLE_RATE
            if ending.stopped_at is not None
            else timestamp_ms
        )
        elapsed = max(0.0, (timestamp_ms - stop_ms) / 1000.0)
        _LOGGER.info(
            "speech went on %.1f s after the detected end; still listening", elapsed
        )
        self._resumes += 1
        resumed_ms = (
            ending.watcher_resumed_ms
            if ending.watcher_resumed_ms is not None
            else timestamp_ms
        )
        self._on_resumed(resumed_ms)

    def _stamp(self, stream_ms: int) -> int:
        return (self._clock_ms or 0) + stream_ms

    def _command_silence_seconds(self) -> float:
        if self._silence_seconds is not None:
            return self._silence_seconds
        if self._vad_pool is not None:
            return self._vad_pool.silence_seconds
        return 0.0

    def _early_pause_seconds(self) -> float:
        """Silence that starts an early decode; the pool builds the watcher."""
        if self._vad_pool is not None:
            return self._vad_pool.early_pause_seconds
        return EARLY_SILENCE_SECONDS

    def _on_resumed(self, resumed_ms: int) -> None:
        attempt = self._early_attempt
        if attempt is None:
            return
        if self._keep_section(attempt, resumed_ms):
            return
        self._cancel_early_attempt(REASON_TALKED_ON)

    def _keep_section(self, attempt: EarlyAttempt, resumed_ms: int) -> bool:
        """Keep an attempt as a finished section iff section mode allows it."""
        if not self._section_decode:
            return False
        if attempt.cancelled.is_set() or attempt.reason is not None:
            return False
        task = attempt.task
        if task is not None and task.done() and attempt.result is None:
            return False
        if (
            attempt.paused_ms is None
            or attempt.speech_end_seconds is None
            or attempt.section_start_seconds is None
        ):
            return False
        sections = self._sections
        length = attempt.speech_end_seconds - attempt.section_start_seconds
        if length < sections.min_seconds - 1e-9:
            return False
        onset_ms = resumed_ms - round(1000 * MIN_SPEECH_SECONDS)
        # The snapshot ends where its chunk did.  With large chunks that can be
        # after speech resumed, and cutting there would split a word.
        if attempt.section_end * 1000 > onset_ms * self._rate:
            return False
        early_pause = self._early_pause_seconds()
        pause_ms = onset_ms - (attempt.paused_ms - round(1000 * early_pause))
        pause_seconds = sections.effective_pause_seconds(early_pause)
        if length < sections.soft_seconds - 1e-9 and pause_ms < round(
            1000 * pause_seconds
        ):
            return False
        attempt.committed = True
        self._early_attempt = None
        self._early_sections.append(attempt)
        self._section_boundary = attempt.section_end
        self._attempts_since_section = 0
        return True

    def _maybe_start_early(self, endpointer: Endpointer, pause_ms: int) -> None:
        early = self._early_decoder
        if early is None or self._watcher is None or not self._early_decode:
            return
        if self._ending is not None:
            return
        if self._answered or self._closed or self._too_long or self._slow:
            return
        if not endpointer.heard_speech or self._attempts_since_section >= 5:
            return
        if self._width not in (2, 4) or not self._have_format:
            return
        early_pause = self._early_pause_seconds()
        if silence_too_short(self._command_silence_seconds(), early_pause):
            return
        speech_start = endpointer.speech_start_seconds
        if speech_start is None:
            return
        pause_seconds = pause_ms / 1000.0
        speech_end = max(pause_seconds - early_pause, 0.0)
        frame_bytes = self._width * self._channels
        if self._section_decode:
            boundary = self._section_boundary
            previous = self._early_sections[-1] if self._early_sections else None
            lead = self._section_lead(previous, boundary=boundary)
            pcm = bytes(self._pcm[(boundary - lead) * frame_bytes :])
        else:
            boundary = 0
            lead = 0
            pcm = bytes(self._pcm)
        section_start = speech_start if boundary == 0 else boundary / self._rate
        attempt = early.start(
            owner=self,
            pcm=pcm,
            rate=self._rate,
            width=self._width,
            channels=self._channels,
            speech_start_seconds=speech_start,
            speech_end_seconds=speech_end,
            language=resolve_language(self._variant, self._requested_language),
            pause_cutter=self._pause_cutter,
            base_sample=boundary if self._section_decode else 0,
            lead_samples=lead,
            trim_head=not self._section_decode or boundary == 0,
            trim_tail=not self._section_decode,
            section_start_seconds=section_start,
            paused_ms=pause_ms,
        )
        if attempt is not None:
            self._early_attempt = attempt
            self._early_attempts.append(attempt)
            self._attempts_since_section += 1

    async def _feed_stream(self, audio: bytes, *, flush: bool = False) -> None:
        """Decode a streaming model while the user is still speaking."""
        stream = self._stream
        assert stream is not None
        frame = self._width * self._channels
        data = self._stream_carry + audio
        usable = len(data) - len(data) % frame if frame else 0
        complete = data[:usable]
        batch_bytes = max(int(self._rate * STREAM_BATCH_SECONDS), 1) * frame
        if not flush and len(complete) < batch_bytes:
            self._stream_carry = data
            return
        self._stream_carry = b"" if flush else data[usable:]
        if not usable:
            return
        try:
            samples = pcm_to_float32(complete, self._width, self._channels)
            self._stream_seconds += await self._run_worker(
                self._timed_stream_accept, stream, samples, self._rate
            )
        except Exception:  # noqa: BLE001 - fall back to one decode at the end
            _LOGGER.exception("streaming decode failed; decoding at the end instead")
            self._stream = None

    def _timed_stream_accept(
        self, stream: StreamSession, samples: np.ndarray, rate: int
    ) -> float:
        # Only the compute inside the worker counts; waiting for the lock is not
        # streaming decode time.
        started = time.perf_counter()
        stream.accept(samples, rate)
        return time.perf_counter() - started

    def _reset(self) -> None:
        self._clear_ending(REASON_NO_PAUSE)
        self._cancel_early(REASON_NO_PAUSE)
        self._early_attempts = []
        self._section_boundary = 0
        self._attempts_since_section = 0
        self._resumes = 0
        self._cancel_timers()
        self._stream_id += 1  # invalidates any timer that fired for the old stream
        self._slow = False
        self._arrival = ArrivalStats()
        self._stream = None
        self._stream_carry = b""
        self._stream_seconds = 0.0
        self._vad_carry = b""
        self._clock_ms = None
        self._opened_at = None
        self._received_audio = False
        self._pcm = bytearray()
        self._have_format = False
        self._too_long = False

    async def _finish(
        self,
        language: str,
        *,
        speech_start_seconds: float | None = None,
        speech_end_seconds: float | None = None,
        heard_speech: bool = False,
        ended_at: float | None = None,
        resumed_count: int | None = None,
    ) -> _Result:
        """Decode the buffered utterance, returning an empty result on failure."""
        ended_at = time.perf_counter() if ended_at is None else ended_at
        if resumed_count is None:
            resumed_count = self._resumes
        if not self._pcm:
            if self._opened_at is not None and not self._received_audio:
                waited = max(time.monotonic() - self._opened_at, 0.0)
                _LOGGER.warning(
                    "the device opened a recording but sent no audio (waited "
                    "%.1f s): check the microphone permission, the app and the "
                    "network on that device; the speech model was not used",
                    waited,
                )
            elif self._received_audio:
                _LOGGER.debug("audio-stop with empty audio; sending empty transcript")
            self._cancel_early(REASON_NO_PAUSE)
            self._reset()
            return _Result("", "empty")

        if self._stream is not None and self._stream_carry:
            # Pending batch audio must reach the stream before it is finished.
            await self._feed_stream(b"", flush=True)

        pcm = bytes(self._pcm)
        rate, width, channels = self._rate, self._width, self._channels
        stream, streamed = self._stream, self._stream_seconds
        arrival = self._arrival
        # Detach the attempt before _reset() cancels the handler's current one:
        # this function decides whether it is used.
        attempt = self._early_attempt
        self._early_attempt = None
        sections = self._early_sections
        self._early_sections = []
        attempts = list(self._early_attempts)
        # Cheap insurance when _finish is reached by a path that skipped the
        # freeze in _answer_locked.
        arrival.freeze()
        self._reset()

        try:
            samples = pcm_to_float32(pcm, width, channels)
        except ValueError as err:
            _LOGGER.error(
                "cannot convert PCM (width=%s channels=%s): %s", width, channels, err
            )
            if self._early_decoder is not None:
                if attempt is not None:
                    self._early_decoder.cancel(attempt, REASON_NO_PAUSE)
                for section in sections:
                    self._early_decoder.cancel(section, REASON_NO_PAUSE)
            return _Result("", "error")

        seconds = len(samples) / rate if rate else 0.0
        speech_start = (
            speech_start_seconds * rate if speech_start_seconds is not None else None
        )
        speech_end = (
            speech_end_seconds * rate if speech_end_seconds is not None else None
        )
        if sections:
            return await self._finish_sections(
                sections,
                attempt,
                attempts,
                samples,
                rate,
                language,
                seconds,
                stream,
                streamed,
                arrival,
                speech_start,
                speech_end,
                speech_start_seconds,
                speech_end_seconds,
                heard_speech,
                ended_at,
                resumed_count,
            )
        early_result: EarlyResult | None = None
        early_saved = 0.0
        if attempt is not None:
            early_result, early_saved = await self._take_early(
                attempt,
                samples,
                rate,
                speech_start_seconds,
                speech_end_seconds,
                speech_start,
                speech_end,
                ended_at,
            )
        early_discarded = _early_discard_summary(
            attempts, attempt if early_result is not None else None
        )
        early_final = bool(
            early_result is not None and attempt is not None and attempt.final
        )
        try:
            return await self._run_worker(
                self._decode,
                samples,
                rate,
                language,
                seconds,
                stream,
                streamed,
                arrival,
                speech_start,
                speech_end,
                heard_speech,
                early_result,
                early_saved,
                early_discarded,
                resumed_count=resumed_count,
                early_final=early_final,
            )
        except Exception:  # noqa: BLE001 - a decode failure must not kill the connection
            _LOGGER.exception("transcription failed; sending empty transcript")
            return _Result("", "error")

    async def _await_section(self, section: EarlyAttempt) -> None:
        """Wait for one kept section, shielded from cancelling its task."""
        task = section.task
        if task is None or task.done():
            return
        await asyncio.shield(task)

    async def _finish_sections(
        self,
        sections: list[EarlyAttempt],
        attempt: EarlyAttempt | None,
        attempts: list[EarlyAttempt],
        samples: np.ndarray,
        rate: int,
        language: str,
        seconds: float,
        stream: StreamSession | None,
        streamed: float,
        arrival: ArrivalStats,
        speech_start: float | None,
        speech_end: float | None,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        heard_speech: bool,
        ended_at: float,
        resumed_count: int = 0,
    ) -> _Result:
        """Join kept sections and decode only the remaining tail.

        Boundary invariant: every kept section decoded its slice
        [base_sample, section_end) with the tail untrimmed, and the next
        section started at section_end.  The used prefix therefore tiles
        [0, boundary) (minus leading silence of the first section, which the
        first section's head trim may drop, and the silence that the normal
        tail trim drops when a detected end became a section) and the tail covers
        [boundary, end) without gaps or overlap.
        """
        early = self._early_decoder
        used: list[EarlyAttempt] = []
        failed: EarlyAttempt | None = None
        try:
            for section in sections:
                await self._await_section(section)
                if section.cancelled.is_set() or section.result is None:
                    if section.reason is None:
                        section.note_reason(REASON_FAILED)
                    failed = section
                    break
                used.append(section)
        except asyncio.CancelledError:
            if early is not None:
                for section in sections:
                    early.cancel(section, REASON_NO_PAUSE)
                if attempt is not None:
                    early.cancel(attempt, REASON_NO_PAUSE)
            raise

        if failed is not None:
            boundary = failed.base_sample
            index = sections.index(failed)
            if early is not None:
                for section in sections[index + 1 :]:
                    early.cancel(section, REASON_SECTION_FAILED)
                if attempt is not None:
                    early.cancel(attempt, REASON_SECTION_FAILED)
            early_result: EarlyResult | None = None
            early_saved = 0.0
        else:
            boundary = used[-1].section_end
            early_result = None
            early_saved = 0.0
            if attempt is not None:
                if attempt.base_sample == boundary:
                    early_result, early_saved = await self._take_early(
                        attempt,
                        samples[boundary:],
                        rate,
                        speech_start_seconds,
                        speech_end_seconds,
                        speech_start,
                        speech_end,
                        ended_at,
                        offset=boundary,
                        trim_head=boundary == 0,
                    )
                elif early is not None:
                    early.cancel(attempt, REASON_NO_PAUSE)

        excluded = set(used)
        if early_result is not None and attempt is not None:
            excluded.add(attempt)
        early_discarded = _early_discard_summary(attempts, excluded)
        early_final = bool(
            early_result is not None and attempt is not None and attempt.final
        )

        if not used:
            # Every section failed from the start: decode the whole command as
            # usual, with the failed section listed among the discarded starts.
            try:
                return await self._run_worker(
                    self._decode,
                    samples,
                    rate,
                    language,
                    seconds,
                    stream,
                    streamed,
                    arrival,
                    speech_start,
                    speech_end,
                    heard_speech,
                    None,
                    0.0,
                    early_discarded,
                    resumed_count=resumed_count,
                )
            except Exception:  # noqa: BLE001
                _LOGGER.exception("transcription failed; sending empty transcript")
                return _Result("", "error")

        pieces = [
            (
                section.result.text if section.result is not None else "",
                section.lead_samples,
            )
            for section in used
        ]
        section_text = _join_overlaps(pieces, rate)
        previous_section = used[-1] if used else None
        if early_result is not None and attempt is not None:
            tail_lead = attempt.lead_samples
        else:
            tail_lead = self._section_lead(previous_section, boundary=boundary)
        tail_start = boundary - tail_lead
        last_section_empty = not bool(
            previous_section is not None
            and previous_section.result is not None
            and previous_section.result.text
        )
        section_compute = sum(
            section.result.compute for section in used if section.result is not None
        )
        section_decoded = sum(
            section.result.decoded for section in used if section.result is not None
        )
        has_tail = boundary < len(samples) and early_result is None
        try:
            return await self._run_worker(
                self._decode,
                samples,
                rate,
                language,
                seconds,
                stream,
                streamed,
                arrival,
                speech_start,
                speech_end,
                heard_speech,
                early_result,
                early_saved,
                early_discarded,
                section_text=section_text,
                section_compute=section_compute,
                section_decoded=section_decoded,
                section_count=len(used),
                tail_start=tail_start,
                tail_lead=tail_lead,
                tail_previous_empty=last_section_empty,
                trim_head=boundary == 0,
                trim_tail=True,
                has_tail=has_tail,
                resumed_count=resumed_count,
                early_final=early_final,
            )
        except Exception:  # noqa: BLE001 - a decode failure must not kill the connection
            _LOGGER.exception("transcription failed; sending empty transcript")
            return _Result("", "error")

    async def _early_check(
        self,
        attempt: EarlyAttempt,
        samples: np.ndarray,
        rate: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        speech_start: float | None,
        speech_end: float | None,
        *,
        offset: int = 0,
        trim_head: bool = True,
    ) -> str | None:
        """Return why ``attempt`` cannot serve the normal range, or None."""
        if speech_start_seconds is None or speech_end_seconds is None:
            return REASON_NO_PAUSE
        stop, reason = self._attempt_blocked(attempt, check_range=False)
        if stop:
            return reason
        task = attempt.task
        if (
            attempt.range is None
            and attempt.holds_lock
            and not (task is None or task.done())
        ):
            await attempt.wait_range_ready()
        stop, reason = self._attempt_blocked(attempt)
        if stop:
            return reason
        try:
            start, end = await asyncio.to_thread(
                trim_silence,
                samples,
                rate,
                None if speech_start is None else speech_start - offset,
                None if speech_end is None else speech_end - offset,
            )
        except Exception:  # noqa: BLE001 - fall back to the normal decode
            _LOGGER.warning("could not check the early decode range", exc_info=True)
            return REASON_FAILED
        stop, reason = self._attempt_blocked(attempt)
        if stop:
            return reason
        if attempt.range is None:
            return REASON_FAILED
        start_abs = offset + (start if trim_head else 0)
        end_abs = offset + end
        a_start, a_end = attempt.range
        tolerance = COVERAGE_TOLERANCE_SECONDS * rate
        if a_start > start_abs + tolerance:
            return REASON_START_NOT_COVERED
        if a_end < end_abs - tolerance:
            if speech_end is not None and (
                speech_end + TAIL_PAD_SECONDS * rate > a_end + tolerance
            ):
                return REASON_TAIL_SPEECH
            pool = self._vad_pool
            if pool is None:
                return REASON_TAIL_SPEECH
            from_rel = max(0, (a_end - offset) - int(TAIL_CHECK_SECONDS * rate))
            tail = samples[from_rel:end]
            try:
                sounds_like_speech = await asyncio.to_thread(
                    pool.may_hold_speech, tail, rate
                )
            except Exception:  # noqa: BLE001 - safe side: normal decode
                _LOGGER.warning(
                    "could not check the sound after the early pause",
                    exc_info=True,
                )
                return REASON_TAIL_SPEECH
            stop, reason = self._attempt_blocked(attempt)
            if stop:
                return reason
            if sounds_like_speech:
                return REASON_TAIL_SPEECH
        return None

    def _attempt_blocked(
        self, attempt: EarlyAttempt, *, check_range: bool = True
    ) -> tuple[bool, str | None]:
        """Whether the attempt is no longer usable, and why."""
        if attempt.cancelled.is_set():
            return True, attempt.reason
        task = attempt.task
        task_done = task is not None and task.done()
        if not (attempt.holds_lock or task_done):
            return True, REASON_NO_TIME
        if check_range and attempt.range is None:
            return True, attempt.reason or REASON_FAILED
        if task_done and attempt.result is None:
            return True, attempt.reason or REASON_FAILED
        return False, None

    async def _take_early(
        self,
        attempt: EarlyAttempt,
        samples: np.ndarray,
        rate: int,
        speech_start_seconds: float | None,
        speech_end_seconds: float | None,
        speech_start: float | None,
        speech_end: float | None,
        ended_at: float,
        *,
        offset: int = 0,
        trim_head: bool = True,
    ) -> tuple[EarlyResult | None, float]:
        """Commit and await the early attempt if it covers the normal range."""
        early = self._early_decoder
        assert early is not None

        def discard(reason: str | None = None) -> tuple[EarlyResult | None, float]:
            early.cancel(attempt, reason)
            return None, 0.0

        already_verified = attempt.final or (
            attempt.verified_for_end is not None
            and attempt.verified_for_end == offset + len(samples)
        )
        if not already_verified:
            reason = await self._early_check(
                attempt,
                samples,
                rate,
                speech_start_seconds,
                speech_end_seconds,
                speech_start,
                speech_end,
                offset=offset,
                trim_head=trim_head,
            )
            if reason is not None:
                return discard(reason)
        attempt.committed = True
        task = attempt.task
        if task is not None and not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                early.cancel(attempt, REASON_NO_PAUSE)
                raise
        if attempt.cancelled.is_set() or attempt.result is None:
            return None, 0.0
        saved = min(
            max(ended_at - (attempt.started_at or ended_at), 0.0),
            attempt.result.compute,
        )
        return attempt.result, saved

    def _log_diagnosis(
        self, samples: np.ndarray, rate: int, arrival: ArrivalStats
    ) -> Diagnosis:
        diagnosis = diagnose(samples, rate, arrival)
        _LOGGER.info(diagnosis.stream_line())
        _LOGGER.info(diagnosis.level_line())
        for warning in diagnosis.warnings():
            _LOGGER.warning(warning)
        return diagnosis

    def _decode(
        self,
        samples: np.ndarray,
        rate: int,
        language: str,
        seconds: float,
        stream: StreamSession | None = None,
        streamed: float = 0.0,
        arrival: ArrivalStats | None = None,
        speech_start: float | None = None,
        speech_end: float | None = None,
        heard_speech: bool = False,
        early: EarlyResult | None = None,
        early_saved: float = 0.0,
        early_discarded: str = "",
        *,
        section_text: str = "",
        section_compute: float = 0.0,
        section_decoded: float = 0.0,
        section_count: int = 0,
        tail_start: int = 0,
        tail_lead: int = 0,
        tail_previous_empty: bool = False,
        trim_head: bool = True,
        trim_tail: bool = True,
        has_tail: bool = False,
        resumed_count: int = 0,
        early_final: bool = False,
    ) -> _Result:
        """Diagnose, voice-lock check and decode, in a worker thread."""
        diagnosis = self._log_diagnosis(samples, rate, arrival or ArrivalStats())
        if stream is None:
            loudest = loudest_frame_dbfs(samples, rate)
            if not heard_speech and loudest < NO_SIGNAL_DBFS:
                _LOGGER.info(
                    "silence: loudest 20 ms frame %.0f dBFS; skipping decode",
                    loudest,
                )
                return _Result("", "silence", samples, rate, diagnosis)

        trimmed: np.ndarray | None = None
        decoded_seconds: float | None = None
        tail_pending = False
        if section_count > 0:
            # Kept sections already decoded [0, tail_start); only the rest is
            # decoded here, with its head untrimmed when it follows a section.
            total_decoded = section_decoded
            if early is not None:
                total_decoded += early.decoded
            elif has_tail and stream is None:
                tail_slice = samples[tail_start:]
                if tail_slice.size:
                    rel_start = (
                        None
                        if speech_start is None
                        else max(speech_start - tail_start, 0.0)
                    )
                    rel_end = (
                        None
                        if speech_end is None
                        else max(speech_end - tail_start, 0.0)
                    )
                    prepared = prepare_audio(
                        tail_slice,
                        rate,
                        rel_start,
                        rel_end,
                        self._pause_cutter,
                        trim_head=trim_head,
                        trim_tail=trim_tail,
                    )
                    trimmed = prepared.audio
                    total_decoded += len(trimmed) / rate if rate else 0.0
                    tail_pending = True
            decoded_seconds = total_decoded
        elif stream is None:
            if early is not None:
                decoded_seconds = early.decoded
            else:
                prepared = prepare_audio(
                    samples, rate, speech_start, speech_end, self._pause_cutter
                )
                if prepared.audio is not samples:
                    trimmed = prepared.audio
                    decoded_seconds = len(trimmed) / rate if rate else 0.0

        try:
            text, outcome = self._recognise(
                samples,
                rate,
                language,
                seconds,
                stream,
                streamed,
                arrival,
                trimmed,
                decoded_seconds,
                early,
                early_saved,
                early_discarded,
                section_text=section_text,
                section_compute=section_compute,
                section_count=section_count,
                has_tail=tail_pending,
                tail_lead=tail_lead,
                tail_previous_empty=tail_previous_empty,
                resumed_count=resumed_count,
                early_final=early_final,
            )
        except Exception:  # noqa: BLE001 - keep the diagnosis and record the failure
            _LOGGER.exception("transcription failed; sending empty transcript")
            return _Result("", "error", samples, rate, diagnosis)
        return _Result(text, outcome, samples, rate, diagnosis)

    def _recognise(
        self,
        samples: np.ndarray,
        rate: int,
        language: str,
        seconds: float,
        stream: StreamSession | None,
        streamed: float,
        arrival: ArrivalStats | None = None,
        trimmed: np.ndarray | None = None,
        decoded_seconds: float | None = None,
        early: EarlyResult | None = None,
        early_saved: float = 0.0,
        early_discarded: str = "",
        *,
        section_text: str = "",
        section_compute: float = 0.0,
        section_count: int = 0,
        has_tail: bool = False,
        tail_lead: int = 0,
        tail_previous_empty: bool = False,
        resumed_count: int = 0,
        early_final: bool = False,
    ) -> tuple[str, str]:
        """Voice-lock check plus decode; returns (text, outcome)."""
        lock = self._voice_lock
        voice = ""
        embedding = None
        if lock is not None:
            started = time.perf_counter()
            embedding = lock.embed(samples, rate)
            check_ms = (time.perf_counter() - started) * 1000
            if embedding is None:
                if lock.enrolled:
                    _LOGGER.info(
                        "voice lock: too little audio for a voiceprint; rejecting"
                    )
                    return "", "rejected"
                voice = ", voice unverifiable"
            elif lock.enrolled:
                score = lock.score(embedding)
                if score < lock.threshold:
                    _LOGGER.info(
                        "voice lock: rejected %.1fs command (similarity %.2f < %.2f, "
                        "%.0f ms); sending empty transcript",
                        seconds,
                        score,
                        lock.threshold,
                        check_ms,
                    )
                    return "", "rejected"
                voice = f", voice {score:.2f} ok in {check_ms:.0f} ms"
            else:
                voice = f", voice enrolling {lock.enrolled_count + 1}/{lock.samples}"

        if section_count > 0:
            decode = section_compute
            right = ""
            if early is not None:
                decode += early.compute
                right = early.text
            elif has_tail:
                started = time.perf_counter()
                audio = trimmed if trimmed is not None else samples
                right = self._transcriber.transcribe(audio, rate, language).strip()
                decode += time.perf_counter() - started
            if right:
                if tail_lead > 0 and section_text and not tail_previous_empty:
                    text = join_overlapping(
                        section_text, right, tail_lead / rate if rate else 0.0
                    )
                elif section_text:
                    text = f"{section_text} {right}"
                else:
                    text = right
            else:
                text = section_text
        elif early is not None:
            text = early.text
            decode = early.compute
        else:
            started = time.perf_counter()
            if stream is not None:
                text = stream.finish()
            else:
                audio = trimmed if trimmed is not None else samples
                text = self._transcriber.transcribe(audio, rate, language).strip()
            decode = time.perf_counter() - started

        timing = f"decode {decode * 1000:.0f} ms"
        if stream is not None:
            timing = (
                f"decode {decode * 1000:.0f} ms after speech "
                f"+ {streamed * 1000:.0f} ms while speaking"
            )
        if early is not None and not early_final:
            timing += f", started early, saved {early_saved * 1000:.0f} ms"
        if section_count > 0:
            label = "section" if section_count == 1 else "sections"
            timing += f", {section_count} {label} done while you spoke"
        if early_discarded:
            timing += f", {early_discarded}"
        if resumed_count:
            timing += f", went on {resumed_count}x after the detected end"
        if decoded_seconds is not None:
            timing += f", decoded {decoded_seconds:.1f}s"
        words = getattr(self._transcriber, "word_state", "word lists off")
        speed = self._speed.add(words, decode + streamed, decoded_seconds or seconds)
        if speed:
            timing += f", {speed}"
        wall = arrival.wall_seconds() if arrival is not None else 0.0
        factor = seconds / wall if wall > 0 else 0.0
        _LOGGER.info(
            "transcript (%.1fs audio in %.1fs wall, %.2fx, %s, RTF %.2f, %s, %s, "
            "pipeline language %s%s): %s",
            seconds,
            wall,
            factor,
            timing,
            (decode + streamed) / seconds if seconds else 0.0,
            self._variant,
            words,
            language,
            voice,
            text,
        )
        if lock is not None and embedding is not None and text and not lock.enrolled:
            lock.enrol(embedding, seconds)
        return text, "ok" if text else "empty"

    def _no_speech_result(self) -> _Result | None:
        """Diagnose an empty answer's audio; runs in its own thread."""
        pcm = bytes(self._pcm)
        if not pcm:
            return None
        rate, width, channels = self._rate, self._width, self._channels
        arrival = self._arrival
        arrival.freeze()

        def analyse() -> _Result | None:
            try:
                samples = pcm_to_float32(pcm, width, channels)
            except ValueError as err:
                _LOGGER.error(
                    "cannot convert PCM (width=%s channels=%s): %s",
                    width,
                    channels,
                    err,
                )
                return None
            diagnosis = self._log_diagnosis(samples, rate, arrival)
            return _Result("", "no_speech", samples, rate, diagnosis)

        return analyse()

    async def _empty_audio_result(self) -> _Result | None:
        # Numpy work off the event loop and without the shared decode lock: an
        # empty answer must not wait behind another connection's transcription.
        return await asyncio.to_thread(self._no_speech_result)

    def _save_recording(self, result: _Result) -> None:
        recorder = self._recorder
        if (
            recorder is None
            or result.samples is None
            or result.diagnosis is None
            or not len(result.samples)
        ):
            return
        try:
            recorder.save(
                result.samples,
                result.rate,
                result.diagnosis,
                result.text,
                result.outcome,
            )
        except Exception:  # noqa: BLE001 - a failed save must not touch the answer
            _LOGGER.exception("could not save recording")

    def _schedule_save(self, result: _Result) -> None:
        if (
            self._recorder is None
            or result.samples is None
            or result.diagnosis is None
            or not len(result.samples)
        ):
            return
        task = asyncio.get_running_loop().create_task(
            asyncio.to_thread(self._save_recording, result)
        )
        self._saves.add(task)
        task.add_done_callback(self._save_done)

    def _save_done(self, task: asyncio.Task) -> None:
        self._saves.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            _LOGGER.error("saving recording failed: %s", error, exc_info=error)
