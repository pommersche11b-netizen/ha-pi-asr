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

import numpy as np
from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncEventHandler
from wyoming.vad import VoiceStarted, VoiceStopped

from . import __version__
from .audio import pcm_to_float32
from .diag import ArrivalStats, diagnose
from .models import get_variant, model_display_name, resolve_language
from .protocols import StreamSession, Transcriber
from .recordings import Recorder
from .vad import VAD_SAMPLE_RATE, Endpointer, VadPool, silence_for
from .voicelock import VoiceLock

_LOGGER = logging.getLogger(__name__)

PROGRAM_NAME = "parakeet-onnx"
PROGRAM_DESCRIPTION = "NVIDIA Parakeet / Canary speech-to-text (sherpa-onnx)"
_PROGRAM_URL = "https://github.com/k2-fsa/sherpa-onnx"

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
                attribution=Attribution(
                    name="NVIDIA NeMo / k2-fsa sherpa-onnx", url=_PROGRAM_URL
                ),
                installed=True,
                version=version,
                models=[
                    AsrModel(
                        name=model_display_name(variant),
                        description=f"{spec.model_name} ({variant})",
                        attribution=Attribution(name="NVIDIA", url=spec.model_url),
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
        no_speech_seconds: float = NO_SPEECH_SECONDS,
        voice_lock: VoiceLock | None = None,
        recorder: Recorder | None = None,
        slow_client: bool = False,
        slow_client_seconds: float | None = None,
    ) -> None:
        super().__init__(reader, writer)
        self._transcriber = transcriber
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

        self._voice_lock = voice_lock
        self._recorder = recorder
        self._arrival = ArrivalStats()
        self._stream: StreamSession | None = None  # streaming models only
        self._stream_carry = b""
        self._stream_seconds = 0.0  # compute spent decoding while audio arrived
        self._vad_pool = vad_pool
        self._no_speech_seconds = no_speech_seconds
        self._silence_seconds: float | None = None
        self._endpointer: Endpointer | None = None
        self._answered = False
        self._vad_carry = b""  # partial PCM frame left over from the last chunk
        self._clock_ms: int | None = None  # client timestamp of the first chunk
        self._start_ms: int | None = None  # audio-start timestamp, as a fallback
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
            self._release_vad()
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
            self._reset()
            self._rate = audio_start.rate or 16000
            self._width = audio_start.width or 2
            self._channels = audio_start.channels or 1
            self._have_format = True
            self._start_ms = audio_start.timestamp
            self._answered = False
            start_stream = getattr(self._transcriber, "start_stream", None)
            if start_stream is not None:
                self._stream = start_stream()
            await self._start_vad()
            if (self._rate, self._width, self._channels) != (16000, 2, 1):
                _LOGGER.warning(
                    "unusual audio format rate=%s width=%s channels=%s "
                    "(HA sends 16000/2/1)",
                    self._rate,
                    self._width,
                    self._channels,
                )
            return True

        if event.type == "audio-chunk":
            if self._too_long or self._answered:
                return True
            if not self._have_format:
                _LOGGER.debug("audio-chunk before audio-start; ignoring")
                return True

            chunk = AudioChunk.from_event(event)
            # A chunk is a sign of life: drop the gap timer before any await, so
            # it cannot fire for audio that has already arrived.
            self._cancel_delivery()
            incoming = chunk.audio
            frame_bytes = self._rate * self._width * self._channels
            limit = self._max_bytes()
            if self._slow:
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
                if self._clock_ms is None:
                    self._clock_ms = chunk.timestamp or self._start_ms or 0
                self._pcm.extend(audio)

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
            if capped and self._slow and limit < self._max_bytes():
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
                return True

            self._observe_delivery()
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

    async def _run_worker(self, call, *args):
        """Run a blocking decoder call in a thread that owns the shared lock.

        The lock is owned by a task of ours rather than by the calling coroutine:
        asyncio cannot interrupt a worker thread, so a cancellation at the await
        must not release the lock while the thread is still inside the
        recognizer.  The task is shielded here; only disconnect() cancels it,
        and only while it is still queued on the lock.
        """
        task = asyncio.ensure_future(self._locked_thread(call, *args))
        self._workers.add(task)
        task.add_done_callback(self._worker_done)
        return await asyncio.shield(task)

    async def _locked_thread(self, call, *args):
        async with self._lock:
            if self._closed:
                raise asyncio.CancelledError
            task = asyncio.current_task()
            self._running.add(task)
            try:
                return await asyncio.to_thread(call, *args)
            finally:
                self._running.discard(task)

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
        # Freeze before the first write or the decode: "in N s wall" must describe
        # how the audio arrived, not how long it then took to answer.
        self._arrival.freeze()
        endpointer = self._endpointer
        try:
            if endpointer is not None and endpointer.in_voice:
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
        if text is None:
            text = await self._finish(language)
        else:
            self._reset()
        if self._closed:
            return
        await self._emit(Transcript(text=text, language=language).event())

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
        task = asyncio.ensure_future(
            asyncio.to_thread(self._vad_pool.acquire, self._silence_seconds)
        )
        try:
            self._endpointer = await asyncio.shield(task)
        except asyncio.CancelledError:
            # The thread cannot be stopped; hand its detector back when it ends.
            task.add_done_callback(self._discard_acquired)
            raise

    def _discard_acquired(self, task: asyncio.Future) -> None:
        if task.cancelled() or task.exception() is not None:
            return
        if self._vad_pool is not None:
            self._vad_pool.release(task.result())

    def _release_vad(self) -> None:
        if self._endpointer is not None and self._vad_pool is not None:
            self._vad_pool.release(self._endpointer)
        self._endpointer = None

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
        """Mark this stream slow once its audio is seen arriving far below real time.

        Wyoming does not say which device is speaking, so the throttle has to be
        measured per stream: audio seconds received divided by wall seconds.  It
        is judged only after a while so Home Assistant's pre-roll burst and the
        first chunk's timestamp cannot look slow.  Opt-in: off by default.
        """
        if not self._slow_client or self._endpointer is None or self._slow:
            return
        arrival = self._arrival
        if arrival.chunks < 2:
            return
        wall = arrival.wall_seconds()
        if wall < SLOW_DETECT_SECONDS:
            return
        factor = arrival.received_seconds / wall if wall > 0 else 0.0
        if factor >= SLOW_FACTOR:
            return
        self._slow = True
        _LOGGER.info(
            "slow audio delivery: %.2fx real time over %.1f s; the stream now "
            "ends after %.1f s of audio or a %.1f s gap without audio",
            factor,
            wall,
            self._slow_seconds,
            self._slow_seconds,
        )

    def _gap_seconds(self) -> float:
        """Wall seconds without a chunk that end a detected-slow stream."""
        return self._slow_seconds

    def _arm_delivery_guard(self) -> None:
        """(Re)start the wall-clock gap bound for a detected-slow stream.

        Trailing silence only ends the command once 0.7 s of *audio* silence has
        arrived, which is 3.5 s of wall time at 0.2x, and a client that stops
        sending never delivers it.  This bounds the gap between chunks, not
        silence: a slow chunk is still a sign of life.  Opt-in: off by default.
        """
        if self._closed or not self._slow or self._answered or self._endpointer is None:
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
        _LOGGER.info(
            "no audio for %.1f s from a slow client; ending the stream",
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

        for vad_event in endpointer.process(samples):
            stamp = self._stamp(vad_event.timestamp_ms)
            if vad_event.kind == "started":
                _LOGGER.debug("voice started at %d ms", stamp)
                await self._emit(VoiceStarted(timestamp=stamp).event())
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

    def _stamp(self, stream_ms: int) -> int:
        return (self._clock_ms or 0) + stream_ms

    async def _feed_stream(self, audio: bytes) -> None:
        """Decode a streaming model while the user is still speaking."""
        stream = self._stream
        assert stream is not None
        frame = self._width * self._channels
        data = self._stream_carry + audio
        usable = len(data) - len(data) % frame if frame else 0
        self._stream_carry = data[usable:]
        if not usable:
            return
        try:
            samples = pcm_to_float32(data[:usable], self._width, self._channels)
            started = time.perf_counter()
            await self._run_worker(stream.accept, samples, self._rate)
            self._stream_seconds += time.perf_counter() - started
        except Exception:  # noqa: BLE001 - fall back to one decode at the end
            _LOGGER.exception("streaming decode failed; decoding at the end instead")
            self._stream = None

    def _reset(self) -> None:
        self._cancel_timers()
        self._stream_id += 1  # invalidates any timer that fired for the old stream
        self._slow = False
        self._arrival = ArrivalStats()
        self._stream = None
        self._stream_carry = b""
        self._stream_seconds = 0.0
        self._vad_carry = b""
        self._clock_ms = None
        self._pcm = bytearray()
        self._have_format = False
        self._too_long = False

    async def _finish(self, language: str) -> str:
        """Decode the buffered utterance, returning "" on any failure."""
        if not self._pcm:
            _LOGGER.debug("audio-stop with empty audio; sending empty transcript")
            self._reset()
            return ""

        pcm = bytes(self._pcm)
        rate, width, channels = self._rate, self._width, self._channels
        stream, streamed = self._stream, self._stream_seconds
        arrival = self._arrival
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
            return ""

        seconds = len(samples) / rate if rate else 0.0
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
            )
        except Exception:  # noqa: BLE001 - a decode failure must not kill the connection
            _LOGGER.exception("transcription failed; sending empty transcript")
            return ""

    def _decode(
        self,
        samples: np.ndarray,
        rate: int,
        language: str,
        seconds: float,
        stream: StreamSession | None = None,
        streamed: float = 0.0,
        arrival: ArrivalStats | None = None,
    ) -> str:
        """Diagnose, record, voice-lock check and decode, in a worker thread."""
        diagnosis = diagnose(samples, rate, arrival or ArrivalStats())
        _LOGGER.info(diagnosis.stream_line())
        _LOGGER.info(diagnosis.level_line())
        for warning in diagnosis.warnings():
            _LOGGER.warning(warning)
        text, outcome = self._recognise(
            samples, rate, language, seconds, stream, streamed, arrival
        )
        if self._recorder is not None:
            try:
                self._recorder.save(samples, rate, diagnosis, text, outcome)
            except OSError:
                _LOGGER.exception("could not save recording")
        return text

    def _recognise(
        self,
        samples: np.ndarray,
        rate: int,
        language: str,
        seconds: float,
        stream: StreamSession | None,
        streamed: float,
        arrival: ArrivalStats | None = None,
    ) -> tuple[str, str]:
        """Voice-lock check plus decode; returns (text, outcome)."""
        lock = self._voice_lock
        voice = ""
        embedding = None
        if lock is not None:
            started = time.perf_counter()
            embedding = lock.embed(samples, rate)
            check_ms = (time.perf_counter() - started) * 1000
            if lock.enrolled:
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

        started = time.perf_counter()
        if stream is not None:
            text = stream.finish()
        else:
            text = self._transcriber.transcribe(samples, rate, language).strip()
        decode = time.perf_counter() - started

        timing = f"decode {decode * 1000:.0f} ms"
        if stream is not None:
            timing = (
                f"decode {decode * 1000:.0f} ms after speech "
                f"+ {streamed * 1000:.0f} ms while speaking"
            )
        wall = arrival.wall_seconds() if arrival is not None else 0.0
        factor = seconds / wall if wall > 0 else 0.0
        _LOGGER.info(
            "transcript (%.1fs audio in %.1fs wall, %.2fx, %s, RTF %.2f, "
            "pipeline language %s%s): %s",
            seconds,
            wall,
            factor,
            timing,
            (decode + streamed) / seconds if seconds else 0.0,
            language,
            voice,
            text,
        )
        if lock is not None and embedding is not None and text and not lock.enrolled:
            lock.enrol(embedding, seconds)
        return text, "ok" if text else "empty"
