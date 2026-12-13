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

#: With server-side VAD, give up if nobody starts speaking within this long.
NO_SPEECH_SECONDS = 8.0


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

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    async def handle_event(self, event: Event) -> bool:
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
            audio = chunk.audio
            frame_bytes = self._rate * self._width * self._channels
            self._arrival.chunk(len(audio) / frame_bytes if frame_bytes else 0.0)
            if self._clock_ms is None:
                self._clock_ms = chunk.timestamp or self._start_ms or 0
            self._pcm.extend(audio)

            bytes_per_second = self._rate * self._width * self._channels
            if bytes_per_second > 0:
                duration = len(self._pcm) / bytes_per_second
                if duration > self._max_seconds:
                    _LOGGER.warning(
                        "audio exceeded max_seconds=%s (%.2fs); "
                        "returning empty transcript",
                        self._max_seconds,
                        duration,
                    )
                    self._too_long = True
                    if self._vad_pool is not None:
                        # The client may never send audio-stop; answer now.
                        await self._answer("")
                    return True

            if self._stream is not None:
                await self._feed_stream(audio)
            if self._endpointer is not None:
                await self._run_vad(audio)
            return True

        if event.type == "audio-stop":
            if self._answered:
                self._reset()
                return True
            await self._answer(None)
            return True

        _LOGGER.debug("ignoring unsupported event type: %s", event.type)
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def disconnect(self) -> None:
        self._release_vad()

    async def _answer(self, text: str | None) -> None:
        """Send the one transcript for this stream; ``None`` means decode now."""
        endpointer = self._endpointer
        if endpointer is not None and endpointer.in_voice:
            await self.write_event(
                VoiceStopped(
                    timestamp=self._stamp(int(endpointer.seconds * 1000))
                ).event()
            )
        self._release_vad()
        self._answered = True
        self._silence_seconds = None  # a bare audio-start next uses the default
        language = resolve_language(self._variant, self._requested_language)
        if text is None:
            text = await self._finish(language)
        else:
            self._reset()
        await self.write_event(Transcript(text=text, language=language).event())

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
        self._endpointer = await asyncio.to_thread(
            self._vad_pool.acquire, self._silence_seconds
        )

    def _release_vad(self) -> None:
        if self._endpointer is not None and self._vad_pool is not None:
            self._vad_pool.release(self._endpointer)
        self._endpointer = None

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
                await self.write_event(VoiceStarted(timestamp=stamp).event())
                continue
            _LOGGER.debug("voice stopped at %d ms", stamp)
            await self.write_event(VoiceStopped(timestamp=stamp).event())
            # Decode only up to the detected end, even if a big chunk ran past it.
            end = int(vad_event.timestamp_ms * self._rate / 1000) * frame
            del self._pcm[end:]
            await self._answer(None)
            return
        if (
            not endpointer.heard_speech
            and endpointer.seconds >= self._no_speech_seconds
        ):
            _LOGGER.info(
                "no speech within %.0f s; ending stream", self._no_speech_seconds
            )
            await self._answer("")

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
            async with self._lock:
                started = time.perf_counter()
                await asyncio.to_thread(stream.accept, samples, self._rate)
                self._stream_seconds += time.perf_counter() - started
        except Exception:  # noqa: BLE001 - fall back to one decode at the end
            _LOGGER.exception("streaming decode failed; decoding at the end instead")
            self._stream = None

    def _reset(self) -> None:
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
        if not self._pcm or self._too_long:
            _LOGGER.debug(
                "audio-stop with %s audio; sending empty transcript",
                "over-long" if self._too_long else "empty",
            )
            self._reset()
            return ""

        pcm = bytes(self._pcm)
        rate, width, channels = self._rate, self._width, self._channels
        stream, streamed = self._stream, self._stream_seconds
        arrival = self._arrival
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
            async with self._lock:
                return await asyncio.to_thread(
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
            samples, rate, language, seconds, stream, streamed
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
        _LOGGER.info(
            "transcript (%.1fs audio, %s, RTF %.2f, pipeline language %s%s): %s",
            seconds,
            timing,
            (decode + streamed) / seconds if seconds else 0.0,
            language,
            voice,
            text,
        )
        if lock is not None and embedding is not None and text and not lock.enrolled:
            lock.enrol(embedding, seconds)
        return text, "ok" if text else "empty"
