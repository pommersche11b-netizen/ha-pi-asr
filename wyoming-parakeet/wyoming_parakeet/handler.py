"""Wyoming protocol ASR handler that wraps the Parakeet recognizer.

One handler instance is created per TCP connection.  Audio is buffered between
``audio-start`` and ``audio-stop`` and decoded as one batch: Parakeet is a
non-streaming model and Home Assistant Assist already does VAD, so a full
utterance per request is exactly what arrives.
"""

from __future__ import annotations

import asyncio
import logging

from wyoming.asr import Transcript
from wyoming.audio import AudioChunk, AudioStart
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncEventHandler

from . import __version__
from .audio import pcm_to_float32
from .models import get_variant, model_display_name, resolve_language
from .protocols import Transcriber

_LOGGER = logging.getLogger(__name__)

PROGRAM_NAME = "parakeet-onnx"
PROGRAM_DESCRIPTION = "NVIDIA Parakeet / Canary speech-to-text (sherpa-onnx)"
_PROGRAM_URL = "https://github.com/k2-fsa/sherpa-onnx"


def build_info(version: str = __version__, variant: str = "tdt-int8") -> Info:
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

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    async def handle_event(self, event: Event) -> bool:
        if event.type == "describe":
            info_event = build_info(self._version, self._variant).event()
            _LOGGER.debug("sending info: %s", info_event.data)
            await self.write_event(info_event)
            return True

        if event.type == "transcribe":
            self._reset()
            self._requested_language = (
                event.data.get("language") if event.data else None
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
            if not self._have_format:
                _LOGGER.debug("audio-chunk before audio-start; ignoring")
                return True
            if self._too_long:
                return True

            self._pcm.extend(AudioChunk.from_event(event).audio)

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
            return True

        if event.type == "audio-stop":
            language = resolve_language(self._variant, self._requested_language)
            text = await self._finish(language)
            await self.write_event(Transcript(text=text, language=language).event())
            return True

        _LOGGER.debug("ignoring unsupported event type: %s", event.type)
        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _reset(self) -> None:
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
        self._reset()

        try:
            samples = pcm_to_float32(pcm, width, channels)
        except ValueError as err:
            _LOGGER.error(
                "cannot convert PCM (width=%s channels=%s): %s", width, channels, err
            )
            return ""

        try:
            async with self._lock:
                text = await asyncio.to_thread(
                    self._transcriber.transcribe, samples, rate, language
                )
        except Exception:  # noqa: BLE001 - a decode failure must not kill the connection
            _LOGGER.exception("transcription failed; sending empty transcript")
            return ""

        text = text.strip()
        _LOGGER.info(
            "transcript (%d samples @ %d Hz, %s): %s",
            len(samples),
            rate,
            language,
            text,
        )
        return text
