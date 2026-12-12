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
from .protocols import Transcriber

_LOGGER = logging.getLogger(__name__)

PROGRAM_NAME = "parakeet-onnx"
PROGRAM_DESCRIPTION = "NVIDIA Parakeet TDT-CTC 110M (sherpa-onnx)"
_PROGRAM_URL = "https://huggingface.co/nvidia/parakeet-tdt_ctc-110m"


def build_info(version: str = __version__, variant: str = "tdt-int8") -> Info:
    """Describe the service the way Home Assistant expects."""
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
                        name=f"parakeet-tdt_ctc-110m-{variant}",
                        description=f"Parakeet TDT-CTC 110M ({variant})",
                        attribution=Attribution(name="NVIDIA", url=_PROGRAM_URL),
                        installed=True,
                        languages=["en"],
                        version="36000",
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
            requested = event.data.get("language") if event.data else None
            _LOGGER.debug("transcribe requested (language=%s, ignored)", requested)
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
            text = await self._finish()
            await self.write_event(Transcript(text=text, language="en").event())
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

    async def _finish(self) -> str:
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
                    self._transcriber.transcribe, samples, rate
                )
        except Exception:  # noqa: BLE001 - a decode failure must not kill the connection
            _LOGGER.exception("transcription failed; sending empty transcript")
            return ""

        text = text.strip()
        _LOGGER.info("transcript (%d samples @ %d Hz): %s", len(samples), rate, text)
        return text
