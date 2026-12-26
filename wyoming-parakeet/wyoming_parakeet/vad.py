"""Server-side voice activity detection (Silero VAD via sherpa-onnx).

When enabled, the add-on tells Home Assistant it detects the end of speech
itself (``requires_external_vad: false``).  Each audio stream is scored as it
arrives; ``voice-started`` / ``voice-stopped`` events are sent to the client and
the transcript is returned as soon as the speaker has been silent for
``silence_seconds``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import resample

_LOGGER = logging.getLogger(__name__)

VAD_SAMPLE_RATE = 16000
VAD_FILE = "silero_vad.onnx"
VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
VAD_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"

DEFAULT_SILENCE_SECONDS = 0.7
MIN_SPEECH_SECONDS = 0.25
SPEECH_THRESHOLD = 0.5
#: A short silence that starts an early decode (see early.py).
EARLY_SILENCE_SECONDS = 0.3

#: Sensitive check of the sound after an early pause (see
#: VadPool.may_hold_speech).  Measured on synthetic sounds: flags soft words
#: the main threshold misses, while ignoring clicks and most bumps.
TAIL_THRESHOLD = 0.2
TAIL_MIN_SPEECH_SECONDS = 0.03
TAIL_MIN_SILENCE_SECONDS = 0.1

#: Home Assistant's own seconds-of-silence for the per-satellite
#: "finished speaking detection" levels (assist_pipeline/vad.py).  "default"
#: maps to the configured ``vad_silence_seconds`` instead.
SENSITIVITY_SECONDS = {"relaxed": 1.25, "aggressive": 0.25}


def silence_for(sensitivity: str | None, configured: float) -> float:
    """Seconds of silence that end a command for a requested sensitivity."""
    level = str(sensitivity).lower() if sensitivity is not None else "default"
    # Relaxed never waits less, and aggressive never more, than the configured value.
    if level == "relaxed":
        return max(SENSITIVITY_SECONDS["relaxed"], configured)
    if level == "aggressive":
        return min(SENSITIVITY_SECONDS["aggressive"], configured)
    return configured


def ensure_vad_model(model_dir: Path, allow_download: bool = True) -> Path:
    """Return the Silero model path, downloading and verifying it if missing."""
    target = Path(model_dir) / VAD_FILE
    if target.is_file():
        return target
    if not allow_download:
        raise FileNotFoundError(f"{target} missing and downloads are disabled")

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vad-", dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _LOGGER.info("downloading %s", VAD_URL)
        started = time.monotonic()
        with urllib.request.urlopen(VAD_URL, timeout=60) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != VAD_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for {VAD_FILE}: expected {VAD_SHA256}, got {actual}"
            )
        tmp.write_bytes(data)
        os.replace(tmp, target)
        _LOGGER.info(
            "VAD model ready: %.1f MB in %.1fs, SHA-256 verified",
            len(data) / (1024 * 1024),
            time.monotonic() - started,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return target


@dataclass
class VadEvent:
    """``started`` or ``stopped``, ``timestamp_ms`` after the stream began."""

    kind: str
    timestamp_ms: int


#: Silero scores fixed 512-sample windows; feeding sherpa larger blocks makes it
#: report one aggregate state per call and miss the end of speech.
WINDOW = 512

#: Like Home Assistant's command_seconds: a command lasts at least this long
#: (from detected speech start, silence included), so a pause right after the
#: first word does not end it.
MIN_COMMAND_SECONDS = 1.0


class Endpointer:
    """Turn a 16 kHz float32 stream into speech start/stop events."""

    def __init__(
        self,
        detector,
        silence_seconds: float,
        min_command_seconds: float = MIN_COMMAND_SECONDS,
    ) -> None:
        self._detector = detector
        self.silence_seconds = silence_seconds
        self._min_command = int(min_command_seconds * VAD_SAMPLE_RATE)
        self.reset()

    def reset(self, hold: bool = False) -> None:
        self._detector.reset()
        self._pending = np.zeros(0, dtype=np.float32)
        self._samples = 0
        self._speaking = False
        self._started_at: int | None = None
        self._stop_at: int | None = None
        self.stopped_at: int | None = None
        #: Hold mode (resume listening): keep scoring after ``stopped`` and
        #: report ``resumed`` when speech comes back.  Off by default and set
        #: per acquire/reset so a pooled endpointer never leaks it.
        self.hold = bool(hold)

    def restore_stop(self, stopped_at: int | None) -> None:
        """Put the last stop back (a held stop answered before a resume)."""
        self.stopped_at = stopped_at

    @property
    def seconds(self) -> float:
        return self._samples / VAD_SAMPLE_RATE

    @property
    def heard_speech(self) -> bool:
        return self._started_at is not None

    @property
    def in_voice(self) -> bool:
        """``voice-started`` was reported and ``voice-stopped`` was not."""
        return self._started_at is not None and self.stopped_at is None

    @property
    def speech_start_seconds(self) -> float | None:
        """True speech start (first window minus the minimum speech length)."""
        if self._started_at is None:
            return None
        start = max(self._started_at - int(MIN_SPEECH_SECONDS * VAD_SAMPLE_RATE), 0)
        return start / VAD_SAMPLE_RATE

    @property
    def speech_end_seconds(self) -> float | None:
        """Where speech really stopped, without the endpointer's silence."""
        if self.stopped_at is None:
            return None
        end = self.stopped_at - self.silence_seconds * VAD_SAMPLE_RATE
        return max(end, 0.0) / VAD_SAMPLE_RATE

    def process(self, samples: np.ndarray) -> list[VadEvent]:
        """Feed samples; return the start/stop transitions they caused.

        After ``stopped`` the stream is over unless hold mode is on: then it
        keeps scoring and reports ``resumed`` when speech comes back.
        """
        if samples.size == 0:
            return []
        if self.stopped_at is not None and not self.hold:
            return []
        buffer = np.concatenate((self._pending, samples.astype(np.float32)))
        events: list[VadEvent] = []
        offset = 0
        while offset + WINDOW <= buffer.size:
            self._detector.accept_waveform(buffer[offset : offset + WINDOW])
            offset += WINDOW
            self._samples += WINDOW
            speaking = bool(self._detector.is_speech_detected())
            while not self._detector.empty():
                self._detector.pop()

            if speaking and not self._speaking:
                if self.stopped_at is not None:
                    # Speech came back after a held stop.
                    self.stopped_at = None
                    self._stop_at = None
                    events.append(VadEvent("resumed", self._ms(self._samples)))
                elif self._stop_at is not None:
                    self._stop_at = None  # resumed inside the minimum command time
                elif self._started_at is None:
                    self._started_at = self._samples
                    events.append(VadEvent("started", self._ms(self._samples)))
            elif self._speaking and not speaking:
                self._stop_at = self._samples
            self._speaking = speaking

            if self._stop_at is not None and self._started_at is not None:
                # The minimum command is counted from true speech start, not
                # from the first detection window, so short commands end sooner.
                speech_start = max(
                    self._started_at - int(MIN_SPEECH_SECONDS * VAD_SAMPLE_RATE), 0
                )
                if self._samples - speech_start >= self._min_command:
                    self.stopped_at = self._stop_at
                    events.append(VadEvent("stopped", self._ms(self._stop_at)))
                    if not self.hold:
                        self._pending = np.zeros(0, dtype=np.float32)
                        return events
                    self._stop_at = None
        self._pending = buffer[offset:].copy()
        return events

    def _ms(self, samples: int) -> int:
        return samples * 1000 // VAD_SAMPLE_RATE


class PauseWatcher:
    """Report pauses and resumed speech in a 16 kHz stream.

    Unlike :class:`Endpointer` it never stops: every speech -> silence and
    silence -> speech transition is reported, with the stream position in ms at
    the end of the window that caused it.
    """

    def __init__(self, detector) -> None:
        self._detector = detector
        self.reset()

    def reset(self) -> None:
        self._detector.reset()
        self._pending = np.zeros(0, dtype=np.float32)
        self._samples = 0
        self._speaking = False
        self._paused = False

    def process(self, samples: np.ndarray) -> list[VadEvent]:
        if samples.size == 0:
            return []
        buffer = np.concatenate((self._pending, samples.astype(np.float32)))
        events: list[VadEvent] = []
        offset = 0
        while offset + WINDOW <= buffer.size:
            self._detector.accept_waveform(buffer[offset : offset + WINDOW])
            offset += WINDOW
            self._samples += WINDOW
            speaking = bool(self._detector.is_speech_detected())
            while not self._detector.empty():
                self._detector.pop()
            if speaking and not self._speaking:
                if self._paused:
                    events.append(VadEvent("resumed", self._ms(self._samples)))
                self._paused = False
                self._speaking = True
            elif not speaking and self._speaking:
                events.append(VadEvent("paused", self._ms(self._samples)))
                self._speaking = False
                self._paused = True
        self._pending = buffer[offset:].copy()
        return events

    @staticmethod
    def _ms(samples: int) -> int:
        return samples * 1000 // VAD_SAMPLE_RATE


class VadPool:
    """Reuse Silero detectors across requests; building one costs ~0.1-0.4 s."""

    #: Idle detectors kept per silence value; more are built on demand.
    MAX_IDLE = 2

    def __init__(
        self,
        model: Path,
        silence_seconds: float,
        max_speech_seconds: float = 30.0,
        threshold: float = SPEECH_THRESHOLD,
        early_pause_seconds: float = EARLY_SILENCE_SECONDS,
        early_threshold: float | None = None,
    ) -> None:
        self._model = str(model)
        self.silence_seconds = silence_seconds
        #: How sure Silero must be that a window is speech.
        self.threshold = threshold
        #: Silence that starts an early decode (see early.py).
        self.early_pause_seconds = early_pause_seconds
        #: Threshold of the pause watcher; ``None`` follows ``threshold``.
        self.early_threshold = threshold if early_threshold is None else early_threshold
        # sherpa defaults this to 20 s, then quietly ends speech after 0.1 s of
        # silence; keep it beyond the handler's own max_seconds cap.
        self._max_speech = max_speech_seconds + 5.0
        self._idle: dict[float, list[Endpointer]] = {}
        self._idle_watchers: list[PauseWatcher] = []
        self._mutex = threading.Lock()
        self._tail_detector = None
        self._tail_lock = threading.Lock()
        self._tail_warned = False

    def _make_detector(
        self,
        silence_seconds: float,
        *,
        threshold: float | None = None,
        min_speech_seconds: float | None = None,
    ):
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = self._model
        config.silero_vad.min_silence_duration = silence_seconds
        config.silero_vad.min_speech_duration = (
            MIN_SPEECH_SECONDS if min_speech_seconds is None else min_speech_seconds
        )
        config.silero_vad.threshold = self.threshold if threshold is None else threshold
        config.silero_vad.max_speech_duration = self._max_speech
        config.sample_rate = VAD_SAMPLE_RATE
        config.num_threads = 1
        return sherpa_onnx.VoiceActivityDetector(
            config, buffer_size_in_seconds=self._max_speech + 5.0
        )

    def _build(self, silence_seconds: float) -> Endpointer:
        return Endpointer(self._make_detector(silence_seconds), silence_seconds)

    def _build_watcher(self) -> PauseWatcher:
        return PauseWatcher(
            self._make_detector(
                self.early_pause_seconds, threshold=self.early_threshold
            )
        )

    def acquire(
        self, silence_seconds: float | None = None, *, hold: bool = False
    ) -> Endpointer:
        silence = round(silence_seconds or self.silence_seconds, 3)
        with self._mutex:
            idle = self._idle.get(silence)
            endpointer = idle.pop() if idle else None
        if endpointer is None:
            endpointer = self._build(silence)
        endpointer.reset(hold=hold)
        return endpointer

    def release(self, endpointer: Endpointer) -> None:
        endpointer.hold = False
        with self._mutex:
            idle = self._idle.setdefault(endpointer.silence_seconds, [])
            if len(idle) < self.MAX_IDLE:
                idle.append(endpointer)

    def acquire_watcher(self) -> PauseWatcher:
        with self._mutex:
            watcher = self._idle_watchers.pop() if self._idle_watchers else None
        if watcher is None:
            watcher = self._build_watcher()
        watcher.reset()
        return watcher

    def release_watcher(self, watcher: PauseWatcher) -> None:
        with self._mutex:
            if len(self._idle_watchers) < self.MAX_IDLE:
                self._idle_watchers.append(watcher)

    def may_hold_speech(self, samples: np.ndarray, rate: int) -> bool:
        """Sensitive check whether a short stretch holds speech.

        Used by early decode on the sound after a pause, where the main
        detector's threshold misses soft words but trim_silence still keeps
        them.  Any failure returns True, so the command is decoded normally.
        """
        if samples.size == 0:
            return False
        with self._tail_lock:
            try:
                if self._tail_detector is None:
                    self._tail_detector = self._make_detector(
                        TAIL_MIN_SILENCE_SECONDS,
                        threshold=TAIL_THRESHOLD,
                        min_speech_seconds=TAIL_MIN_SPEECH_SECONDS,
                    )
                detector = self._tail_detector
                detector.reset()
                try:
                    audio = resample(samples, rate, VAD_SAMPLE_RATE)
                    padding = (-audio.size) % WINDOW
                    if padding:
                        audio = np.concatenate(
                            (audio, np.zeros(padding, dtype=np.float32))
                        )
                    for offset in range(0, audio.size, WINDOW):
                        detector.accept_waveform(audio[offset : offset + WINDOW])
                        if detector.is_speech_detected() or not detector.empty():
                            return True
                    return False
                finally:
                    detector.reset()
            except Exception:  # noqa: BLE001 - safe side: decode normally
                if not self._tail_warned:
                    self._tail_warned = True
                    _LOGGER.warning(
                        "early tail check failed; decoding normally at the end",
                        exc_info=True,
                    )
                return True
