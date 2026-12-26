"""Cut long pauses out of Cohere audio before the batch decode.

Cohere's decoder cost grows with the audio length, so a long silence between
two commands is decoded for nothing.  Silero VAD finds the speech, and pauses
longer than a couple of seconds are shortened, keeping real audio around the
speech and around quieter words the detector may have missed.  The cut audio is
only used for the decode: diagnosis, recordings and voice lock keep the full
buffer.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from .audio import resample
from .trim import AUDIBLE_FLOOR, FRAME_SECONDS, NOISE_FACTOR, SPEECH_FACTOR

_LOGGER = logging.getLogger(__name__)

RATE = 16000
#: Silero scores 512-sample windows at 16 kHz.
WINDOW = 512
THRESHOLD = 0.5
MIN_SILENCE_SECONDS = 0.1
MIN_SPEECH_SECONDS = 0.25
#: Added to the longest recording the handler accepts: sherpa's
#: max_speech_duration must exceed the audio fed to it, or it quietly ends a
#: segment after a short silence (see vad.py).
MAX_SECONDS_MARGIN = 5.0
#: Audio shorter than this is not worth cutting.
MIN_AUDIO_SECONDS = 3.0
#: A result shorter than this is not worth the risk of having dropped speech.
MIN_KEPT_SECONDS = 1.0
#: Real audio kept before and after speech and audible frames.
KEEP_SECONDS = 0.5
#: Pauses up to this long between speech stay untouched.
MAX_PAUSE_SECONDS = 1.8


def _make_detector(model_path: Path, max_seconds: float):
    import sherpa_onnx

    longest = max_seconds + MAX_SECONDS_MARGIN
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(model_path)
    config.silero_vad.threshold = THRESHOLD
    config.silero_vad.min_silence_duration = MIN_SILENCE_SECONDS
    config.silero_vad.min_speech_duration = MIN_SPEECH_SECONDS
    config.silero_vad.max_speech_duration = longest
    config.sample_rate = RATE
    config.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(
        config, buffer_size_in_seconds=longest + 5.0
    )


class PauseCutter:
    """Shorten long pauses in one recording; safe to call from worker threads."""

    def __init__(self, model_path: Path, max_seconds: float) -> None:
        self._detector = _make_detector(model_path, max_seconds)
        self._lock = threading.Lock()

    def cut(self, samples: np.ndarray, rate: int) -> np.ndarray:
        """Return ``samples`` with long pauses shortened, or it unchanged."""
        try:
            if rate <= 0 or samples.size < MIN_AUDIO_SECONDS * rate:
                return samples
            segments = self._segments(samples, rate)
            if not segments:
                return samples
            spans = self._spans(samples, rate, segments)
            kept = sum(end - start for start, end in spans)
            if kept < MIN_KEPT_SECONDS * rate or kept >= samples.size:
                return samples
            return np.concatenate([samples[start:end] for start, end in spans])
        except Exception:  # noqa: BLE001 - a failed cut must not lose the audio
            _LOGGER.warning(
                "pause cutting failed; decoding the uncut audio", exc_info=True
            )
            return samples

    def _segments(self, samples: np.ndarray, rate: int) -> list[tuple[int, int]]:
        """Silero speech segments mapped back to sample indices of ``samples``."""
        pcm = np.ascontiguousarray(samples, dtype=np.float32)
        if rate != RATE:
            pcm = resample(pcm, rate, RATE)
        found: list[tuple[int, int]] = []
        with self._lock:
            detector = self._detector
            detector.reset()
            try:
                for offset in range(0, pcm.size, WINDOW):
                    chunk = pcm[offset : offset + WINDOW]
                    if chunk.size < WINDOW:
                        chunk = np.pad(chunk, (0, WINDOW - chunk.size))
                    detector.accept_waveform(chunk)
                    self._collect(detector, found)
                detector.flush()
                self._collect(detector, found)
            finally:
                detector.reset()
        mapped = []
        for start, length in found:
            if rate == RATE:
                begin, end = start, start + length
            else:
                begin = round(start * rate / RATE)
                end = round((start + length) * rate / RATE)
            begin = max(0, begin)
            end = min(samples.size, end)
            if end > begin:
                mapped.append((begin, end))
        return mapped

    @staticmethod
    def _collect(detector, found: list[tuple[int, int]]) -> None:
        while not detector.empty():
            piece = detector.front
            found.append((int(piece.start), int(len(piece.samples))))
            detector.pop()

    def _spans(
        self, samples: np.ndarray, rate: int, segments: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Kept sample ranges, built from speech and audible runs."""
        sources = sorted(segments + self._audible(samples, rate))
        if not sources:
            return []
        merged = [list(sources[0])]
        max_pause = MAX_PAUSE_SECONDS * rate
        for start, end in sources[1:]:
            if start - merged[-1][1] <= max_pause:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        pad = int(KEEP_SECONDS * rate)
        spans: list[list[int]] = []
        for start, end in merged:
            start = max(0, start - pad)
            end = min(samples.size, end + pad)
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], end)
            else:
                spans.append([start, end])
        return [(start, end) for start, end in spans]

    @staticmethod
    def _audible(samples: np.ndarray, rate: int) -> list[tuple[int, int]]:
        """Runs of audible 20 ms frames outside the VAD's speech segments."""
        frame = max(int(rate * FRAME_SECONDS), 1)
        count = samples.size // frame
        if count == 0:
            return []
        frames = samples[: count * frame].astype(np.float64).reshape(count, frame)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        threshold = max(
            AUDIBLE_FLOOR,
            NOISE_FACTOR * float(np.percentile(rms, 10)),
            SPEECH_FACTOR * float(np.percentile(rms, 90)),
        )
        audible = rms > threshold
        steady = (
            np.convolve(audible.astype(np.int32), np.ones(5, dtype=np.int32), "same")
            >= 4
        )
        edges = np.flatnonzero(
            np.diff(np.concatenate(([0], steady.astype(np.int8), [0])))
        )
        runs: list[tuple[int, int]] = []
        for index in range(0, edges.size, 2):
            start = int(edges[index]) * frame
            end = min(int(edges[index + 1]) * frame, samples.size)
            if end > start:
                runs.append((start, end))
        return runs
