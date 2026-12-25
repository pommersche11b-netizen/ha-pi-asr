"""Per-command diagnostics: how the audio arrived and what it sounds like.

Wyoming does not say which device is speaking, so a misbehaving satellite has
to be recognised from its audio: arriving slower than real time (a throttled
client), a high noise floor or low signal-to-noise ratio (a poor microphone),
clipping or a DC offset (a broken capture path).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

_FRAME_SECONDS = 0.02
#: Digital zero samples have no finite dB value; stop at a plausible floor
#: instead of letting -200 dBFS make a noisy room look perfect.
_DBFS_FLOOR = -96.0
_EPS = 10 ** (_DBFS_FLOOR / 20)

#: Thresholds for the warnings in :meth:`Diagnosis.warnings`.
SLOW_REALTIME = 0.8
LOW_SNR_DB = 15.0
HIGH_NOISE_DBFS = -45.0
QUIET_SPEECH_DBFS = -35.0
CLIPPED_PERCENT = 0.5
DC_OFFSET = 0.02
ZERO_FRAMES_PERCENT = 10.0

#: Below this the recording holds no audible speech, so judging its SNR or
#: loudness would invent a problem: digital silence measures as 0 dB SNR.
NO_SIGNAL_DBFS = -60.0


@dataclass
class ArrivalStats:
    """Wall-clock arrival of one stream's chunks."""

    clock: Callable[[], float] = time.monotonic
    first: float | None = None
    last: float | None = None
    chunks: int = 0
    longest_gap: float = 0.0
    received_seconds: float = 0.0
    #: Set by :meth:`freeze`: decode latency must not leak into arrival timing.
    frozen_wall: float | None = None

    def chunk(self, seconds: float) -> None:
        self.received_seconds += seconds
        now = self.clock()
        if self.first is None:
            self.first = now
        elif self.last is not None:
            self.longest_gap = max(self.longest_gap, now - self.last)
        self.last = now
        self.chunks += 1

    def wall_seconds(self) -> float:
        if self.frozen_wall is not None:
            return self.frozen_wall
        if self.first is None:
            return 0.0
        return max(self.clock() - self.first, 0.0)

    def freeze(self) -> None:
        """Stop the wall clock now, before a decode that can take milliseconds."""
        if self.frozen_wall is None:
            if self.first is None:
                self.frozen_wall = 0.0
                return
            now = self.clock()
            self.frozen_wall = max(now - self.first, 0.0)
            # A long wait for audio-stop is a gap too, not part of delivery.
            if self.last is not None:
                self.longest_gap = max(self.longest_gap, now - self.last)


@dataclass
class Diagnosis:
    audio_seconds: float
    wall_seconds: float
    chunks: int
    longest_gap: float
    speech_dbfs: float
    noise_dbfs: float
    clipped_percent: float
    dc_offset: float
    zero_percent: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def snr_db(self) -> float:
        return self.speech_dbfs - self.noise_dbfs

    @property
    def realtime(self) -> float:
        """Audio seconds per wall second; 1.0 means it arrived in real time."""
        if self.wall_seconds <= 0:
            return 0.0
        return self.audio_seconds / self.wall_seconds

    def delivery_realtime(self) -> float:
        """Delivery rate with the longest stall removed."""
        effective = self.wall_seconds - self.longest_gap
        if effective <= 0:
            return 0.0
        return self.audio_seconds / effective

    def stream_line(self) -> str:
        return (
            f"stream: {self.audio_seconds:.1f}s audio in {self.wall_seconds:.1f}s wall "
            f"({self.realtime:.2f}x real time), {self.chunks} chunks, "
            f"longest gap {self.longest_gap:.2f}s"
        )

    @property
    def gated(self) -> bool:
        """The pauses are digital zeros, so what is left to measure is speech."""
        return self.zero_percent > ZERO_FRAMES_PERCENT

    def level_line(self) -> str:
        noise = (
            "noise floor n/a, SNR n/a"
            if self.gated
            else f"noise floor {self.noise_dbfs:.0f} dBFS, SNR {self.snr_db:.0f} dB"
        )
        line = (
            f"level: speech {self.speech_dbfs:.0f} dBFS, {noise}, clipped "
            f"{self.clipped_percent:.1f}%, DC offset {self.dc_offset:.3f}"
        )
        if self.gated:
            line += f", {self.zero_percent:.0f}% digital silence (noise gate?)"
        return line

    def warnings(self) -> list[str]:
        found = []
        # Home Assistant sends a short pre-roll burst first, so only judge
        # streams long enough for the arrival rate to mean something.  The
        # longest stall is excluded so one stall only yields the gap warning.
        effective = self.wall_seconds - self.longest_gap
        delivery = self.delivery_realtime()
        if effective >= 1.5 and delivery < SLOW_REALTIME:
            found.append(
                "the device or network delivers audio slower than it is recorded "
                f"({delivery:.2f}x real time over {effective:.1f} s): update the "
                "app on that device; compare wake word with the mic button"
            )
        if self.longest_gap >= 1.0:
            found.append(
                f"{self.longest_gap:.1f}s gap between audio chunks: the client "
                "stalled or the network dropped"
            )
        # A recording with no audible speech measures as 0 dB SNR by
        # construction (both percentiles are the same silence), so judging its
        # noise floor, SNR or loudness would invent problems.
        if self.speech_dbfs < NO_SIGNAL_DBFS and self.noise_dbfs < NO_SIGNAL_DBFS:
            found.append(
                f"no audible speech ({self.speech_dbfs:.0f} dBFS): the client sent "
                "silence, or the microphone is muted; nothing to transcribe"
            )
            return found
        if self.gated:
            pass  # no noise floor to judge
        elif self.noise_dbfs > HIGH_NOISE_DBFS:
            found.append(
                f"high noise floor ({self.noise_dbfs:.0f} dBFS): hiss, hum or "
                "room noise; move the device away from the noise, or lower the "
                "microphone gain"
            )
        elif self.snr_db < LOW_SNR_DB:
            found.append(
                f"low signal-to-noise ratio ({self.snr_db:.0f} dB): the voice is "
                "close to the room noise; speak closer, or move the device away "
                "from the noise"
            )
        if self.speech_dbfs < QUIET_SPEECH_DBFS:
            found.append(
                f"quiet speech ({self.speech_dbfs:.0f} dBFS): far from the microphone "
                "or low mic gain"
            )
        if self.clipped_percent >= CLIPPED_PERCENT:
            found.append(
                f"{self.clipped_percent:.1f}% of samples clipped: mic gain too high"
            )
        if abs(self.dc_offset) >= DC_OFFSET:
            found.append(f"DC offset {self.dc_offset:.3f}: faulty capture path")
        return found

    def tag(self) -> str:
        """Short form for file names."""
        snr = "gated" if self.gated else f"snr{self.snr_db:.0f}"
        return f"{snr}_rt{self.realtime:.2f}"


def _dbfs(value: float) -> float:
    return float(20 * np.log10(max(value, _EPS)))


def loudest_frame_dbfs(samples: np.ndarray, rate: int) -> float:
    """Loudest 20 ms frame RMS in dBFS, with the same floor as :func:`_dbfs`."""
    frame = max(int(rate * _FRAME_SECONDS), 1)
    usable = len(samples) - len(samples) % frame
    if usable < frame:
        return _dbfs(0.0)
    frames = samples[:usable].reshape(-1, frame)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return _dbfs(float(np.max(rms)))


def diagnose(samples: np.ndarray, rate: int, arrival: ArrivalStats) -> Diagnosis:
    """Level statistics of ``samples`` (float32 mono) plus arrival timing."""
    frame = max(int(rate * _FRAME_SECONDS), 1)
    usable = len(samples) - len(samples) % frame
    zero_percent = 0.0
    if usable >= frame:
        frames = samples[:usable].reshape(-1, frame)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        zero = rms == 0
        zero_percent = float(np.mean(zero)) * 100
        nonzero = rms[~zero]
        if nonzero.size:
            # Digital zeros (a noise gate or a mute) would drag the 10th
            # percentile to the floor and invent a huge SNR; skip them.
            speech = _dbfs(float(np.percentile(nonzero, 90)))
            noise = _dbfs(float(np.percentile(nonzero, 10)))
        else:
            speech = noise = _dbfs(0.0)
    else:
        speech = noise = _dbfs(0.0)
    clipped = float(np.mean(np.abs(samples) >= 0.999)) * 100 if len(samples) else 0.0
    dc = float(np.mean(samples)) if len(samples) else 0.0
    return Diagnosis(
        audio_seconds=arrival.received_seconds,
        wall_seconds=arrival.wall_seconds(),
        chunks=arrival.chunks,
        longest_gap=arrival.longest_gap,
        speech_dbfs=speech,
        noise_dbfs=noise,
        clipped_percent=clipped,
        dc_offset=dc,
        zero_percent=zero_percent,
    )
