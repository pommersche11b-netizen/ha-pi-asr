"""Log progress of long model downloads and extractions.

A 0.6B model is ~490 MB; on a Pi that is minutes of download and minutes of
bz2 decompression, so the log must show it is moving and how fast.
"""

from __future__ import annotations

import logging
import time
from typing import BinaryIO

_MB = 1024 * 1024


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    return f"{seconds // 60}m{seconds % 60:02d}s"


class Progress:
    """Logs every ``step`` percent of ``total`` bytes, plus a heartbeat."""

    def __init__(
        self,
        logger: logging.Logger,
        label: str,
        total: int,
        *,
        step: int = 5,
        heartbeat: float = 30.0,
        clock=time.monotonic,
    ) -> None:
        self._logger = logger
        self._label = label
        self._total = max(total, 1)
        self._step = step
        self._heartbeat = heartbeat
        self._clock = clock
        self._start = clock()
        self._last_time = self._start
        self._last_bytes = 0
        self._next_percent = step
        self.done = 0

    def update(self, nbytes: int) -> None:
        self.done += nbytes
        now = self._clock()
        percent = self.done * 100 // self._total
        if percent >= self._next_percent or now - self._last_time >= self._heartbeat:
            self._log(now, min(percent, 100))
            while self._next_percent <= percent:
                self._next_percent += self._step

    def _log(self, now: float, percent: int) -> None:
        elapsed = max(now - self._start, 1e-6)
        recent = (self.done - self._last_bytes) / max(now - self._last_time, 1e-6)
        average = self.done / elapsed
        remaining = max(self._total - self.done, 0)
        eta = _duration(remaining / average) if average > 0 else "?"
        self._logger.info(
            "%s %3d%% (%.1f/%.1f MB) %.2f MB/s now, %.2f MB/s avg, eta %s",
            self._label,
            percent,
            self.done / _MB,
            self._total / _MB,
            recent / _MB,
            average / _MB,
            eta,
        )
        self._last_time = now
        self._last_bytes = self.done

    def finish(self, what: str = "done") -> None:
        elapsed = max(self._clock() - self._start, 1e-6)
        self._logger.info(
            "%s %s: %.1f MB in %s (%.2f MB/s avg)",
            self._label,
            what,
            self.done / _MB,
            _duration(elapsed),
            self.done / _MB / elapsed,
        )


class CountingReader:
    """File wrapper that reports bytes read to a :class:`Progress`."""

    def __init__(self, handle: BinaryIO, progress: Progress) -> None:
        self._handle = handle
        self._progress = progress

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        self._progress.update(len(data))
        return data

    def readinto(self, buffer) -> int:  # pragma: no cover - bz2 uses read()
        count = self._handle.readinto(buffer)
        self._progress.update(count or 0)
        return count

    def close(self) -> None:
        self._handle.close()
