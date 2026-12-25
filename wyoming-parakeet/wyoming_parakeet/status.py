"""Thread-safe startup status and heartbeat for the status page and /health.

Startup runs in the main thread (model download, unpack) while the page is
served from HTTP threads; once the Wyoming server runs, an asyncio task beats
the heartbeat every few seconds.  /health stays 200 while the add-on is not
ready (the Supervisor must not restart it mid-download) and checks the
heartbeat once it is ready, so a wedged event loop is noticed.
"""

from __future__ import annotations

import threading
import time

#: How often :func:`serve` beats the heartbeat while the event loop runs.
HEARTBEAT_SECONDS = 5.0
#: A heartbeat older than this means the event loop stopped responding.
HEALTH_MAX_AGE = 60.0


class Status:
    """Current startup phase plus a monotonic heartbeat, safe across threads."""

    def __init__(
        self,
        *,
        version: str = "",
        variant: str = "",
        vad: str = "off",
        clock=time.monotonic,
    ) -> None:
        self._clock = clock
        self._mutex = threading.Lock()
        self._phase = "starting"
        self._heartbeat = clock()
        self.version = version
        self.variant = variant
        self.vad = vad

    @property
    def phase(self) -> str:
        with self._mutex:
            return self._phase

    def set_phase(self, phase: str) -> None:
        # A phase change is itself a sign of life, so the first beat after
        # "ready" is never judged against a stale timestamp from startup.
        with self._mutex:
            self._phase = phase
            self._heartbeat = self._clock()

    def beat(self) -> None:
        with self._mutex:
            self._heartbeat = self._clock()

    def heartbeat_age(self) -> float:
        with self._mutex:
            return self._clock() - self._heartbeat

    def healthy(self) -> bool:
        with self._mutex:
            if self._phase != "ready":
                return True
            return self._clock() - self._heartbeat < HEALTH_MAX_AGE

    def summary(self) -> str:
        with self._mutex:
            phase = self._phase
        parts = [phase]
        if self.version:
            parts.append(f"version {self.version}")
        if self.variant:
            parts.append(f"model {self.variant}")
        parts.append(f"VAD {self.vad}")
        return " · ".join(parts)
