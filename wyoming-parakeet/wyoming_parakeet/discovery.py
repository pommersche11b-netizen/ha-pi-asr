"""Announce the Wyoming service to the Home Assistant Supervisor.

Runs as an asyncio task next to the Wyoming server: waits until the listener
accepts on our port (the first model download can take minutes, so the server
starts only after it), then POSTs the discovery record once.  Failures are
logged once and never fatal; the token is never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import urllib.request

_LOGGER = logging.getLogger(__name__)

DISCOVERY_URL = "http://supervisor/discovery"
#: Seconds per HTTP attempt.
POST_TIMEOUT_SECONDS = 10.0
#: How often to probe whether our own Wyoming listener is accepting yet.
LISTEN_POLL_SECONDS = 0.5
#: Total POST attempts and first backoff between them.
POST_TRIES = 5
BACKOFF_SECONDS = 1.0


def _request_discovery(token: str, uri: str, timeout: float) -> None:
    body = json.dumps({"service": "wyoming", "config": {"uri": uri}}).encode("utf-8")
    request = urllib.request.Request(
        DISCOVERY_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout):
        pass


async def _wait_for_listener(host: str, port: int, interval: float) -> None:
    """Poll until something accepts connections on ``port``."""
    target = host if host not in ("", "0.0.0.0", "::") else "127.0.0.1"
    while True:
        try:
            _reader, writer = await asyncio.wait_for(
                asyncio.open_connection(target, port), timeout=1.0
            )
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            return
        except (OSError, TimeoutError):
            await asyncio.sleep(interval)


async def announce(
    host: str,
    port: int,
    *,
    token: str | None = None,
    poll_interval: float = LISTEN_POLL_SECONDS,
    tries: int = POST_TRIES,
    backoff: float = BACKOFF_SECONDS,
    timeout: float = POST_TIMEOUT_SECONDS,
) -> None:
    """Wait for the listener, then post the discovery record; never raises."""
    if token is None:
        token = os.environ.get("SUPERVISOR_TOKEN", "").strip()
    if not token:
        _LOGGER.info("SUPERVISOR_TOKEN unset (standalone mode); skipping discovery")
        return

    await _wait_for_listener(host, port, poll_interval)
    uri = f"tcp://{socket.gethostname()}:{port}"
    delay = backoff
    for attempt in range(1, tries + 1):
        try:
            await asyncio.to_thread(_request_discovery, token, uri, timeout)
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - discovery must never be fatal
            if attempt < tries:
                await asyncio.sleep(delay)
                delay *= 2
                continue
            _LOGGER.warning(
                "discovery failed after %d tries for %s (%s); "
                "add the integration manually",
                tries,
                uri,
                err,
            )
            return
        _LOGGER.info("discovery posted for %s", uri)
        return
