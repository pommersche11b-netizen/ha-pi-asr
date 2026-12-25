"""Supervisor discovery: waits for the listener, posts once, never fatal."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest

from wyoming_parakeet import discovery

_ENV_TOKEN = "SUPERVISOR_TOKEN"


async def _listener(port: int):
    async def _handle(reader, writer):
        writer.close()
        await writer.wait_closed()

    return await asyncio.start_server(_handle, "127.0.0.1", port)


async def test_missing_token_logs_one_info_line_and_posts_nothing(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(_ENV_TOKEN, raising=False)

    def _boom(*args, **kwargs):
        raise AssertionError("must not post without a token")

    monkeypatch.setattr(discovery.urllib.request, "urlopen", _boom)
    with caplog.at_level(logging.INFO, logger="wyoming_parakeet.discovery"):
        await discovery.announce("127.0.0.1", 1, poll_interval=0.001)

    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1
    assert "SUPERVISOR_TOKEN" in lines[0]


async def test_announce_waits_for_listener_then_posts(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    server = await _listener(0)
    port = server.sockets[0].getsockname()[1]
    monkeypatch.setattr(discovery.socket, "gethostname", lambda: "addon-host")
    captured: list = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        captured.append((request, timeout))
        return _Response()

    monkeypatch.setattr(discovery.urllib.request, "urlopen", fake_urlopen)
    try:
        with caplog.at_level(logging.INFO, logger="wyoming_parakeet.discovery"):
            await discovery.announce(
                "127.0.0.1", port, token="top-secret", poll_interval=0.001
            )
    finally:
        server.close()
        await server.wait_closed()

    assert len(captured) == 1
    request, timeout = captured[0]
    assert timeout == discovery.POST_TIMEOUT_SECONDS
    assert request.full_url == "http://supervisor/discovery"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer top-secret"
    assert json.loads(request.data) == {
        "service": "wyoming",
        "config": {"uri": f"tcp://addon-host:{port}"},
    }
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and f"tcp://addon-host:{port}" in messages[0]
    assert "top-secret" not in caplog.text


async def test_announce_retries_then_logs_one_warning_without_token(
    monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    server = await _listener(0)
    port = server.sockets[0].getsockname()[1]
    calls = []

    def failing_urlopen(request, timeout=None):
        calls.append(request)
        raise OSError("supervisor unreachable")

    monkeypatch.setattr(discovery.urllib.request, "urlopen", failing_urlopen)
    try:
        with caplog.at_level(logging.WARNING, logger="wyoming_parakeet.discovery"):
            await discovery.announce(
                "127.0.0.1",
                port,
                token="top-secret",
                poll_interval=0.001,
                tries=3,
                backoff=0.001,
            )
    finally:
        server.close()
        await server.wait_closed()

    assert len(calls) == 3
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "failed after 3 tries" in warnings[0].getMessage()
    assert "top-secret" not in caplog.text


async def test_announce_is_cancelled_cleanly_while_waiting(monkeypatch) -> None:
    task = asyncio.create_task(
        discovery.announce("127.0.0.1", 1, token="secret", poll_interval=0.05)
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_discovery_has_no_shell_script_left() -> None:
    root = Path(__file__).resolve().parents[1]
    run_sh = (root / "run.sh").read_text()
    assert "post_discovery" not in run_sh
    assert "curl" not in run_sh
    assert "exec python3 -m wyoming_parakeet" in run_sh
