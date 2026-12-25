"""Status/heartbeat, /health, and the startup page over a real HTTP socket."""

from __future__ import annotations

import asyncio
import http.client
import importlib.util
import sys
from pathlib import Path

import pytest

from wyoming_parakeet import __main__ as main_module
from wyoming_parakeet.recordings import serve_web
from wyoming_parakeet.status import Status

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_addon_config.py"
_spec = importlib.util.spec_from_file_location("check_addon_config", _SCRIPT)
assert _spec is not None and _spec.loader is not None
check_addon = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = check_addon
_spec.loader.exec_module(check_addon)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _get(port: int, path: str, method: str = "GET") -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_status_phases_summary_and_health_rule() -> None:
    clock = _Clock()
    status = Status(version="0.8.0", variant="tdt-int8", vad="on, 0.7s", clock=clock)

    assert status.phase == "starting"
    assert status.healthy()  # not ready yet: the Supervisor must not restart
    status.set_phase("preparing model tdt-int8")
    assert status.healthy()

    status.set_phase("ready")
    assert status.healthy()
    clock.now += 61.0
    assert not status.healthy()  # heartbeat is 61 s old
    status.beat()
    assert status.healthy()

    summary = status.summary()
    assert "ready" in summary
    assert "0.8.0" in summary and "tdt-int8" in summary and "VAD on, 0.7s" in summary


def test_page_shows_status_and_health_over_http(tmp_path) -> None:
    clock = _Clock()
    status = Status(version="0.8.0", variant="tdt-int8", vad="off", clock=clock)
    server = serve_web(None, 0, status)
    port = server.server_address[1]
    try:
        code, body = _get(port, "/health")
        assert (code, body) == (200, b"ok")
        code, body = _get(port, "/")
        assert code == 200
        page = body.decode()
        assert "Status: starting" in page
        assert "0.8.0" in page and "tdt-int8" in page and "VAD off" in page

        status.set_phase("ready")
        clock.now += 61.0
        assert _get(port, "/health")[0] == 503
        status.beat()
        assert _get(port, "/health") == (200, b"ok")
        assert _get(port, "/health", "HEAD")[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_page_starts_when_debug_dir_is_unusable_and_before_model_download(
    tmp_path, monkeypatch
) -> None:
    port = _free_port()
    bad_debug_dir = tmp_path / "not-a-directory"
    bad_debug_dir.write_text("x")
    seen: dict = {}
    servers = []

    real_serve_web = main_module.serve_web

    def capture_serve_web(recorder, web_port, status=None, **kwargs):
        server = real_serve_web(recorder, web_port, status, **kwargs)
        servers.append(server)
        return server

    def fake_ensure_model(*args, **kwargs):
        seen["health"] = _get(port, "/health")
        code, body = _get(port, "/")
        seen["page"] = (code, body.decode())
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(main_module, "serve_web", capture_serve_web)
    monkeypatch.setattr("wyoming_parakeet.download.ensure_model", fake_ensure_model)
    try:
        assert (
            main_module.main(
                [
                    "--model-dir",
                    str(tmp_path / "models"),
                    "--debug-dir",
                    str(bad_debug_dir),
                    "--web-port",
                    str(port),
                    "--no-vad",
                ]
            )
            == 1
        )
        assert seen["health"] == (200, b"ok")
        code, page = seen["page"]
        assert code == 200
        assert "preparing model tdt-int8" in page
        assert "Keep recordings for troubleshooting" in page
        assert "all.zip" not in page
        # The phase became failed after the exception; page still answers.
        code, body = _get(port, "/")
        assert code == 200 and "failed" in body.decode()
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


async def test_serve_beats_heartbeat_and_cancels_cleanly(monkeypatch) -> None:
    class _Dummy:
        def transcribe(self, samples, rate, language=None):
            return ""

    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    monkeypatch.setattr(main_module, "HEARTBEAT_SECONDS", 0.02)
    clock = _Clock()
    status = Status(version="0.8.0", variant="tdt-int8", clock=clock)
    status.set_phase("ready")
    port = _free_port()
    task = asyncio.create_task(
        main_module.serve(
            f"tcp://127.0.0.1:{port}",
            _Dummy(),
            max_seconds=30,
            variant="tdt-int8",
            status=status,
        )
    )
    try:
        for _ in range(200):
            try:
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                await writer.wait_closed()
                break
            except OSError:
                await asyncio.sleep(0.01)
        clock.now += 30.0
        await asyncio.sleep(0.1)
        assert status.heartbeat_age() < 5.0
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--num-threads", "0"),
        ("--num-threads", "17"),
        ("--max-seconds", "4"),
        ("--max-seconds", "301"),
    ],
)
def test_cli_rejects_values_outside_the_schema(flag: str, value: str) -> None:
    assert main_module.main(["--model-dir", "/unused", flag, value]) == 2


def test_config_check_fails_when_an_option_lacks_a_translation(tmp_path) -> None:
    source = Path(__file__).resolve().parents[1]
    addon = tmp_path / "addon"
    (addon / "translations").mkdir(parents=True)
    for name in ("config.yaml", "Dockerfile", "DOCS.md", "CHANGELOG.md", "run.sh"):
        (addon / name).write_text((source / name).read_text())
    (addon / "requirements.txt").write_text((source / "requirements.txt").read_text())
    for lang in ("en", "de"):
        text = (source / "translations" / f"{lang}.yaml").read_text()
        (addon / "translations" / f"{lang}.yaml").write_text(text)

    assert check_addon.check(addon / "config.yaml") == []

    de_path = addon / "translations" / "de.yaml"
    lines = de_path.read_text().splitlines()
    # Drop the "log_level" block (its name and description lines).
    stripped = []
    skipping = False
    for line in lines:
        if line.startswith("  log_level:"):
            skipping = True
            continue
        if skipping and line.startswith("    "):
            continue
        skipping = False
        stripped.append(line)
    de_path.write_text("\n".join(stripped) + "\n")

    errors = check_addon.check(addon / "config.yaml")
    assert any("log_level" in err and "de.yaml" in err for err in errors)


def test_page_reloads_itself_only_until_the_model_is_ready() -> None:
    from wyoming_parakeet.recordings import _render_page

    status = Status(variant="tdt-int8")
    status.set_phase("preparing model tdt-int8")
    assert b'http-equiv="refresh"' in _render_page(None, status)
    status.set_phase("ready")
    assert b'http-equiv="refresh"' not in _render_page(None, status)


def test_decode_speed_averages_per_word_list_state() -> None:
    from wyoming_parakeet.status import DecodeSpeed

    speed = DecodeSpeed()

    assert speed.add("on", 0.1, 2.0) == "50 ms per audio second (average 50 over 1)"
    assert speed.add("on", 0.3, 2.0) == "150 ms per audio second (average 100 over 2)"
    # Another state starts its own average; no audio is not a measurement.
    assert speed.add("off", 0.1, 1.0) == "100 ms per audio second (average 100 over 1)"
    assert speed.add("off", 0.1, 0.0) == ""
