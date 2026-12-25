"""Recorder: pruning, sidecars, name resolution, zip — and the download page."""

from __future__ import annotations

import http.client
import io
import json
import socket
import struct
import time
import zipfile
from pathlib import Path

import numpy as np

from wyoming_parakeet.diag import ArrivalStats, Diagnosis, diagnose
from wyoming_parakeet.recordings import RECORDINGS_OPTION, Recorder, serve_web

RATE = 16000


class _StubTime:
    """A clock that advances a second per call, so names never collide."""

    strftime = staticmethod(time.strftime)
    localtime = staticmethod(time.localtime)

    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def time(self) -> float:
        self.now += 1.0
        return self.now


def _fixed_clock(monkeypatch) -> None:
    import wyoming_parakeet.recordings as recordings

    monkeypatch.setattr(recordings, "time", _StubTime())


def _samples(seconds: float = 0.2) -> np.ndarray:
    return np.full(int(seconds * RATE), 0.1, dtype=np.float32)


def _diagnosis() -> Diagnosis:
    arrival = ArrivalStats(clock=_iterator([0.0, 0.1, 0.2]))
    arrival.chunk(0.1)
    arrival.chunk(0.1)
    return diagnose(_samples(), RATE, arrival)


def _iterator(values: list[float]):
    pending = iter(values)
    return lambda: next(pending)


def _save(recorder: Recorder, text: str = "hello", outcome: str = "ok") -> Path:
    path = recorder.save(_samples(), RATE, _diagnosis(), text, outcome)
    assert path is not None
    return path


# ------------------------------------------------------------------- recorder


def test_keeps_only_the_newest_files_with_their_sidecars(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)

    names = [_save(recorder, f"text {i}").name for i in range(3)]

    files = recorder.files()
    assert [path.name for path in files] == names[:0:-1]
    for path in files:
        assert path.with_suffix(".json").is_file()
    assert json.loads(files[0].with_suffix(".json").read_text())["text"] == "text 2"


def test_sidecar_carries_outcome_and_diagnosis(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    path = _save(recorder, "turn on the light", "ok")

    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["outcome"] == "ok"
    assert meta["text"] == "turn on the light"
    assert meta["rate"] == RATE
    assert meta["stream"].startswith("stream:")
    assert meta["level"].startswith("level:")


def test_clear_empties_the_directory(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=3)
    _save(recorder)
    _save(recorder)

    assert recorder.clear() == 2
    assert recorder.files() == []
    assert list(tmp_path.glob("*.json")) == []


def test_keep_zero_deletes_existing_recordings(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    keeper = Recorder(tmp_path, keep=3)
    _save(keeper)

    off = Recorder(tmp_path, keep=0)

    assert off.files() == []
    assert list(tmp_path.iterdir()) == []
    # Nothing is saved while recording is off, so the directory stays gone.
    assert _save_or_none(off) is None


def _save_or_none(recorder: Recorder) -> Path | None:
    return recorder.save(_samples(), RATE, None, "x", "ok")


def test_resolve_rejects_traversal_and_unknown_names(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)

    assert recorder.resolve("../x.wav") is None
    assert recorder.resolve("x.wav") is None
    assert recorder.resolve(saved.name) == saved


# ------------------------------------------------------------------------ web


def _request(
    port: int, method: str, path: str, headers: dict | None = None
) -> tuple[int, dict, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def _serve(recorder: Recorder | None):
    server = serve_web(recorder, 0)  # an ephemeral free port
    return server, server.server_address[1]


def test_zip_contains_wav_and_sidecar_and_skips_pruned(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)

    server, port = _serve(recorder)
    try:
        status, headers, body = _request(port, "GET", "/all.zip")
        assert status == 200
        assert headers["Content-Type"] == "application/zip"
        assert headers["Content-Disposition"] == 'attachment; filename="parakeet.zip"'
        assert headers["X-Content-Type-Options"] == "nosniff"
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            assert sorted(archive.namelist()) == sorted(
                [saved.name, saved.with_suffix(".json").name]
            )

        status, headers, body = _request(port, "HEAD", "/all.zip")
        assert status == 200
        assert body == b""
        assert int(headers["Content-Length"]) == len(
            _request(port, "GET", "/all.zip")[2]
        )
    finally:
        server.shutdown()
        server.server_close()

    # A file that disappears after the listing must not break the zip.
    gone = tmp_path / ("parakeet-20000101-000000-000_1.0s_ok_x.wav")
    real_files = recorder.files
    monkeypatch.setattr(recorder, "files", lambda: [gone, *real_files()])
    buffer = io.BytesIO()
    recorder.zip_into(buffer)
    with zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as archive:
        assert archive.namelist() == [saved.name, saved.with_suffix(".json").name]


def test_zip_uses_a_temp_file_outside_the_recorder_directory(
    tmp_path, monkeypatch
) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    _save(recorder)
    server, port = _serve(recorder)
    tmp_path.chmod(0o555)
    try:
        status, _, body = _request(port, "GET", "/all.zip")
        assert status == 200
        with zipfile.ZipFile(io.BytesIO(body)) as archive:
            assert len(archive.namelist()) == 2
    finally:
        tmp_path.chmod(0o755)
        server.shutdown()
        server.server_close()


def test_page_lists_and_serves_and_deletes(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)

    server, port = _serve(recorder)
    try:
        status, headers, body = _request(port, "GET", "/")
        assert status == 200
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert saved.name.encode() in body

        status, headers, body = _request(port, "GET", f"/files/{saved.name}")
        assert status == 200
        assert headers["Content-Type"] == "audio/wav"
        assert headers["Accept-Ranges"] == "bytes"
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert body[:4] == b"RIFF"

        status, _, _ = _request(port, "GET", "/files/../../etc/passwd")
        assert status == 404

        status, _, _ = _request(port, "POST", "/delete")
        assert status == 303
        assert recorder.files() == []
    finally:
        server.shutdown()
        server.server_close()


def test_page_does_not_reach_outside_the_directory(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    _save(recorder)

    server, port = _serve(recorder)
    try:
        status, _, _ = _request(port, "GET", "/files/..%2Fx.wav")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()


def test_range_requests_and_head(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)
    payload = saved.read_bytes()
    size = len(payload)

    server, port = _serve(recorder)
    try:
        status, headers, body = _request(
            port, "GET", f"/files/{saved.name}", {"Range": "bytes=0-3"}
        )
        assert status == 206
        assert body == payload[:4]
        assert headers["Content-Range"] == f"bytes 0-3/{size}"
        assert headers["Content-Length"] == "4"
        assert headers["Accept-Ranges"] == "bytes"

        status, headers, body = _request(
            port, "GET", f"/files/{saved.name}", {"Range": "bytes=-8"}
        )
        assert status == 206
        assert body == payload[-8:]
        assert headers["Content-Range"] == f"bytes {size - 8}-{size - 1}/{size}"

        status, headers, body = _request(
            port, "GET", f"/files/{saved.name}", {"Range": "bytes=100-"}
        )
        assert status == 206
        assert body == payload[100:]
        assert headers["Content-Range"] == f"bytes 100-{size - 1}/{size}"

        status, headers, _ = _request(
            port, "GET", f"/files/{saved.name}", {"Range": f"bytes={size}-"}
        )
        assert status == 416
        assert headers["Content-Range"] == f"bytes */{size}"

        for malformed in ("bytes=abc", "bytes=0-1,4-5", "bytes=9-2", "items=0-3"):
            status, headers, body = _request(
                port, "GET", f"/files/{saved.name}", {"Range": malformed}
            )
            assert status == 200, malformed
            assert body == payload, malformed
            assert headers["Content-Length"] == str(size), malformed

        status, headers, body = _request(port, "HEAD", f"/files/{saved.name}")
        assert status == 200
        assert body == b""
        assert headers["Content-Length"] == str(size)

        status, headers, body = _request(
            port, "HEAD", f"/files/{saved.name}", {"Range": "bytes=0-3"}
        )
        assert status == 206
        assert body == b""
        assert headers["Content-Length"] == "4"
        assert headers["Content-Range"] == f"bytes 0-3/{size}"
    finally:
        server.shutdown()
        server.server_close()


def test_delete_refuses_cross_site_and_missing_header_still_works(
    tmp_path, monkeypatch
) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    _save(recorder)
    server, port = _serve(recorder)
    try:
        status, _, _ = _request(
            port, "POST", "/delete", {"Sec-Fetch-Site": "cross-site"}
        )
        assert status == 403
        assert len(recorder.files()) == 1

        status, _, _ = _request(
            port, "POST", "/delete", {"Sec-Fetch-Site": "same-origin"}
        )
        assert status == 303
        assert recorder.files() == []
    finally:
        server.shutdown()
        server.server_close()


def test_page_hides_controls_when_recordings_are_off(tmp_path) -> None:
    server, port = _serve(Recorder(tmp_path, keep=0))
    try:
        status, _, body = _request(port, "GET", "/")
        assert status == 200
        page = body.decode()
        assert RECORDINGS_OPTION in page
        assert "Configuration" in page
        assert "all.zip" not in page
        assert "<table" not in page
        assert "Delete all" not in page

        status, _, _ = _request(port, "GET", "/all.zip")
        assert status == 404
        status, _, _ = _request(port, "POST", "/delete")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()

    server, port = _serve(None)
    try:
        status, _, body = _request(port, "GET", "/")
        assert status == 200
        assert RECORDINGS_OPTION in body.decode()
    finally:
        server.shutdown()
        server.server_close()


def test_page_labels_new_outcomes_and_is_phone_and_theme_friendly(
    tmp_path, monkeypatch
) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=5)
    recorder.save(_samples(), RATE, None, "", "no_speech")
    recorder.save(_samples(), RATE, None, "", "silence")

    server, port = _serve(recorder)
    try:
        _, _, body = _request(port, "GET", "/")
        page = body.decode()
        assert "no speech:" in page
        assert "silence:" in page
        assert "prefers-color-scheme" in page
        assert "max-width:600px" in page
        assert ":focus-visible" in page
    finally:
        server.shutdown()
        server.server_close()


def test_broken_pipe_does_not_break_the_page(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)
    server, port = _serve(recorder)
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        sock.sendall(f"GET /files/{saved.name} HTTP/1.0\r\nHost: x\r\n\r\n".encode())
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()

        status, _, body = _request(port, "GET", "/")
        assert status == 200
        assert saved.name.encode() in body
    finally:
        server.shutdown()
        server.server_close()


def test_malformed_ranges_are_ignored() -> None:
    from wyoming_parakeet.recordings import _parse_range

    for header in ("bytes=--5", "bytes=+0-3", "bytes=1_0-2_0"):
        assert _parse_range(header, 1000) is None
