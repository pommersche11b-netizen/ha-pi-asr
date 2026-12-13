"""Recorder: pruning, sidecars, name resolution, zip — and the download page."""

from __future__ import annotations

import http.client
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from wyoming_parakeet.diag import ArrivalStats, Diagnosis, diagnose
from wyoming_parakeet.recordings import Recorder, serve_web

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


def test_zip_contains_wav_and_sidecar(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)

    with zipfile.ZipFile(io.BytesIO(recorder.zip_bytes())) as archive:
        assert sorted(archive.namelist()) == sorted(
            [saved.name, saved.with_suffix(".json").name]
        )


# ------------------------------------------------------------------------ web


def _request(port: int, method: str, path: str) -> tuple[int, dict, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_page_lists_and_serves_and_deletes(tmp_path, monkeypatch) -> None:
    _fixed_clock(monkeypatch)
    recorder = Recorder(tmp_path, keep=2)
    saved = _save(recorder)

    server = serve_web(recorder, 0)  # an ephemeral free port
    port = server.server_address[1]
    try:
        status, _, body = _request(port, "GET", "/")
        assert status == 200
        assert saved.name.encode() in body

        status, headers, body = _request(port, "GET", f"/files/{saved.name}")
        assert status == 200
        assert headers["Content-Type"] == "audio/wav"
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

    server = serve_web(recorder, 0)
    try:
        status, _, _ = _request(server.server_address[1], "GET", "/files/..%2Fx.wav")
        assert status == 404
    finally:
        server.shutdown()
        server.server_close()
