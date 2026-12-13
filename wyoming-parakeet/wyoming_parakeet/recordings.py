"""Keep the last N commands as WAV files, and serve them for download.

Off by default.  Recordings are raw room audio, so the directory holds at most
``keep`` of them (oldest deleted first) and is emptied when ``keep`` is 0.
Each WAV has a JSON sidecar with the transcript and the diagnosis.
"""

from __future__ import annotations

import html
import io
import json
import logging
import re
import threading
import time
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from .diag import Diagnosis

_LOGGER = logging.getLogger(__name__)

_NAME = re.compile(r"parakeet-\d{8}-\d{6}-\d{3}_[A-Za-z0-9._-]+\.wav\Z")
#: Home Assistant's ingress proxy; the only client allowed besides localhost.
INGRESS_CLIENTS = frozenset({"172.30.32.2", "127.0.0.1", "::1"})


class Recorder:
    def __init__(self, directory: Path, keep: int) -> None:
        self.directory = Path(directory)
        self.keep = keep
        self._mutex = threading.Lock()
        if keep <= 0:
            self.clear()
        else:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._prune()

    def files(self) -> list[Path]:
        if not self.directory.is_dir():
            return []
        return sorted(
            (p for p in self.directory.iterdir() if _NAME.match(p.name)),
            reverse=True,
        )

    def save(
        self,
        samples: np.ndarray,
        rate: int,
        diagnosis: Diagnosis | None,
        text: str,
        outcome: str,
    ) -> Path | None:
        if self.keep <= 0 or not len(samples):
            return None
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
        millis = int(now * 1000) % 1000
        seconds = len(samples) / rate if rate else 0.0
        tag = f"{seconds:.1f}s_{outcome}"
        if diagnosis is not None:
            tag += f"_{diagnosis.tag()}"
        path = self.directory / f"parakeet-{stamp}-{millis:03d}_{tag}.wav"

        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        meta = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "seconds": round(seconds, 2),
            "rate": rate,
            "outcome": outcome,
            "text": text,
        }
        if diagnosis is not None:
            meta["stream"] = diagnosis.stream_line()
            meta["level"] = diagnosis.level_line()
            meta["warnings"] = diagnosis.warnings()
        with self._mutex:
            self.directory.mkdir(parents=True, exist_ok=True)
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(rate)
                wav.writeframes(pcm)
            path.with_suffix(".json").write_text(json.dumps(meta))
            self._prune()
        _LOGGER.info("saved recording %s", path.name)
        return path

    def _prune(self) -> None:
        for old in self.files()[max(self.keep, 0) :]:
            old.unlink(missing_ok=True)
            old.with_suffix(".json").unlink(missing_ok=True)

    def clear(self) -> int:
        with self._mutex:
            files = self.files()
            for path in files:
                path.unlink(missing_ok=True)
                path.with_suffix(".json").unlink(missing_ok=True)
        if files:
            _LOGGER.info("deleted %d recordings from %s", len(files), self.directory)
        return len(files)

    def meta(self, path: Path) -> dict:
        try:
            return json.loads(path.with_suffix(".json").read_text())
        except (OSError, ValueError):
            return {}

    def resolve(self, name: str) -> Path | None:
        if not _NAME.match(name):
            return None
        path = self.directory / name
        return path if path.is_file() else None

    def zip_bytes(self) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in self.files():
                archive.write(path, path.name)
                sidecar = path.with_suffix(".json")
                if sidecar.is_file():
                    archive.write(sidecar, sidecar.name)
        return buffer.getvalue()


_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Parakeet recordings</title>
<style>
body{{font:14px system-ui,sans-serif;margin:16px;color:#e1e1e1;background:#111}}
a{{color:#03a9f4}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #333;padding:8px;text-align:left;vertical-align:top}}
.w{{color:#ffb74d}} .m{{color:#9e9e9e;font-size:12px}} audio{{width:220px}}
button{{background:#03a9f4;color:#fff;border:0;border-radius:4px;padding:8px 12px}}
</style></head><body>
<h2>Parakeet recordings</h2>
<p>{summary}</p>
<p><a href="all.zip">Download all (zip)</a></p>
<form method="post" action="delete" onsubmit="return confirm('Delete all recordings?')">
<button>Delete all</button></form>
<table><tr><th>When</th><th>Audio</th><th>Result</th><th>Diagnosis</th></tr>
{rows}
</table></body></html>
"""


def _row(recorder: Recorder, path: Path) -> str:
    meta = recorder.meta(path)
    name = html.escape(path.name)
    warnings = "".join(
        f'<div class="w">⚠ {html.escape(w)}</div>' for w in meta.get("warnings", [])
    )
    text = html.escape(meta.get("text") or "(empty)")
    return (
        f"<tr><td>{html.escape(meta.get('time', ''))}<br>"
        f'<span class="m">{html.escape(str(meta.get("seconds", "?")))} s</span></td>'
        f'<td><audio controls preload="none" src="files/{name}"></audio><br>'
        f'<a href="files/{name}" download>{name}</a></td>'
        f"<td>{html.escape(meta.get('outcome', ''))}: {text}</td>"
        f'<td><div class="m">{html.escape(meta.get("stream", ""))}</div>'
        f'<div class="m">{html.escape(meta.get("level", ""))}</div>{warnings}</td></tr>'
    )


def make_handler(recorder: Recorder) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _allowed(self) -> bool:
            if self.client_address[0] in INGRESS_CLIENTS:
                return True
            self.send_error(403)
            return False

        def _send(self, body: bytes, kind: str, extra: dict | None = None) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if not self._allowed():
                return
            path = unquote(self.path.split("?", 1)[0]).lstrip("/")
            if path in ("", "index.html"):
                files = recorder.files()
                summary = (
                    f"{len(files)} of at most {recorder.keep} recordings, newest first."
                    if recorder.keep > 0
                    else "Recording is off (debug_recordings is 0)."
                )
                rows = "".join(_row(recorder, p) for p in files)
                page = _PAGE.format(summary=summary, rows=rows)
                self._send(page.encode(), "text/html; charset=utf-8")
            elif path == "all.zip":
                self._send(
                    recorder.zip_bytes(),
                    "application/zip",
                    {"Content-Disposition": 'attachment; filename="parakeet.zip"'},
                )
            elif path.startswith("files/"):
                found = recorder.resolve(path.removeprefix("files/"))
                if found is None:
                    self.send_error(404)
                    return
                self._send(
                    found.read_bytes(),
                    "audio/wav",
                    {"Content-Disposition": f'inline; filename="{found.name}"'},
                )
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if not self._allowed():
                return
            path = unquote(self.path.split("?", 1)[0]).strip("/")
            if path == "delete":
                recorder.clear()
                self.send_response(303)
                self.send_header("Location", "./")
                self.end_headers()
            else:
                self.send_error(404)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            _LOGGER.debug("web: " + format, *args)

    return Handler


def serve_web(recorder: Recorder, port: int) -> ThreadingHTTPServer:
    """Start the download page on ``port`` in a daemon thread."""
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(recorder))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _LOGGER.info("recordings page on port %d (Open Web UI in Home Assistant)", port)
    return server
