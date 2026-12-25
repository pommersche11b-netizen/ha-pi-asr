"""Keep the last N commands as WAV files, and serve them for download.

Off by default.  Recordings are raw room audio, so the directory holds at most
``keep`` of them (oldest deleted first) and is emptied when ``keep`` is 0.
Each WAV has a JSON sidecar with the transcript and the diagnosis.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import tempfile
import threading
import time
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

import numpy as np

from . import webwords
from .diag import Diagnosis
from .status import Status
from .words import WordStore

_LOGGER = logging.getLogger(__name__)

_NAME = re.compile(r"parakeet-\d{8}-\d{6}-\d{3}_[A-Za-z0-9._-]+\.wav\Z")
#: Home Assistant's ingress proxy; the only client allowed besides localhost.
INGRESS_CLIENTS = frozenset({"172.30.32.2", "127.0.0.1", "::1"})
#: Size of one write to the client, small enough to keep memory flat.
_STREAM_CHUNK = 64 * 1024
#: Name of the option in ``translations/en.yaml``; the off page names it.
RECORDINGS_OPTION = "Keep recordings for troubleshooting"
_OUTCOME_LABELS = {
    "ok": "ok",
    "empty": "empty",
    "rejected": "rejected",
    "no_speech": "no speech",
    "silence": "silence",
}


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

    def zip_into(self, handle) -> None:
        """Write all recordings and sidecars to ``handle``, skipping pruned ones."""
        with zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED) as archive:
            for path in self.files():
                for item in (path, path.with_suffix(".json")):
                    try:
                        if item.is_file():
                            archive.write(item, item.name)
                    except OSError:
                        # Pruned between listing and opening; skip it.
                        continue


def _outcome_label(outcome: str) -> str:
    return _OUTCOME_LABELS.get(outcome, outcome.replace("_", " "))


def _row(recorder: Recorder, path: Path) -> str:
    meta = recorder.meta(path)
    name = html.escape(path.name)
    warnings = "".join(
        f'<div class="w">⚠ {html.escape(w)}</div>' for w in meta.get("warnings", [])
    )
    text = html.escape(meta.get("text") or "(empty)")
    outcome = html.escape(_outcome_label(meta.get("outcome", "")))
    return (
        f'<tr><td data-label="When">{html.escape(meta.get("time", ""))}<br>'
        f'<span class="m">{html.escape(str(meta.get("seconds", "?")))} s</span></td>'
        f'<td data-label="Audio"><audio controls preload="none" src="files/{name}">'
        f"</audio><br>"
        f'<a href="files/{name}" download>{name}</a></td>'
        f'<td data-label="Result">{outcome}: {text}</td>'
        f'<td data-label="Diagnosis"><div class="m">'
        f"{html.escape(meta.get('stream', ''))}</div>"
        f'<div class="m">{html.escape(meta.get("level", ""))}</div>{warnings}</td></tr>'
    )


def _render_page(recorder: Recorder | None, status: Status) -> bytes:
    if recorder is not None and recorder.keep > 0:
        files = recorder.files()
        summary = f"{len(files)} of at most {recorder.keep} recordings, newest first."
        rows = "".join(_row(recorder, p) for p in files)
        controls = (
            '<p><a href="all.zip">Download all (zip)</a></p>\n'
            '<p>A name came out wrong? Add it under <a href="words">Words</a>.</p>\n'
            '<form method="post" action="delete" '
            "onsubmit=\"return confirm('Delete all recordings?')\">\n"
            "<button>Delete all</button></form>\n"
            "<table><thead><tr><th>When</th><th>Audio</th><th>Result</th>"
            f"<th>Diagnosis</th></tr></thead><tbody>\n{rows}\n</tbody></table>"
        )
    else:
        summary = (
            f"Recordings are off. To keep the last commands, set "
            f'"{html.escape(RECORDINGS_OPTION)}" under Configuration to a number '
            f"above 0 and restart the add-on."
        )
        controls = ""
    body = (
        "<h2>Parakeet recordings</h2>\n"
        f'<p class="status">Status: {html.escape(status.summary())}</p>\n'
        f"<p>{summary}</p>\n{controls}"
    )
    # Reload by itself only while the model is being prepared: a reload later
    # would stop a recording that is playing.
    refresh = (
        "" if status.phase == "ready" else '<meta http-equiv="refresh" content="10">\n'
    )
    page = webwords.page(
        "Parakeet recordings", body, current="recordings", refresh=refresh
    )
    return page.encode("utf-8")


def _parse_range(header: str, size: int) -> tuple[int, int] | None | str:
    """Parse one byte range; ``None`` means serve the full file, ``"416"`` fail."""
    value = header.strip()
    if not value.lower().startswith("bytes="):
        return None
    spec = value[len("bytes=") :].strip()
    if "," in spec or "-" not in spec:
        return None
    first, _, last = spec.partition("-")
    first, last = first.strip(), last.strip()
    # int() also takes signs and underscores, which are not valid ranges.
    if any(part and not (part.isascii() and part.isdigit()) for part in (first, last)):
        return None
    try:
        if first == "":
            if last == "":
                return None
            suffix = int(last)
            if suffix <= 0 or size == 0:
                return "416"
            start = max(size - suffix, 0)
            return start, size - 1
        start = int(first)
        if start < 0 or size == 0 or start >= size:
            return "416"
        if last == "":
            return start, size - 1
        end = int(last)
        if end < start:
            return None
        return start, min(end, size - 1)
    except ValueError:
        return None


def make_handler(
    recorder: Recorder | None,
    status: Status | None = None,
    *,
    words: WordStore | None = None,
    word_lists: bool = True,
) -> type[BaseHTTPRequestHandler]:
    page_status: Status = status if status is not None else Status()
    page_words: WordStore = words if words is not None else WordStore(None)
    page_word_lists = word_lists

    class Handler(BaseHTTPRequestHandler):
        # A stalled client must not pin an HTTP worker thread forever.
        timeout = 30

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                TimeoutError,
            ):
                self.close_connection = True

        def end_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def _allowed(self) -> bool:
            if self.client_address[0] in INGRESS_CLIENTS:
                return True
            self.send_error(403)
            return False

        def _start(
            self,
            code: int,
            kind: str,
            length: int | None = None,
            extra: dict | None = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            if length is not None:
                self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()

        def _send(
            self,
            body: bytes,
            kind: str,
            extra: dict | None = None,
            *,
            code: int = 200,
            head: bool = False,
        ) -> None:
            self._start(code, kind, len(body), extra)
            if head:
                return
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _stream(
            self,
            handle,
            offset: int,
            length: int,
            kind: str,
            extra: dict | None = None,
            *,
            code: int = 200,
        ) -> None:
            self._start(code, kind, length, extra)
            try:
                handle.seek(offset)
                left = length
                while left > 0:
                    block = handle.read(min(_STREAM_CHUNK, left))
                    if not block:
                        break
                    self.wfile.write(block)
                    left -= len(block)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_file(self, path: Path, *, head: bool) -> None:
            try:
                handle = open(path, "rb")
            except OSError:
                self.send_error(404)
                return
            try:
                size = os.fstat(handle.fileno()).st_size
                extra = {
                    "Accept-Ranges": "bytes",
                    "Content-Disposition": f'inline; filename="{path.name}"',
                }
                start, end = 0, size - 1
                code = 200
                header = self.headers.get("Range")
                if header:
                    parsed = _parse_range(header, size)
                    if parsed == "416":
                        self._send(
                            b"",
                            "text/plain; charset=utf-8",
                            {"Content-Range": f"bytes */{size}"},
                            code=416,
                            head=head,
                        )
                        return
                    if isinstance(parsed, tuple):
                        start, end = parsed
                        code = 206
                        extra["Content-Range"] = f"bytes {start}-{end}/{size}"
                length = end - start + 1 if size else 0
                if head:
                    self._start(code, "audio/wav", length, extra)
                else:
                    self._stream(handle, start, length, "audio/wav", extra, code=code)
            finally:
                handle.close()

        def _send_zip(self, *, head: bool) -> None:
            if recorder is None or recorder.keep <= 0:
                self.send_error(404)
                return
            # A system temporary file, not the recorder directory: the latter
            # may be full or unmounted, and the zip must survive pruning.
            with tempfile.TemporaryFile() as tmp:
                recorder.zip_into(tmp)
                size = tmp.tell()
                extra = {"Content-Disposition": 'attachment; filename="parakeet.zip"'}
                if head:
                    self._start(200, "application/zip", size, extra)
                else:
                    self._stream(tmp, 0, size, "application/zip", extra)

        def _post_words(self, store: WordStore) -> None:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                self.send_error(411)
                return
            try:
                length = int(length_header)
            except ValueError:
                self.send_error(411)
                return
            if length < 0:
                self.send_error(411)
                return
            if length > webwords.MAX_BODY_BYTES:
                self.send_error(413)
                return
            body = self.rfile.read(length)
            if len(body) != length:
                self.send_error(400)
                return
            try:
                presets, strength, typed, commands = webwords.parse_post(body)
            except webwords.WordFormError as err:
                self.send_error(400, str(err))
                return
            try:
                store.save(
                    presets=presets,
                    strength=strength,
                    words=typed,
                    commands=commands,
                )
            except Exception as err:  # noqa: BLE001 - page shows the failure
                _LOGGER.warning("could not save word list: %s", err)
                page = webwords.render_words(
                    store,
                    page_status,
                    word_lists=page_word_lists,
                    error=f"Could not save the word list: {err}",
                    form={
                        "presets": set(presets),
                        "strength": strength,
                        "words": typed,
                        "commands": commands,
                    },
                )
                self._send(page, "text/html; charset=utf-8", code=500)
                return
            self.send_response(303)
            self.send_header("Location", "words?saved=1")
            self.end_headers()

        def _serve_get(self, *, head: bool) -> None:
            if not self._allowed():
                return
            path = unquote(self.path.split("?", 1)[0]).lstrip("/")
            if path in ("", "index.html"):
                self._send(
                    _render_page(recorder, page_status),
                    "text/html; charset=utf-8",
                    head=head,
                )
            elif path == "words":
                query = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
                saved = query.get("saved", [""])[-1] == "1"
                page = webwords.render_words(
                    page_words,
                    page_status,
                    saved=saved,
                    word_lists=page_word_lists,
                )
                self._send(page, "text/html; charset=utf-8", head=head)
            elif path == "health":
                ok = page_status.healthy()
                self._send(
                    b"ok" if ok else b"unhealthy\n",
                    "text/plain; charset=utf-8",
                    code=200 if ok else 503,
                    head=head,
                )
            elif path == "all.zip":
                self._send_zip(head=head)
            elif path.startswith("files/"):
                found = (
                    recorder.resolve(path.removeprefix("files/"))
                    if recorder is not None
                    else None
                )
                if found is None:
                    self.send_error(404)
                    return
                self._send_file(found, head=head)
            else:
                self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            self._serve_get(head=False)

        def do_HEAD(self) -> None:  # noqa: N802 - http.server API
            self._serve_get(head=True)

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if not self._allowed():
                return
            # Ingress frames the page same-origin; a missing header is allowed.
            site = self.headers.get("Sec-Fetch-Site", "").strip().lower()
            if site not in ("", "same-origin"):
                self.send_error(403)
                return
            path = unquote(self.path.split("?", 1)[0]).lstrip("/")
            if path == "words":
                self._post_words(page_words)
            elif path == "delete" and recorder is not None and recorder.keep > 0:
                recorder.clear()
                self.send_response(303)
                self.send_header("Location", "./")
                self.end_headers()
            else:
                self.send_error(404)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            _LOGGER.debug("web: " + format, *args)

    return Handler


def serve_web(
    recorder: Recorder | None,
    port: int,
    status: Status | None = None,
    *,
    words: WordStore | None = None,
    word_lists: bool = True,
) -> ThreadingHTTPServer:
    """Start the download/status/words page on ``port`` in a daemon thread."""
    handler = make_handler(recorder, status, words=words, word_lists=word_lists)
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _LOGGER.info("recordings page on port %d (Open Web UI in Home Assistant)", port)
    return server
