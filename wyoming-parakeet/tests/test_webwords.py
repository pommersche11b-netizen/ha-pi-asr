"""The Words page: rendering, saving, escaping, limits and error paths."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

from wyoming_parakeet.recordings import serve_web
from wyoming_parakeet.status import Status
from wyoming_parakeet.words import WordStore


def _request(
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict | None = None,
) -> tuple[int, dict, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def _serve(
    store: WordStore,
    status: Status | None = None,
    *,
    word_lists: bool = True,
):
    if status is None:
        status = Status(version="0.9.0", variant="tdt-int8", vad="off")
    server = serve_web(None, 0, status, words=store, word_lists=word_lists)
    return server, server.server_address[1]


def _post(port: int, pairs: list[tuple[str, str]], *, site: str = "same-origin"):
    body = urlencode(pairs).encode("utf-8")
    return _request(
        port,
        "POST",
        "/words",
        body=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Sec-Fetch-Site": site,
        },
    )


def test_words_page_renders_form_nav_and_loading_state_while_model_loads(
    tmp_path: Path,
) -> None:
    store = WordStore(tmp_path / "words.json")
    status = Status(version="0.9.0", variant="tdt-int8", vad="off")
    server, port = _serve(store, status)
    try:
        code, headers, body = _request(port, "GET", "/words")
        assert code == 200
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        page = body.decode("utf-8")
        assert 'http-equiv="refresh"' not in page
        assert "<script" not in page
        assert 'href="./"' in page and 'href="words"' in page
        assert 'method="post" action="words"' in page
        assert "Status: starting" in page
        assert "Changes apply to the next command." in page
        assert 'id="words"' in page and 'for="words"' in page
        assert 'autocapitalize="off"' in page and 'spellcheck="false"' in page
        assert 'placeholder="Jellyfin = jelly fin, jellifant"' in page
        assert "Smart home and media names" in page
        assert "65 words" in page
        assert "<details>" in page
        assert 'id="strength-normal"' in page and 'value="normal" checked' in page
        assert "High finds more names but may write one that was not said." in page
        assert '<button type="submit">Save</button>' in page

        code, _, index = _request(port, "GET", "/")
        assert code == 200
        assert b'href="words"' in index and b'href="./"' in index
    finally:
        server.shutdown()
        server.server_close()


def test_words_page_explains_off_and_unavailable_saving(tmp_path: Path) -> None:
    store = WordStore(None)
    server, port = _serve(store, word_lists=False)
    try:
        code, _, body = _request(port, "GET", "/words")
        assert code == 200
        page = body.decode("utf-8")
        assert "switched off" in page
        assert "word_lists" in page
        assert "Configuration" in page
        assert "cannot save" in page
        assert "<textarea" in page and 'name="words"' in page
        assert '<button type="submit">Save</button>' in page
    finally:
        server.shutdown()
        server.server_close()


def test_words_page_tells_non_boosting_models_they_only_get_fixes(
    tmp_path: Path,
) -> None:
    store = WordStore(tmp_path / "words.json")
    status = Status(version="0.9.0", variant="ctc-int8", vad="off")
    server, port = _serve(store, status)
    try:
        code, _, body = _request(port, "GET", "/words")
        assert code == 200
        page = body.decode("utf-8")
        assert (
            "this model only gets spelling fixes, choose tdt-int8 or "
            "parakeet-v3-int8 for full effect"
        ) in page
    finally:
        server.shutdown()
        server.server_close()


def test_words_page_counts_gguf_variants_as_spelling_fix_only(
    tmp_path: Path,
) -> None:
    store = WordStore(tmp_path / "words.json")
    for variant in (
        "cohere-nano-q4km",
        "cohere-nano-q4ks",
        "cohere-nano-q3km",
        "cohere-nano-q3ks",
        "cohere-nano-q2k",
    ):
        status = Status(version="0.10.0", variant=variant, vad="off")
        server, port = _serve(store, status)
        try:
            code, _, body = _request(port, "GET", "/words")
            assert code == 200
            page = body.decode("utf-8")
            assert (
                "this model only gets spelling fixes, choose tdt-int8 or "
                "parakeet-v3-int8 for full effect"
            ) in page
            assert "only get spelling fixes" not in page or "Note:" in page
        finally:
            server.shutdown()
            server.server_close()


def test_words_page_lists_words_the_model_cannot_spell(tmp_path: Path) -> None:
    store = WordStore(tmp_path / "words.json")

    class _Booster:
        enabled = True

        def plan(self, snapshot):
            return SimpleNamespace(unboosted=("Z-Wave", "room2"))

    store.set_booster(_Booster())
    status = Status(version="0.9.0", variant="tdt-int8", vad="off")
    server, port = _serve(store, status)
    try:
        code, _, body = _request(port, "GET", "/words")
        assert code == 200
        page = body.decode("utf-8")
        assert "Words this model cannot spell" in page
        assert "Z-Wave" in page and "room2" in page

        _Booster.enabled = False
        code, _, body = _request(port, "GET", "/words")
        assert code == 200
        assert "Boosting is unavailable" in body.decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_saves_redirects_relative_and_normalises_crlf(
    tmp_path: Path,
) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    server, port = _serve(store)
    try:
        code, headers, _ = _post(
            port,
            [
                ("words", "Jellyfin = jelly fin\r\nPhilips Hue\r\n"),
                ("preset", "home_de"),
                ("preset", "unknown"),
                ("strength", "high"),
            ],
        )
        assert code == 303
        assert headers["Location"] == "words?saved=1"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data == {
            "version": 1,
            "presets": ["home_de"],
            "strength": "high",
            "words": "Jellyfin = jelly fin\nPhilips Hue\n",
            "commands": False,
        }
        assert store.snapshot.strength == "high"
        assert store.snapshot.presets == ("home_de",)

        code, _, body = _request(port, "GET", "/words?saved=1")
        assert code == 200
        page = body.decode("utf-8")
        assert "Saved." in page
        assert "Changes apply to the next command." in page
        assert "Jellyfin = jelly fin" in page
        assert 'id="preset-home_de"' in page
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_saves_raw_text_and_valid_entries_with_problems(
    tmp_path: Path,
) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    raw = "Good\nBad/Name"
    server, port = _serve(store)
    try:
        code, headers, _ = _post(port, [("words", raw), ("strength", "normal")])
        assert code == 303
        assert headers["Location"] == "words?saved=1"
        snapshot = store.snapshot
        assert [entry.word for entry in snapshot.entries] == ["Good"]
        assert snapshot.words == raw
        assert len(snapshot.problems) == 1
        assert snapshot.problems[0].startswith("line 2:")

        code, _, body = _request(port, "GET", "/words?saved=1")
        assert code == 200
        page = body.decode("utf-8")
        assert "Lines that were skipped" in page
        assert "line 2:" in page
        assert "Bad/Name" in page
    finally:
        server.shutdown()
        server.server_close()


def test_words_page_escapes_textarea_and_problems(tmp_path: Path) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    raw = "Good = </textarea><script>alert(1)</script>"
    server, port = _serve(store)
    try:
        code, _, _ = _post(port, [("words", raw), ("strength", "normal")])
        assert code == 303
        code, _, body = _request(port, "GET", "/words?saved=1")
        assert code == 200
        page = body.decode("utf-8")
        assert "</textarea><script>" not in page
        assert "<script>" not in page
        assert "&lt;/textarea&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in page
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_save_failure_returns_500_and_keeps_typed_text(
    tmp_path: Path, monkeypatch
) -> None:
    store = WordStore(tmp_path / "words.json")

    def fail_save(**kwargs):
        raise OSError("disk </script> full")

    monkeypatch.setattr(store, "save", fail_save)
    server, port = _serve(store)
    try:
        code, _, body = _post(
            port,
            [
                ("words", "Keep me\nGood"),
                ("preset", "home_de"),
                ("strength", "high"),
            ],
        )
        assert code == 500
        page = body.decode("utf-8")
        assert "Could not save the word list" in page
        assert "disk &lt;/script&gt; full" in page
        assert "Keep me" in page
        assert 'id="preset-home_de"' in page
        assert 'value="high" checked' in page
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_rejects_cross_site_and_bad_input(tmp_path: Path) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    server, port = _serve(store)
    try:
        for site in ("cross-site", "same-site"):
            code, _, _ = _post(
                port, [("words", "Good"), ("strength", "normal")], site=site
            )
            assert code == 403

        code, _, _ = _post(port, [("words", "Good"), ("strength", "extreme")])
        assert code == 400

        code, _, _ = _post(port, [("strength", "normal")])
        assert code == 400

        for body in (
            b"words=%zz&strength=normal",
            b"words=%FF&strength=normal",
            b"words=\xff&strength=normal",
        ):
            code, _, _ = _request(
                port,
                "POST",
                "/words",
                body=body,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Sec-Fetch-Site": "same-origin",
                },
            )
            assert code == 400
        assert not path.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_requires_content_length_and_caps_body_size(
    tmp_path: Path,
) -> None:
    store = WordStore(tmp_path / "words.json")
    server, port = _serve(store)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/words")
        conn.putheader("Sec-Fetch-Site", "same-origin")
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 411
        response.read()
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/words")
        conn.putheader("Sec-Fetch-Site", "same-origin")
        conn.putheader("Content-Length", str(128 * 1024 + 1))
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 413
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_post_words_commands_checkbox_present_on_absent_off(tmp_path: Path) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    server, port = _serve(store)
    try:
        code, _, _ = _post(
            port,
            [("words", ""), ("strength", "normal"), ("commands", "1")],
        )
        assert code == 303
        assert json.loads(path.read_text(encoding="utf-8"))["commands"] is True
        assert store.snapshot.commands is True

        code, _, _ = _post(port, [("words", ""), ("strength", "normal")])
        assert code == 303
        assert json.loads(path.read_text(encoding="utf-8"))["commands"] is False
        assert store.snapshot.commands is False
    finally:
        server.shutdown()
        server.server_close()
