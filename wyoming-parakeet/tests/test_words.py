"""Word list parsing, presets, the store and the transcript corrector.

No model and no network: everything here runs on plain text.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wyoming_parakeet import words as words_module
from wyoming_parakeet.words import (
    PRESETS,
    Corrector,
    WordStore,
    key,
    parse,
    preset_entries,
)


def test_words_module_does_not_import_sherpa_onnx() -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, wyoming_parakeet.words\n"
            "assert 'sherpa_onnx' not in sys.modules",
        ],
        check=True,
        env=env,
    )


def test_parse_accepts_comments_aliases_nfc_and_collapses_whitespace() -> None:
    text = (
        "# a comment\r\n"
        "\r\n"
        "  Jellyfin   =   jelly   fan ,  jellifant \r\n"
        "Cafe\u0301 = cafe\n"
        "jellyfin\n"
    )
    entries, problems = parse(text)

    assert problems == ()
    assert [(entry.word, entry.aliases) for entry in entries] == [
        ("Jellyfin", ("jelly fan", "jellifant")),
        ("Café", ("cafe",)),
    ]


def test_parse_reports_line_numbers_and_keeps_good_lines() -> None:
    text = "\n".join(
        [
            "Good",
            "Bad/Name",
            "A = x",
            "Bad : Name",
            "Bad@Name",
            "x" * 61,
            "Bad\x01Name",
            "Bad=Name=Other",
            "Jellyfin = jelly fan",
            "Jellyfin = duplicate",
            "Other",
        ]
    )
    entries, problems = parse(text)

    assert [entry.word for entry in entries] == ["Good", "Jellyfin", "Other"]
    assert len(problems) == 7
    for line_number in (2, 3, 4, 5, 6, 7, 8):
        assert any(
            problem.startswith(f"line {line_number}:") for problem in problems
        ), problems


def test_parse_caps_at_500_entries_and_reports_the_rest() -> None:
    text = "\n".join(f"Word{index}" for index in range(501))
    entries, problems = parse(text)

    assert len(entries) == 500
    assert len(problems) == 1
    assert problems[0].startswith("line 501:")


def test_presets_parse_cleanly_with_the_expected_words() -> None:
    assert [(p.key, p.title, p.default) for p in PRESETS] == [
        ("brands", "Smart home and media names", True),
        ("home_en", "Home words, English", False),
        ("home_de", "Home words, German", False),
    ]
    for preset in PRESETS:
        assert parse(preset.text)[1] == (), preset.key
    counts = {preset.key: len(preset_entries(preset)) for preset in PRESETS}
    assert counts == {"brands": 65, "home_en": 37, "home_de": 28}

    brands = {entry.word: entry.aliases for entry in preset_entries(PRESETS[0])}
    for excluded in ("Ring", "Nest", "Matter", "Thread", "Miele", "Withings", "Sonoff"):
        assert excluded not in brands
    assert brands["Ecobee"] == ("echo b", "echo bee", "ecubee")
    assert brands["Fritzbox"] == ("fritz box",)
    assert brands["Jellyfin"] == ("jelly fin", "jellifant")
    assert brands["Nanoleaf"] == ("nano leaf",)
    assert brands["Philips Hue"] == (
        "phillips hue",
        "phillips hugh",
        "phillips you",
    )
    assert brands["Roborock"] == ("robo rock",)
    assert brands["Zigbee"] == ("zig bee", "zigby")


def test_store_defaults_when_file_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)

    snapshot = store.snapshot
    assert snapshot.presets == ("brands",)
    assert snapshot.strength == "normal"
    assert snapshot.words == ""
    assert len(snapshot.entries) == 65
    assert store.can_save
    assert not path.exists()


def test_store_corrupt_file_warns_and_is_not_overwritten_until_save(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "words.json"
    path.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="wyoming_parakeet.words"):
        store = WordStore(path)

    assert store.snapshot.presets == ("brands",)
    assert store.snapshot.words == ""
    assert path.read_text(encoding="utf-8") == "{not json"
    assert any("invalid word list file" in r.getMessage() for r in caplog.records)

    store.save(presets=(), words="Jellyfin")
    assert json.loads(path.read_text(encoding="utf-8"))["words"] == "Jellyfin"


def test_store_unreadable_file_warns_and_uses_defaults(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "words.json"
    path.mkdir()

    with caplog.at_level(logging.WARNING, logger="wyoming_parakeet.words"):
        store = WordStore(path)

    assert store.snapshot.presets == ("brands",)
    assert any("cannot read word list" in r.getMessage() for r in caplog.records)


def test_store_save_roundtrip_and_user_entries_win(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "words.json"
    store = WordStore(path)

    snapshot = store.save(
        presets={"home_de", "brands", "unknown"},
        strength="high",
        words="Sonos = sonoss\nJolanda = Yolanda",
    )

    assert snapshot.presets == ("brands", "home_de")
    assert snapshot.strength == "high"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {
        "version": 1,
        "presets": ["brands", "home_de"],
        "strength": "high",
        "words": "Sonos = sonoss\nJolanda = Yolanda",
        "commands": True,
    }
    sonos = next(entry for entry in snapshot.entries if entry.word == "Sonos")
    assert sonos.aliases == ("sonoss",)
    assert any(entry.word == "Jolanda" for entry in snapshot.entries)
    assert not list(path.parent.glob(".words-*.tmp"))

    loaded = WordStore(path)
    assert loaded.snapshot.presets == ("brands", "home_de")
    assert loaded.snapshot.strength == "high"
    assert loaded.snapshot.words == data["words"]


def test_store_failed_write_keeps_old_snapshot_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "words.json"
    store = WordStore(path)
    store.save(presets=(), words="Jellyfin")
    before = store.snapshot
    original = path.read_text(encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(words_module.os, "replace", fail_replace)
    with pytest.raises(OSError):
        store.save(words="Philips Hue", strength="high")

    assert store.snapshot is before
    assert path.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob(".words-*.tmp"))


def test_store_without_path_cannot_save() -> None:
    store = WordStore(None)

    assert not store.can_save
    assert store.snapshot.presets == ("brands",)
    with pytest.raises(OSError):
        store.save(words="Jellyfin")


def _brands_corrector() -> Corrector:
    entries = (*preset_entries(PRESETS[0]), *parse("kitchen")[0])
    return Corrector(entries)


def test_corrector_fixes_aliases_sound_matches_and_punctuation() -> None:
    fix = _brands_corrector().fix

    assert fix("phillips hue") == "Philips Hue"
    assert fix("phillips hue.") == "Philips Hue."
    assert fix("play phillips hue, then stop!") == "play Philips Hue, then stop!"
    assert fix("accara") == "Aqara"
    assert fix("zig bee") == "Zigbee"
    assert fix("zigby") == "Zigbee"
    assert fix("jelly fin") == "Jellyfin"
    assert Corrector(parse("Jolanda")[0]).fix("Yolanda") == "Jolanda"


def test_corrector_leaves_everyday_phrases_alone() -> None:
    fix = _brands_corrector().fix

    for phrase in (
        "the son of prometheus",
        "he walked a mile",
        "with things she",
        "kitchens",
        "kitchen's",
        "play rumba music",
        "unify the lights",
        "die böse Katze",
        "der Tiber",
    ):
        assert fix(phrase) == phrase


def test_corrector_finds_a_listed_word_the_model_split_in_two() -> None:
    fix = Corrector(parse("Dunstabzugshaube")[0]).fix

    assert fix("Dunstabzugs Haube an") == "Dunstabzugshaube an"


def test_corrector_does_not_join_across_sentence_punctuation() -> None:
    fix = _brands_corrector().fix

    assert fix("phillips. hue") == "phillips. hue"
    assert fix("phillips, hue") == "phillips, hue"
    assert fix("phillips; hue") == "phillips; hue"
    assert fix("phillips hue") == "Philips Hue"


def test_sound_key_shared_by_two_words_is_not_used_at_all() -> None:
    entries, _ = parse("Kodi\nCody")
    assert key("Kodi") == key("Cody") == key("codey")

    fix = Corrector(entries).fix
    assert fix("codey") == "codey"
    assert fix("cody") == "Cody"
    assert fix("kodi") == "Kodi"


def test_listed_words_stay_themselves_when_sound_keys_collide() -> None:
    entries, _ = parse("Kodi\nCodey")
    fix = Corrector(entries).fix
    assert fix("codey") == "Codey"
    assert fix("kodi") == "Kodi"
    assert fix("cody") == "cody"


def test_corrector_case_rule_and_start_capital() -> None:
    entries, problems = parse("turn on\ndim = tim\nlights = likes\nZigbee\nTV")
    assert problems == ()
    fix = Corrector(entries).fix

    # Only the case differs and the listed word is all lowercase: keep it.
    assert fix("Turn on the lights") == "Turn on the lights"
    assert fix("TURN ON the lights") == "TURN ON the lights"
    # A real fix at the start keeps the capital of the spoken word.
    assert fix("Tim the lights") == "Dim the lights"
    assert fix("tim the lights") == "dim the lights"
    assert fix("Likes") == "Lights"
    assert fix("likes") == "lights"
    # Mixed-case listed words still enforce their spelling.
    assert fix("zigbee") == "Zigbee"
    assert fix("ZIGBEE") == "Zigbee"
    assert fix("tv") == "TV"
    assert fix("Tv") == "TV"


def test_home_en_preset_additions_and_exclusions() -> None:
    home = {entry.word: entry.aliases for entry in preset_entries(PRESETS[1])}
    for word in (
        "hallway",
        "balcony",
        "kids room",
        "table light",
        "ceiling light",
        "mirror light",
        "plant light",
        "curtains",
        "heating",
        "ventilation",
        "projector",
        "surround",
        "playlist",
        "shuffle",
    ):
        assert word in home
    assert home["kids room"] == ("kits room",)
    for excluded in (
        "bedroom",
        "bathroom",
        "mute",
        "unmute",
        "15",
        "50",
        "on",
        "off",
    ):
        assert excluded not in home


def test_corrector_is_fast_for_500_entries_and_a_30_word_transcript() -> None:
    text = "\n".join(f"Name{i} = name {i}, naym {i}" for i in range(500))
    entries, problems = parse(text)
    assert len(entries) == 500 and problems == ()
    fixer = Corrector(entries)
    transcript = " ".join(f"name word{i} alpha beta gamma delta" for i in range(5))
    assert len(transcript.split()) == 30

    started = time.perf_counter()
    for _ in range(50):
        fixer.fix(transcript)
    elapsed = (time.perf_counter() - started) / 50

    # The target is under 5 ms; measured well under 1 ms on a desktop.
    assert elapsed < 0.05


@pytest.mark.parametrize(
    "text",
    [
        "Mach das Licht in dieser Küche an",
        "Sei nicht böse",
        "La porte est codée",
        "Il unifie les comptes",
        "De boze hond blaft",
        "vou dizer uma coisa",
        "add raspberry pie to the shopping list",
        "stop hitting the table",
        "Die Dachböden sind kalt",
        "Die Rollläden sind offen",
    ],
)
def test_presets_keep_everyday_words_of_other_languages(text: str) -> None:
    for preset in PRESETS:
        assert Corrector(preset_entries(preset)).fix(text) == text


def test_fix_composes_accents_and_restores_sharp_s() -> None:
    entries, _ = parse("Café\nstraße = strasse")
    assert Corrector(entries).fix("Cafe\u0301 strasse") == "Café straße"


def test_parse_accepts_tabs() -> None:
    entries, problems = parse("Zigbee\tHub")
    assert problems == ()
    assert entries[0].word == "Zigbee Hub"
