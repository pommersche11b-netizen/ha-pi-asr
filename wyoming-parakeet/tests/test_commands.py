"""Table-driven tests for the English command fixes and their wiring."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from wyoming_parakeet import commands as commands_module
from wyoming_parakeet import models, webwords
from wyoming_parakeet.commands import fix_command
from wyoming_parakeet.status import Status
from wyoming_parakeet.words import WordStore

_STATUS = Status(version="0.9.0", variant="tdt-int8", vad="off")


def test_commands_module_does_not_import_sherpa_onnx() -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, wyoming_parakeet.commands\n"
            "assert 'sherpa_onnx' not in sys.modules",
        ],
        check=True,
        env=env,
    )


# One or more hits for every rule (a-p), including the sub-branches.
HITS = [
    # a: off
    ("turn of the lights", "turn off the lights"),
    ("Turn of the lights.", "Turn off the lights."),
    ("turn it of", "turn it off"),
    ("switch them of", "switch them off"),
    ("turn the lights of", "turn the lights off"),
    ("please turn of the lamp", "please turn off the lamp"),
    ("and switch of the fan", "and switch off the fan"),
    ("okay, turn of the volume", "okay, turn off the volume"),
    ("turn of the heating", "turn off the heating"),
    # b: on
    ("turn an the lights", "turn on the lights"),
    ("switch and my lights", "switch on my lights"),
    ("turn in the kitchen lights", "turn on the kitchen lights"),
    ("turn it an", "turn it on"),
    ("turn it in", "turn it on"),
    ("switch it and", "switch it on"),
    # c: him -> it, turned/switched -> turn/switch
    ("turn him on", "turn it on"),
    ("switch him off", "switch it off"),
    ("switched on the lights", "switch on the lights"),
    ("turned off the tv", "turn off the tv"),
    ("turned on the kitchen lights", "turn on the kitchen lights"),
    ("turned it on", "turn it on"),
    ("turned it off", "turn it off"),
    ("turned it", "turn it"),
    ("switched off", "switch off"),
    # d: dim
    ("Tim the lights to 20", "Dim the lights to 20"),
    ("tim the kitchen lights to 20", "dim the kitchen lights to 20"),
    ("him the lights by 30", "dim the lights by 30"),
    ("dem the lights to twenty five", "dim the lights to twenty five"),
    ("din the lights", "dim the lights"),
    ("bim the lights", "dim the lights"),
    ("gim the lights", "dim the lights"),
    ("tim the lights", "dim the lights"),
    ("gin the lights to 20", "dim the lights to 20"),
    ("then the lights to 20", "dim the lights to 20"),
    ("in the lights to 20", "dim the lights to 20"),
    ("bin the lights to twenty", "dim the lights to twenty"),
    ("ben the lights to 20", "dim the lights to 20"),
    # e: set
    ("said the volume to 30", "set the volume to 30"),
    ("tet the lights to 20", "set the lights to 20"),
    ("fit my fan to 3", "set my fan to 3"),
    ("cut the heating to 21", "set the heating to 21"),
    ("bet the kitchen lights to 20", "set the kitchen lights to 20"),
    ("tet a timer", "set a timer"),
    ("bet a timer", "set a timer"),
    ("said a timer", "set a timer"),
    # f: lights
    ("the likes on", "the lights on"),
    ("turn the lice off", "turn the lights off"),
    ("the lied on", "the lights on"),
    ("the likes to 20", "the lights to 20"),
    ("the lice by 30", "the lights by 30"),
    # g: light
    ("ceiling right on", "ceiling light on"),
    ("turn on the table right", "turn on the table light"),
    ("dim the kitchen like to 20", "dim the kitchen light to 20"),
    ("set the mirror right off", "set the mirror light off"),
    ("turn the plant like on", "turn the plant light on"),
    ("hall right", "hall light"),
    ("office right", "office light"),
    ("bathroom right on", "bathroom light on"),
    # h: rooms
    ("turn on the whole lights", "turn on the hall lights"),
    ("hole lights", "hall lights"),
    ("kitchens lights", "kitchen lights"),
    ("chicken lights", "kitchen lights"),
    ("chicken on", "kitchen on"),
    ("chicken off", "kitchen off"),
    ("bass lights", "bath lights"),
    ("path window", "bath window"),
    ("beth heating", "bath heating"),
    ("bet room", "bedroom"),
    ("bat room", "bedroom"),
    ("bad lights", "bed lights"),
    ("bet lights", "bed lights"),
    ("bat lights", "bed lights"),
    ("kits room", "kids room"),
    ("kid's room", "kids room"),
    ("kid’s room", "kids room"),
    # i: curtains
    ("open certain", "open curtain"),
    ("open certains", "open curtains"),
    ("clothes curtains", "close curtains"),
    ("cloze curtain", "close curtain"),
    ("open kurt in", "open curtain"),
    ("close certain to 20", "close curtain to 20"),
    ("close certain", "close curtain"),
    ("open curtain", "open curtain"),
    ("close curtains", "close curtains"),
    # j: heating
    ("eating to 21", "heating to 21"),
    ("heeding to 20", "heating to 20"),
    ("hitting to 19", "heating to 19"),
    ("kitchen it on", "kitchen heating on"),
    ("bedroom it off", "bedroom heating off"),
    ("hall it", "hall heating"),
    # k: volume
    ("volumes up", "volume up"),
    ("william down", "volume down"),
    ("volumes to 50", "volume to 50"),
    ("william 30", "volume 30"),
    ("William to twenty", "Volume to twenty"),
    # l: whole utterance
    ("Paws.", "Pause."),
    ("pours", "pause"),
    ("boss!", "pause!"),
    ("moot", "mute"),
    ("mood?", "mute?"),
    ("ladder", "louder"),
    ("lauder", "louder"),
    ("wormer", "warmer"),
    ("former", "warmer"),
    ("make it wormer", "make it warmer"),
    ("Make it former.", "Make it warmer."),
    # m: play
    ("plate some music", "play some music"),
    ("blade the radio", "play the radio"),
    ("pray my songs", "play my songs"),
    ("plate my favourite playlist", "play my favourite playlist"),
    ("blade the album", "play the album"),
    # n: queue
    ("add milk to the cue", "add milk to the queue"),
    ("put that to the q", "put that to the queue"),
    ("add the book to the cute", "add the book to the queue"),
    ("please add milk to the cue", "please add milk to the queue"),
    # o: timer glued "for"
    ("timer 420 minutes", "timer for 20 minutes"),
    ("timer 415 seconds", "timer for 15 seconds"),
    ("timer 410 minutes", "timer for 10 minutes"),
    ("timer 455 minutes", "timer for 55 minutes"),
    ("timer four 20 minutes", "timer for 20 minutes"),
    ("timer four 15 seconds", "timer for 15 seconds"),
    ("Timer 410 minutes", "Timer for 10 minutes"),
    # p: glued "to"
    # compound chains
    ("Tim the likes to 20", "Dim the lights to 20"),
    ("whole likes on", "hall lights on"),
    ("said the eating to 21", "set the heating to 21"),
]


@pytest.mark.parametrize(("heard", "written"), HITS)
def test_command_fixes_table(heard: str, written: str) -> None:
    assert fix_command(heard) == written


# Every NEVER-change line from the specification, plus the extra guards.
NEVER = [
    "in the bedroom set the lights to 50",
    "in the morning set the lights to 100",
    "turn in the bedroom light off",
    "turn in my homework before the lights go out",
    "set the table right",
    "replace the bad lights",
    "we ate in the kitchen it",
    "Turned off the lights and went to bed",
    "turn all of the lights on",
    "turn all of the lights off",
    "switch all of my lamps on",
    "set the lights 220 percent",
    "set the volume 245",
    "set brightness 255",
    "turn on the lights in room 212",
    "set the oven 220 degrees with heating",
    "humidity is 245 percent",
    "the cat likes off",
    "cancel the timer 415 minutes left",
    "turn on the lights at 245",
    "turn off the lights at two 45",
    "take the chicken off",
    "turn on the path lights",
    "25",
    "28",
    "15",
    "50",
    "13",
    "14",
    "16",
    "17",
    "18",
    "19",
    "30",
    "40",
    "60",
    "70",
    "80",
    "90",
    "set the lights to 25",
    "set the lights to 28",
    "unmute",
    "and mute",
    "on mute",
    "bedroom",
    "bathroom",
    "bedroom lights",
    "bathroom lights",
    "bad room",
    "bad room lights",
    "all lights off",
    "kids room",
    "kitchen",
    "turn up the volume",
    "turn it up",
    "turn of the century",
    "then the lights went out",
    "in the kitchen lights are on",
    "play Blade Runner",
    "blade runner",
    "put it on the table right now",
    "a whole lot of light",
    "set a timer for 420 minutes",
    "chicken recipe",
    "what is the mood",
    "add milk to the list",
    "certain lights off",
    "he said the volume was low",
    "John Lennon",
    "close certain windows",
    "set the heating 240 degrees",
    "timer 413 minutes",
    "gin the lights",
    "then the lights",
    "in the lights",
    "bin the lights",
    "ben the lights",
    "set the lights to 220 percent",
    "turn the volume by 225",
    "dim the lights to 250%",
    "turned on a dime",
    "turn all of",
]


@pytest.mark.parametrize("heard", NEVER)
def test_never_changed(heard: str) -> None:
    assert fix_command(heard) == heard


@pytest.mark.parametrize(
    "number", [13, 14, 15, 16, 17, 18, 19, 25, 28, 30, 40, 50, 60, 70, 80, 90]
)
def test_numbers_are_never_changed_in_a_sentence(number: int) -> None:
    sentence = f"set the lights to {number} and start the timer for {number}"
    assert fix_command(sentence) == sentence


def test_fix_command_guard_keeps_transcript(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(text: str) -> str:
        raise RuntimeError("broken")

    monkeypatch.setattr(commands_module, "_fix_command", boom)
    with caplog.at_level(logging.ERROR, logger="wyoming_parakeet.commands"):
        assert fix_command("turn of the lights") == "turn of the lights"
    assert any("command fixes failed" in r.getMessage() for r in caplog.records)


def _commands_store(tmp_path: Path, words: str, commands: bool = True) -> WordStore:
    store = WordStore(tmp_path / "words.json")
    store.save(presets=(), words=words, commands=commands)
    return store


def test_store_commands_defaults_true_when_key_missing(tmp_path: Path) -> None:
    path = tmp_path / "words.json"
    path.write_text(
        json.dumps({"version": 1, "presets": [], "strength": "normal", "words": ""}),
        encoding="utf-8",
    )
    store = WordStore(path)
    assert store.snapshot.commands is True


@pytest.mark.parametrize("bad", [1, 0, "true", None, [], {}])
def test_store_rejects_non_bool_commands(tmp_path: Path, bad: object) -> None:
    path = tmp_path / "words.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "presets": [],
                "strength": "normal",
                "words": "",
                "commands": bad,
            }
        ),
        encoding="utf-8",
    )
    store = WordStore(path)
    # Invalid file: falls back to the defaults (commands on).
    assert store.snapshot.commands is True
    assert store.snapshot.presets == ("brands",)


def test_store_commands_roundtrip(tmp_path: Path) -> None:
    store = _commands_store(tmp_path, "", commands=False)
    data = json.loads((tmp_path / "words.json").read_text(encoding="utf-8"))
    assert data["commands"] is False
    assert WordStore(tmp_path / "words.json").snapshot.commands is False

    with pytest.raises(ValueError):
        store.save(commands=1)  # type: ignore[arg-type]
    assert store.save(commands=True).commands is True
    assert WordStore(tmp_path / "words.json").snapshot.commands is True


def test_single_log_line_for_combined_word_list_and_command_change(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _commands_store(tmp_path, "lights = likes", commands=True)
    snapshot = store.snapshot
    with caplog.at_level(logging.INFO, logger="wyoming_parakeet.models"):
        fixed = models._apply_fixes("tim the likes to 20", snapshot, "en")
    assert fixed == "dim the lights to 20"
    lines = [r for r in caplog.records if "word list:" in r.getMessage()]
    assert len(lines) == 1
    assert (
        lines[0].getMessage()
        == "word list: 'tim the likes to 20' -> 'dim the lights to 20'"
    )


def test_apply_fixes_command_failure_keeps_corrected_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _commands_store(tmp_path, "lights = likes", commands=True)

    def boom(text: str) -> str:
        raise RuntimeError("broken")

    monkeypatch.setattr(models, "fix_command", boom)
    fixed = models._apply_fixes("tim the likes to 20", store.snapshot, "en")
    assert fixed == "tim the lights to 20"


@pytest.mark.parametrize(
    ("language", "variant", "applied"),
    [
        (None, "parakeet-v3-int8", True),
        ("en", "parakeet-v3-int8", True),
        ("en-US", "canary-int8", True),
        ("EN_GB", "cohere-nano-int8", True),
        ("de", "parakeet-v3-int8", False),
        ("fr", "canary-int8", False),
        ("es", "cohere-nano-int8", False),
        ("de", "tdt-int8", True),  # English-only variant
        ("de", "nemotron-int8", True),  # English-only variant
        (None, "", True),
    ],
)
def test_language_gating(
    tmp_path: Path, language: str | None, variant: str, applied: bool
) -> None:
    snapshot = _commands_store(tmp_path, "", commands=True).snapshot
    result = models._apply_fixes("Tim the lights to 20", snapshot, language, variant)
    assert result == ("Dim the lights to 20" if applied else "Tim the lights to 20")


def test_commands_off_skips_command_fixes(tmp_path: Path) -> None:
    snapshot = _commands_store(tmp_path, "", commands=False).snapshot
    assert (
        models._apply_fixes("Tim the lights to 20", snapshot, "en", "tdt-int8")
        == "Tim the lights to 20"
    )


def test_words_page_checkbox_checked_and_unchecked(tmp_path: Path) -> None:
    store = _commands_store(tmp_path, "", commands=True)
    page = webwords.render_words(store, _STATUS).decode("utf-8")
    assert (
        '<input type="checkbox" id="commands" name="commands" value="1" checked>'
        in page
    )
    assert "Fix common mistakes in English commands" in page
    assert (
        "For example 'Tim the lights to 20' becomes 'Dim the lights to 20'. "
        "Numbers such as 15 and 50 are never changed." in page
    )

    store.save(commands=False)
    page = webwords.render_words(store, _STATUS).decode("utf-8")
    assert '<input type="checkbox" id="commands" name="commands" value="1">' in page


def test_words_post_checkbox_present_and_absent(tmp_path: Path) -> None:
    store = WordStore(tmp_path / "words.json")
    _presets, _strength, _words, commands = webwords.parse_post(
        b"words=&strength=normal&commands=1"
    )
    assert commands is True
    _presets, _strength, _words, commands = webwords.parse_post(
        b"words=&strength=normal"
    )
    assert commands is False

    store.save(commands=True)
    assert store.snapshot.commands is True


def test_howto_open_when_own_list_empty_and_closed_after_words(tmp_path: Path) -> None:
    store = _commands_store(tmp_path, "", commands=True)
    page = webwords.render_words(store, _STATUS).decode("utf-8")
    assert "<details open>\n<summary>How to use word lists</summary>" in page
    assert "Say a command and look at what was understood" in page
    assert "Press Save and say it again. No restart is needed." in page
    assert "<strong>Good to know</strong>" in page
    assert "Garden lamp = guard in lamp, garten lamp" in page
    # The old standalone hint must not repeat the how-to.
    assert "One entry per line" not in page

    store.save(words="Jellyfin")
    page = webwords.render_words(store, _STATUS).decode("utf-8")
    assert "<details open>\n<summary>How to use word lists</summary>" not in page
    assert "<details>\n<summary>How to use word lists</summary>" in page


def test_howto_is_escaped_like_the_rest_of_the_page(tmp_path: Path) -> None:
    store = _commands_store(tmp_path, "Good = </textarea><script>alert(1)</script>")
    page = webwords.render_words(store, _STATUS).decode("utf-8")
    assert "<script>" not in page
    assert "&lt;/textarea&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in page
