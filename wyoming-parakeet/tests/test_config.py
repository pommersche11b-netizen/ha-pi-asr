"""Add-on packaging: versions agree, option order, translations, watchdog."""

from __future__ import annotations

from pathlib import Path

import yaml

from wyoming_parakeet import __version__
from wyoming_parakeet.recordings import RECORDINGS_OPTION

_ROOT = Path(__file__).resolve().parents[1]


def _toml_version(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.startswith("version"):
            return line.split('"')[1]
    raise AssertionError("no version in pyproject.toml")


def test_version_agrees_across_config_module_and_pyproject() -> None:
    config = yaml.safe_load((_ROOT / "config.yaml").read_text())
    assert config["version"] == "0.13.0"
    assert __version__ == "0.13.0"
    assert _toml_version(_ROOT.parent / "pyproject.toml") == "0.13.0"


def test_config_option_order_schema_ports_and_watchdog() -> None:
    config = yaml.safe_load((_ROOT / "config.yaml").read_text())
    assert list(config["options"]) == [
        "variant",
        "num_threads",
        "max_seconds",
        "vad",
        "vad_silence_seconds",
        "vad_threshold",
        "early_decode",
        "section_decode",
        "slow_client",
        "slow_client_seconds",
        "voice_lock",
        "voice_lock_samples",
        "voice_lock_threshold",
        "voice_lock_reset",
        "clean_transcript",
        "word_lists",
        "debug_recordings",
        "log_level",
    ]
    assert list(config["schema"]) == list(config["options"])
    assert config["schema"]["num_threads"] == "int(1,16)"
    assert config["schema"]["max_seconds"] == "int(5,300)"
    assert config["schema"]["word_lists"] == "bool"
    assert config["options"]["word_lists"] is True
    assert config["schema"]["early_decode"] == "bool"
    assert config["options"]["early_decode"] is False
    assert config["schema"]["section_decode"] == "bool"
    assert config["options"]["section_decode"] is False
    assert list(config["options"]).index("section_decode") == (
        list(config["options"]).index("early_decode") + 1
    )
    assert config["ports"] == {"10300/tcp": 10300}
    assert config["ports_description"]["10300/tcp"]
    assert config["watchdog"] == "http://[HOST]:[PORT:8099]/health"
    assert config["options"]["variant"] == "tdt-int8"
    assert config["schema"]["variant"] == (
        "list(tdt-int8|ctc-int8|tdt-fp32|ctc-fp32|parakeet-v3-int8|canary-int8"
        "|nemotron-int8|cohere-nano-int8|cohere-nano-q4km|cohere-nano-q4ks"
        "|cohere-nano-q3km|cohere-nano-q3ks|cohere-nano-q2k)"
    )


def test_translations_cover_every_option_and_stay_equal() -> None:
    config = yaml.safe_load((_ROOT / "config.yaml").read_text())
    translations = {
        lang: yaml.safe_load((_ROOT / "translations" / f"{lang}.yaml").read_text())[
            "configuration"
        ]
        for lang in ("en", "de")
    }
    assert set(translations["en"]) == set(translations["de"])
    assert set(translations["en"]) == set(config["options"])
    for lang, entries in translations.items():
        for option, entry in entries.items():
            assert entry.get("name"), (lang, option)
            assert entry.get("description"), (lang, option)


def test_translations_spell_out_the_tricky_options() -> None:
    en = yaml.safe_load((_ROOT / "translations" / "en.yaml").read_text())
    de = yaml.safe_load((_ROOT / "translations" / "de.yaml").read_text())
    assert en["configuration"]["debug_recordings"]["name"] == RECORDINGS_OPTION
    assert "0.6" in en["configuration"]["vad_threshold"]["description"]
    assert "1.0" in en["configuration"]["vad_silence_seconds"]["description"]
    assert "slow" in en["configuration"]["slow_client_seconds"]["description"]
    assert "Protokoll" in de["configuration"]["log_level"]["description"]
    assert (
        "Benutzeroberfläche öffnen"
        in (de["configuration"]["debug_recordings"]["description"])
    )
    assert "Words" in en["configuration"]["word_lists"]["description"]
    assert "Open Web UI" in en["configuration"]["word_lists"]["description"]
    assert "Words" in de["configuration"]["word_lists"]["description"]
    # The speed cost must be explained where the option is switched on.
    assert "50 %" in en["configuration"]["word_lists"]["description"]
    assert "50 %" in de["configuration"]["word_lists"]["description"]


def test_run_script_passes_word_list_flags_and_config_path() -> None:
    run_sh = (_ROOT / "run.sh").read_text()
    assert "--word-lists" in run_sh
    assert "--no-word-lists" in run_sh
    assert "--words-file /data/words.json" in run_sh
    assert 'opt word_lists "true"' in run_sh
    assert "--early-decode" in run_sh
    assert "--no-early-decode" in run_sh
    assert 'opt early_decode "false"' in run_sh
    assert "early_decode=${EARLY_DECODE}" in run_sh
    assert "--section-decode" in run_sh
    assert "--no-section-decode" in run_sh
    assert 'opt section_decode "false"' in run_sh
    assert "section_decode=${SECTION_DECODE}" in run_sh


def test_no_unpinned_pip_upgrade_and_no_curl_in_dockerfile() -> None:
    dockerfile = (_ROOT / "Dockerfile").read_text()
    assert "--upgrade pip" not in dockerfile
    assert "curl" not in dockerfile
