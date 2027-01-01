"""Add-on packaging: versions agree, option order, translations, watchdog."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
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
    assert config["version"] == "0.18.0"
    assert __version__ == "0.18.0"
    assert _toml_version(_ROOT.parent / "pyproject.toml") == "0.18.0"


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
        "early_pause_seconds",
        "section_min_seconds",
        "section_pause_seconds",
        "section_soft_seconds",
        "section_overlap_seconds",
        "resume_listening",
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
    assert [key for key in config["schema"] if key != "early_threshold"] == list(
        config["options"]
    )
    assert config["schema"]["num_threads"] == "int(1,16)"
    assert config["schema"]["max_seconds"] == "int(5,300)"
    assert config["schema"]["word_lists"] == "bool"
    assert config["options"]["word_lists"] is True
    assert config["schema"]["early_decode"] == "bool"
    assert config["options"]["early_decode"] is False
    assert config["schema"]["section_decode"] == "bool"
    assert config["options"]["section_decode"] is False
    assert config["schema"]["early_pause_seconds"] == "float(0.2,3)"
    assert config["options"]["early_pause_seconds"] == 0.3
    assert config["schema"]["early_threshold"] == "float(0.1,0.95)?"
    assert "early_threshold" not in config["options"]
    assert config["schema"]["section_min_seconds"] == "float(1,60)"
    assert config["options"]["section_min_seconds"] == 4
    assert config["schema"]["section_pause_seconds"] == "float(0.2,5)"
    assert config["options"]["section_pause_seconds"] == 0.5
    assert config["schema"]["section_soft_seconds"] == "float(1,300)"
    assert config["options"]["section_soft_seconds"] == 8
    assert config["schema"]["section_overlap_seconds"] == "float(0,3)"
    assert config["options"]["section_overlap_seconds"] == 0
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
        "|cohere-nano-q3km|cohere-nano-q3ks|cohere-nano-q2k|cohere-2b-q4km|tinyasr)"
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
    schema_keys = {key.rstrip("?") for key in config["schema"]}
    assert set(translations["en"]) == schema_keys
    assert set(config["options"]) | {"early_threshold"} == schema_keys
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
    assert 'opt early_pause_seconds "0.3"' in run_sh
    assert 'opt early_threshold ""' in run_sh
    assert 'opt section_min_seconds "4"' in run_sh
    assert 'opt section_pause_seconds "0.5"' in run_sh
    assert 'opt section_soft_seconds "8"' in run_sh
    assert 'opt section_overlap_seconds "0"' in run_sh
    assert "--early-pause-seconds" in run_sh
    assert "--early-threshold" in run_sh
    assert "--section-min-seconds" in run_sh
    assert "--section-pause-seconds" in run_sh
    assert "--section-soft-seconds" in run_sh
    assert "--section-overlap-seconds" in run_sh
    assert "early_pause_seconds=${EARLY_PAUSE_SECONDS}" in run_sh
    assert "early_threshold=${EARLY_THRESHOLD:-auto}" in run_sh
    assert "section_min_seconds=${SECTION_MIN_SECONDS}" in run_sh
    assert "section_pause_seconds=${SECTION_PAUSE_SECONDS}" in run_sh
    assert "section_soft_seconds=${SECTION_SOFT_SECONDS}" in run_sh
    assert "section_overlap_seconds=${SECTION_OVERLAP_SECONDS}" in run_sh


def test_run_script_passes_pause_options_and_auto_threshold(tmp_path: Path) -> None:
    if shutil.which("jq") is None:
        pytest.skip("jq is needed by run.sh")
    options_path = tmp_path / "options.json"
    text = (_ROOT / "run.sh").read_text()
    text = text.replace(
        "OPTIONS_FILE=/data/options.json", f"OPTIONS_FILE={options_path}"
    )
    text = text.replace("MODEL_DIR=/data/models", f"MODEL_DIR={tmp_path / 'models'}")
    script = tmp_path / "run.sh"
    script.write_text(text)
    script.chmod(0o755)

    stub = tmp_path / "bin" / "python3"
    stub.parent.mkdir()
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "${STUB_ARGS}"\n')
    stub.chmod(0o755)

    def run(options: dict[str, object] | None) -> tuple[list[str], str]:
        if options is None:
            options_path.unlink(missing_ok=True)
        else:
            options_path.write_text(json.dumps(options))
        args_file = tmp_path / "args.txt"
        env = dict(os.environ)
        env["PATH"] = f"{stub.parent}:{env['PATH']}"
        env["STUB_ARGS"] = str(args_file)
        result = subprocess.run(
            ["bash", str(script)], env=env, capture_output=True, text=True, check=True
        )
        return args_file.read_text().splitlines(), result.stdout

    def value(args: list[str], flag: str) -> str:
        return args[args.index(flag) + 1]

    # Upgraded setups without the new keys get the 0.13.0 defaults.
    args, out = run(None)
    assert "early_threshold=auto" in out
    assert "early_pause_seconds=0.3" in out
    assert "section_min_seconds=4" in out
    assert "section_pause_seconds=0.5" in out
    assert "section_soft_seconds=8" in out
    assert "section_overlap_seconds=0" in out
    assert value(args, "--early-pause-seconds") == "0.3"
    assert value(args, "--section-min-seconds") == "4"
    assert value(args, "--section-pause-seconds") == "0.5"
    assert value(args, "--section-soft-seconds") == "8"
    assert "--early-threshold" not in args

    args, out = run(
        {
            "early_decode": True,
            "section_decode": True,
            "early_pause_seconds": 0.5,
            "early_threshold": 0.7,
            "section_min_seconds": 2.5,
            "section_pause_seconds": 0.8,
            "section_soft_seconds": 12,
            "section_overlap_seconds": 0.5,
        }
    )
    assert "--early-decode" in args
    assert "--section-decode" in args
    assert value(args, "--early-pause-seconds") == "0.5"
    assert value(args, "--early-threshold") == "0.7"
    assert value(args, "--section-min-seconds") == "2.5"
    assert value(args, "--section-pause-seconds") == "0.8"
    assert value(args, "--section-soft-seconds") == "12"
    assert "early_pause_seconds=0.5" in out
    assert "early_threshold=0.7" in out
    assert "section_min_seconds=2.5" in out
    assert "section_pause_seconds=0.8" in out
    assert "section_soft_seconds=12" in out
    assert "section_overlap_seconds=0.5" in out


def test_no_unpinned_pip_upgrade_and_no_curl_in_dockerfile() -> None:
    dockerfile = (_ROOT / "Dockerfile").read_text()
    assert "--upgrade pip" not in dockerfile
    assert "curl" not in dockerfile
