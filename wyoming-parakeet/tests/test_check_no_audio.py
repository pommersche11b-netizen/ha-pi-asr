"""The audio guard: staged audio, transcripts and voice profiles are refused.

The tests build a throwaway Git repository, because the guard reads the index
(`git show :path`), not the working tree.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_no_audio.py"
_spec = importlib.util.spec_from_file_location("check_no_audio", _SCRIPT)
assert _spec is not None and _spec.loader is not None
guard = importlib.util.module_from_spec(_spec)
# dataclasses resolve annotations through sys.modules, so register it first.
sys.modules[_spec.name] = guard
_spec.loader.exec_module(guard)

WAV = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\0" * 32
OGG = b"OggS" + b"\0" * 40
FLAC = b"fLaC" + b"\0" * 40
MP3 = b"ID3\x04\x00\x00" + b"\0" * 40
M4A = b"\0\0\0\x20ftypM4A " + b"\0" * 40


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def _stage(root: Path, name: str, data: bytes) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    _git(root, "add", name)


def _paths(root: Path) -> list[str]:
    return [violation.path for violation in guard.check(root, staged=True)]


def test_a_clean_change_passes(repo: Path) -> None:
    _stage(repo, "wyoming-parakeet/notes.py", b"print('hi')\n")
    assert guard.check(repo, staged=True) == []


@pytest.mark.parametrize(
    ("name", "data"), [("x.wav", WAV), ("x.ogg", OGG), ("x.flac", FLAC), ("x.mp3", MP3)]
)
def test_audio_by_extension_is_refused(repo: Path, name: str, data: bytes) -> None:
    _stage(repo, name, data)
    assert _paths(repo) == [name]


@pytest.mark.parametrize(
    ("name", "data", "reason"),
    [
        ("recording.txt", WAV, "WAV audio content"),
        ("blob.bin", OGG, "Ogg audio content"),
        ("voice.dat", FLAC, "FLAC audio content"),
        ("clip", M4A, "MP4/M4A container"),
        ("memo.md", MP3, "MP3 audio"),
    ],
)
def test_renamed_audio_is_caught_by_its_content(
    repo: Path, name: str, data: bytes, reason: str
) -> None:
    _stage(repo, name, data)
    violations = guard.check(repo, staged=True)
    assert [violation.path for violation in violations] == [name]
    assert reason in violations[0].reason


def test_transcript_and_sidecar_artifacts_are_refused(repo: Path) -> None:
    _stage(repo, "captions.srt", b"1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    _stage(repo, "parakeet-20261213-042157-518_7.4s_ok_snr53_rt1.00.json", b"{}\n")
    _stage(repo, "models/voice_profile.json", b"[]\n")
    _stage(repo, "transcript-2026-12-13.txt", b"hello\n")

    assert sorted(_paths(repo)) == sorted(
        [
            "captions.srt",
            "models/voice_profile.json",
            "parakeet-20261213-042157-518_7.4s_ok_snr53_rt1.00.json",
            "transcript-2026-12-13.txt",
        ]
    )


def test_the_staged_blob_is_judged_not_the_working_tree(repo: Path) -> None:
    path = repo / "notes.txt"
    _stage(repo, "notes.txt", b"just text\n")
    path.write_bytes(WAV)  # changed after staging, and not staged

    assert guard.check(repo, staged=True) == []


def test_deleting_an_audio_file_is_allowed(repo: Path) -> None:
    _git(repo, "rm", "-q", "--cached", "--force", "README.md")
    assert "README.md" not in _paths(repo)


def test_allowlist_grants_a_reviewed_exception(repo: Path) -> None:
    _stage(repo, "docs/example.wav", WAV)
    (repo / ".audio-allowlist").write_text(
        "docs/example.wav  # a 3-byte header used in documentation\n",
        encoding="utf-8",
    )

    assert guard.check(repo, staged=True) == []


def test_all_mode_scans_every_tracked_file(repo: Path) -> None:
    _stage(repo, "kept.ogg", OGG)
    _git(repo, "commit", "-qm", "audio slipped in")

    assert _paths(repo) == []  # nothing staged now
    assert [v.path for v in guard.check(repo, staged=False)] == ["kept.ogg"]


def test_main_reports_the_reason_and_exits_nonzero(
    repo: Path, monkeypatch, capsys
) -> None:
    _stage(repo, "x.wav", WAV)
    monkeypatch.chdir(repo)

    assert guard.main(["--staged"]) == 1
    error = capsys.readouterr().err
    assert "x.wav: audio file (.wav)" in error
    assert "git rm --cached" in error


def test_main_is_quiet_and_succeeds_on_a_clean_index(
    repo: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(repo)

    assert guard.main(["--staged"]) == 0
    assert capsys.readouterr().err == ""


def test_a_missing_repository_is_reported(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)

    assert guard.main(["--staged"]) == 2
    assert "could not run" in capsys.readouterr().err
