#!/usr/bin/env python3
"""Refuse commits that contain audio recordings, transcript artifacts or voice profiles.

The add-on writes raw room audio, its JSON sidecars and the learned speaker
profile outside the repository, but a stray copy must never end up in Git.

Runs as ``.githooks/pre-commit`` for every commit (``--staged``), or by hand to
audit everything Git tracks (``--all``).  Both modes inspect the index (the
bytes the commit would contain), not the working tree, so a file staged clean
and modified afterwards is judged by what is staged.

Exit codes: 0 clean, 1 a forbidden file was found, 2 the check could not run.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

AUDIO_EXTENSIONS = frozenset(
    {
        ".wav",
        ".wave",
        ".mp3",
        ".flac",
        ".ogg",
        ".oga",
        ".opus",
        ".m4a",
        ".aac",
        ".wma",
        ".aif",
        ".aiff",
        ".au",
        ".caf",
        ".amr",
        ".pcm",
    }
)

TRANSCRIPT_EXTENSIONS = frozenset(
    {".srt", ".vtt", ".lrc", ".sbv", ".ass", ".ssa", ".ttml", ".dfxp"}
)

#: Names that are only ever produced by this add-on, so they are always refused.
ARTIFACT_NAMES = (
    re.compile(r"(^|/)parakeet-\d{8}-\d{6}-\d{3}_[^/]*$"),  # recorder WAV + sidecar
    re.compile(r"(^|/)voice_profile\.json$"),  # learned speaker embedding
)

#: A text file whose name says it is a transcript.
TRANSCRIPT_NAMES = (
    re.compile(r"(^|/)[^/]*transcript[^/]*\.(txt|json|md|csv)$"),
    re.compile(r"(^|/)transcripts?[-_.][^/]*\.(txt|json|md|csv)$"),
)

_TEXT_EXTENSIONS = frozenset({".txt", ".json", ".md", ".csv"})


@dataclass(frozen=True)
class Violation:
    path: str
    reason: str


class CheckError(RuntimeError):
    """The check itself could not run (not a repository, Git missing)."""


def _git(args: list[str], root: Path) -> bytes:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout
    except FileNotFoundError as error:  # pragma: no cover - git is a given here
        raise CheckError("git is not installed") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode(errors="replace").strip()
        raise CheckError(f"git {args[0]} failed: {message}") from error


def repo_root(cwd: Path | None = None) -> Path:
    return Path(
        _git(["rev-parse", "--show-toplevel"], cwd or Path.cwd()).decode().strip()
    )


def tracked_paths(root: Path, staged: bool) -> list[str]:
    if staged:
        raw = _git(
            ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], root
        )
    else:
        raw = _git(["ls-files", "-z"], root)
    return [path for path in raw.decode().split("\0") if path]


def staged_bytes(path: str, root: Path, limit: int = 4096) -> bytes:
    """The first ``limit`` bytes of the index entry for ``path``.

    Streamed and cut short so staging a large recording cannot load it into
    memory just to be refused.
    """
    process = subprocess.Popen(
        ["git", "show", f":{path}"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert process.stdout is not None
    try:
        return process.stdout.read(limit)
    finally:
        process.kill()
        process.wait()


def audio_kind(head: bytes) -> str | None:
    """Name the audio container in ``head``, or None."""
    if len(head) < 12:
        return None
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "WAV audio"
    if head[:4] == b"RF64":
        return "RF64 audio"
    if head[:4] == b"OggS":
        return "Ogg audio"
    if head[:4] == b"fLaC":
        return "FLAC audio"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "AIFF audio"
    if head[:4] == b".snd":
        return "AU audio"
    if head[:4] == b"caff":
        return "CAF audio"
    if head[:5] == b"#!AMR":
        return "AMR audio"
    if head[4:8] == b"ftyp":
        return "MP4/M4A container"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "Matroska/WebM container"
    if head[:3] == b"ID3":
        return "MP3 audio"
    if head[0] == 0xFF and (head[1] & 0xE0) == 0xE0 and (head[1] & 0x06) != 0:
        return "MPEG audio"
    return None


def _looks_text(data: bytes) -> bool:
    return b"\0" not in data


def name_reasons(path: str) -> list[str]:
    """Refusals that follow from the path alone."""
    lowered = path.lower()
    suffix = Path(lowered).suffix
    reasons = []
    if suffix in AUDIO_EXTENSIONS:
        reasons.append(f"audio file ({suffix})")
    if suffix in TRANSCRIPT_EXTENSIONS:
        reasons.append(f"transcript/subtitle file ({suffix})")
    for pattern in ARTIFACT_NAMES:
        if pattern.search(lowered):
            reasons.append("recording or voice-profile artifact")
            break
    if suffix in _TEXT_EXTENSIONS:
        for pattern in TRANSCRIPT_NAMES:
            if pattern.search(lowered):
                reasons.append("transcript text file")
                break
    return reasons


def content_reasons(path: str, data: bytes) -> list[str]:
    """Refusals that need the bytes, so a renamed recording is still caught."""
    kind = audio_kind(data)
    if kind is not None:
        return [f"{kind} content (renamed?)"]
    return []


def load_allowlist(root: Path) -> list[str]:
    path = root / ".audio-allowlist"
    if not path.is_file():
        return []
    patterns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            patterns.append(entry)
    return patterns


def _allowed(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def check(root: Path, staged: bool) -> list[Violation]:
    patterns = load_allowlist(root)
    violations = []
    for path in tracked_paths(root, staged):
        if _allowed(path, patterns):
            continue
        reasons = name_reasons(path)
        data = staged_bytes(path, root)
        reasons += content_reasons(path, data)
        if reasons:
            violations.append(Violation(path=path, reason="; ".join(reasons)))
    return violations


def report(violations: list[Violation]) -> None:
    print(
        "Refusing: audio recordings and transcripts must not be in Git.",
        file=sys.stderr,
    )
    for violation in violations:
        print(f"  {violation.path}: {violation.reason}", file=sys.stderr)
    print(
        "\nUnstage them with `git rm --cached <file>`, add the path to .gitignore,\n"
        "and keep recordings under /share/parakeet-debug or another directory\n"
        "outside the repository. A deliberate exception goes into .audio-allowlist\n"
        "with a `# reason`.",
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refuse commits that contain audio, transcripts or voice profiles."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--staged",
        action="store_true",
        help="check what a commit would contain (default)",
    )
    mode.add_argument("--all", action="store_true", help="check every tracked file")
    args = parser.parse_args(argv)
    try:
        root = repo_root()
        violations = check(root, staged=not args.all)
    except CheckError as error:
        print(f"audio guard could not run: {error}", file=sys.stderr)
        return 2
    if violations:
        report(violations)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
