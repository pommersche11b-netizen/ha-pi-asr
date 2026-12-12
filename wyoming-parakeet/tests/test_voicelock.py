import json
import logging
from pathlib import Path

import numpy as np
import pytest

from wyoming_parakeet.voicelock import SPEAKER_FILE, VoiceLock

ME = np.array([1.0, 0.0, 0.0], dtype=np.float32)
ME_AGAIN = np.array([0.9, 0.3, 0.0], dtype=np.float32)
STRANGER = np.array([0.1, 0.0, 1.0], dtype=np.float32)


def _lock(tmp_path: Path, samples: int = 2) -> VoiceLock:
    # The "audio" is the embedding itself, so tests pick the voice directly.
    return VoiceLock(
        tmp_path / "profile.json",
        samples=samples,
        threshold=0.5,
        embed=lambda audio, rate: audio,
    )


def test_enrols_then_accepts_me_and_rejects_stranger(tmp_path: Path) -> None:
    lock = _lock(tmp_path)
    assert not lock.enrolled
    assert lock.enrol(lock.embed(ME, 16000), seconds=2.0)
    assert not lock.enrolled
    assert lock.enrol(lock.embed(ME_AGAIN, 16000), seconds=2.0)
    assert lock.enrolled
    assert not lock.enrol(lock.embed(STRANGER, 16000), seconds=2.0)

    assert lock.score(lock.embed(ME, 16000)) > 0.9
    assert lock.score(lock.embed(STRANGER, 16000)) < 0.5


def test_short_commands_do_not_enrol(tmp_path: Path) -> None:
    lock = _lock(tmp_path)
    assert not lock.enrol(lock.embed(ME, 16000), seconds=0.5)
    assert lock.enrolled_count == 0


def test_profile_survives_restart_and_reset_deletes_it(tmp_path: Path) -> None:
    lock = _lock(tmp_path, samples=1)
    lock.enrol(lock.embed(ME, 16000), seconds=2.0)
    assert json.loads((tmp_path / "profile.json").read_text())["model"] == SPEAKER_FILE

    again = _lock(tmp_path, samples=1)
    assert again.enrolled
    again.reset()
    assert not again.enrolled
    assert not (tmp_path / "profile.json").exists()


def test_profile_from_other_model_is_ignored(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "profile.json").write_text(
        json.dumps({"model": "other.onnx", "embeddings": [[1, 0, 0]]})
    )
    with caplog.at_level(logging.WARNING):
        lock = _lock(tmp_path, samples=1)
    assert not lock.enrolled
    assert "another model" in caplog.text
