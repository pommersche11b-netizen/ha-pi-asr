"""Voice lock: only transcribe commands spoken by the enrolled voice.

A speaker-embedding model (3D-Speaker CAM++, VoxCeleb, via sherpa-onnx) turns
each utterance into a 512-d voiceprint.  The first ``samples`` commands after
the lock is switched on (or reset) are the enrolment: they are transcribed
normally and their voiceprints averaged into a profile saved next to the
models.  From then on an utterance whose cosine similarity to the profile is
below ``threshold`` gets an empty transcript, which Assist treats as "nothing
heard".
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

_LOGGER = logging.getLogger(__name__)

SPEAKER_FILE = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
SPEAKER_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"speaker-recongition-models/{SPEAKER_FILE}"
)
SPEAKER_SHA256 = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5"
PROFILE_FILE = "voice_profile.json"

DEFAULT_SAMPLES = 3
DEFAULT_THRESHOLD = 0.5
#: Shorter commands give a noisy voiceprint, so they never enrol.
MIN_ENROL_SECONDS = 1.0


def ensure_speaker_model(model_dir: Path, allow_download: bool = True) -> Path:
    """Return the speaker-embedding model path, downloading it if missing."""
    target = Path(model_dir) / SPEAKER_FILE
    if target.is_file():
        return target
    if not allow_download:
        raise FileNotFoundError(f"{target} missing and downloads are disabled")

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".speaker-", dir=target.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        _LOGGER.info("downloading %s", SPEAKER_URL)
        started = time.monotonic()
        with urllib.request.urlopen(SPEAKER_URL, timeout=60) as response:
            data = response.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != SPEAKER_SHA256:
            raise ValueError(
                f"SHA-256 mismatch for {SPEAKER_FILE}: "
                f"expected {SPEAKER_SHA256}, got {actual}"
            )
        tmp.write_bytes(data)
        os.replace(tmp, target)
        _LOGGER.info(
            "voice lock model ready: %.1f MB in %.1fs, SHA-256 verified",
            len(data) / (1024 * 1024),
            time.monotonic() - started,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


class VoiceLock:
    """Enrol one voice, then score every utterance against it.

    Not thread-safe; the handler calls it under the shared decode lock.
    """

    def __init__(
        self,
        profile_path: Path,
        *,
        samples: int = DEFAULT_SAMPLES,
        threshold: float = DEFAULT_THRESHOLD,
        embed=None,
        model: Path | None = None,
        num_threads: int = 1,
    ) -> None:
        if embed is None:
            if model is None:
                raise ValueError("VoiceLock needs a model path or an embed function")
            embed = _sherpa_embedder(model, num_threads)
        self._embed = embed
        self._path = Path(profile_path)
        self.samples = samples
        self.threshold = threshold
        self._enrolment: list[np.ndarray] = self._load()
        self._profile = self._mean()

    # -- profile storage -------------------------------------------------

    def _load(self) -> list[np.ndarray]:
        try:
            data = json.loads(self._path.read_text())
        except FileNotFoundError:
            return []
        except (OSError, ValueError) as err:
            _LOGGER.warning("ignoring unreadable voice profile %s: %s", self._path, err)
            return []
        if data.get("model") != SPEAKER_FILE:
            _LOGGER.warning("voice profile was made with another model; re-enrolling")
            return []
        return [np.asarray(e, dtype=np.float32) for e in data.get("embeddings", [])]

    def _save(self) -> None:
        payload = {
            "model": SPEAKER_FILE,
            "embeddings": [e.round(6).tolist() for e in self._enrolment],
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, self._path)

    def _mean(self) -> np.ndarray | None:
        if not self._enrolment:
            return None
        return _unit(np.mean(self._enrolment, axis=0))

    def reset(self) -> None:
        self._enrolment = []
        self._profile = None
        self._path.unlink(missing_ok=True)
        _LOGGER.info("voice lock: profile deleted; the next commands re-enrol")

    # -- per utterance ---------------------------------------------------

    @property
    def enrolled(self) -> bool:
        return len(self._enrolment) >= self.samples

    @property
    def enrolled_count(self) -> int:
        return min(len(self._enrolment), self.samples)

    def embed(self, samples: np.ndarray, rate: int) -> np.ndarray | None:
        raw = self._embed(samples, rate)
        if raw is None:
            return None
        vector = np.asarray(raw, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.any(vector):
            # Too little audio (or a silent window) has no usable voiceprint.
            return None
        return _unit(vector)

    def score(self, embedding: np.ndarray) -> float:
        """Cosine similarity to the profile; only meaningful once enrolled."""
        assert self._profile is not None
        return float(embedding @ self._profile)

    def enrol(self, embedding: np.ndarray | None, seconds: float) -> bool:
        """Add one enrolment sample; returns whether it was used."""
        if embedding is None or self.enrolled:
            return False
        if seconds < MIN_ENROL_SECONDS:
            _LOGGER.info(
                "voice lock: %.1fs command too short to enrol (needs %.1fs)",
                seconds,
                MIN_ENROL_SECONDS,
            )
            return False
        self._enrolment.append(embedding)
        self._profile = self._mean()
        try:
            self._save()
        except OSError as err:
            # Keep the in-memory sample: the command still transcribes and the
            # profile is retried on the next enrolment.
            _LOGGER.error("could not save voice profile %s: %s", self._path, err)
        if self.enrolled:
            _LOGGER.info(
                "voice lock: enrolment complete (%d samples); only this voice is "
                "transcribed from now on",
                self.samples,
            )
        else:
            _LOGGER.info(
                "voice lock: enrolment sample %d/%d recorded",
                len(self._enrolment),
                self.samples,
            )
        return True


def _sherpa_embedder(model: Path, num_threads: int):
    import sherpa_onnx

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model), num_threads=num_threads
        )
    )

    def embed(samples: np.ndarray, rate: int) -> list[float]:
        stream = extractor.create_stream()
        stream.accept_waveform(rate, samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            return []
        return extractor.compute(stream)

    return embed
