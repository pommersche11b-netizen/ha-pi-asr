"""Fetch, verify and extract a pinned model archive.

The release tag on GitHub is mutable; the SHA-256 in :mod:`models` is not, so
every download is hashed before it is extracted.  Extraction is confined to the
model directory and uses ``tarfile``'s ``data`` filter, which strips absolute
paths, ``..`` components, links and device nodes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .models import Variant, get_variant, model_path
from .progress import CountingReader, Progress

_LOGGER = logging.getLogger(__name__)

_CHUNK = 1024 * 1024


class ModelDownloadError(RuntimeError):
    """Raised when a model cannot be fetched, verified or extracted."""


def sha256_of(path: Path) -> str:
    """Hex SHA-256 of a file, streamed so large archives stay off the heap."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_ready(target: Path) -> bool:
    return (target / "tokens.txt").is_file()


def _download(variant: Variant, destination: Path) -> None:
    """Stream the archive to ``destination``, verifying the digest as it goes."""
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(variant.url, timeout=60) as response:
            length = response.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else variant.size_bytes
            progress = Progress(_LOGGER, f"download {variant.key}", total)
            with open(destination, "wb") as handle:
                while True:
                    block = response.read(_CHUNK)
                    if not block:
                        break
                    digest.update(block)
                    handle.write(block)
                    progress.update(len(block))
            progress.finish("complete")
    except OSError as err:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(f"download failed for {variant.url}: {err}") from err

    actual = digest.hexdigest()
    if actual != variant.sha256:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"SHA-256 mismatch for {variant.archive}: "
            f"expected {variant.sha256}, got {actual}"
        )
    _LOGGER.info("download %s: SHA-256 verified", variant.key)


def _check_member(member: tarfile.TarInfo, root: Path) -> None:
    """Refuse a member that would land outside ``root``."""
    resolved = (root / member.name).resolve()
    if resolved != root and root not in resolved.parents:
        raise ModelDownloadError(f"unsafe path in archive: {member.name!r}")


def _extract(archive_path: Path, destination: Path, variant: Variant) -> None:
    """Extract ``archive_path`` into ``destination`` and move the payload into place.

    One streaming pass: listing members first would decompress the bz2 twice,
    which on a Pi costs minutes for the larger models.
    """
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=destination.parent))
    root = staging.resolve()
    progress = Progress(_LOGGER, f"unpack {variant.key}", archive_path.stat().st_size)
    files = 0
    unpacked = 0
    try:
        with open(archive_path, "rb") as raw:
            reader = CountingReader(raw, progress)
            with tarfile.open(fileobj=reader, mode="r|bz2") as archive:
                for member in archive:
                    _check_member(member, root)
                    try:
                        archive.extract(member, path=staging, filter="data")
                    except TypeError:  # pragma: no cover - Python < 3.11.4
                        archive.extract(member, path=staging)
                    if member.isfile():
                        files += 1
                        unpacked += member.size
        progress.finish("complete")
        _LOGGER.info(
            "unpack %s: %d files, %.1f MB on disk",
            variant.key,
            files,
            unpacked / (1024 * 1024),
        )

        payload = staging / variant.stem
        if not payload.is_dir():
            # The archive usually contains exactly one top-level directory;
            # tolerate a differently named one rather than trusting the stem.
            entries = list(staging.iterdir())
            payload = (
                entries[0] if len(entries) == 1 and entries[0].is_dir() else staging
            )

        if destination.exists():
            shutil.rmtree(destination)
        os.replace(payload, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def ensure_model(model_dir: Path, variant: str, allow_download: bool = True) -> Path:
    """Return the extracted model directory, downloading it if needed.

    Args:
        model_dir: Directory that holds extracted models and the download cache.
        variant: One of :data:`models.VARIANTS`.
        allow_download: When false, a missing model raises instead of downloading.

    Raises:
        ModelDownloadError: If the model is absent and cannot be downloaded or verified.
        ValueError: If ``variant`` is unknown.
    """
    spec = get_variant(variant)
    root = Path(model_dir)
    target = model_path(root, variant)

    if _is_ready(target):
        _LOGGER.debug("model %s already present at %s", variant, target)
        return target

    if not allow_download:
        raise ModelDownloadError(
            f"model {variant} not found at {target} and downloads are disabled"
        )

    root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".download-", suffix=".tar.bz2", dir=root)
    os.close(fd)
    archive_path = Path(tmp_name)
    try:
        _LOGGER.info(
            "downloading %s (%d bytes) from %s", spec.archive, spec.size_bytes, spec.url
        )
        _download(spec, archive_path)
        _extract(archive_path, target, spec)
    except ModelDownloadError:
        archive_path.unlink(missing_ok=True)
        raise
    except Exception as err:  # noqa: BLE001 - surface as one typed failure
        archive_path.unlink(missing_ok=True)
        raise ModelDownloadError(f"failed to install {spec.archive}: {err}") from err
    finally:
        archive_path.unlink(missing_ok=True)

    if not _is_ready(target):
        raise ModelDownloadError(f"extraction produced no tokens.txt in {target}")

    _LOGGER.info("model %s ready at %s", variant, target)
    return target
