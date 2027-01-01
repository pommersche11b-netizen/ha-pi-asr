"""Fetch, verify and extract a pinned model archive or file set.

The release tag on GitHub is mutable; the SHA-256 in :mod:`models` is not, so
every download is hashed before it is extracted.  Extraction is confined to the
model directory and uses ``tarfile``'s ``data`` filter, which strips absolute
paths, ``..`` components, links and device nodes.

Models published as plain files (the Cohere variants) are fetched one file at a
time from a URL pinned to a commit, each hashed as it arrives, into a staging
directory that only becomes the model directory once every file has verified.
Gzip file sets (TinyASR) are hashed compressed, unpacked bounded to the
declared size, and kept only as the unpacked files.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import logging
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from .models import ModelFile, Variant, get_variant, model_path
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


def _is_ready(target: Path, spec: Variant | None = None) -> bool:
    """Ready: every declared file at its size, or for archives tokens plus weights.

    File-set variants (Cohere int8 and the GGUF models) are checked file by
    file, so a GGUF install needs no ``tokens.txt``.  Archive variants keep the
    original rule: ``tokens.txt`` and a non-empty ``.onnx`` file.
    """
    if spec is not None and spec.files:
        for item in spec.files:
            path = target / item.name
            if not path.is_file() or path.stat().st_size != item.size_bytes:
                return False
        return True
    if not (target / "tokens.txt").is_file():
        return False
    for weight in target.glob("*.onnx"):
        try:
            if weight.stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


def _fetch(
    url: str, destination: Path, expected: str, label: str, progress: Progress
) -> None:
    """Stream ``url`` to ``destination`` and require its SHA-256 to be ``expected``."""
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            with open(destination, "wb") as handle:
                while True:
                    block = response.read(_CHUNK)
                    if not block:
                        break
                    digest.update(block)
                    handle.write(block)
                    progress.update(len(block))
    except (OSError, http.client.HTTPException) as err:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(f"download failed for {url}: {err}") from err

    actual = digest.hexdigest()
    if actual != expected:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"SHA-256 mismatch for {label}: expected {expected}, got {actual}"
        )


def _download(variant: Variant, destination: Path) -> None:
    """Stream the archive to ``destination``, verifying the digest as it goes."""
    progress = Progress(_LOGGER, f"download {variant.key}", variant.size_bytes)
    _fetch(variant.url, destination, variant.sha256, variant.archive, progress)
    progress.finish("complete")
    _LOGGER.info("download %s: SHA-256 verified", variant.key)


def _prune_stale(root: Path) -> None:
    """Remove leftovers of downloads that were killed mid-way."""
    for pattern in (
        ".files-*",
        ".extract-*",
        ".download-*",
        ".vad-*",
        ".speaker-*",
    ):
        for stale in root.glob(pattern):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
            else:
                stale.unlink(missing_ok=True)


def _file_url(variant: Variant, item: ModelFile) -> str:
    return f"{variant.files_url}/{item.download_name}"


def _unpack_gz(source: Path, destination: Path, expected: int, label: str) -> None:
    """Decompress ``source`` to ``destination``, bounded to ``expected`` bytes."""
    total = 0
    try:
        with gzip.open(source, "rb") as packed, open(destination, "wb") as out:
            while True:
                block = packed.read(_CHUNK)
                if not block:
                    break
                total += len(block)
                if total > expected:
                    raise ModelDownloadError(
                        f"{label}: unpacked data exceeds the expected {expected} bytes"
                    )
                out.write(block)
    except ModelDownloadError:
        destination.unlink(missing_ok=True)
        raise
    except (OSError, EOFError) as err:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(f"{label}: cannot unpack: {err}") from err
    if total != expected:
        destination.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"{label}: unpacked size {total} bytes, expected {expected}"
        )


def _install_files(variant: Variant, destination: Path) -> None:
    """Fetch every file of ``variant`` into a staging directory, then move it in."""
    staging = Path(tempfile.mkdtemp(prefix=".files-", dir=destination.parent))
    try:
        total = sum(item.download_size_bytes for item in variant.files)
        progress = Progress(_LOGGER, f"download {variant.key}", total)
        for item in variant.files:
            if (
                not item.name
                or item.name in {".", ".."}
                or Path(item.name).name != item.name
            ):
                raise ModelDownloadError(f"unsafe file name: {item.name!r}")
            fetched = staging / item.download_name
            _fetch(
                _file_url(variant, item),
                fetched,
                item.sha256,
                item.download_name,
                progress,
            )
            if item.gz_size_bytes:
                _unpack_gz(fetched, staging / item.name, item.size_bytes, item.name)
                fetched.unlink(missing_ok=True)
        progress.finish("complete")
        _LOGGER.info(
            "download %s: %d files, SHA-256 verified", variant.key, len(variant.files)
        )
        if not _is_ready(staging, variant):
            raise ModelDownloadError(f"incomplete file set for {variant.key}")
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(staging, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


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

    # Stale staging files are debris from a killed download; clean them on
    # every start, not only when another download is about to start.
    if root.is_dir():
        _prune_stale(root)

    if _is_ready(target, spec):
        _LOGGER.debug("model %s already present at %s", variant, target)
        return target

    if not allow_download:
        raise ModelDownloadError(
            f"model {variant} not found at {target} and downloads are disabled"
        )

    root.mkdir(parents=True, exist_ok=True)
    _LOGGER.info("model licence: %s (%s)", spec.license, spec.license_url)
    if spec.notice_url:
        _LOGGER.info("model notice: %s", spec.notice_url)
    if spec.files:
        _LOGGER.info(
            "downloading %s (%d bytes) from %s",
            spec.key,
            spec.size_bytes,
            spec.files_url,
        )
        try:
            _install_files(spec, target)
        except ModelDownloadError:
            raise
        except Exception as err:  # noqa: BLE001 - surface as one typed failure
            raise ModelDownloadError(f"failed to install {spec.key}: {err}") from err
        _LOGGER.info("model %s ready at %s", variant, target)
        return target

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

    if not _is_ready(target, spec):
        raise ModelDownloadError(f"extraction produced no model files in {target}")

    _LOGGER.info("model %s ready at %s", variant, target)
    return target
