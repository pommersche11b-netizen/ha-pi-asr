"""Read dropped parts of a memory-mapped model file back while the user speaks.

GGUF weights are memory-mapped: Linux drops their pages when it needs the
memory, and the next decode reads them from disk again, which takes seconds on
an SD card.  :class:`ReadBack` learns from each decode which pages the model
uses, and at the start of a command reads the ones that are gone in a
background thread.  Nothing is pinned.
"""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from mmap import PAGESIZE

import numpy as np

_LOGGER = logging.getLogger(__name__)

#: Missing pages are read in blocks of this size, into one reused buffer.
BLOCK_SIZE = 1 << 20
#: A smaller read-back is not worth a log line.
LOG_BYTES = 8 << 20
#: ``/proc/self/pagemap``: one 64-bit entry per page; the top bit says that this
#: process has the page mapped, so it has used it (or a close neighbour).
_ENTRY = 8
_PRESENT = np.uint64(1 << 63)


def _areas(path: str) -> list[tuple[int, int, int]]:
    """(address, pages, first file page) of each mapping of ``path``."""
    areas = []
    with open("/proc/self/maps", encoding="utf-8", errors="surrogateescape") as maps:
        for line in maps:
            fields = line.rstrip("\n").split(maxsplit=5)
            if len(fields) == 6 and fields[5] == path:
                start, end = (int(part, 16) for part in fields[0].split("-"))
                offset = int(fields[2], 16)
                areas.append((start, (end - start) // PAGESIZE, offset // PAGESIZE))
    if not areas:
        raise OSError(f"{path} is not memory-mapped")
    return areas


def _collect(path: str, read_area) -> np.ndarray:
    """One flag per page of ``path``, from ``read_area(address, pages)``."""
    flags = np.zeros((os.path.getsize(path) + PAGESIZE - 1) // PAGESIZE, dtype=bool)
    for address, pages, first in _areas(path):
        here = read_area(address, pages)[: max(flags.size - first, 0)]
        flags[first : first + here.size] |= here
    return flags


def _used_pages(path: str) -> np.ndarray:
    """Pages of the mapped file that this process has touched."""
    fd = os.open("/proc/self/pagemap", os.O_RDONLY)

    def read_area(address: int, pages: int) -> np.ndarray:
        raw = os.pread(fd, pages * _ENTRY, address // PAGESIZE * _ENTRY)
        if len(raw) != pages * _ENTRY:
            raise OSError("short read from /proc/self/pagemap")
        return (np.frombuffer(raw, dtype=np.uint64) & _PRESENT) != 0

    try:
        return _collect(path, read_area)
    finally:
        os.close(fd)


def _cached_pages(path: str) -> np.ndarray:
    """Pages of the mapped file that are in memory, whoever read them."""
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]

    def read_area(address: int, pages: int) -> np.ndarray:
        flags = np.zeros(pages, dtype=np.uint8)
        if mincore(address, pages * PAGESIZE, flags.ctypes.data) != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        return (flags & 1) != 0

    return _collect(path, read_area)


def _available_bytes() -> int:
    """Memory Linux can hand out without swapping."""
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("no MemAvailable in /proc/meminfo")


def _blocks(pages: np.ndarray) -> list[int]:
    """Offsets of the blocks that hold at least one marked page."""
    return np.unique(
        np.flatnonzero(pages) * PAGESIZE // BLOCK_SIZE * BLOCK_SIZE
    ).tolist()


class ReadBack:
    """Keeps track of one mapped model file; every method is safe to call."""

    def __init__(self, path: os.PathLike[str] | str) -> None:
        self._path = os.path.realpath(path)
        self._used: np.ndarray | None = None
        self._disabled = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def learn(self) -> None:
        """Remember which pages the model uses; call right after a decode.

        Repeated, because other words or languages can use further pages.
        """
        if self._disabled:
            return
        try:
            used = _used_pages(self._path)
            if self._used is not None:
                used |= self._used
            self._used = used
        except Exception as err:  # noqa: BLE001 - an optimisation only
            self._disable(err)

    def start(self) -> None:
        """Read dropped pages in the background; returns at once."""
        try:
            with self._lock:
                if self._used is None or self._disabled:
                    return
                if self._thread is not None and self._thread.is_alive():
                    return
                self._thread = threading.Thread(
                    target=self._run, name="readback", daemon=True
                )
                self._thread.start()
        except Exception as err:  # noqa: BLE001 - must never affect a command
            self._disable(err)

    def _disable(self, reason: object) -> None:
        self._disabled = True
        _LOGGER.debug("model read-back is off: %s", reason)

    def _run(self) -> None:
        try:
            used = self._used
            assert used is not None
            missing = used & ~_cached_pages(self._path)
            size = int(missing.sum()) * PAGESIZE
            if not size:
                return
            if size > _available_bytes():
                # The start would be dropped again before the decode gets there,
                # and the disk would have to deliver everything twice.
                _LOGGER.debug("too little free memory to read the model back")
                return
            started = time.monotonic()
            buffer = bytearray(BLOCK_SIZE)
            with open(self._path, "rb") as file:
                for offset in _blocks(missing):
                    file.seek(offset)
                    file.readinto(buffer)
            if size >= LOG_BYTES:
                _LOGGER.info(
                    "the system had dropped the model from memory: read %d of %d MB "
                    "back from disk in %.1f s",
                    size >> 20,
                    int(used.sum()) * PAGESIZE >> 20,
                    time.monotonic() - started,
                )
        except Exception as err:  # noqa: BLE001 - an optimisation only
            self._disable(err)
