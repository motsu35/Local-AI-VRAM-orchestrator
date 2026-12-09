"""Where each of a model's tensors is: in VRAM, in RAM, or still on disk, read from the memory map
of the process that loaded it.

llama.cpp memory-maps the model file, copies the tensors it puts on a GPU there, and then unmaps
those parts of the file: what stays mapped is what the CPU computes with. So for each tensor:
- bytes no longer mapped in the process were copied to the GPU (VRAM);
- mapped bytes whose pages are in memory are in RAM (mincore: the page cache);
- mapped bytes not read yet are still only on disk (read when first used).

A process that does not map the file at all (llama.cpp with --no-mmap, or a tool that reads the
file its own way) gives no answer: placement() returns None.

Read-only: the file is mapped here only to ask the kernel which of its pages are in memory.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import mmap
import os
from collections.abc import Iterable

log = logging.getLogger(__name__)

PAGE = mmap.PAGESIZE
_libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_MAP_FAILED = ctypes.c_void_p(-1).value


def mapped_ranges(pid: int, path: str) -> list[tuple[int, int]]:
    """The byte ranges of `path` (start, end) that process `pid` has mapped, merged."""
    try:
        real, inode = os.path.realpath(path), os.stat(path).st_ino
        with open(f"/proc/{pid}/maps") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    ranges = []
    for line in lines:
        parts = line.split(maxsplit=5)  # address perms offset dev inode path
        # By inode and path, not device: on btrfs the device in maps is not the one stat() says.
        if len(parts) < 6 or int(parts[4]) != inode or parts[5] != real:
            continue
        start, end = (int(x, 16) for x in parts[0].split("-"))
        offset = int(parts[2], 16)
        ranges.append((offset, offset + end - start))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class Residency:
    """Which pages of a file are in memory (one mincore call on a read-only mapping)."""

    def __init__(self, path: str):
        self.size = os.path.getsize(path)
        self.pages = b""
        if not self.size:
            return
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = _libc.mmap(None, self.size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        finally:
            os.close(fd)
        if addr in (None, _MAP_FAILED):
            raise OSError(ctypes.get_errno(), f"cannot map {path}")
        try:
            vec = ctypes.create_string_buffer((self.size + PAGE - 1) // PAGE)
            if _libc.mincore(addr, self.size, vec) != 0:
                raise OSError(ctypes.get_errno(), f"mincore on {path} failed")
            self.pages = vec.raw
        finally:
            _libc.munmap(addr, self.size)

    def resident(self, start: int, end: int) -> int:
        """Bytes of [start, end) whose pages are in memory."""
        if end <= start or not self.pages:
            return 0
        first, last = start // PAGE, (end - 1) // PAGE
        pages = self.pages[first : last + 1]
        n = len(pages) - pages.count(0)
        if not n:
            return 0
        # The first and last page may be partly outside the range.
        total = n * PAGE
        if self.pages[first]:
            total -= start - first * PAGE
        if self.pages[last]:
            total -= (last + 1) * PAGE - end
        return max(0, total)


def _overlaps(start: int, end: int, ranges: list[tuple[int, int]]) -> Iterable[tuple[int, int]]:
    for a, b in ranges:
        lo, hi = max(start, a), min(end, b)
        if lo < hi:
            yield lo, hi


def placement(pids: Iterable[int], tensors: list) -> dict[tuple[str, str], tuple[int, int, int]] | None:
    """(file, tensor name) -> (bytes in VRAM, in RAM, on disk only), for gguf.TensorInfo `tensors`
    (with their file and offset), from the first of `pids` that maps their files. None: none maps
    them."""
    files = sorted({t.file for t in tensors if t.file})
    pid_maps: dict[str, list[tuple[int, int]]] = {}
    for pid in pids:
        found = {f: mapped_ranges(pid, f) for f in files}
        if any(found.values()):
            pid_maps = found
            break
    if not pid_maps:
        return None
    residency: dict[str, Residency | None] = {}
    out: dict[tuple[str, str], tuple[int, int, int]] = {}
    for t in tensors:
        ranges = pid_maps.get(t.file) or []
        if t.file not in residency:
            try:
                residency[t.file] = Residency(t.file) if ranges else None
            except OSError as e:
                log.warning("Weight placement: %s", e)
                residency[t.file] = None
        res = residency[t.file]
        mapped = ram = 0
        for lo, hi in _overlaps(t.offset, t.offset + t.nbytes, ranges):
            mapped += hi - lo
            ram += res.resident(lo, hi) if res is not None else 0
        out[(t.file, t.name)] = (t.nbytes - mapped, ram, mapped - ram)
    return out
