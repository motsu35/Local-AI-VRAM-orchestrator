"""Where each tensor is, from the memory map of the process that loaded the model: unmapped bytes
went to the GPU, mapped and resident ones are in RAM, mapped but never read ones are only on disk.
This test is that process: it maps parts of a file of its own, reads some of them, and asks."""

import mmap
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from vram_orchestrator import weight_placement as W

P = mmap.PAGESIZE


@pytest.fixture
def model_file():
    # On a real disk: in /tmp (tmpfs, memory) every page is always resident.
    folder = Path(tempfile.mkdtemp(prefix=".placement-", dir=Path(__file__).resolve().parent))
    path = folder / "m.gguf"
    path.write_bytes(os.urandom(8 * P))
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # nothing of it in memory to begin with
    yield path, fd
    os.close(fd)
    shutil.rmtree(folder, ignore_errors=True)


def test_mapped_resident_and_unmapped_bytes(model_file):
    path, fd = model_file
    # Pages 0-1: mapped and read (RAM). 2-3: not mapped (the GPU's). 4-5: mapped, never read (disk).
    ram_map = mmap.mmap(fd, 2 * P, prot=mmap.PROT_READ, offset=0)
    disk_map = mmap.mmap(fd, 2 * P, prot=mmap.PROT_READ, offset=4 * P)
    try:
        _ = bytes(ram_map[:])  # read: its pages come into memory
        os.posix_fadvise(fd, 2 * P, 6 * P, os.POSIX_FADV_DONTNEED)  # what the kernel read ahead goes again
        assert W.mapped_ranges(os.getpid(), str(path)) == [(0, 2 * P), (4 * P, 6 * P)]
        tensor = lambda name, start, size: SimpleNamespace(name=name, file=str(path), offset=start, nbytes=size)
        where = W.placement([999_999_999, os.getpid()], [
            tensor("in_ram", 0, 2 * P), tensor("on_gpu", 2 * P, 2 * P), tensor("on_disk", 4 * P, 2 * P),
            tensor("half", P, 2 * P),  # straddles RAM and the GPU's part
        ])
        res = W.Residency(str(path))
        if res.resident(4 * P, 6 * P):
            pytest.skip("the system read ahead into the mapped pages; residency cannot be tested here")
        assert where[(str(path), "in_ram")] == (0, 2 * P, 0)
        assert where[(str(path), "on_gpu")] == (2 * P, 0, 0)
        assert where[(str(path), "on_disk")] == (0, 0, 2 * P)
        assert where[(str(path), "half")] == (P, P, 0)
    finally:
        ram_map.close()
        disk_map.close()


def test_no_process_mapping_the_file_gives_no_answer(model_file):
    path, _fd = model_file
    t = SimpleNamespace(name="x", file=str(path), offset=0, nbytes=P)
    assert W.placement([os.getpid()], [t]) is None


def test_residency_counts_part_pages(model_file):
    path, fd = model_file
    m = mmap.mmap(fd, P, prot=mmap.PROT_READ, offset=0)
    try:
        _ = m[0]
        res = W.Residency(str(path))
        assert res.resident(0, P) == P and res.resident(100, 200) == 100
    finally:
        m.close()
