"""Performance timeline: what each service is doing, sampled ten times a second.

A background thread records whole-system readings (GPU compute and memory bandwidth, PCIe
traffic, GPU power, CPU, RAM, disk reads) and the same readings per service (summed over
its process tree, where the source can tell processes apart), together with the service's
phase: waiting for VRAM, loading a model from disk, moving weights into VRAM, reading the
prompt, generating, and so on. The Performance tab's Timeline view draws the last five
minutes of it.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from .perf import format_live

log = logging.getLogger(__name__)

INTERVAL = 0.1  # seconds between samples
KEEP = 300.0  # seconds of history
MB = 1024**2

# Above these, a service counts as reading from disk / moving data onto the GPU.
DISK_ACTIVE = 32 * MB  # bytes/s read by the service's processes
VRAM_GROWING = 192 * MB  # bytes/s growth of the service's VRAM
PCIE_ACTIVE = 512 * MB  # bytes/s host -> GPU over PCIe (whole GPU)
# How long a per-process GPU reading stands until NVML reports a newer one.
GPU_HOLD = 1.0


# ----- what is drawn --------------------------------------------------------------------


@dataclass(frozen=True)
class Phase:
    key: str
    label: str
    color: str
    help: str


PHASES = (
    Phase(
        "waiting", "Waiting for VRAM", "#d9a33a",
        "The service asked the orchestrator for GPU memory to load a model and is queued until another "
        "service frees enough. Nothing runs for it in the meantime, so this is pure waiting.",
    ),
    Phase(
        "unloading", "Unloading", "#8c8c8c",
        "The orchestrator told the service to free its VRAM (its idle timeout ran out, another service "
        "needs the memory, or you unloaded it) and it has not finished yet.",
    ),
    Phase(
        "loading_disk", "Loading from disk", "#cf6f3c",
        "The service is busy or was granted memory for a load, and its processes read more than 32 MB/s "
        "from disk: model files coming off the drive. A file already in the OS file cache loads without "
        "disk reads, so a second load of the same model often skips this phase.",
    ),
    Phase(
        "loading_vram", "Weights → VRAM", "#9a6ad6",
        "The service's VRAM grows faster than 192 MB/s, or a load the orchestrator granted is copying more "
        "than 512 MB/s over PCIe: weights moving from system RAM onto the GPU.",
    ),
    Phase(
        "loading", "Loading model", "#bba5df",
        "The orchestrator granted memory for a load that has not shown up in VRAM yet, with no disk or "
        "PCIe traffic to explain the wait: often the tool preparing (reading metadata, building graphs, "
        "compiling kernels).",
    ),
    Phase(
        "prompt", "Reading prompt", "#2aa3a3",
        "An LLM is processing the prompt (prefill), as its console output reports. This runs many tokens "
        "at once, so it is much faster per token than generating.",
    ),
    Phase(
        "generating", "Generating", "#4caf50",
        "The tool reports a generation speed in its console output: tokens per second for LLMs, sampler "
        "steps per second for image tools. The speed is in the hover text.",
    ),
    Phase(
        "working", "Working", "#4a8ad6",
        "The tool says it is busy (its status endpoint or job queue) but prints no speed the orchestrator "
        "can read. Unlike Generating, there is no progress to measure: for example a ComfyUI node without a "
        "progress bar, VAE decoding, or an LLM request before its first timing line.",
    ),
)
PHASE = {p.key: p for p in PHASES}

# Extra activity while reading the prompt, generating or working, drawn as hatching over the region.
MODS = {
    "disk": "also reading from disk",
    "pcie": "also copying to the GPU over PCIe",
}
MOD_HELP = {
    "disk": "While reading the prompt, generating or working, the service's processes also read more than "
    "32 MB/s from disk: for example PolyStrata streaming experts from the SSD, or weights memory-mapped from "
    "a file that is not in the OS file cache. Disks are far slower than RAM, so this often explains slow "
    "generation.",
    "pcie": "While reading the prompt, generating or working, the GPU also receives more than 512 MB/s over "
    "PCIe: weights kept in system RAM streamed in for each step or prompt batch (ComfyUI's low-VRAM mode, "
    "llama.cpp with CPU layers on large prompt batches). PCIe is much slower than VRAM, so this often "
    "limits speed.",
}

# How each whole-system reading (the dashed line) is measured.
SYSTEM_HELP = {
    "gpu": "NVML utilization: the share of the last sample period (1/6 s to 1 s, depending on the GPU) in "
    "which at least one kernel ran on the GPU, from every process, the desktop included. 100% means the "
    "GPU was never idle, not that every core was busy.",
    "gpu_bw": "NVML memory utilization: the share of the last sample period in which VRAM was being read "
    "or written, by every process.",
    "vram": "NVML memory info: VRAM in use (total minus free), including the desktop, other programs and "
    "the driver's own reservations.",
    "pcie_rx": "NVML PCIe throughput, host → GPU: bytes per second over the last 20 ms at each sample, for "
    "the whole GPU, display traffic included.",
    "pcie_tx": "NVML PCIe throughput, GPU → host: bytes per second over the last 20 ms at each sample, for "
    "the whole GPU.",
    "cpu": "psutil: the share of all CPU cores busy since the last sample (100% = every core).",
    "ram": "psutil: total RAM minus available RAM, i.e. memory programs hold. The OS file cache is not "
    "counted.",
    "disk": "Bytes per second read from whole disks (from /proc/diskstats via psutil). Partitions and "
    "device-mapper volumes such as LUKS are left out, so a read is not counted twice.",
    "power": "NVML power draw of the whole graphics card, in watts. The axis goes up to its enforced power "
    "limit.",
}


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    unit: str  # "%", "bytes", "bytes/s" or "W"
    per_service: bool  # False: only a whole-GPU reading exists; it is shared among active services


METRICS = (
    Metric("gpu", "GPU compute", "%", True),
    Metric("gpu_bw", "GPU memory bandwidth", "%", True),
    Metric("vram", "VRAM (size)", "bytes", True),
    Metric("pcie_rx", "PCIe host → GPU (bandwidth)", "bytes/s", False),
    Metric("pcie_tx", "PCIe GPU → host (bandwidth)", "bytes/s", False),
    Metric("cpu", "CPU compute", "%", True),
    Metric("ram", "System RAM (size)", "bytes", True),
    Metric("disk", "Disk read (bandwidth)", "bytes/s", True),
    Metric("power", "GPU power", "W", False),
)
METRIC = {m.key: m for m in METRICS}


@dataclass
class ServiceSample:
    phase: str | None
    mods: tuple[str, ...]
    values: dict[str, float]
    # Extra lines for the hover text: "phase" (model, speed, what it waits for) and per measure
    # (e.g. "disk": the files being read).
    notes: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass
class Sample:
    t: float  # time.monotonic()
    system: dict[str, float]
    services: dict[str, ServiceSample]


@dataclass
class Limits:
    """What this machine can do at most, read from the hardware: the top of the vertical axis for
    each measure (0: not known), so that a graph at half height means half of what is possible."""

    vram: float = 0.0  # bytes: the card's memory
    ram: float = 0.0  # bytes: the PC's memory
    power: float = 0.0  # W: the card's enforced power limit
    pcie: float = 0.0  # bytes/s each way, at the link's top generation and width
    disk: float = 0.0  # bytes/s: the fastest disk's interface (NVMe's PCIe link, SATA's link speed)
    gpu_clock: float = 0.0  # MHz: the card's highest graphics clock
    cpu_full: float = 100.0  # system CPU % with every physical core busy (50 with 2-way SMT)
    # What each top is, in words, for the graph's key: measure key -> "PCIe 4.0 ×16"
    notes: dict = field(default_factory=dict)


# ----- bottlenecks ----------------------------------------------------------------------

# Phases in which a service is doing work that a resource can hold up.
WORKING = frozenset({"loading_disk", "loading_vram", "loading", "prompt", "generating", "working"})
# NVML readings at or above these mean the resource is saturated.
GPU_BUSY = 95.0  # % of the time a kernel ran
GPU_BW_BUSY = 75.0  # % of the time VRAM was read or written
GPU_IDLE_ENOUGH = 80.0  # below this the GPU is waiting on something else (CPU)
PCIE_BUSY = 0.6  # share of the link's peak: NVML's 20 ms readings rarely get far above it
POWER_BUSY = 0.97  # share of the enforced power limit
RAM_BUSY = 0.95  # share of the PC's RAM held by programs
CPU_BUSY = 0.85  # share of Limits.cpu_full
# GPU counters (when a recording covers the moment) decide compute vs memory instead of NVML.
COUNTER_BUSY = 70.0  # %
# Bytes/s per lane of each PCIe generation (after line coding).
PCIE_LANE = {1: 250e6, 2: 500e6, 3: 984.6e6, 4: 1969e6, 5: 3938e6, 6: 7563e6}

BOTTLENECK_HELP = (
    "What the work in progress is waiting on, from the readings: VRAM (size) while a service waits for "
    "memory; disk read while a model loads from disk or a service reads from disk as it works; GPU memory "
    f"bandwidth when VRAM is busy {GPU_BW_BUSY:.0f}% of the time or more; GPU compute when kernels run "
    f"{GPU_BUSY:.0f}% of the time or more without that; PCIe when traffic reaches {PCIE_BUSY:.0%} of the "
    f"link's peak; CPU when a service keeps {CPU_BUSY:.0%} of the physical cores busy while the GPU is under "
    f"{GPU_IDLE_ENOUGH:.0f}%; System RAM above {RAM_BUSY:.0%} full; GPU power at {POWER_BUSY:.0%} of its limit "
    "or more. Where a GPU counter recording covers the moment, its VRAM bandwidth, SM issue, tensor and PCIe "
    f"counters (at {COUNTER_BUSY:.0f}% or more) decide between compute, memory bandwidth and PCIe instead."
)


def sample_bottlenecks(
    s: Sample, limits: Limits, counters: dict[str, float] | None = None
) -> tuple[bool, set[str]]:
    """(any service working or waiting at this sample, the measures holding it up).

    Measure keys are those of the vertical axis: METRICS, and "gc:<counter>" for GPU counters
    (counters: counter key -> value at this moment, when a recording covers it)."""
    phases = [ss for ss in s.services.values() if ss.phase in WORKING or ss.phase == "waiting"]
    if not phases:
        return False, set()
    out: set[str] = set()
    if any(ss.phase == "waiting" for ss in phases):
        out.add("vram")
    working = [ss for ss in phases if ss.phase in WORKING]
    if not working:
        return True, out
    sysv = s.system
    gpu, gpu_bw = sysv.get("gpu", 0.0), sysv.get("gpu_bw", 0.0)
    if any(ss.phase == "loading_disk" or "disk" in ss.mods for ss in working):
        out.add("disk")
    counters = counters or {}
    dram = {k: counters[k] for k in ("dram_read", "dram_write") if k in counters}
    compute = {k: counters[k] for k in ("sm_issue", "tensor") if k in counters}
    if dram or compute:
        if sum(dram.values()) >= COUNTER_BUSY:
            out.add("gpu_bw")
            out |= {"gc:" + k for k, v in dram.items() if v >= COUNTER_BUSY / 2}
        busy_compute = {k for k, v in compute.items() if v >= COUNTER_BUSY}
        if busy_compute:
            out.add("gpu")
            out |= {"gc:" + k for k in busy_compute}
    elif gpu_bw >= GPU_BW_BUSY:
        out.add("gpu_bw")
    elif gpu >= GPU_BUSY:
        out.add("gpu")
    for key in ("pcie_rx", "pcie_tx"):
        if counters.get(key, 0.0) >= COUNTER_BUSY:
            out |= {key, "gc:" + key}
        elif limits.pcie and sysv.get(key, 0.0) >= PCIE_BUSY * limits.pcie:
            out.add(key)
    if gpu < GPU_IDLE_ENOUGH and any(ss.values.get("cpu", 0.0) >= CPU_BUSY * limits.cpu_full for ss in working):
        out.add("cpu")
    if limits.ram and sysv.get("ram", 0.0) >= RAM_BUSY * limits.ram:
        out.add("ram")
    if limits.power and sysv.get("power", 0.0) >= POWER_BUSY * limits.power:
        out.add("power")
    return True, out


def bottlenecks(samples: list[Sample], limits: Limits, counters_at=None, share: float = 0.5,
                least: int = 3) -> dict[str, float]:
    """Measure key -> the share of the active samples (a service working or waiting) in which it
    held the work up, for those at `share` or more; nothing with fewer than `least` active
    samples. counters_at(t): counter key -> value at time t, or None."""
    active = 0
    counts: dict[str, int] = {}
    for s in samples:
        busy_now, keys = sample_bottlenecks(s, limits, counters_at(s.t) if counters_at else None)
        if not busy_now:
            continue
        active += 1
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
    if active < least:
        return {}
    return {k: n / active for k, n in counts.items() if n / active >= share}


# ----- pure logic (tested) --------------------------------------------------------------


def classify(
    *,
    queued: bool,
    reserved: bool,
    unloading: bool,
    live: str | None,
    busy: bool,
    disk: float,
    vram_growth: float,
    pcie_rx: float,
) -> tuple[str | None, tuple[str, ...]]:
    """The phase of one service at one moment, and extra activity going on during it.

    live: "prompt" or "generating" while the tool reports a speed, else None.
    """
    if queued:
        return "waiting", ()
    if unloading:
        return "unloading", ()
    mods = tuple(m for m, on in (("disk", disk > DISK_ACTIVE), ("pcie", pcie_rx > PCIE_ACTIVE)) if on)
    if live in ("prompt", "generating"):
        return live, mods
    if disk > DISK_ACTIVE and (busy or reserved):
        return "loading_disk", ()
    if vram_growth > VRAM_GROWING or (reserved and pcie_rx > PCIE_ACTIVE):
        return "loading_vram", ()
    if reserved:
        return "loading", ()
    if busy:
        return "working", mods  # e.g. ComfyUI streaming offloaded weights during a job
    return None, ()


def share_system(sample_services: dict[str, ServiceSample], system: dict[str, float]) -> None:
    """Whole-GPU readings (PCIe, power) have no per-process split: give each active service an
    equal share, so stacked regions add up to the measured total."""
    active = [s for s in sample_services.values() if s.phase is not None]
    for m in METRICS:
        if m.per_service:
            continue
        value = system.get(m.key, 0.0)
        for s in sample_services.values():
            s.values[m.key] = value / len(active) if active and s.phase is not None else 0.0


def nice_ceiling(x: float) -> float:
    """Round an axis maximum up to 1, 2 or 5 times a power of ten."""
    if x <= 0:
        return 1.0
    exp = 10 ** int(f"{x:e}".split("e")[1])
    for step in (1, 2, 5, 10):
        if x <= step * exp:
            return step * exp
    return 10 * exp


def limit_of(key: str, limits: Limits) -> float:
    """The most this machine can do for a measure (0: not known)."""
    if key in ("gpu", "gpu_bw", "cpu"):
        return 100.0
    return {"vram": limits.vram, "ram": limits.ram, "power": limits.power, "pcie_rx": limits.pcie,
            "pcie_tx": limits.pcie, "disk": limits.disk}.get(key, 0.0)


def peak_of(metric: Metric, samples: list[Sample]) -> float:
    peak = 0.0
    for s in samples:
        stacked = sum(v.values.get(metric.key, 0.0) for v in s.services.values())
        peak = max(peak, stacked, s.system.get(metric.key, 0.0))
    return peak


def axis_max(metric: Metric, samples: list[Sample], limits: Limits) -> float:
    """Top of the vertical axis: the most this machine can do (so a line at half height is half of
    that), and only when that is not known, the highest reading shown. A reading above the limit
    (a power spike, a noisy sample) raises the top to it rather than being cut off."""
    peak = peak_of(metric, samples)
    if metric.unit == "%":
        return 100.0
    if limit := limit_of(metric.key, limits):
        return limit if peak <= limit else peak * 1.02
    floor = {"bytes/s": 64 * MB, "W": 100.0, "bytes": 1024 * MB}.get(metric.unit, 1.0)
    peak = max(peak, floor) * 1.1
    if metric.unit in ("bytes", "bytes/s"):  # round in MB or GB, so the labels come out even
        size = 1024**3 if peak >= 1024**3 else MB
        return nice_ceiling(peak / size) * size
    return nice_ceiling(peak)


def axis_note(metric: Metric, limits: Limits) -> str:
    """What the top of the axis is, in words."""
    if metric.unit == "%":
        return "100%"
    if limit := limit_of(metric.key, limits):
        what = limits.notes.get(metric.key, "")
        return format_value(metric, limit) + (f": {what}" if what else "")
    return "the highest reading shown (this machine's maximum could not be read)"


# Bytes/s per lane of each PCIe generation (after line coding), by its transfer rate in GT/s.
_PCIE_GTS = {2.5: 250e6, 5.0: 500e6, 8.0: 984.6e6, 16.0: 1969e6, 32.0: 3938e6, 64.0: 7563e6}
_PCIE_GEN = {2.5: "1.0", 5.0: "2.0", 8.0: "3.0", 16.0: "4.0", 32.0: "5.0", 64.0: "6.0"}


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def disk_interface(name: str, sys_block: Path = Path("/sys/block"),
                   ata_links: Path = Path("/sys/class/ata_link")) -> tuple[float, str]:
    """(bytes/s, description) of a disk's interface: an NVMe drive's PCIe link, a SATA drive's link
    speed; (0, "") when the system does not say (virtual disks, USB)."""
    device = sys_block / name / "device"
    if name.startswith("nvme"):
        pci = device / "device"  # the controller's PCI device
        for prefix in ("current", "max"):
            speed, width = _read(pci / f"{prefix}_link_speed"), _read(pci / f"{prefix}_link_width")
            try:
                gts, lanes = float(speed.split()[0]), int(width)
            except (ValueError, IndexError):
                continue
            if gts in _PCIE_GTS and lanes:
                return _PCIE_GTS[gts] * lanes, f"{name}, PCIe {_PCIE_GEN[gts]} ×{lanes}"
        return 0.0, ""
    try:
        parts = device.resolve().parts
    except OSError:
        return 0.0, ""
    port = next((p[3:] for p in parts if p.startswith("ata") and p[3:].isdigit()), None)
    if port is None:
        return 0.0, ""
    for link in (ata_links / f"link{port}", *sorted(ata_links.glob(f"link{port}.*"))):
        text = _read(link / "sata_spd")  # "6.0 Gbps"
        try:
            gbps = float(text.split()[0])
        except (ValueError, IndexError):
            continue
        return gbps * 1e9 * 0.8 / 8, f"{name}, SATA {text}"  # 8b/10b line coding
    return 0.0, ""


def disk_limit(disks: set[str]) -> tuple[float, str]:
    """The fastest disk's interface: a model is read from one disk at a time."""
    best = (0.0, "")
    for name in sorted(disks):
        found = disk_interface(name)
        if found[0] > best[0]:
            best = found
    return best


def format_value(metric: Metric, value: float | None) -> str:
    if value is None:
        return "—"
    if metric.unit == "%":
        return f"{value:.0f}%"
    if metric.unit == "W":
        return f"{value:.0f} W"
    if metric.unit == "MHz":
        return f"{value:.0f} MHz"
    suffix = "/s" if metric.unit == "bytes/s" else ""
    for unit, size in (("GB", 1024**3), ("MB", MB), ("KB", 1024)):
        if abs(value) >= size:
            return f"{value / size:.1f} {unit}{suffix}" if value < 100 * size else f"{value / size:.0f} {unit}{suffix}"
    return f"{value:.0f} B{suffix}"


# Phases that are not part of a request: an unload happens on its own (idle timeout, or to make
# room, in which case the requesting service is "waiting"). It can also stay pending for long.
NOT_A_REQUEST = frozenset({"unloading"})


def busy(sample: Sample, only: str | None = None) -> bool:
    """Any memory-managed service (or only the one named) working on a request at this sample."""
    services = sample.services.values() if only is None else [sample.services[only]] if only in sample.services else []
    return any(ss.phase and ss.phase not in NOT_A_REQUEST for ss in services)


def request_span(
    samples: list[Sample], now: float, settle: float = 0.5, only: str | None = None
) -> tuple[float, float | None] | None:
    """The latest request: from when services became busy to when they went idle.

    Idle stretches shorter than `settle` belong to the same request (between a prompt and
    its answer, between workflow nodes). Returns (start, end), with end None while the request
    is still running (busy now, or idle for less than `settle`), or None if nothing was busy.
    only: look at one service instead of all of them.
    """
    i = len(samples) - 1
    while i >= 0 and not busy(samples[i], only):
        i -= 1
    if i < 0:
        return None
    end = samples[i].t
    first = end
    for s in reversed(samples[:i]):
        if not busy(s, only):
            continue
        if first - s.t > settle:
            break
        first = s.t
    start = first - INTERVAL  # a sample covers the interval before it
    return start, (end if now - end >= settle else None)


# ----- sampling -------------------------------------------------------------------------


def physical_disks() -> set[str]:
    """Whole disks only: partitions, device-mapper (LUKS, LVM) and loop devices would count the
    same reads twice."""
    try:
        names = os.listdir("/sys/block")
    except OSError:
        return set()
    return {n for n in names if not n.startswith(("loop", "dm-", "zram", "md", "sr", "ram", "nbd"))}


class FileWatch:
    """Which large files a service's processes are reading, for the hover text.

    Open files come from /proc/<pid>/fd, with the read position from /proc/<pid>/fdinfo; a file
    whose position moved since the last look is being read now. Memory-mapped model files
    (llama.cpp, PolyStrata) have no position: they are listed from /proc/<pid>/maps.
    Looked at only while the service reads from disk, and at most twice a second.
    """

    MIN_SIZE = 64 * 1024**2
    EVERY = 0.5

    def __init__(self) -> None:
        self._pos: dict[tuple[int, str], tuple[float, int]] = {}  # (pid, path) -> (when, position)
        self._last: dict[frozenset, tuple[float, tuple[str, ...]]] = {}

    def reading(self, pids: set[int], now: float) -> tuple[str, ...]:
        key = frozenset(pids)
        cached = self._last.get(key)
        if cached and now - cached[0] < self.EVERY:
            return cached[1]
        active, mapped, idle = [], [], []
        seen: set[str] = set()
        for pid in pids:
            for path, pos, size in self._open(pid):
                seen.add(path)
                prev = self._pos.get((pid, path))
                self._pos[(pid, path)] = (now, pos)
                name = os.path.basename(path)
                done = f"{format_value(METRIC['ram'], pos)} of {format_value(METRIC['ram'], size)}"
                if prev and pos > prev[1] and now > prev[0]:
                    rate = format_value(METRIC["disk"], (pos - prev[1]) / (now - prev[0]))
                    active.append(f"reading {name} ({done}, {rate})")
                else:
                    idle.append(f"open: {name} ({done})")
            for path, size in self._mapped(pid):
                if path not in seen:
                    seen.add(path)
                    mapped.append(f"mapped: {os.path.basename(path)} ({format_value(METRIC['ram'], size)})")
        lines = tuple((active + mapped + idle)[:4]) or ("no large file open (reads may be memory-mapped pages)",)
        self._last = {key: (now, lines)}
        return lines

    def _open(self, pid: int):
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            return
        for fd in fds:
            try:
                path = os.readlink(f"/proc/{pid}/fd/{fd}")
                if not path.startswith("/") or path.startswith(("/dev/", "/proc/", "/sys/")):
                    continue
                st = os.stat(path)
                if st.st_size < self.MIN_SIZE or not os.path.isfile(path):
                    continue
                with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                    pos = int(f.readline().split()[1])  # "pos:\t<offset>"
            except (OSError, ValueError, IndexError):
                continue
            yield path, pos, st.st_size

    def _mapped(self, pid: int):
        paths: set[str] = set()
        try:
            with open(f"/proc/{pid}/maps") as f:
                for line in f:
                    parts = line.split(None, 5)
                    if len(parts) == 6 and parts[5].startswith("/") and not parts[5].startswith(("/dev/", "/usr/", "/lib")):
                        paths.add(parts[5].strip())
        except OSError:
            return
        for path in paths:
            try:
                size = os.stat(path).st_size
            except OSError:
                continue
            if size >= self.MIN_SIZE:
                yield path, size


@dataclass
class _Counters:
    """Cumulative counters of one process, for per-interval rates."""

    proc: psutil.Process
    cpu: float = 0.0
    read: int = 0
    seen: bool = False


@dataclass
class TimelineRecorder:
    """Owned by the Orchestrator; reads its state, NVML and psutil."""

    orch: object
    samples: deque = field(default_factory=lambda: deque(maxlen=int(KEEP / INTERVAL) + 50))
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # Set while the timeline is paused: once the history is full, recording stops (held)
        # instead of dropping the oldest samples, until it is cleared again.
        self.hold = False
        self.held = False
        self._thread: threading.Thread | None = None
        self._procs: dict[int, _Counters] = {}
        self._prev_vram: dict[str, deque] = {}
        self._files = FileWatch()
        self._disks = physical_disks()
        self._disk_read: int | None = None
        self._last_t: float | None = None
        self._ncpu = psutil.cpu_count() or 1
        self._nvml_seen = 0  # last timestamp (µs) of per-process GPU samples
        self._gpu_held: dict[int, tuple[float, int, int]] = {}  # pid -> (when, SM %, bandwidth %)
        self.limits.ram = float(psutil.virtual_memory().total)
        gpu = self.orch.gpu
        if gpu._handle is not None:
            nv = gpu._nvml
            try:
                self.limits.vram = float(nv.nvmlDeviceGetMemoryInfo(gpu._handle).total)
                self.limits.power = nv.nvmlDeviceGetEnforcedPowerLimit(gpu._handle) / 1000
            except nv.NVMLError:
                pass
            try:
                gen = nv.nvmlDeviceGetMaxPcieLinkGeneration(gpu._handle)
                width = nv.nvmlDeviceGetMaxPcieLinkWidth(gpu._handle)
                self.limits.pcie = PCIE_LANE.get(gen, 0.0) * width
                if self.limits.pcie:
                    note = f"the GPU's link, PCIe {gen}.0 ×{width}"
                    self.limits.notes.update(pcie_rx=note, pcie_tx=note)
            except nv.NVMLError:
                pass
            try:
                self.limits.gpu_clock = float(nv.nvmlDeviceGetMaxClockInfo(gpu._handle, nv.NVML_CLOCK_GRAPHICS))
            except nv.NVMLError:
                pass
            if self.limits.vram:
                self.limits.notes["vram"] = "the card's memory"
            if self.limits.power:
                self.limits.notes["power"] = "the card's power limit"
        self.limits.notes["ram"] = "this PC's memory"
        self.limits.disk, disk_note = disk_limit(self._disks)
        if self.limits.disk:
            self.limits.notes["disk"] = f"the fastest disk's interface ({disk_note})"
        physical = psutil.cpu_count(logical=False) or self._ncpu
        self.limits.cpu_full = 100.0 * min(1.0, physical / self._ncpu)
        psutil.cpu_percent(None)  # start the system CPU counter

    # ----- thread -----------------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="timeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                self.record(time.monotonic())
            except Exception:  # noqa: BLE001 - the recorder must survive anything
                log.exception("timeline sample failed")
            next_at += INTERVAL
            delay = next_at - time.monotonic()
            if delay < 0:  # fell behind (a slow NVML call): skip, do not burst
                next_at = time.monotonic()
                delay = 0
            self._stop.wait(delay)

    def window(self, start: float, end: float) -> list[Sample]:
        """Samples with start - INTERVAL <= t <= end (one before the window, so drawing starts at its edge)."""
        with self._lock:
            items = list(self.samples)
        times = [s.t for s in items]
        i = bisect_left(times, start - INTERVAL)
        return [s for s in items[i:] if s.t <= end]

    # ----- one sample -------------------------------------------------------------------

    def record(self, now: float) -> None:
        if self.hold and len(self.samples) == self.samples.maxlen:
            # The graph is paused on this history: keep it rather than push the oldest out.
            self.held = True
            return
        self.held = False
        dt = now - self._last_t if self._last_t is not None else None
        self._last_t = now
        system = self._system(dt)
        gpu_snap = self.orch.gpu.snapshot()
        per_pid_gpu = self._process_gpu(now)
        orch = self.orch
        with orch.lock:
            sched = orch.scheduler
            queued = {sid for sid, _ in sched.queue}
            queued_for = {r.service: (r.model, r.bytes) for r in sched.queue.values() if hasattr(r, "service")}
            reserved = {r.service for r in sched.reservations}
            reserved_for = {r.service: (r.model, r.bytes) for r in sched.reservations if hasattr(r, "bytes")}
            unloading = {sid: s.unload_reason or "" for sid, s in sched.services.items() if s.unload}
            busy = {sid: s.busy for sid, s in sched.services.items()}
        live = orch.perf.live(now)
        per_unit = bool(getattr(getattr(getattr(orch, "config", None), "general", None), "speed_as_seconds", False))
        services: dict[str, ServiceSample] = {}
        alive: set[int] = set()
        for svc in orch.service_configs():
            if not svc.manages_memory:
                continue
            st = orch.proc_status.get(svc.id)
            pids = set(st.pids) if st else set()
            alive |= pids
            if not pids and svc.id not in queued:
                continue
            values = self._process_values(pids, dt)
            values["vram"] = float(sum(gpu_snap.per_pid.get(p, 0) for p in pids))
            values["gpu"] = float(min(100, sum(per_pid_gpu.get(p, (0, 0))[0] for p in pids)))
            values["gpu_bw"] = float(min(100, sum(per_pid_gpu.get(p, (0, 0))[1] for p in pids)))
            growth = self._vram_growth(svc.id, now, int(values["vram"]))
            reading = live.get(svc.id)
            state = None
            if reading and reading.get("rate") is not None:
                state = "prompt" if reading.get("phase") == "prompt" else "generating"
            phase, mods = classify(
                queued=svc.id in queued,
                reserved=svc.id in reserved,
                unloading=svc.id in unloading,
                live=state,
                busy=busy.get(svc.id, False),
                disk=values.get("disk", 0.0),
                vram_growth=growth,
                pcie_rx=system.get("pcie_rx", 0.0),
            )
            notes: dict[str, tuple[str, ...]] = {}
            if phase == "waiting" and svc.id in queued_for:
                model, nbytes = queued_for[svc.id]
                notes["phase"] = (f"needs {format_value(METRIC['vram'], nbytes)} for {model or 'a model'}",)
            elif phase == "unloading" and unloading.get(svc.id):
                notes["phase"] = (unloading[svc.id],)
            elif phase in ("loading", "loading_vram", "loading_disk") and svc.id in reserved_for:
                model, nbytes = reserved_for[svc.id]
                notes["phase"] = (f"granted {format_value(METRIC['vram'], nbytes)} for {model or 'a model'}",)
            elif phase in ("prompt", "generating", "working") and reading:
                lines = []
                if reading.get("model"):
                    lines.append(f"model: {reading['model']}")
                if text := format_live(reading, per_unit):
                    lines.append(text)
                notes["phase"] = tuple(lines)
            if growth > VRAM_GROWING:
                notes["vram"] = (f"growing {format_value(METRIC['disk'], growth)}",)
            if values.get("disk", 0.0) > DISK_ACTIVE:
                notes["disk"] = self._files.reading(pids, now)
            services[svc.id] = ServiceSample(phase, mods, values, notes)
        share_system(services, system)
        for pid in list(self._procs):
            if pid not in alive:
                del self._procs[pid]
        with self._lock:
            self.samples.append(Sample(now, system, services))

    def _system(self, dt: float | None) -> dict[str, float]:
        out: dict[str, float] = {}
        gpu = self.orch.gpu
        if gpu._handle is not None:
            nv, h = gpu._nvml, gpu._handle
            try:
                util = nv.nvmlDeviceGetUtilizationRates(h)
                out["gpu"], out["gpu_bw"] = float(util.gpu), float(util.memory)
                mem = nv.nvmlDeviceGetMemoryInfo(h)
                out["vram"] = float(mem.total - mem.free)
                out["power"] = nv.nvmlDeviceGetPowerUsage(h) / 1000
                # KB/s, averaged over the last 20 ms
                out["pcie_rx"] = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES) * 1024.0
                out["pcie_tx"] = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES) * 1024.0
            except nv.NVMLError as e:
                log.debug("NVML: %s", e)
        out["cpu"] = psutil.cpu_percent(None)
        vm = psutil.virtual_memory()
        out["ram"] = float(vm.total - vm.available)
        try:
            disks = psutil.disk_io_counters(perdisk=True) or {}
            read = sum(c.read_bytes for name, c in disks.items() if name in self._disks)
        except (OSError, RuntimeError):
            read = None
        if read is not None and self._disk_read is not None and dt:
            out["disk"] = max(0.0, (read - self._disk_read) / dt)
        self._disk_read = read
        return out

    def _process_gpu(self, now: float) -> dict[int, tuple[int, int]]:
        """pid -> (SM %, memory bandwidth %). NVML adds a per-process sample only every few hundred
        ms, so the latest one is kept for up to GPU_HOLD seconds instead of reading as 0 between them."""
        gpu = self.orch.gpu
        if gpu._handle is None:
            return {}
        nv = gpu._nvml
        try:
            rows = nv.nvmlDeviceGetProcessUtilization(gpu._handle, self._nvml_seen)
        except nv.NVMLError:
            rows = []  # no samples since last time (idle), or not supported
        newest: dict[int, int] = {}
        for r in rows:
            if r.timeStamp >= newest.get(r.pid, -1):
                newest[r.pid] = r.timeStamp
                self._gpu_held[r.pid] = (now, r.smUtil, r.memUtil)
            self._nvml_seen = max(self._nvml_seen, r.timeStamp)
        for pid, (at, _, _) in list(self._gpu_held.items()):
            if now - at > GPU_HOLD:
                del self._gpu_held[pid]
        return {pid: (sm, bw) for pid, (_, sm, bw) in self._gpu_held.items()}

    def _process_values(self, pids: set[int], dt: float | None) -> dict[str, float]:
        cpu = rss = read = 0.0
        for pid in pids:
            c = self._procs.get(pid)
            try:
                if c is None:
                    c = self._procs[pid] = _Counters(psutil.Process(pid))
                with c.proc.oneshot():
                    times = c.proc.cpu_times()
                    total_cpu = times.user + times.system
                    rss += c.proc.memory_info().rss
                    try:
                        io_read = c.proc.io_counters().read_bytes
                    except (psutil.AccessDenied, AttributeError):
                        io_read = c.read
            except psutil.Error:
                self._procs.pop(pid, None)
                continue
            if c.seen and dt:
                cpu += max(0.0, total_cpu - c.cpu) / dt
                read += max(0, io_read - c.read) / dt
            c.cpu, c.read, c.seen = total_cpu, io_read, True
        return {"cpu": min(100.0, 100.0 * cpu / self._ncpu), "ram": float(rss), "disk": float(read)}

    def _vram_growth(self, sid: str, now: float, vram: int) -> float:
        """Bytes/s of VRAM growth over the last half second (one sample is too noisy)."""
        hist = self._prev_vram.setdefault(sid, deque())
        hist.append((now, vram))
        while len(hist) > 1 and now - hist[0][0] > 0.5:
            hist.popleft()
        t0, v0 = hist[0]
        return max(0.0, (vram - v0) / (now - t0)) if now > t0 else 0.0
