"""The GPU, through NVML: the only module that talks to it. Memory snapshots for the scheduler;
limits, readings and per-process use for the timeline. Without NVML every call answers "nothing"
(an empty snapshot or dict), so callers need not check."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


@dataclass
class GpuLimits:
    """What the card can do at most (0: not known)."""

    vram: float = 0.0  # bytes
    power: float = 0.0  # W, the enforced power limit
    pcie_gen: int = 0  # the link's top generation and width
    pcie_width: int = 0
    clock: float = 0.0  # MHz, the highest graphics clock


@dataclass
class GpuSnapshot:
    total: int
    free: int
    # Bytes of VRAM held by each process, keyed by host PID.
    per_pid: dict[int, int] = field(default_factory=dict)
    available: bool = True
    # Every PID with a GPU context: "compute", "graphics" or "compute+graphics".
    kinds: dict[int, str] = field(default_factory=dict)

    @property
    def used(self) -> int:
        return self.total - self.free


class Gpu:
    def __init__(self, index: int = 0):
        self.index = index
        self.name = "unknown GPU"
        self._handle = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.name = pynvml.nvmlDeviceGetName(self._handle)
        except Exception as e:  # noqa: BLE001 - NVML raises its own error hierarchy
            log.error("NVML unavailable, VRAM-aware scheduling disabled: %s", e)

    def snapshot(self) -> GpuSnapshot:
        if self._handle is None:
            return GpuSnapshot(total=0, free=0, available=False)
        nv = self._nvml
        mem = nv.nvmlDeviceGetMemoryInfo(self._handle)
        per_pid: dict[int, int] = {}
        kinds: dict[int, str] = {}
        for kind, getter in (
            ("compute", nv.nvmlDeviceGetComputeRunningProcesses),
            ("graphics", nv.nvmlDeviceGetGraphicsRunningProcesses),
        ):
            try:
                for proc in getter(self._handle):
                    kinds[proc.pid] = f"{kinds[proc.pid]}+{kind}" if proc.pid in kinds else kind
                    if proc.usedGpuMemory:
                        per_pid[proc.pid] = max(per_pid.get(proc.pid, 0), proc.usedGpuMemory)
            except nv.NVMLError:
                pass
        return GpuSnapshot(total=mem.total, free=mem.free, per_pid=per_pid, kinds=kinds)

    def limits(self) -> GpuLimits:
        out = GpuLimits()
        if self._handle is None:
            return out
        nv, h = self._nvml, self._handle
        for field_name, read in (
            ("vram", lambda: float(nv.nvmlDeviceGetMemoryInfo(h).total)),
            ("power", lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
            ("pcie_gen", lambda: nv.nvmlDeviceGetMaxPcieLinkGeneration(h)),
            ("pcie_width", lambda: nv.nvmlDeviceGetMaxPcieLinkWidth(h)),
            ("clock", lambda: float(nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_GRAPHICS))),
        ):
            try:
                setattr(out, field_name, read())
            except nv.NVMLError:
                pass  # this card or driver does not say
        return out

    def readings(self) -> dict[str, float]:
        """The whole card now: compute and memory-bandwidth utilization (%), VRAM in use (bytes),
        power (W), PCIe throughput each way (bytes/s, averaged over the last 20 ms)."""
        if self._handle is None:
            return {}
        nv, h = self._nvml, self._handle
        out: dict[str, float] = {}
        try:
            util = nv.nvmlDeviceGetUtilizationRates(h)
            out["gpu"], out["gpu_bw"] = float(util.gpu), float(util.memory)
            mem = nv.nvmlDeviceGetMemoryInfo(h)
            out["vram"] = float(mem.total - mem.free)
            out["power"] = nv.nvmlDeviceGetPowerUsage(h) / 1000
            out["pcie_rx"] = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_RX_BYTES) * 1024.0  # KB/s
            out["pcie_tx"] = nv.nvmlDeviceGetPcieThroughput(h, nv.NVML_PCIE_UTIL_TX_BYTES) * 1024.0
        except nv.NVMLError as e:
            log.debug("NVML: %s", e)
        return out

    def process_utilization(self, since: int) -> list[tuple[int, int, int, int]]:
        """(pid, timestamp in µs, SM %, memory bandwidth %) of each per-process sample NVML took
        after `since`; none when there were none (idle) or the card does not keep them."""
        if self._handle is None:
            return []
        nv = self._nvml
        try:
            rows = nv.nvmlDeviceGetProcessUtilization(self._handle, since)
        except nv.NVMLError:
            return []
        return [(r.pid, r.timeStamp, r.smUtil, r.memUtil) for r in rows]
