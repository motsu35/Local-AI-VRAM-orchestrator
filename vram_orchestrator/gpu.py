"""GPU memory snapshots via NVML."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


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
