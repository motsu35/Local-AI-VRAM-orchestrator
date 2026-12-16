"""What a model config will do on this machine, before it is loaded: the parts every tool's estimate
shares. estimate_strata.py and estimate_llama.py work out the figures and what to change.

These are estimates (from the model's header, the config and the hardware) and read as such; where a
tool's own log says what happened on its last load with the same settings, that is used and named.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .gguf import MiB
from .memory_report import DRAFT, EXPERTS, VISION, ModelFiles

GiB = 1024**3
SPARE = 1 * GiB  # unused VRAM worth mentioning


class Level(StrEnum):
    GOOD = "good"
    TIP = "tip"  # could be better
    WARN = "warn"  # costs speed, or may not work
    BAD = "bad"  # will not work, or very slowly


@dataclass
class Finding:
    level: Level
    text: str
    fix: str = ""  # the lines to put in the config (as its editor takes them)


@dataclass
class Figure:
    label: str
    value: str
    note: str = ""


@dataclass
class Estimate:
    figures: list[Figure] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    def add(self, level: Level, text: str, fix: str = "") -> None:
        self.findings.append(Finding(level, text, fix))

    def figure(self, label: str, value: str, note: str = "") -> None:
        self.figures.append(Figure(label, value, note))


@dataclass
class Machine:
    """The hardware, and what everything but the service being estimated uses of it now."""

    vram: int  # bytes; 0: no GPU could be read
    vram_others: int
    ram: int
    ram_others: int
    cores: int  # physical
    threads: int  # logical

    @property
    def vram_free(self) -> int:
        return max(0, self.vram - self.vram_others)

    @property
    def ram_free(self) -> int:
        return max(0, self.ram - self.ram_others)


def gb(n: float) -> str:
    return f"{n / GiB:.1f} GB"


def tokens(n: float) -> str:
    """"~4,000", "~52,000": as exact as an estimate is."""
    step = 1000 if n >= 10_000 else 100
    return f"~{int(n // step * step):,}"


def whole(value: str | None, default: int | None = None) -> int | None:
    """A setting's value as a number ("auto", "all" and the like: default)."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def trained_context(meta: dict) -> int:
    return whole(meta.get(f"{meta.get('general.architecture', '')}.context_length"), 0)


# ----- a model's weights ---------------------------------------------------------------------------------

# Read by the CPU from mapped memory by every engine here: not in VRAM.
ON_HOST = ("Token embeddings", "Per-layer embeddings (PLE)")


def layer_of(name: str) -> int | None:
    parts = name.split(".")
    return int(parts[1]) if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit() else None


@dataclass
class Weights:
    experts: int  # bytes of routed experts
    experts_by_layer: dict[int, int]
    dense: int  # what computes on the GPU besides them
    dense_by_layer: dict[int, int]  # the part of it that is in a layer
    vision: int
    draft: int
    host: int  # embeddings, on the CPU side

    @classmethod
    def of(cls, files: ModelFiles) -> Weights:
        experts: dict[int, int] = {}
        dense: dict[int, int] = {}
        dense_total = 0
        for kind, tensors in files.kinds.items():
            if kind in (VISION, DRAFT, *ON_HOST):
                continue
            for t in tensors:
                layer = layer_of(t.name)
                if kind == EXPERTS and layer is not None:
                    experts[layer] = experts.get(layer, 0) + t.nbytes
                    continue
                dense_total += t.nbytes
                if layer is not None:
                    dense[layer] = dense.get(layer, 0) + t.nbytes
        return cls(sum(experts.values()), experts, dense_total, dense, files.total(VISION), files.total(DRAFT),
                   sum(files.total(k) for k in ON_HOST))


def cpu_threads(est: Estimate, machine: Machine, threads: int | None, default: int, flag: str, work: str) -> None:
    """Judge the threads given to `work` on the CPU. `flag`: how the config sets them ("--threads")."""
    used = default if threads is None else threads
    if not machine.cores:
        return
    est.figure("CPU threads", f"{used} for {machine.cores} cores",
               "" if threads is not None else "the tool's default")
    line = f"{flag} = {machine.cores}"
    if used > machine.cores:
        est.add(Level.TIP, f"{used} threads share {machine.cores} physical cores. {work} is limited by memory "
                           "bandwidth, so one thread per core is usually faster.", line)
    elif used < 0.6 * machine.cores:
        est.add(Level.WARN, f"Only {used} of {machine.cores} cores work on it. {work} speeds up with more.", line)

