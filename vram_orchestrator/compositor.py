"""KWin compositing GPU, through the `kwin-gpu` command of kwin-gpuswitch.

Compositing on the integrated GPU frees the discrete card's VRAM that KWin holds. The
orchestrator moves compositing there while a service flagged `switch_compositor` runs, and
back to the discrete GPU once the last of them has stopped.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

COMMAND = "kwin-gpu"
TIMEOUT = 30  # a switch re-initialises rendering and may restart plasmashell

INTEGRATED = "integrated"
DISCRETE = "discrete"


class CompositorError(Exception):
    pass


@dataclass
class Gpu:
    pci: str
    vendor: str
    integrated: bool = False

    @property
    def label(self) -> str:
        kind = "Integrated" if self.integrated else "Discrete"
        return f"{kind} GPU ({self.vendor.upper()} {self.pci})"


@dataclass
class CompositorStatus:
    current: str  # PCI address
    gpus: list[Gpu] = field(default_factory=list)
    auto: str = ""  # kwin-gpuswitch's own screen-based switching: on | off | ...

    @property
    def current_gpu(self) -> Gpu | None:
        return next((g for g in self.gpus if g.pci == self.current), None)

    @property
    def current_kind(self) -> str | None:
        g = self.current_gpu
        return None if g is None else (INTEGRATED if g.integrated else DISCRETE)


def available() -> bool:
    return shutil.which(COMMAND) is not None


def _run(*args: str) -> str:
    try:
        r = subprocess.run(
            [COMMAND, *args], capture_output=True, text=True, timeout=TIMEOUT, stdin=subprocess.DEVNULL
        )
    except FileNotFoundError as e:
        raise CompositorError(f"{COMMAND} is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise CompositorError(f"{COMMAND} {' '.join(args)} did not finish in {TIMEOUT}s") from e
    if r.returncode != 0:
        msg = (r.stderr or r.stdout).strip().splitlines()
        raise CompositorError(msg[0] if msg else f"{COMMAND} {' '.join(args)} exited with {r.returncode}")
    return r.stdout


_CURRENT = re.compile(r"^Compositing on:\s+(\S+)", re.M)
_AUTO = re.compile(r"^Automatic switching:\s+(.+)$", re.M)
_GPU = re.compile(r"^[* ]\s+(\S+)\s+(\S+)\s+\S+\s+screens:", re.M)


def parse_status(text: str) -> CompositorStatus:
    current = _CURRENT.search(text)
    if not current:
        raise CompositorError(f"unexpected {COMMAND} output: {text[:200]!r}")
    gpus = [Gpu(pci, vendor) for pci, vendor in _GPU.findall(text)]
    # kwin-gpuswitch's integratedDevice(): KWin's internal GPU, else the first non-NVIDIA one.
    # KWin's "internal" flag is not in the CLI output; on desktops and laptops with one NVIDIA
    # card both rules pick the same GPU. Switching itself uses the plugin's own words.
    igpu = next((g for g in gpus if g.vendor != "nvidia"), None)
    if igpu is not None and len(gpus) > 1:
        igpu.integrated = True
    auto = _AUTO.search(text)
    return CompositorStatus(current.group(1), gpus, auto.group(1).strip() if auto else "")


def status() -> CompositorStatus:
    return parse_status(_run("status"))


def switch(target: str) -> str:
    """target: integrated | discrete | a PCI address. Returns kwin-gpu's message."""
    return _run(target).strip()


class AutoSwitch:
    """Decides when to switch: on the first flagged service starting, and after the last one stops.

    Only transitions act, so a manual choice made from the tray (or kwin-gpuswitch's own
    screen-based switching) is left alone until the set of running flagged services changes.
    """

    def __init__(self):
        self._active: bool | None = None  # None: not observed yet (startup, or feature re-enabled)

    def reset(self) -> None:
        self._active = None

    def update(self, enabled: bool, active: bool) -> str | None:
        if not enabled:
            self._active = None
            return None
        prev, self._active = self._active, active
        if active and prev is not True:
            return INTEGRATED
        if not active and prev is True:
            return DISCRETE
        return None
