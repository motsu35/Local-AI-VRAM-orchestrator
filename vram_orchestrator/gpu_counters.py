"""Whole-GPU hardware counters, recorded by the root helper (helpers/gpu_counters_helper.py).

The user starts the helper by hand (pkexec asks for the password once). While it runs, the
orchestrator tells it when to record: the Record button, or Auto record, which starts at the
first sign of a request and stops half a second after it is over (timeline.request_span, as
"Capture single request" does, looking at every service: the counters cover the whole GPU).
Each recording is exported to SQLite as the user and read into a CounterCapture that the
Timeline draws as extra vertical-axis measures.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import threading
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from pathlib import Path

from .config import APP_DIR, STATE_DIR
from .cuda_profiler import nsys_path
from .timeline import KEEP, Metric, request_span

log = logging.getLogger(__name__)

# The helper's source, and the root-owned copy that pkexec runs (helpers/install_gpu_counters_helper.sh
# puts it there). The source is the user's to edit, so it is never run as root itself: anything
# running as the user could change it and wait for the password prompt.
HELPER_SOURCE = APP_DIR / "helpers" / "gpu_counters_helper.py"
HELPER = Path("/usr/local/libexec/vram-orchestrator/gpu-counters-helper")
INSTALL_HINT = "sudo helpers/install_gpu_counters_helper.sh"
CAPTURE_DIR = STATE_DIR / "gpu_counters"
KEEP_CAPTURES = 10  # recent recordings kept in memory for the timeline
BUCKET = 0.01  # seconds: the coarse copy drawn on long views
AUTO_POLL = 0.1
AUTO_SETTLE = 0.5


@dataclass(frozen=True)
class Counter:
    source: str  # metric name in the nsys export
    key: str
    label: str
    unit: str  # "%" or "MHz"
    help: str


COUNTERS = (
    Counter("SMs Active [Throughput %]", "sm_active", "SMs active", "%",
            "Share of the GPU's streaming multiprocessors (SMs) with work on them. Low while the GPU looks busy "
            "means kernels too small to fill the GPU."),
    Counter("SM Issue [Throughput %]", "sm_issue", "SM instruction issue", "%",
            "How often the SMs issue an instruction, of the most they could. Low with SMs active means they "
            "are waiting, usually on memory."),
    Counter("Tensor Active [Throughput %]", "tensor", "Tensor cores active", "%",
            "Share of time the tensor cores (matrix math in fp16/bf16/int8) are working."),
    Counter("Compute Warps in Flight [Throughput %]", "warps", "Compute warps in flight", "%",
            "Occupancy: resident compute warps, of the most the active SMs can hold. Low occupancy leaves the "
            "SMs less work to hide memory latency with."),
    Counter("Unallocated Warps in Active SMs [Throughput %]", "warps_free", "Unused warp slots", "%",
            "Warp slots on active SMs that hold no warp: the other side of occupancy."),
    Counter("DRAM Read Bandwidth [Throughput %]", "dram_read", "VRAM read bandwidth", "%",
            "VRAM read traffic, of the card's peak. LLM token generation is usually limited here."),
    Counter("DRAM Write Bandwidth [Throughput %]", "dram_write", "VRAM write bandwidth", "%",
            "VRAM write traffic, of the card's peak."),
    Counter("PCIe RX Throughput [Throughput %]", "pcie_rx", "PCIe host → GPU", "%",
            "Traffic from system RAM to the GPU, of the PCIe link's peak (at its current speed)."),
    Counter("PCIe TX Throughput [Throughput %]", "pcie_tx", "PCIe GPU → host", "%",
            "Traffic from the GPU to system RAM, of the PCIe link's peak."),
    Counter("Async Copy Engine Active [Throughput %]", "copy", "Copy engines active", "%",
            "Share of time the copy engines move data between system RAM and VRAM."),
    Counter("GR Active [Throughput %]", "gr_active", "Graphics / compute engine active", "%",
            "Share of time the graphics/compute engine has work, from any process (like NVML's GPU "
            "utilization, but sampled 1000 times a second)."),
    Counter("GPC Clock Frequency [MHz]", "clock", "GPU clock", "MHz",
            "The GPU core clock. A drop under load means power or temperature limits."),
)
COUNTER = {c.key: c for c in COUNTERS}
PREFIX = "gc:"  # vertical-axis measure keys: "gc:<counter key>"
MEASURES = tuple(Metric(PREFIX + c.key, f"{c.label} (GPU counters)", c.unit, False) for c in COUNTERS)


def counter_of(measure_key: str) -> Counter | None:
    return COUNTER.get(measure_key[len(PREFIX):]) if measure_key.startswith(PREFIX) else None


@dataclass
class Series:
    times: list[float]  # monotonic
    values: list[float]
    buckets: list[tuple[float, float, float, float]] = field(default_factory=list)  # (t, mean, low, high)

    def __post_init__(self) -> None:
        if self.buckets or not self.times:
            return
        start = self.times[0]
        acc: list[float] = []
        edge = start + BUCKET
        for t, v in zip(self.times, self.values):
            if t >= edge and acc:
                self.buckets.append((edge - BUCKET / 2, sum(acc) / len(acc), min(acc), max(acc)))
                acc = []
                edge += BUCKET * (1 + int((t - edge) // BUCKET))
            acc.append(v)
        if acc:
            self.buckets.append((edge - BUCKET / 2, sum(acc) / len(acc), min(acc), max(acc)))

    def at(self, t: float, within: float = 0.01) -> float | None:
        i = bisect_left(self.times, t)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self.times) and abs(self.times[j] - t) <= within:
                if best is None or abs(self.times[j] - t) < abs(self.times[best] - t):
                    best = j
        return None if best is None else self.values[best]


@dataclass
class CounterCapture:
    start: float
    end: float
    series: dict[str, Series]

    def value(self, key: str, t: float) -> float | None:
        s = self.series.get(key)
        return s.at(t) if s and self.start <= t <= self.end else None


def read_capture(path: Path) -> CounterCapture:
    """GPU_METRICS from an `nsys export --type=sqlite` file, on the timeline's clock."""
    if not Path(path).exists():
        raise FileNotFoundError(path)
    by_source = {c.source: c for c in COUNTERS}
    with sqlite3.connect(path) as db:
        base = int(db.execute("SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0])
        start_ns, stop_ns = db.execute("SELECT startTime, stopTime FROM ANALYSIS_DETAILS").fetchone()
        names = {mid: name for mid, name in db.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS")}
        wanted = {mid: by_source[n] for mid, n in names.items() if n in by_source}
        data: dict[str, tuple[list[float], list[float]]] = {c.key: ([], []) for c in wanted.values()}
        for ts, mid, value in db.execute("SELECT timestamp, metricId, value FROM GPU_METRICS ORDER BY timestamp"):
            c = wanted.get(mid)
            if c is None:
                continue
            if c.unit == "MHz" and value > 100_000:
                value /= 1e6  # exported in Hz despite the name
            times, values = data[c.key]
            times.append((base + ts) / 1e9)
            values.append(float(value))
    return CounterCapture(start_ns / 1e9, stop_ns / 1e9, {k: Series(t, v) for k, (t, v) in data.items() if t})


def helper_command(nsys: str) -> list[str]:
    return ["pkexec", str(HELPER), "--nsys", nsys]


def helper_problem(helper: Path = HELPER, source: Path = HELPER_SOURCE) -> str:
    """Why the installed helper must not be run as root, or "" when it is fine: it must exist, be
    owned and writable only by root along its whole path, and match this version's source."""
    if not helper.exists():
        return f"The GPU counter helper is not installed. Install it once with: {INSTALL_HINT}"
    p = helper
    while True:
        st = p.stat()
        if st.st_uid != 0 or st.st_mode & 0o022:
            return f"{p} is not owned and writable only by root; reinstall with: {INSTALL_HINT}"
        if p.parent == p:
            break
        p = p.parent
    try:
        if source.exists() and helper.read_bytes() != source.read_bytes():
            return f"The installed GPU counter helper is from another version; update it with: {INSTALL_HINT}"
    except OSError as e:
        return f"Cannot read {helper}: {e}"
    return ""


class GpuCounters:
    """Owned by the Orchestrator."""

    def __init__(self, orch, command=None):
        self.orch = orch
        self.nsys = nsys_path()
        self.command = command  # for tests: the helper's argv (else pkexec + the real helper)
        self.state = "off"  # off | starting | ready | recording | processing
        self.message = ""
        self.recording_since: float | None = None
        self.captures: list[CounterCapture] = []
        self.version = 0
        self.auto = False
        self._auto_started = False
        self._auto_armed = 0.0
        self._auto_forget = float("-inf")
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        if self.command is not None:
            return True
        return not self.missing()

    def missing(self) -> str:
        if not self.nsys:
            return "Nsight Systems (nsys) is not installed"
        if not shutil.which("pkexec"):
            return "pkexec (polkit) is not installed"
        return helper_problem()

    # ----- the helper process -----------------------------------------------------------

    def start_helper(self) -> None:
        with self._lock:
            if self._proc is not None or not self.available:
                return
            argv = self.command or helper_command(os.path.realpath(self.nsys))
            self.state, self.message = "starting", ""
            try:
                self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.PIPE, text=True, bufsize=1)
            except OSError as e:
                self.state, self.message = "off", f"Could not start the helper: {e}"
                return
        threading.Thread(target=self._read, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._read_errors, args=(self._proc,), daemon=True).start()

    def stop_helper(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._send("quit")
        try:
            proc.stdin.close()
        except OSError:
            pass

    def _send(self, command: str) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            return
        try:
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            self._handle(msg)
        code = proc.wait()
        with self._lock:
            self._proc = None
            self.state, self.recording_since, self._auto_started = "off", None, False
            if code == 126:
                self.message = "The password prompt was cancelled."
            elif code == 127 and not self.message:
                self.message = "Not authorized to run the helper."

    def _read_errors(self, proc: subprocess.Popen) -> None:
        for line in proc.stderr:
            log.warning("GPU counter helper: %s", line.rstrip())

    def _handle(self, msg: dict) -> None:
        event = msg.get("event")
        if event == "ready":
            self.state, self.message = "ready", ""
        elif event == "recording":
            self.state, self.recording_since = "recording", time.monotonic()
        elif event == "stopped":
            self.state, self.recording_since = "processing", None
            threading.Thread(target=self._load, args=(msg.get("report", ""),), daemon=True).start()
        elif event == "error":
            self.message = str(msg.get("message", "error"))
            if self.state == "starting" and self._proc is None:
                self.state = "off"
            elif self.state == "recording" and "limit" not in self.message:
                self.state = "ready"
        elif event == "bye":
            self.state = "off"

    def _load(self, report: str) -> None:
        try:
            CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
            out = CAPTURE_DIR / "latest.sqlite"
            r = subprocess.run([self.nsys, "export", "--type=sqlite", "--force-overwrite=true", f"--output={out}",
                                report], capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1:] or r.returncode)
            cap = read_capture(out)
            self.captures = (self.captures + [cap])[-KEEP_CAPTURES:]
            self.version += 1
            self.message = f"Recorded {cap.end - cap.start:.1f} s of GPU counters."
        except Exception as e:  # noqa: BLE001 - shown in the panel
            log.exception("GPU counter capture")
            self.message = f"Could not read the GPU counter recording: {e}"
        finally:
            if self.state == "processing":
                self.state = "ready"

    # ----- recording --------------------------------------------------------------------

    def start(self) -> None:
        if self.state == "ready":
            self.state = "recording"  # until the helper confirms or reports an error
            self._send("start")

    def stop(self, manual: bool = True) -> None:
        if self.state != "recording":
            return
        if manual and self._auto_started:
            self._auto_forget = time.monotonic()  # do not start again for the request in progress
        self._auto_started = False
        self._send("stop")

    def set_auto(self, on: bool) -> None:
        self.auto = on
        self._auto_armed = time.monotonic()
        self._auto_forget = float("-inf")
        if on:
            threading.Thread(target=self._auto_loop, name="gpu-counters-auto", daemon=True).start()

    def _auto_loop(self) -> None:
        while self.auto:
            try:
                self.auto_step(time.monotonic())
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("GPU counters auto record")
            time.sleep(AUTO_POLL)

    def auto_step(self, now: float) -> None:
        """Start recording when any service starts a request, stop once it is over."""
        since = max(now - KEEP, self._auto_forget)
        samples = [s for s in self.orch.timeline.window(since, now) if s.t > self._auto_forget]
        span = request_span(samples, now, AUTO_SETTLE)
        if self.state == "ready":
            if span is not None and span[1] is None:
                self._auto_started = True
                self.start()
        elif self.state == "recording" and self._auto_started:
            if span is None or span[1] is not None:
                end = span[1] if span is not None else now
                self._auto_forget = end + AUTO_SETTLE
                self.stop(manual=False)

    def capture_at(self, t: float) -> CounterCapture | None:
        for cap in reversed(self.captures):
            if cap.start <= t <= cap.end:
                return cap
        return None
