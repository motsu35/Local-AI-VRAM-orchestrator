"""CUDA profiling of a service with Nsight Systems (nsys), shown on the Performance timeline.

nsys cannot attach to a running process, so a service is first restarted under
`nsys launch`, which loads the CUDA tracing hooks but records nothing. Recording is then
switched on and off with `nsys start` / `nsys stop` as often as needed. Each capture is
exported to SQLite and summarised into:

- kernels: one row per kernel name (launches, GPU time, share of GPU time),
- memory copies: one row per direction (bytes, time, bandwidth),
- events: GPU idle gaps, large copy bursts, large allocations, and each kernel's first
  launch in the capture, with times on the same clock as the timeline (time.monotonic()).

Only the latest capture of each service is kept, under state/profiles/.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import STATE_DIR
from .timeline import KEEP, request_span

log = logging.getLogger(__name__)

PROFILE_DIR = STATE_DIR / "profiles"
MB = 1024**2

GAP_MIN = 0.002  # GPU idle for at least this long (s) is an event
COPY_BURST_GAP = 0.002  # copies of one direction closer than this (s) form one burst
COPY_BURST_MIN = 32 * MB  # a burst at least this big is an event
ALLOC_MIN = 64 * MB  # an allocation at least this big is an event
MAX_GAP_EVENTS = 2000  # keep the longest ones; the summary still counts all of them
AUTO_POLL = 0.1  # seconds between auto record's looks at the timeline
AUTO_SETTLE = 0.5  # idle this long ends a request (as the timeline's "Capture single request")

COPY_KINDS = {1: "Host → GPU", 2: "GPU → host", 8: "GPU → GPU", 10: "Peer → peer"}


def nsys_path() -> str | None:
    return shutil.which("nsys") or next(
        (str(p) for p in sorted(Path("/opt/nvidia").glob("nsight-systems/*/bin/nsys"), reverse=True)), None
    )


def nsys_ui_path() -> str | None:
    found = shutil.which("nsys-ui")
    if found:
        return found
    nsys = nsys_path()
    if nsys:
        ui = Path(nsys).resolve().parent / "nsys-ui"
        if ui.exists():
            return str(ui)
    return None


def session_name(sid: str) -> str:
    return f"vram_orch_{sid}"


def launch_argv(nsys: str, sid: str, argv: list[str]) -> list[str]:
    """The service's command, started under nsys with tracing hooks but no recording yet."""
    return [
        nsys,
        "launch",
        f"--session-new={session_name(sid)}",
        "--trace=cuda",
        "--cuda-memory-usage=true",
        "--wait=all",
        "--show-output=true",
        *argv,
    ]


# ----- capture summary --------------------------------------------------------------------


@dataclass
class KernelStat:
    name: str  # short name
    full: str  # demangled name
    launches: int
    total: float  # seconds of GPU time
    longest: float
    first: float  # monotonic time of the first launch in the capture


@dataclass
class CopyStat:
    kind: str
    count: int
    bytes: int
    total: float  # seconds


@dataclass
class ProfEvent:
    t: float  # monotonic start
    dur: float  # seconds
    kind: str  # gap | copy | alloc | first
    label: str
    detail: str = ""
    kernel: str = ""  # for kind == "first": the kernel's short name
    # The table row it belongs under: ("kernel", short name), ("copy", direction), ("alloc", "")
    # or ("other", ""). An idle gap belongs to whatever finished last before the GPU went idle.
    owner: tuple[str, str] = ("other", "")


EVENT_KINDS = {
    "gap": ("GPU idle", "#d64545", "the GPU ran nothing: waiting on the CPU, disk, network or the next request"),
    "copy": ("Copy burst", "#9a6ad6", "a large memory copy (or a run of copies close together)"),
    "alloc": ("Allocation", "#d9a33a", "a large GPU memory allocation"),
    "first": ("First launch", "#5b8bd6", "the first launch of a kernel in this capture"),
}


@dataclass
class Capture:
    sid: str
    start: float
    end: float
    sqlite: Path
    report: Path
    kernels: list[KernelStat] = field(default_factory=list)
    copies: list[CopyStat] = field(default_factory=list)
    events: list[ProfEvent] = field(default_factory=list)
    gpu_busy: float = 0.0  # seconds with a kernel or copy running
    gaps: int = 0  # idle gaps >= GAP_MIN (all of them, not only the kept events)
    gap_time: float = 0.0
    sync_time: float = 0.0  # seconds the host spent waiting for the GPU
    # owner -> (number of idle gaps right after it, their total seconds), counting every gap
    idle_after: dict[tuple[str, str], tuple[int, float]] = field(default_factory=dict)

    @property
    def length(self) -> float:
        return max(0.0, self.end - self.start)

    def summary(self) -> str:
        busy = 100 * self.gpu_busy / self.length if self.length else 0
        h2d = sum(c.bytes for c in self.copies if c.kind == "Host → GPU")
        parts = [
            f"{self.length:.1f} s captured",
            f"GPU busy {busy:.0f}%",
            f"{self.gaps:,} idle gaps of {GAP_MIN * 1000:.0f} ms or more ({self.gap_time:.2f} s)",
            f"{sum(k.launches for k in self.kernels):,} kernel launches",
            f"host → GPU {h2d / 1024**3:.2f} GB",
        ]
        return " · ".join(parts)

    def launches(self, kernel: str) -> list[tuple[float, float]]:
        """(monotonic start, duration) of every launch of a kernel (by short name)."""
        with sqlite3.connect(self.sqlite) as db:
            base = _clock(db)
            rows = db.execute(
                "SELECT k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
                "WHERE s.value = ? ORDER BY k.start",
                (kernel,),
            ).fetchall()
        return [((base + s) / 1e9, (e - s) / 1e9) for s, e in rows]


def _clock(db: sqlite3.Connection) -> int:
    """Event timestamps are ns since the session started; this is that start on CLOCK_MONOTONIC."""
    return int(db.execute("SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0])


def _has(db: sqlite3.Connection, table: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def _size(n: float) -> str:
    return f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / MB:.0f} MB"


def analyze(sqlite_path: Path, sid: str, report: Path | None = None) -> Capture:
    if not Path(sqlite_path).exists():  # sqlite3.connect would create an empty file
        raise FileNotFoundError(sqlite_path)
    with sqlite3.connect(sqlite_path) as db:
        base = _clock(db)
        start_ns, stop_ns = db.execute("SELECT startTime, stopTime FROM ANALYSIS_DETAILS").fetchone()
        cap = Capture(sid, start_ns / 1e9, stop_ns / 1e9, Path(sqlite_path), report or Path(sqlite_path))

        def t(ns: int) -> float:
            return (base + ns) / 1e9

        has_kernels = _has(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        if has_kernels:
            for short, full, n, total, longest, first in db.execute(
                "SELECT s.value, d.value, COUNT(*), SUM(k.end - k.start), MAX(k.end - k.start), MIN(k.start) "
                "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
                "JOIN StringIds d ON d.id = k.demangledName GROUP BY s.value ORDER BY SUM(k.end - k.start) DESC"
            ):
                cap.kernels.append(KernelStat(short, full, n, total / 1e9, longest / 1e9, t(first)))
                cap.events.append(
                    ProfEvent(t(first), 0.0, "first", f"First launch: {short}", full if full != short else "", short,
                              ("kernel", short))
                )

        # Copies: totals per direction, and bursts of one direction as events.
        if _has(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            totals: dict[str, CopyStat] = {}
            burst: dict[str, list[float]] = {}  # kind -> [start, end, bytes]

            def flush(kind: str) -> None:
                b = burst.pop(kind, None)
                if b and b[2] >= COPY_BURST_MIN:
                    dur = (b[1] - b[0]) / 1e9
                    rate = f"{b[2] / dur / 1024**3:.1f} GB/s" if dur > 0 else ""
                    cap.events.append(ProfEvent(t(b[0]), dur, "copy", f"{kind} {_size(b[2])}", rate,
                                                owner=("copy", kind)))

            for s, e, nbytes, kind_id in db.execute(
                "SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
            ):
                kind = COPY_KINDS.get(kind_id, "Other copy")
                c = totals.setdefault(kind, CopyStat(kind, 0, 0, 0.0))
                c.count, c.bytes, c.total = c.count + 1, c.bytes + nbytes, c.total + (e - s) / 1e9
                b = burst.get(kind)
                if b and s - b[1] <= COPY_BURST_GAP * 1e9:
                    b[1], b[2] = max(b[1], e), b[2] + nbytes
                else:
                    flush(kind)
                    burst[kind] = [s, e, nbytes]
            for kind in list(burst):
                flush(kind)
            cap.copies = sorted(totals.values(), key=lambda c: -c.bytes)

        if _has(db, "CUDA_GPU_MEMORY_USAGE_EVENTS"):
            for s, nbytes in db.execute(
                "SELECT start, bytes FROM CUDA_GPU_MEMORY_USAGE_EVENTS "
                "WHERE memoryOperationType = 0 AND bytes >= ? AND start >= 0 ORDER BY start",
                (ALLOC_MIN,),
            ):
                cap.events.append(ProfEvent(t(s), 0.0, "alloc", f"Allocated {_size(nbytes)}", owner=("alloc", "")))

        if _has(db, "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION"):
            total = db.execute("SELECT SUM(end - start) FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION").fetchone()[0]
            cap.sync_time = (total or 0) / 1e9

        # GPU busy time and idle gaps: the union of everything that ran on the GPU, remembering
        # what finished last before each gap.
        parts = []
        if has_kernels:
            parts.append("SELECT k.start, k.end, 'kernel', s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                         "JOIN StringIds s ON s.id = k.shortName")
        if _has(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
            parts.append("SELECT start, end, 'copy', copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY")
        if _has(db, "CUPTI_ACTIVITY_KIND_MEMSET"):
            parts.append("SELECT start, end, 'other', 'memset' FROM CUPTI_ACTIVITY_KIND_MEMSET")
        gaps: list[ProfEvent] = []
        if parts:
            cur_s = cur_e = None
            last: tuple[str, str] = ("other", "")
            for s, e, what, name in db.execute(" UNION ALL ".join(parts) + " ORDER BY start"):
                op = ("copy", COPY_KINDS.get(name, "Other copy")) if what == "copy" else (what, str(name))
                if what == "other":
                    op = ("other", "")
                if cur_e is None:
                    cur_s, cur_e, last = s, e, op
                elif s <= cur_e:
                    if e >= cur_e:
                        cur_e, last = e, op
                else:
                    cap.gpu_busy += (cur_e - cur_s) / 1e9
                    gap = (s - cur_e) / 1e9
                    if gap >= GAP_MIN:
                        cap.gaps += 1
                        cap.gap_time += gap
                        n, total = cap.idle_after.get(last, (0, 0.0))
                        cap.idle_after[last] = (n + 1, total + gap)
                        after = f"after {last[1]}" if last[1] else ""
                        gaps.append(ProfEvent(t(cur_e), gap, "gap", f"GPU idle {gap * 1000:.1f} ms", after, owner=last))
                    cur_s, cur_e, last = s, e, op
            if cur_e is not None:
                cap.gpu_busy += (cur_e - cur_s) / 1e9
        if len(gaps) > MAX_GAP_EVENTS:
            gaps = sorted(sorted(gaps, key=lambda g: -g.dur)[:MAX_GAP_EVENTS], key=lambda g: g.t)
        cap.events += gaps
    cap.events.sort(key=lambda ev: ev.t)
    return cap


# ----- recording ----------------------------------------------------------------------------


class CudaProfiler:
    """Owned by the Orchestrator. One recording at a time."""

    def __init__(self, orch):
        self.orch = orch
        self.nsys = nsys_path()
        self.state = "idle"  # idle | starting | recording | processing
        self.recording: str | None = None  # service id
        self.recording_since: float | None = None
        self.message = ""  # last error or result, for the UI
        self.captures: dict[str, Capture] = {}
        self.version = 0  # bumped when a capture is added, so views know to refresh
        self._lock = threading.Lock()
        # Auto record: record each request of this service, found the way the timeline's
        # "Capture single request" finds them (timeline.request_span).
        self.auto: str | None = None
        self._auto_armed = 0.0  # requests that ended before this are not recorded
        self._auto_forget = float("-inf")  # samples up to here belong to a request already handled
        self._auto_started = False  # the current recording was started by auto record
        self._auto_thread: threading.Thread | None = None

    @property
    def auto_started(self) -> bool:
        """The current recording was started by auto record (it stops when the request is done)."""
        return self._auto_started

    @property
    def available(self) -> bool:
        return self.nsys is not None

    # ----- launching under nsys ---------------------------------------------------------

    def wanted(self, sid: str) -> bool:
        proc = self.orch.procs.get(sid)
        return bool(proc and proc.profile_session)

    def attached(self, sid: str) -> bool:
        """The service is running under nsys, ready to record."""
        proc = self.orch.procs.get(sid)
        return bool(proc and proc.running_session and proc.is_up())

    def set_profiled(self, sid: str, on: bool) -> None:
        """Restart the service under nsys (on) or normally (off). Blocks; call from a thread."""
        proc = self.orch.procs[sid]
        if on and not self.nsys:
            raise RuntimeError("Nsight Systems (nsys) is not installed")
        proc.profile_session = session_name(sid) if on else None
        proc.profile_argv = (lambda argv: launch_argv(self.nsys, sid, argv)) if on else None
        if proc.is_up():
            self.orch.restart_service(sid)

    # ----- recording --------------------------------------------------------------------

    def start(self, sid: str) -> None:
        with self._lock:
            if self.state != "idle":
                return
            self.state, self.recording, self.message = "starting", sid, ""
        threading.Thread(target=self._start, args=(sid,), daemon=True).start()

    def _start(self, sid: str) -> None:
        PROFILE_DIR.mkdir(parents=True, exist_ok=True)
        out = PROFILE_DIR / f"{sid}-latest"
        r = self._run("start", f"--session={session_name(sid)}", f"--output={out}", "--force-overwrite=true")
        with self._lock:
            if r is None:
                self.state, self.recording = "idle", None
            else:
                self.state, self.recording_since = "recording", time.monotonic()

    def stop(self, manual: bool = True) -> None:
        with self._lock:
            if self.state != "recording":
                return
            self.state = "processing"
            sid = self.recording
            if manual and self._auto_started:
                # Stopped by hand during an automatic recording: do not start again for this request.
                self._auto_forget = time.monotonic()
            self._auto_started = False
        threading.Thread(target=self._stop, args=(sid,), daemon=True).start()

    def clear(self, sid: str) -> None:
        """Forget the capture of `sid` (the table and the graph's CUDA lane empty)."""
        with self._lock:
            cap = self.captures.pop(sid, None)
            if cap is not None:
                if self.message == cap.summary():
                    self.message = ""
                self.version += 1

    # ----- auto record --------------------------------------------------------------------

    def set_auto(self, sid: str | None) -> None:
        """Record every request of `sid` automatically from now on (None: stop doing so)."""
        with self._lock:
            self.auto = sid
            self._auto_armed = time.monotonic()
            self._auto_forget = float("-inf")
            if sid is not None and (self._auto_thread is None or not self._auto_thread.is_alive()):
                self._auto_thread = threading.Thread(target=self._auto_loop, name="auto-record", daemon=True)
                self._auto_thread.start()

    def _auto_loop(self) -> None:
        while self.auto is not None:
            try:
                self.auto_step(time.monotonic())
            except Exception:  # noqa: BLE001 - keep watching
                log.exception("auto record")
            time.sleep(AUTO_POLL)

    def auto_step(self, now: float) -> None:
        """One look at the timeline: start recording when a request begins, stop when it is over."""
        sid = self.auto
        if sid is None or not self.attached(sid):
            return
        since = max(now - KEEP, self._auto_forget)
        samples = [smp for smp in self.orch.timeline.window(since, now) if smp.t > self._auto_forget]
        span = request_span(samples, now, AUTO_SETTLE, only=sid)
        if self.state == "idle":
            if span is not None and span[1] is None and self.recording is None:
                with self._lock:
                    self._auto_started = True
                self.start(sid)
        elif self.state == "recording" and self._auto_started and self.recording == sid:
            if span is None or span[1] is not None:
                end = span[1] if span is not None else now
                self._auto_forget = end + AUTO_SETTLE  # this request is done
                self.stop(manual=False)

    def _stop(self, sid: str) -> None:
        report = PROFILE_DIR / f"{sid}-latest.nsys-rep"
        sqlite = PROFILE_DIR / f"{sid}-latest.sqlite"
        try:
            if self._run("stop", f"--session={session_name(sid)}") is None:
                return
            if self._run("export", "--type=sqlite", "--force-overwrite=true", f"--output={sqlite}", str(report)) is None:
                return
            cap = analyze(sqlite, sid, report)
            self.captures[sid] = cap
            self.version += 1
            self.message = cap.summary()
        except Exception as e:  # noqa: BLE001 - shown in the UI
            log.exception("profile analysis failed")
            self.message = f"Could not read the capture: {e}"
        finally:
            with self._lock:
                self.state, self.recording, self.recording_since = "idle", None, None

    def _run(self, *args: str) -> subprocess.CompletedProcess | None:
        try:
            r = subprocess.run([self.nsys, *args], capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as e:
            self.message = f"nsys {args[0]} failed: {e}"
            return None
        if r.returncode != 0:
            err = (r.stderr or r.stdout).strip().splitlines()
            self.message = f"nsys {args[0]} failed: {err[-1] if err else f'exit code {r.returncode}'}"
            log.warning("%s", self.message)
            return None
        return r
