"""Start/stop services and find their process trees (for per-service VRAM accounting)."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from enum import StrEnum

import psutil

from .config import LOG_DIR, ServiceConfig
from .toollog import ServiceLog

log = logging.getLogger(__name__)


class ProcState(StrEnum):
    """Where a service is: what status() says, and the tray shows."""

    STOPPED = "stopped"
    STARTING = "starting"  # started, not answering on its port yet
    RUNNING = "running"
    STOPPING = "stopping"
    EXTERNAL = "external"  # running, started elsewhere (adopted)
    UNKNOWN = "unknown"  # the GUI cannot reach the orchestrator (client.py)


@dataclass
class ProcStatus:
    state: ProcState
    pid: int | None
    pids: set[int]
    reachable: bool


def port_open(port: int | None, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    if not port:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def listening(cfg: ServiceConfig) -> bool:
    """The service accepts connections where its URL says (host and port): the one check of
    whether it is up, so the tray, the gate and every call to it agree."""
    return port_open(cfg.port(), cfg.host())


def pid_listening_on(port: int | None) -> int | None:
    if not port:
        return None
    try:
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port and conn.pid:
                return conn.pid
    except psutil.AccessDenied:
        pass
    return None


@dataclass(frozen=True)
class Listener:
    """A listening TCP socket on this machine."""

    ip: str
    port: int
    pid: int | None  # None: another user's


def listeners() -> list[Listener]:
    """Every listening TCP socket (one scan)."""
    try:
        return [Listener(c.laddr.ip.split("%", 1)[0].removeprefix("::ffff:"), c.laddr.port, c.pid)
                for c in psutil.net_connections(kind="tcp") if c.status == psutil.CONN_LISTEN and c.laddr]
    except psutil.AccessDenied:
        return []


def listening_sockets() -> dict[int, set[tuple[str, int]]]:
    """PID -> {(ip, port)} of the listening TCP sockets whose process is known."""
    out: dict[int, set[tuple[str, int]]] = {}
    for s in listeners():
        if s.pid:
            out.setdefault(s.pid, set()).add((s.ip, s.port))
    return out


def describe_address(ip: str, port: int) -> str:
    """"ALL:8188" for a wildcard bind, otherwise "<interface>:<port>" (e.g. "lo:8188")."""
    ip = ip.split("%", 1)[0]
    if ip in ("0.0.0.0", "::", ""):
        return f"ALL:{port}"
    for name, addrs in psutil.net_if_addrs().items():
        if any(a.address.split("%", 1)[0] == ip for a in addrs):
            return f"{name}:{port}"
    return f"{ip}:{port}"


def describe_addresses(addrs) -> str:
    """Comma-separated, deduplicated (0.0.0.0 and :: are both "ALL")."""
    return ", ".join(dict.fromkeys(describe_address(ip, port) for ip, port in sorted(addrs)))


def tree(pid: int | None) -> set[int]:
    if not pid:
        return set()
    try:
        p = psutil.Process(pid)
        return {pid} | {c.pid for c in p.children(recursive=True)}
    except psutil.Error:
        return set()


class ManagedProcess:
    def __init__(self, cfg: ServiceConfig):
        self.cfg = cfg
        self.proc: subprocess.Popen | None = None
        # The plugin API, for the plugins in the service (VRAM_ORCH_URL; set by the orchestrator).
        self.api_url: str | None = None
        # A service started elsewhere, seen listening on the service's port: (pid, its start time).
        # The start time tells it from a later process that reuses the pid.
        self.adopted: tuple[int, float] | None = None
        self.stop_requested_at: float | None = None
        self.started_at: float | None = None  # when this orchestrator last started it
        self.crashed: int | None = None  # exit code of an unexpected exit, until reported
        self.log_path = LOG_DIR / f"{cfg.id}.log"
        # Short log for people; the console output itself goes to LOG_DIR/raw (see toollog).
        self.log = ServiceLog(self.log_path, LOG_DIR / "raw" / f"{cfg.id}.out")
        self._log_file = None
        self._was_up = False
        # CUDA profiling (cuda_profiler): when set, the next start runs the command under nsys.
        self.profile_session: str | None = None
        self.profile_argv = None  # Callable[[list[str]], list[str]] | None
        self.running_session: str | None = None  # the nsys session the running process is under
        # status() and start() are called from the tick thread, the proxy and the tray.
        self._lock = threading.RLock()

    # ----- state --------------------------------------------------------------------

    def _own_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def status(self) -> ProcStatus:
        with self._lock:
            st = self._status()
            self._track(st)
            return st

    def _track(self, st: ProcStatus) -> None:
        """Start / stop markers and the console tail for services started elsewhere."""
        up = st.state != ProcState.STOPPED
        if up and not self.log.attached:
            # Started before this orchestrator (by an earlier run): follow its console file from here.
            self.log.attach(from_start=False)
        if self._was_up and not up:
            self.log.marker("stopped")
            self.log.detach()
        self._was_up = up

    def _status(self) -> ProcStatus:
        port = self.cfg.port()
        reachable = listening(self.cfg)
        if self._own_alive():
            pid = self.proc.pid
            if self.stop_requested_at is not None:
                state = ProcState.STOPPING
            else:
                state = ProcState.RUNNING if reachable or not port else ProcState.STARTING
            return ProcStatus(state, pid, tree(pid), reachable)
        if self.proc is not None:
            self._reap()
        # Not started by us: adopt whatever is listening on the service's port.
        if reachable:
            if self.adopted is None or not _same_process(*self.adopted):
                pid = pid_listening_on(port)
                self.adopted = (pid, _created(pid)) if pid else None
            pid = self.adopted[0] if self.adopted else None
            state = ProcState.STOPPING if self.stop_requested_at is not None else ProcState.EXTERNAL
            return ProcStatus(state, pid, tree(pid), True)
        self.adopted = None
        self.stop_requested_at = None
        return ProcStatus(ProcState.STOPPED, None, set(), False)

    @property
    def external_pid(self) -> int | None:
        return self.adopted[0] if self.adopted else None

    def _reap(self) -> None:
        code = self.proc.poll()
        if code not in (None, 0) and self.stop_requested_at is None:
            self.crashed = code
            self.log.marker(f"exited unexpectedly (code {code})")
        else:
            self.log.marker(f"stopped (exit code {code})")
        self.log.detach()
        self._was_up = False
        self.proc = None
        self.running_session = None
        self.stop_requested_at = None
        if self._log_file:
            self._log_file.close()
            self._log_file = None

    def is_up(self) -> bool:
        return self.status().state != ProcState.STOPPED

    # ----- control ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self._status().state != ProcState.STOPPED:
            return
        argv = self.cfg.argv()
        if not argv:
            raise RuntimeError(f"{self.cfg.name}: no command configured")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log.detach(wait=True)  # a tail of an earlier run, if any, finishes first
        self.log.marker(f"starting: {self.cfg.command}")
        self._log_file = self.log.open_raw()
        env = self.cfg.resolved_env()
        env["VRAM_ORCH_SERVICE"] = self.cfg.id
        if self.api_url:
            env["VRAM_ORCH_URL"] = self.api_url
        cwd = self.cfg.workdir()
        if self.profile_argv is not None:
            argv = self.profile_argv(argv)
            self.log.note(f"started under the CUDA profiler (nsys session {self.profile_session})")
        self.running_session = self.profile_session if self.profile_argv is not None else None
        log.info("Starting %s: %s", self.cfg.name, argv)
        self.proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group: survives us, and stops as a unit
        )
        self.stop_requested_at = None
        self.started_at = time.monotonic()
        self._was_up = True
        self.log.attach(from_start=True)

    def stop(self, own_only: bool = False) -> None:
        """Normal shutdown: SIGTERM to the service's process group, or to the process it adopted
        (a service started elsewhere) unless `own_only`."""
        if self._signal(signal.SIGTERM, own_only) and self.stop_requested_at is None:
            self.stop_requested_at = time.monotonic()

    def kill(self) -> None:
        self._signal(signal.SIGKILL)

    def stuck(self, timeout: float) -> bool:
        return self.stop_requested_at is not None and time.monotonic() - self.stop_requested_at > timeout

    def _signal(self, sig: int, own_only: bool = False) -> bool:
        """Signal the service. Only ever a process this orchestrator started, or the one it adopted,
        checked to be that same process and still listening on the service's port: never whatever
        happens to listen on the port now. Returns whether anything was signalled."""
        if self._own_alive():
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                return False
            return True
        if own_only or self.adopted is None:
            return False
        pid, created = self.adopted
        port = self.cfg.port()
        if not _same_process(pid, created) or (port and pid_listening_on(port) not in tree(pid)):
            log.warning("%s: not signalling pid %s: it is no longer the process that served the service",
                        self.cfg.name, pid)
            self.adopted = None
            return False
        try:
            pgid = os.getpgid(pid)
            # Only signal the whole group if this process leads it; otherwise we might
            # hit a terminal or launcher (e.g. Stability Matrix) that started it.
            if pgid == pid:
                os.killpg(pgid, sig)
            elif sig == signal.SIGKILL:
                for p in tree(pid):
                    os.kill(p, sig)
            else:
                os.kill(pid, sig)  # a normal shutdown lets the service stop its own children
        except ProcessLookupError:
            return False
        return True


def _created(pid: int) -> float:
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return 0.0


def _same_process(pid: int, created: float) -> bool:
    """`pid` is still the process that had it when it was adopted (not a new one reusing it)."""
    return bool(created) and _created(pid) == created


def process_info(pid: int) -> tuple[str, str, str]:
    """(name, user, command line) of a process, for the GPU processes tab."""
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            return p.name(), p.username(), " ".join(p.cmdline()) or p.name()
    except psutil.Error:
        return "(unavailable)", "", ""


def rss(pids: set[int]) -> int:
    """Resident memory of these processes together."""
    total = 0
    for pid in pids:
        try:
            total += psutil.Process(pid).memory_info().rss
        except psutil.Error:
            pass
    return total
