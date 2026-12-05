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

import psutil

from .config import LOG_DIR, ServiceConfig
from .toollog import ServiceLog

log = logging.getLogger(__name__)


@dataclass
class ProcStatus:
    state: str  # stopped | starting | running | stopping | external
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


def listening_sockets() -> dict[int, set[tuple[str, int]]]:
    """PID -> {(ip, port)} of every listening TCP socket on the machine (one scan)."""
    out: dict[int, set[tuple[str, int]]] = {}
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.pid:
                out.setdefault(conn.pid, set()).add((conn.laddr.ip, conn.laddr.port))
    except psutil.AccessDenied:
        pass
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
        self.external_pid: int | None = None
        self.stop_requested_at: float | None = None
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
        up = st.state != "stopped"
        if up and not self.log.attached:
            # Started before this orchestrator (by an earlier run): follow its console file from here.
            self.log.attach(from_start=False)
        if self._was_up and not up:
            self.log.marker("stopped")
            self.log.detach()
        self._was_up = up

    def _status(self) -> ProcStatus:
        port = self.cfg.port()
        reachable = port_open(port)
        if self._own_alive():
            pid = self.proc.pid
            if self.stop_requested_at is not None:
                state = "stopping"
            else:
                state = "running" if reachable or not port else "starting"
            return ProcStatus(state, pid, tree(pid), reachable)
        if self.proc is not None:
            self._reap()
        # Not started by us: adopt whatever is listening on the service's port.
        if reachable:
            pid = self.external_pid if self.external_pid and psutil.pid_exists(self.external_pid) else None
            pid = pid or pid_listening_on(port)
            self.external_pid = pid
            state = "stopping" if self.stop_requested_at is not None else "external"
            return ProcStatus(state, pid, tree(pid), True)
        self.external_pid = None
        self.stop_requested_at = None
        return ProcStatus("stopped", None, set(), False)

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
        return self.status().state != "stopped"

    # ----- control ------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self._status().state != "stopped":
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
        cwd = os.path.expanduser(self.cfg.cwd) if self.cfg.cwd else None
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
        self._was_up = True
        self.log.attach(from_start=True)

    def stop(self) -> None:
        """Normal shutdown: SIGTERM to the service's process group (or the adopted process)."""
        self._signal(signal.SIGTERM)
        if self.stop_requested_at is None:
            self.stop_requested_at = time.monotonic()

    def kill(self) -> None:
        self._signal(signal.SIGKILL)

    def stuck(self, timeout: float) -> bool:
        return self.stop_requested_at is not None and time.monotonic() - self.stop_requested_at > timeout

    def _signal(self, sig: int) -> None:
        if self._own_alive():
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                pass
            return
        pid = self.external_pid or pid_listening_on(self.cfg.port())
        if not pid:
            return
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
            pass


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
