"""The tray app for a headless orchestrator on another machine (--remote [USER@]HOST).

- SshTunnel: asks HOST over SSH where the daemon's control socket is (control.FIND_SOCKET),
  then forwards it to a private local socket with `ssh -N -L local.sock:remote.sock`. SSH does
  the authentication, by key only: BatchMode turns password and keyboard-interactive prompts
  off, and an unknown host key is refused (connect with plain ssh once to accept it).
- ControlClient: the control API's calls over that socket, and the offset between this
  machine's monotonic clock and the server's (the timeline is stamped with the server's).
- RemoteOrchestrator: stands in for orchestrator.Orchestrator in the GUI. A background thread
  polls a snapshot four times a second into caches, so drawing never waits for the network;
  actions are calls, and their failures arrive as tray notifications.

Features that need this machine's desktop (compositor switching, start at login, the GPU
counter helper's polkit prompt, Nsight's UI) show as desktop-only.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import os
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from . import control
from .config import STATE_DIR, Config, ServiceConfig
from .control import RpcError

log = logging.getLogger(__name__)

POLL_INTERVAL = 0.25
CALL_TIMEOUT = 15.0
KEEP = 300.0  # seconds of timeline kept here, as on the server
DESKTOP_ONLY = "This feature is intended for desktop use only (not for an orchestrator on another machine)."
SSH_OPTIONS = [
    "-o", "BatchMode=yes",  # never ask for a password or passphrase: keys (or an agent) only
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]


class TunnelError(Exception):
    pass


# ----- the SSH tunnel --------------------------------------------------------------------------


def _private_dir() -> Path:
    run = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(run) if run and Path(run).is_dir() else Path(f"/tmp/vram-orchestrator-{os.getuid()}")
    d = base / "vram-orchestrator-remote"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d


class SshTunnel:
    def __init__(self, target: str, remote_socket: str | None = None, ssh: str = "ssh"):
        self.target = target
        self.remote_socket = remote_socket
        self.ssh = ssh
        name = hashlib.sha1(target.encode()).hexdigest()[:12]  # socket paths are short (108 bytes)
        self.local_path = _private_dir() / f"{name}.sock"
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _find_socket(self) -> str:
        try:
            r = subprocess.run([self.ssh, *SSH_OPTIONS, self.target, control.FIND_SOCKET],
                               capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise TunnelError(f"Could not run ssh: {e}") from None
        if r.returncode == 3:
            raise TunnelError(
                f"No headless VRAM Orchestrator is running on {self.target}.\n"
                "Start it there (helpers/install_headless_service.sh, or systemctl --user start vram-orchestrator)."
            )
        if r.returncode != 0 or not r.stdout.strip():
            raise TunnelError(f"ssh {self.target} failed:\n{(r.stderr or r.stdout).strip()}\n\n{_ssh_hint()}")
        return r.stdout.strip()

    def start(self) -> None:
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        remote = self.remote_socket or self._find_socket()
        try:
            self.local_path.unlink()
        except FileNotFoundError:
            pass
        cmd = [self.ssh, *SSH_OPTIONS, "-N", "-T", "-o", "ExitOnForwardFailure=yes",
               "-o", "StreamLocalBindUnlink=yes", "-L", f"{self.local_path}:{remote}", self.target]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, preexec_fn=lambda: os.umask(0o077))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode(errors="replace").strip() if self.proc.stderr else ""
                raise TunnelError(f"ssh {self.target} ended: {err or 'no reason given'}\n\n{_ssh_hint()}")
            if self.local_path.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.connect(str(self.local_path))
                    return
                except OSError:
                    pass
            time.sleep(0.1)
        self.close()
        raise TunnelError(f"ssh {self.target} did not open the tunnel in time")

    def hostname(self) -> str:
        """The address `target` stands for (an alias's HostName in ~/.ssh/config), for opening a
        service's page in this machine's browser. ssh -G reads the config without connecting."""
        try:
            r = subprocess.run([self.ssh, "-G", self.target], capture_output=True, text=True, timeout=10,
                               stdin=subprocess.DEVNULL)
            for line in r.stdout.splitlines():
                if line.startswith("hostname "):
                    return line.split(" ", 1)[1].strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
        return self.target.rsplit("@", 1)[-1]

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self) -> None:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
            try:
                self.local_path.unlink()
            except FileNotFoundError:
                pass


def _ssh_hint() -> str:
    return (
        "The connection uses your SSH key only (no passwords). Check that `ssh HOST` logs in without a "
        "prompt: the key is in ~/.ssh or your ssh-agent, and the host key was accepted once."
    )


# ----- calls -------------------------------------------------------------------------------------


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class ControlClient:
    def __init__(self, path: Path | str):
        control._register_defaults()
        self.path = str(path)
        self.offset = 0.0  # server monotonic - local monotonic
        self._samples: deque[tuple[float, float]] = deque(maxlen=20)  # (round trip, offset)

    def call(self, method: str, *args, timeout: float = CALL_TIMEOUT):
        body = json.dumps({"method": method, "args": control.encode(list(args))}).encode()
        conn = _UnixConnection(self.path, timeout)
        t0 = time.monotonic()
        try:
            conn.request("POST", "/rpc", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
        except OSError as e:
            raise ConnectionError(f"lost the connection: {e}") from None
        finally:
            conn.close()
        t1 = time.monotonic()
        data = json.loads(raw)
        if "now" in data:
            # The estimate from the quickest recent round trip is the most exact.
            self._samples.append((t1 - t0, data["now"] - (t0 + t1) / 2))
            self.offset = min(self._samples)[1]
        if data.get("error") is not None:
            raise RpcError(data["error"])
        return control.decode(data.get("result"))


# ----- standing in for the Orchestrator ---------------------------------------------------------


@dataclass
class _Proc:
    cfg: ServiceConfig
    up: bool
    external: bool

    def is_up(self) -> bool:
        return self.up

    @property
    def proc(self):
        return None if self.external else True


class RemoteTimeline:
    def __init__(self, orch: RemoteOrchestrator):
        self._orch = orch
        self.samples: deque = deque()
        self.limits = None
        self.held = False
        self._hold = False

    def window(self, start: float, end: float) -> list:
        with self._orch._lock:  # the poller appends meanwhile
            samples = list(self.samples)
        return [s for s in samples if start <= s.t <= end]

    @property
    def hold(self) -> bool:
        return self._hold

    @hold.setter
    def hold(self, on: bool) -> None:
        if bool(on) != self._hold:
            self._hold = bool(on)
            self._orch._background("set_hold", bool(on))

    def _add(self, samples: list, now: float) -> None:
        self.samples.extend(samples)
        while self.samples and self.samples[0].t < now - KEEP and not self._hold:
            self.samples.popleft()

    @property
    def last_t(self) -> float:
        return self.samples[-1].t if self.samples else float("-inf")


class RemoteProfiler:
    """The CUDA profiler's state as the server last reported it; its actions are calls."""

    def __init__(self, orch: RemoteOrchestrator):
        self._orch = orch
        self.available = False
        self.state = "idle"
        self.recording = None
        self.recording_since = None
        self.auto = None
        self._auto_started = False
        self.message = ""
        self.version = -1
        self.captures: dict = {}
        self._attached: dict = {}
        self._wanted: dict = {}

    def _update(self, d: dict) -> None:
        self.available = d["available"]
        self.state, self.recording, self.recording_since = d["state"], d["recording"], d["recording_since"]
        self.auto, self._auto_started, self.message = d["auto"], d["auto_started"], d["message"]
        self._attached, self._wanted = d["attached"], d["wanted"]
        if "captures" in d:
            self.captures = d["captures"]
            self.version = d["version"]

    def attached(self, sid: str) -> bool:
        return self._attached.get(sid, False)

    def wanted(self, sid: str) -> bool:
        return self._wanted.get(sid, False)

    def set_profiled(self, sid: str, on: bool) -> None:
        self._orch._call_or_raise("profiler_set_profiled", sid, on)

    def start(self, sid: str) -> None:
        self._orch._background("profiler_start", sid)

    def stop(self) -> None:
        self._orch._background("profiler_stop")

    def set_auto(self, sid: str | None) -> None:
        self.auto = sid
        self._orch._background("profiler_set_auto", sid)

    def clear(self, sid: str) -> None:
        self.captures.pop(sid, None)
        self._orch._background("profiler_clear", sid)


class DesktopOnlyCounters:
    """The GPU counter helper asks for root through polkit on this desktop: not for a remote one."""

    available = False
    state = "off"
    auto = False
    recording_since = None
    message = ""
    version = 0
    captures: list = []

    def missing(self) -> str:
        return DESKTOP_ONLY

    def capture_at(self, t: float):
        return None

    def start_helper(self) -> None: ...
    def stop_helper(self) -> None: ...
    def start(self) -> None: ...
    def stop(self, manual: bool = True) -> None: ...
    def set_auto(self, on: bool) -> None: ...


class RemoteStore:
    """A presets store on the server: each call goes over the control API."""

    def __init__(self, client: ControlClient, kind: str):
        self._client = client
        self._kind = kind

    def __getattr__(self, name: str):
        from .presets_store import StoreError

        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args):
            try:
                return self._client.call(f"store.{self._kind}.{name}", *args)
            except (RpcError, ConnectionError) as e:
                raise StoreError(str(e)) from None

        return call


class RemoteOrchestrator:
    remote = True
    headless = True
    compositor_available = False

    def __init__(self, target: str, client: ControlClient, tunnel: SshTunnel | None, hello: dict):
        self.host = target
        self.client = client
        self.tunnel = tunnel
        self.server_host = hello.get("host", target)
        # Services' pages open here at the server's address (their URLs say 127.0.0.1).
        self.browser_host = tunnel.hostname() if tunnel is not None else target.rsplit("@", 1)[-1]
        self.config: Config = hello["config"]
        self.connected = True
        self.error = ""
        self.timeline = RemoteTimeline(self)
        self.profiler = RemoteProfiler(self)
        self.gpu_counters = DesktopOnlyCounters()
        self.gpu = SimpleNamespace(name="GPU", snapshot=lambda: self._gpu)
        self.perf = SimpleNamespace(calls=lambda: self._calls, context=lambda sid: self._context.get(sid, (None, None)),
                                    current_model=lambda sid: self._model.get(sid, ""))
        self.proc_status: dict = {}
        self.procs: dict[str, _Proc] = {}
        self.file_versions: dict[str, int] = {}
        self._gpu = None
        self._calls: list = []
        self._context: dict = {}
        self._model: dict = {}
        self._rss: dict = {}
        self._status: dict | None = None
        self._events: list = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pids: dict[int, tuple[str, str, str]] = {}
        self.poll()

    # --- polling

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="remote-poll", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        if self.tunnel is not None:
            self.tunnel.close()

    def _loop(self) -> None:
        retry_at = 0.0
        while not self._stop.wait(POLL_INTERVAL):
            if not self.connected and time.monotonic() < retry_at:
                continue
            try:
                if not self.connected and self.tunnel is not None:
                    self.tunnel.start()  # again, after the connection dropped
                self.poll()
                if not self.connected:
                    self.connected, self.error = True, ""
                    self._event("info", f"Connected to {self.host} again.")
            except (ConnectionError, TunnelError, RpcError, OSError, ValueError) as e:
                if self.connected:
                    self._event("error", f"Lost the connection to {self.host}: {e}")
                    log.warning("Lost %s: %s", self.host, e)
                self.connected, self.error = False, str(e)
                retry_at = time.monotonic() + 3.0
                if self.tunnel is not None and not self.tunnel.alive():
                    self.tunnel.close()

    def poll(self) -> None:
        snap = self.client.call("snapshot", self.timeline.last_t, self.profiler.version)
        with self._lock:
            self._status = snap["status"]
            self._events += [(e.level, e.message) for e in snap["events"]]
            self.timeline._add(snap["samples"], self.monotonic())
            self.timeline.limits = snap["limits"]
            self.timeline.held = snap["held"]
            self.proc_status = snap["proc_status"]
            self.config = snap["config"]
            cfgs = {s.id: s for s in self.config.services}
            self.procs = {sid: _Proc(cfgs[sid], p["up"], p["external"]) for sid, p in snap["procs"].items() if sid in cfgs}
            self._gpu = snap["gpu"]
            self.gpu.name = snap["gpu_name"]
            self._calls = snap["perf_calls"]
            self._context = snap["perf_context"]
            self._model = snap["perf_model"]
            self._rss = snap.get("rss", {})
            self.profiler._update(snap["profiler"])
            self.file_versions = snap.get("file_versions", {})

    def _event(self, level: str, message: str) -> None:
        with self._lock:
            self._events.append((level, message))

    # --- what the GUI reads

    def monotonic(self) -> float:
        """The server's clock (its timeline and profiler are stamped with it)."""
        return time.monotonic() + self.client.offset

    def status(self) -> dict:
        with self._lock:
            status = dict(self._status) if self._status else {
                "gpu": {"available": False, "total": 0, "free": 0, "name": ""}, "queue": [], "services": [],
            }
        status["remote"] = {"host": self.host, "connected": self.connected, "error": self.error}
        if not self.connected:
            status["services"] = [{**s, "state": "unknown"} for s in status["services"]]
        status["compositor"] = None
        return status

    def drain_events(self) -> list:
        from .orchestrator import Event

        with self._lock:
            events, self._events = self._events, []
        return [Event(level, message) for level, message in events]

    def service_configs(self) -> list[ServiceConfig]:
        return [s for s in self.config.services if s.enabled]

    def models(self, sid: str) -> list[str]:
        try:
            return self.client.call("models", sid, timeout=5)
        except (RpcError, ConnectionError) as e:
            log.warning("Could not list the models of %s: %s", sid, e)
            return []

    def rss(self, pids) -> int:
        for sid, st in self.proc_status.items():
            if set(st.pids) == set(pids):
                return self._rss.get(sid, 0)
        return 0

    def process_info(self, pid: int) -> tuple[str, str, str]:
        if pid not in self._pids:
            try:
                self._pids.update(self.client.call("process_info", [pid], timeout=5))
            except (RpcError, ConnectionError):
                return "(unavailable)", "", ""
        return self._pids.get(pid, ("(unavailable)", "", ""))

    def gguf_header(self, path):
        return self.client.call("gguf_header", str(path), timeout=60)

    def log_sources(self) -> list[dict]:
        return self.client.call("log_sources", timeout=10)

    def clear_logs(self, sids: list[str]) -> list[str]:
        return self.client.call("clear_logs", list(sids), timeout=30)

    def read_logs(self, requests: list) -> list[dict]:
        return self.client.call("read_logs", [list(r) for r in requests], timeout=30)

    def store(self, kind: str) -> RemoteStore:
        return RemoteStore(self.client, kind)

    def log_file(self, sid: str) -> Path:
        """The service's log, copied here so it can be opened (the newest 4 MB of it)."""
        text = self.client.call("read_log", sid, timeout=30)
        d = STATE_DIR / "remote" / hashlib.sha1(self.host.encode()).hexdigest()[:12]
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{sid}.log"
        path.write_text(text)
        return path

    # --- actions

    def _call_or_raise(self, method: str, *args):
        return self.client.call(method, *args)

    def _background(self, method: str, *args) -> None:
        def run() -> None:
            try:
                self.client.call(method, *args)
            except (RpcError, ConnectionError) as e:
                self._event("error", f"{self.host}: {e}")

        threading.Thread(target=run, daemon=True).start()

    def start_service(self, sid: str) -> None:
        self.client.call("start_service", sid)

    def stop_service(self, sid: str) -> None:
        self._background("stop_service", sid)

    def restart_service(self, sid: str) -> None:
        self._background("restart_service", sid)

    def kill_service(self, sid: str) -> None:
        self._background("kill_service", sid)

    def unload(self, sid: str, force: bool) -> None:
        self._background("unload", sid, force)

    def force_load(self, sid: str, model: str | None) -> None:
        self._background("force_load", sid, model)

    def switch_compositor(self, target: str, reason: str = "manual") -> None:
        pass  # desktop only

    def kill_pid(self, pid: int, force: bool) -> None:
        try:
            self.client.call("kill_pid", pid, force)
        except RpcError as e:
            raise PermissionError(str(e)) from None

    def restart_worker(self) -> None:
        self.client.call("restart_worker", timeout=10)

    def stop_worker(self) -> None:
        self.client.call("stop_worker", timeout=10)

    def apply_config(self, config: Config) -> None:
        self.client.call("set_config", config)
        self.config = config


# ----- the app -----------------------------------------------------------------------------------


def main_remote(target: str, remote_socket: str | None = None) -> int:
    import signal
    import sys

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

    from . import desktop
    from .__main__ import single_instance, teardown
    from .tray import Tray

    app = QApplication(sys.argv)
    app.setApplicationName(f"VRAM Orchestrator ({target})")
    app.setDesktopFileName(desktop.APP_ID)
    app.setWindowIcon(QIcon(str(desktop.ICON)))
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    title = f"VRAM Orchestrator — {target}"

    lock = single_instance(f"remote-{hashlib.sha1(target.encode()).hexdigest()[:12]}.lock")
    if lock is None:
        QMessageBox.information(None, title, f"A VRAM Orchestrator window for {target} is already open.")
        return 1
    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, title, "No system tray is available.")
        return 1
    tunnel = SshTunnel(target, remote_socket)
    try:
        tunnel.start()
        client = ControlClient(tunnel.local_path)
        hello = client.call("hello")
    except (TunnelError, ConnectionError, RpcError, OSError) as e:
        tunnel.close()
        QMessageBox.critical(None, title, f"Could not connect to {target}:\n\n{e}")
        return 1
    if hello.get("protocol") != control.PROTOCOL:
        tunnel.close()
        QMessageBox.critical(
            None, title,
            f"The orchestrator on {target} speaks version {hello.get('protocol')} of the control API, this one "
            f"{control.PROTOCOL}. Update both to the same version.",
        )
        return 1
    orch = RemoteOrchestrator(target, client, tunnel, hello)
    tray = Tray(app, orch, orch.config, orch.apply_config)
    orch.start()
    wake = QTimer()
    wake.timeout.connect(lambda: None)  # lets Python handle SIGINT while Qt's loop runs
    wake.start(500)
    log.info("Connected to %s (%s)", target, hello.get("host"))
    code = app.exec()
    orch.shutdown()
    teardown(app, tray, wake)
    return code
