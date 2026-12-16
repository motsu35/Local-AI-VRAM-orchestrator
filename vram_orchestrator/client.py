"""The GUI's one way to an orchestrator: the control API (control.py).

The tray and Settings hold an OrchestratorClient, never an Orchestrator. It reaches a
ControlService through a transport:

- InProcess: the desktop app, whose orchestrator runs in the same process. Every call and answer
  still passes through the JSON codec, so what works on a desktop works over the network.
- SocketTransport: a headless orchestrator's control socket, forwarded over SSH (remote.py).

A background thread polls a snapshot four times a second into caches, so drawing never waits for
a call. The calls themselves block: the GUI makes the slow ones from a background thread.

Every @api call of ControlService is a method here with the same name (forwarded); the few
below that do more (cache, adapt errors) are written out. What a GUI part may use of this class
is the View protocol; a test checks that the GUI uses nothing else and that this class has it all.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

from . import control
from .background import background
from .config import STATE_DIR, Config, ServiceConfig
from .control import CALLS, Feature, RpcError
from .events import Event, EventLevel
from .processes import ProcState
from .updater import UpdateStatus

log = logging.getLogger(__name__)

POLL_INTERVAL = 0.25
KEEP = 300.0  # seconds of timeline kept here, as by the orchestrator
DESKTOP_ONLY = "This feature is intended for desktop use only (not for an orchestrator on another machine)."


# ----- transports --------------------------------------------------------------------------------


class Transport(Protocol):
    offset: float  # the orchestrator's monotonic clock minus this process's

    def call(self, method: str, *args, timeout: float = control.CALL_TIMEOUT): ...

    def reset(self) -> None:
        """Forget what was learnt of the orchestrator's clock (it restarted)."""


class InProcess:
    """Calls a ControlService in this process, through the codec both ways."""

    offset = 0.0

    def reset(self) -> None:
        pass  # the same clock

    def __init__(self, service: control.ControlService):
        control._register_defaults()
        self.service = service

    def call(self, method: str, *args, timeout: float = control.CALL_TIMEOUT):
        args = control.loads(control.dumps(list(args)))
        result = self.service.dispatch(method, args)  # RpcError passes through as over the socket
        return control.loads(control.dumps(result))


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


class SocketTransport:
    """Calls over a control socket, and keeps the offset between the two machines' clocks."""

    def __init__(self, path: Path | str):
        control._register_defaults()
        self.path = str(path)
        self.offset = 0.0
        self._samples: deque[tuple[float, float]] = deque(maxlen=20)  # (round trip, offset)

    def reset(self) -> None:
        self._samples.clear()
        self.offset = 0.0

    def call(self, method: str, *args, timeout: float = control.CALL_TIMEOUT):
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


# ----- what the GUI reads, kept from the snapshots ------------------------------------------------


@dataclass
class ProcView:
    cfg: ServiceConfig
    up: bool
    external: bool  # started elsewhere (adopted)

    def is_up(self) -> bool:
        return self.up


class TimelineView:
    def __init__(self, client: OrchestratorClient):
        self._client = client
        self.samples: deque = deque()
        self.limits = None
        self.held = False
        self._hold = False

    def window(self, start: float, end: float) -> list:
        with self._client._lock:  # the poller appends meanwhile
            samples = list(self.samples)
        return [s for s in samples if start <= s.t <= end]

    @property
    def hold(self) -> bool:
        return self._hold

    @hold.setter
    def hold(self, on: bool) -> None:
        if bool(on) != self._hold:
            self._hold = bool(on)
            self._client.in_background("set_hold", bool(on))

    def _add(self, samples: list, now: float) -> None:
        self.samples.extend(samples)
        while self.samples and self.samples[0].t < now - KEEP and not self._hold:
            self.samples.popleft()

    @property
    def last_t(self) -> float:
        return self.samples[-1].t if self.samples else float("-inf")


class ProfilerView:
    """The CUDA profiler as the orchestrator last reported it; its actions are calls."""

    def __init__(self, client: OrchestratorClient):
        self._client = client
        self.available = False
        self.state = "idle"
        self.recording = None
        self.recording_since = None
        self.auto = None
        self.auto_started = False
        self.message = ""
        self.version = -1
        self.captures: dict = {}
        self._attached: dict = {}
        self._wanted: dict = {}

    def _update(self, d: dict) -> None:
        self.available = d["available"]
        self.state, self.recording, self.recording_since = d["state"], d["recording"], d["recording_since"]
        self.auto, self.auto_started, self.message = d["auto"], d["auto_started"], d["message"]
        self._attached, self._wanted = d["attached"], d["wanted"]
        if "captures" in d:
            self.captures = d["captures"]
            self.version = d["version"]

    def attached(self, sid: str) -> bool:
        return self._attached.get(sid, False)

    def wanted(self, sid: str) -> bool:
        return self._wanted.get(sid, False)

    def set_profiled(self, sid: str, on: bool) -> None:
        self._client.call("profiler_set_profiled", sid, on)

    def start(self, sid: str) -> None:
        self._client.in_background("profiler_start", sid)

    def stop(self) -> None:
        self._client.in_background("profiler_stop")

    def set_auto(self, sid: str | None) -> None:
        self.auto = sid
        self._client.in_background("profiler_set_auto", sid)

    def clear(self, sid: str) -> None:
        self.captures.pop(sid, None)
        self._client.in_background("profiler_clear", sid)


class CountersView:
    """The GPU counter helper as the orchestrator last reported it; its actions are calls."""

    def __init__(self, client: OrchestratorClient):
        self._client = client
        self.available = False
        self.state = "off"
        self.auto = False
        self.recording_since = None
        self.message = ""
        self.version = -1
        self.captures: list = []
        self._missing = ""

    def _update(self, d: dict) -> None:
        self.available, self.state, self.auto = d["available"], d["state"], d["auto"]
        self.recording_since, self.message = d["recording_since"], d["message"]
        self._missing = DESKTOP_ONLY if d["missing"] == "desktop" else d["missing"]
        if "captures" in d:
            self.captures = d["captures"]
            self.version = d["version"]

    def missing(self) -> str:
        return self._missing

    def capture_at(self, t: float):
        for cap in reversed(self.captures):
            if cap.start <= t <= cap.end:
                return cap
        return None

    def start_helper(self) -> None:
        self._client.in_background("counters_start_helper")

    def stop_helper(self) -> None:
        self._client.in_background("counters_stop_helper")

    def start(self) -> None:
        self._client.in_background("counters_start")

    def stop(self) -> None:
        self._client.in_background("counters_stop")

    def set_auto(self, on: bool) -> None:
        self.auto = bool(on)
        self._client.in_background("counters_set_auto", bool(on))


class Remote:
    """An object the orchestrator keeps per tool (a presets store, ...): each of its calls (`calls`:
    name -> seconds to wait) goes over the control API as <family>.<kind>.<call>. A refusal, or a lost
    connection, is a StoreError."""

    def __init__(self, client: OrchestratorClient, family: str, kind: str, calls: dict[str, float]):
        self._client = client
        self._prefix = f"{family}.{kind}"
        self._calls = calls

    def __getattr__(self, name: str):
        from .presets_store import StoreError

        if name.startswith("_") or name not in self._calls:
            raise AttributeError(name)

        def call(*args):
            try:
                return self._client.call(f"{self._prefix}.{name}", *args, timeout=self._calls[name])
            except (RpcError, ConnectionError) as e:
                raise StoreError(str(e)) from None

        return call


def remote_store(client: OrchestratorClient, kind: str) -> Remote:
    """The presets store for `kind` in the orchestrator `client` reaches (presets_store.Store)."""
    from .presets_store import STORES

    return Remote(client, "store", kind, STORES[kind].REMOTE)


def remote_manager(client: OrchestratorClient, kind: str) -> Remote:
    """The model manager for `kind` in the orchestrator `client` reaches (model_manager.ModelManager)."""
    from .model_manager import manager_classes

    return Remote(client, "models", kind, next(m.REMOTE for m in manager_classes() if m.KIND == kind))


# ----- the client ----------------------------------------------------------------------------------


class View(Protocol):
    """What the GUI parts (tray, Settings and its tabs) may use of an orchestrator. A test checks
    that they use nothing else, and that OrchestratorClient offers all of it."""

    config: Config
    host: str
    browser_host: str
    local: bool
    headless: bool
    connected: bool
    timeline: TimelineView
    profiler: ProfilerView
    gpu_counters: CountersView
    gpu: SimpleNamespace
    perf: SimpleNamespace
    procs: dict[str, ProcView]
    proc_status: dict
    file_versions: dict[str, int]
    update: UpdateStatus

    def supports(self, feature: Feature) -> bool: ...
    def in_background(self, method: str, *args) -> None: ...
    def monotonic(self) -> float: ...
    def status(self) -> dict: ...
    def drain_events(self) -> list: ...
    def service_configs(self) -> list[ServiceConfig]: ...
    def store(self, kind: str) -> Remote: ...
    def manager(self, kind: str) -> Remote: ...
    def apply_config(self, config: Config) -> None: ...
    def rss(self, pids) -> int: ...
    def log_file(self, sid: str) -> Path: ...
    # and every control.CALLS method, forwarded


class OrchestratorClient:
    def __init__(self, transport: Transport, hello: dict, target: str = "", tunnel=None):
        """`target`: the [user@]host of a remote orchestrator ("" on this machine)."""
        self.transport = transport
        self.tunnel = tunnel
        self.local = not target
        self.host = target
        self.instance = hello.get("instance")  # the run of the orchestrator this client follows
        self.headless = bool(hello.get("headless"))
        self.server_host = hello.get("host", target)
        self.features = frozenset(Feature(f) for f in hello.get("features", ()))
        # Services' pages open here at the orchestrator's address (their URLs say 127.0.0.1).
        self.browser_host = "" if self.local else (tunnel.hostname() if tunnel is not None else target.rsplit("@", 1)[-1])
        self.config: Config = hello["config"]
        self.connected = True
        self.error = ""
        self.timeline = TimelineView(self)
        self.profiler = ProfilerView(self)
        self.gpu_counters = CountersView(self)
        self.gpu = SimpleNamespace(name="GPU", snapshot=lambda: self._gpu)
        self.perf = SimpleNamespace(calls=lambda: self._calls, context=lambda sid: self._context.get(sid, (None, None)),
                                    current_model=lambda sid: self._model.get(sid, ""))
        self.proc_status: dict = {}
        self.procs: dict[str, ProcView] = {}
        self.file_versions: dict[str, int] = {}
        self.update = UpdateStatus()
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

    @classmethod
    def in_process(cls, service: control.ControlService) -> OrchestratorClient:
        transport = InProcess(service)
        return cls(transport, transport.call("hello"))

    def supports(self, feature: Feature) -> bool:
        return feature in self.features

    # --- calls

    def call(self, method: str, *args, timeout: float | None = None):
        return self.transport.call(method, *args, timeout=timeout or CALLS.get(method, control.CALL_TIMEOUT))

    def in_background(self, method: str, *args) -> None:
        """A call whose failure becomes a tray notification instead of an exception."""

        def run() -> None:
            try:
                self.call(method, *args)
            except (RpcError, ConnectionError) as e:
                self._event(EventLevel.ERROR, f"{self.host or 'Orchestrator'}: {e}")

        background(run, name=f"call-{method}")

    # --- polling

    def start(self) -> None:
        self._thread = background(self._loop, name="client-poll")

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        if self.tunnel is not None:
            self.tunnel.close()

    def _loop(self) -> None:
        from .remote import TunnelError

        retry_at = 0.0
        while not self._stop.wait(POLL_INTERVAL):
            if not self.connected and time.monotonic() < retry_at:
                continue
            try:
                if not self.connected:
                    if self.tunnel is not None:
                        self.tunnel.start()  # again, after the connection dropped
                    # The clocks may have drifted apart meanwhile (this machine asleep, its clock
                    # stopped): measure their offset afresh rather than trust the old round trips.
                    self.transport.reset()
                self.poll()
                if not self.connected:
                    self.connected, self.error = True, ""
                    self._event(EventLevel.SUCCESS, f"Connected to {self.host} again.")
            except (ConnectionError, TunnelError, RpcError, OSError, ValueError) as e:
                if self.connected:
                    self._event(EventLevel.WARNING, f"Lost the connection to {self.host or 'the orchestrator'}: {e}")
                    log.warning("Lost %s: %s", self.host or "the orchestrator", e)
                self.connected, self.error = False, str(e)
                retry_at = time.monotonic() + 3.0
                if self.tunnel is not None and not self.tunnel.alive():
                    self.tunnel.close()

    def poll(self) -> None:
        snap = self.call("snapshot", self.timeline.last_t, self.profiler.version, self.gpu_counters.version)
        if snap.get("instance") != self.instance:  # it restarted: start over with the new one
            self._new_instance()
            snap = self.call("snapshot", self.timeline.last_t, self.profiler.version, self.gpu_counters.version)
        with self._lock:
            self._status = snap["status"]
            self._events += [(e.level, e.message) for e in snap["events"]]
            self.timeline._add(snap["samples"], self.monotonic())
            self.timeline.limits = snap["limits"]
            self.timeline.held = snap["held"]
            self.proc_status = snap["proc_status"]
            self.config = snap["config"]
            cfgs = {s.id: s for s in self.config.services}
            self.procs = {sid: ProcView(cfgs[sid], p["up"], p["external"])
                          for sid, p in snap["procs"].items() if sid in cfgs}
            self._gpu = snap["gpu"]
            self.gpu.name = snap["gpu_name"]
            self._calls = snap["perf_calls"]
            self._context = snap["perf_context"]
            self._model = snap["perf_model"]
            self._rss = snap["rss"]
            self.profiler._update(snap["profiler"])
            self.gpu_counters._update(snap["counters"])
            self.file_versions = snap["file_versions"]
            self.update = snap["update"]

    def _new_instance(self) -> None:
        """The orchestrator restarted (or its machine did): what was kept of the old run is
        forgotten. Its timeline samples carry the old clock, which a rebooted machine starts again
        from near zero; asking for samples after the last old one would never get any."""
        hello = self.call("hello")
        if hello.get("protocol") != control.PROTOCOL:
            raise RpcError(f"the orchestrator there now speaks version {hello.get('protocol')} of the control API, "
                           f"this one {control.PROTOCOL}; update both to the same version")
        self.transport.reset()
        with self._lock:
            self.instance = hello.get("instance")
            self.features = frozenset(Feature(f) for f in hello.get("features", ()))
            self.headless = bool(hello.get("headless"))
            self.timeline.samples.clear()
            self.profiler.version, self.profiler.captures = -1, {}
            self.gpu_counters.version, self.gpu_counters.captures = -1, []
            self._pids.clear()
        if self.timeline.hold:  # a paused graph keeps the new run's history too
            self.in_background("set_hold", True)
        log.info("%s restarted: following its new run", self.host or "The orchestrator")

    def _event(self, level: str, message: str) -> None:
        with self._lock:
            self._events.append((level, message))

    # --- what the GUI reads

    def monotonic(self) -> float:
        """The orchestrator's clock (its timeline and profiler are stamped with it)."""
        return time.monotonic() + self.transport.offset

    def status(self) -> dict:
        with self._lock:
            status = dict(self._status) if self._status else {
                "gpu": {"available": False, "total": 0, "free": 0, "name": ""}, "queue": [], "services": [],
            }
        if not self.local:
            status["remote"] = {"host": self.host, "connected": self.connected, "error": self.error}
        if not self.connected:
            status["services"] = [{**s, "state": ProcState.UNKNOWN} for s in status["services"]]
        return status

    def drain_events(self) -> list:
        with self._lock:
            events, self._events = self._events, []
        return [Event(level, message) for level, message in events]

    def service_configs(self) -> list[ServiceConfig]:
        return [s for s in self.config.services if s.enabled]

    def rss(self, pids) -> int:
        for sid, st in self.proc_status.items():
            if set(st.pids) == set(pids):
                return self._rss.get(sid, 0)
        return 0

    def store(self, kind: str) -> Remote:
        return remote_store(self, kind)

    def manager(self, kind: str) -> Remote:
        return remote_manager(self, kind)

    def apply_config(self, config: Config) -> None:
        """Save and apply a changed config (Settings → OK)."""
        self.call("set_config", config)
        self.config = config

    # --- calls that do more than forward

    def models(self, sid: str) -> list[str]:
        try:
            return self.call("models", sid)
        except (RpcError, ConnectionError) as e:
            log.warning("Could not list the models of %s: %s", sid, e)
            return []

    def process_info(self, pid: int) -> tuple[str, str, str]:
        if pid not in self._pids:
            try:
                self._pids.update(self.call("process_info", [pid]))
            except (RpcError, ConnectionError):
                return "(unavailable)", "", ""
        return self._pids.get(pid, ("(unavailable)", "", ""))

    def kill_pid(self, pid: int, force: bool) -> None:
        try:
            self.call("kill_pid", pid, force)
        except RpcError as e:
            raise PermissionError(str(e)) from None

    def log_file(self, sid: str) -> Path:
        """A file here with the service's log, to open: the log itself on this machine, else a copy
        of its newest 4 MB."""
        if self.local:
            return self.call("log_path", sid)
        text = self.call("read_log", sid)
        d = STATE_DIR / "remote" / hashlib.sha1(self.host.encode()).hexdigest()[:12]
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{sid}.log"
        path.write_text(text)
        return path


def _forward(name: str):
    def call(self, *args):
        return self.call(name, *args)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = getattr(control.ControlService, name).__doc__
    return call


# Every other call is forwarded as it is: a call added to ControlService is here too.
for _name in CALLS:
    if not hasattr(OrchestratorClient, _name):
        setattr(OrchestratorClient, _name, _forward(_name))
