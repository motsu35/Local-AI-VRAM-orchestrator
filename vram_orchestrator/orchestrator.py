"""Ties together the scheduler, GPU monitor, process manager and service adapters."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import dataclass

from .adapters import Adapter, AdapterError, LlamaAdapter, PollResult, make_adapter
from .config import Config, ServiceConfig
from .gpu import Gpu
from .processes import ManagedProcess, ProcStatus, port_open
from .proxy import ProxyManager, parse_listen
from .scheduler import MiB, Decision, Load, Scheduler, Unload

log = logging.getLogger(__name__)

# Used when a plugin cannot tell how much it needs (e.g. an unparseable GGUF).
FALLBACK_REQUEST = 4 * 1024 * MiB
# How long a connection to an on-demand service waits for it to start.
ON_DEMAND_START_TIMEOUT = 120.0


@dataclass
class Event:
    level: str  # info | warning | error
    message: str


class Orchestrator:
    def __init__(self, config: Config):
        self.lock = threading.RLock()
        self.config = config
        self.gpu = Gpu(config.general.gpu_index)
        self.scheduler = Scheduler()
        self.procs: dict[str, ManagedProcess] = {}
        self.adapters: dict[str, Adapter] = {}
        self.proc_status: dict[str, ProcStatus] = {}
        self.poll_results: dict[str, PollResult] = {}
        self.events: list[Event] = []
        self._stop = threading.Event()
        self._tick_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._start_locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._up_since: dict[str, float] = {}
        self.proxy = ProxyManager(self.ensure_running, lambda msg: self.notify("error", msg))
        self.apply_config(config)

    # ----- configuration ----------------------------------------------------------------

    def apply_config(self, config: Config) -> None:
        with self.lock:
            self.config = config
            g = config.general
            self.scheduler.safety_margin = g.safety_margin_mb * MiB
            self.scheduler.starvation_seconds = g.starvation_seconds
            services = [s for s in config.services if s.enabled]
            for sid in list(self.procs):
                if not config.service(sid) or not config.service(sid).enabled:
                    self.procs.pop(sid)
                    self.adapters.pop(sid, None)
            for svc in services:
                if sid_proc := self.procs.get(svc.id):
                    sid_proc.cfg = svc
                else:
                    self.procs[svc.id] = ManagedProcess(svc)
                adapter = self.adapters.get(svc.id)
                if adapter is None or adapter.cfg.kind != svc.kind or adapter.cfg.url != svc.url:
                    self.adapters[svc.id] = make_adapter(svc)
                else:
                    adapter.cfg = svc
            self.scheduler.set_services(
                {
                    s.id: (s.idle_timeout, self.adapters[s.id].defers_unload)
                    for s in services
                    if s.manages_memory
                }
            )
        wanted = {}
        for s in services:
            if s.on_demand and s.port():
                try:
                    wanted[s.id] = (*parse_listen(s.listen), s.port())
                except ValueError:
                    self.notify("error", f"{s.name}: invalid on-demand address {s.listen!r}")
        self.proxy.sync(wanted)

    def service_configs(self) -> list[ServiceConfig]:
        return [s for s in self.config.services if s.enabled]

    # ----- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        for svc in self.service_configs():
            if svc.autostart:
                try:
                    self.start_service(svc.id)
                except Exception as e:  # noqa: BLE001 - report any launch failure to the user
                    self.notify("error", f"Could not start {svc.name}: {e}")
        self._thread = threading.Thread(target=self._loop, name="orchestrator", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self.proxy.shutdown()
        if self.config.general.stop_services_on_quit:
            for sid in list(self.procs):
                self.stop_service(sid)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - the loop must survive anything
                log.exception("tick failed")
            self._stop.wait(self.config.general.poll_interval)

    def tick(self) -> None:
        with self._tick_lock:
            self._tick()

    def _tick(self) -> None:
        now = time.monotonic()
        snap = self.gpu.snapshot()
        observed = []
        for sid, proc in list(self.procs.items()):
            st = proc.status()
            self.proc_status[sid] = st
            if proc.crashed is not None:
                self.notify("warning", f"{proc.cfg.name} exited unexpectedly (code {proc.crashed}); see {proc.log_path}")
                proc.crashed = None
            if proc.stuck(self.config.general.stop_timeout):
                self.notify("warning", f"{proc.cfg.name} has not stopped yet; use Force stop from the tray")
                proc.stop_requested_at = time.monotonic()  # re-arm instead of repeating every tick
            if proc.cfg.on_demand:
                self._stop_if_idle(proc, st, now)
            if not proc.cfg.manages_memory:
                continue
            usage = sum(snap.per_pid.get(p, 0) for p in st.pids)
            result = PollResult()
            if st.reachable:
                try:
                    result = self.adapters[sid].poll()
                except AdapterError as e:
                    log.debug("poll %s: %s", sid, e)
            self.poll_results[sid] = result
            observed.append((sid, st.state != "stopped", usage, result.busy))

        with self.lock:
            self.scheduler.observe_gpu(snap.available, snap.total, snap.free)
            for sid, running, usage, busy in observed:
                self.scheduler.observe_service(sid, running, usage, busy, now)
                if sid in self.scheduler.services:
                    adapter = self.adapters[sid]
                    adapter.observe_usage(self.scheduler.services[sid].held, busy)
                    # A model swap may not grow usage, so confirm llama loads by status instead.
                    if isinstance(adapter, LlamaAdapter) and any(
                        r.service == sid and adapter.is_loaded(r.model) for r in self.scheduler.reservations
                    ):
                        self.scheduler.confirm_loaded(sid)
            actions = self.scheduler.tick(now)
        for action in actions:
            threading.Thread(target=self._execute, args=(action,), daemon=True).start()

    def _stop_if_idle(self, proc: ManagedProcess, st: ProcStatus, now: float) -> None:
        sid = proc.cfg.id
        if st.state not in ("running", "external"):
            self._up_since.pop(sid, None)
            return
        up_since = self._up_since.setdefault(sid, now)
        stats = self.proxy.stats(sid)
        if stats is None or proc.cfg.idle_timeout <= 0:
            return
        _connections, last_traffic = stats
        if now - max(last_traffic, up_since) >= proc.cfg.idle_timeout:
            log.info("Stopping %s: no traffic for %ds", proc.cfg.name, proc.cfg.idle_timeout)
            proc.stop()

    def ensure_running(self, sid: str) -> bool:
        """Called by the proxy for each new connection: start the service if needed and
        block until its internal port accepts connections."""
        proc = self.procs.get(sid)
        if proc is None:
            return False
        port = proc.cfg.port()
        deadline = time.monotonic() + ON_DEMAND_START_TIMEOUT
        with self._start_locks[sid]:
            # An idle stop may be in progress; let it finish before starting again.
            while proc.status().state == "stopping" and time.monotonic() < deadline:
                time.sleep(0.2)
            if port_open(port):
                return True
            if not proc.is_up():
                log.info("Starting %s on demand", proc.cfg.name)
                try:
                    proc.start()
                except Exception as e:  # noqa: BLE001 - report any launch failure to the user
                    self.notify("error", f"Could not start {proc.cfg.name}: {e}")
                    return False
                self._up_since[sid] = time.monotonic()
            while time.monotonic() < deadline:
                if port_open(port):
                    return True
                if not proc.is_up():
                    self.notify("error", f"{proc.cfg.name} exited while starting; see {proc.log_path}")
                    return False
                time.sleep(0.2)
        self.notify("error", f"{proc.cfg.name} did not start within {ON_DEMAND_START_TIMEOUT:.0f}s")
        return False

    def _execute(self, action) -> None:
        adapter = self.adapters.get(action.service)
        if adapter is None:
            return
        try:
            if isinstance(action, Unload):
                verb = "Force unloading" if action.force else "Unloading"
                log.info("%s %s (%s)", verb, adapter.cfg.name, action.reason)
                adapter.unload(action.force)
            elif isinstance(action, Load):
                log.info("Loading %s on %s", action.model, adapter.cfg.name)
                adapter.load(action.model)
        except AdapterError as e:
            self.notify("error", f"{adapter.cfg.name}: {e}")

    def notify(self, level: str, message: str) -> None:
        log.log(logging.getLevelName(level.upper()), message)
        with self.lock:
            self.events.append(Event(level, message))

    def drain_events(self) -> list[Event]:
        with self.lock:
            events, self.events = self.events, []
        return events

    # ----- plugin API -------------------------------------------------------------------

    def request(self, sid: str, model: str, nbytes: int | None) -> Decision:
        adapter = self.adapters.get(sid)
        if adapter is None or not adapter.cfg.manages_memory:
            return Decision("unmanaged", message=f"{sid!r} is not a memory-managed service")
        if isinstance(adapter, LlamaAdapter):
            # HTTP calls happen outside the lock.
            if not adapter.is_known(model):
                return Decision("unmanaged", message=f"{model!r} is not served by {adapter.cfg.name}")
            with self.lock:
                state = self.scheduler.services.get(sid)
                if adapter.is_loaded(model) and state is not None and state.unload is None:
                    self.scheduler.activity(sid, time.monotonic())
                    return Decision("granted")
            nbytes = adapter.estimate(model)
        with self.lock:
            return self.scheduler.request(sid, model or "", nbytes or FALLBACK_REQUEST, time.monotonic())

    def loaded(self, sid: str) -> None:
        with self.lock:
            self.scheduler.confirm_loaded(sid)

    def activity(self, sid: str) -> None:
        with self.lock:
            self.scheduler.activity(sid, time.monotonic())

    def release(self, sid: str) -> None:
        with self.lock:
            self.scheduler.release(sid, time.monotonic())

    # ----- user actions (tray) ---------------------------------------------------------

    def start_service(self, sid: str) -> None:
        self.procs[sid].start()

    def stop_service(self, sid: str) -> None:
        self.procs[sid].stop()

    def kill_service(self, sid: str) -> None:
        self.procs[sid].kill()

    def restart_service(self, sid: str) -> None:
        """Normal stop, wait for it to finish, then start again. Blocks; call from a thread."""
        proc = self.procs[sid]
        if proc.is_up():
            proc.stop()
            deadline = time.monotonic() + self.config.general.stop_timeout
            while proc.is_up():
                if time.monotonic() > deadline:
                    self.notify("error", f"{proc.cfg.name} did not stop; not restarting. Use Force stop.")
                    return
                time.sleep(0.25)
        try:
            proc.start()
        except Exception as e:  # noqa: BLE001 - report any launch failure
            self.notify("error", f"{proc.cfg.name} failed to start: {e}")
        self.tick_soon()

    def unload(self, sid: str, force: bool) -> None:
        with self.lock:
            self.scheduler.request_unload(sid, force, reason="force unload" if force else "manual unload")
        self.tick_soon()

    def force_load(self, sid: str, model: str | None) -> None:
        nbytes = 0
        adapter = self.adapters.get(sid)
        if model and adapter is not None:
            nbytes = adapter.estimate(model) or FALLBACK_REQUEST
        with self.lock:
            self.scheduler.force_load(sid, model, nbytes, time.monotonic())
        self.tick_soon()

    def tick_soon(self) -> None:
        threading.Thread(target=self.tick, daemon=True).start()

    def models(self, sid: str) -> list[str]:
        adapter = self.adapters.get(sid)
        return adapter.models() if adapter else []

    # ----- reporting --------------------------------------------------------------------

    def status(self) -> dict:
        with self.lock:
            sched = self.scheduler.status(time.monotonic())
        services = []
        for svc in self.service_configs():
            st = self.proc_status.get(svc.id)
            entry = {
                "id": svc.id,
                "name": svc.name,
                "kind": svc.kind,
                "url": svc.url,
                "state": st.state if st else "unknown",
                "stuck": self.procs[svc.id].stuck(self.config.general.stop_timeout) if svc.id in self.procs else False,
                "log": str(self.procs[svc.id].log_path) if svc.id in self.procs else "",
                "detail": self.poll_results.get(svc.id, PollResult()).detail,
                "on_demand": svc.listen if svc.on_demand else "",
            }
            if svc.on_demand and (stats := self.proxy.stats(svc.id)):
                entry["connections"] = stats[0]
            entry.update(sched["services"].get(svc.id, {}))
            services.append(entry)
        return {"gpu": {**sched["gpu"], "name": self.gpu.name}, "services": services, "queue": sched["queue"]}
