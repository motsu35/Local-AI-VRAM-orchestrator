"""Ties together the scheduler, GPU monitor, process manager and service adapters."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from pathlib import Path

from . import compositor, processes
from .adapters import Adapter, AdapterError, PollResult, RouterAdapter, make_adapter
from .background import background
from .benchmarks.framework import suite as bench_suite
from .config import Config, ServiceConfig, ServiceKind, expand
from .config_history import ConfigTracker
from .cuda_profiler import CudaProfiler
from .events import LOG_LEVEL, Event, EventLevel
from .gpu import Gpu
from .gpu_counters import GpuCounters
from .perf import PerfMonitor
from .processes import (
    ManagedProcess,
    ProcState,
    ProcStatus,
    describe_address,
    describe_addresses,
    listening,
    listening_sockets,
)
from .proxy import ProxyManager, Route, RouteKind
from .request_log import RequestLog
from .scheduler import RESERVATION_TTL, Decision, Load, MiB, Scheduler, Unload
from .timeline import TimelineRecorder
from .updater import Updater
from .watch import Changed, Watcher

log = logging.getLogger(__name__)

# Used when a plugin cannot tell how much it needs (e.g. an unparseable GGUF).
FALLBACK_REQUEST = 4 * 1024 * MiB
# How long a connection to an on-demand service waits for it to start.
ON_DEMAND_START_TIMEOUT = 120.0
# How often the compositing GPU is read again (it can change outside the orchestrator).
COMPOSITOR_REFRESH = 10.0
MAX_EVENTS = 100


# A router that has not answered at its URL this long after it was started does not answer there.
STARTING_TOO_LONG = 120.0


class Orchestrator:
    # The GUI talks to this object; remote.RemoteOrchestrator stands in for it when the
    # orchestrator runs on another machine.
    remote = False
    host = ""

    def __init__(self, config: Config, headless: bool = False, config_path: Path | None = None):
        self.lock = threading.RLock()
        self.config = config
        self.config_path = config_path  # the config.toml to follow (None: changes are not followed)
        # Headless (a daemon, no desktop): no compositor switching, and its services stop with it.
        self.headless = headless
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
        self.addresses: dict[str, str] = {}  # sid -> where it listens, e.g. "lo:8188"
        self.proxy = ProxyManager(self)  # on-demand starts and the VRAM gate proxy
        self.request_log = RequestLog(processes.LOG_DIR)  # the requests through the gate proxies
        self._run_pid: dict[str, int] = {}  # the process each service was last seen running as
        # KWin compositing GPU (kwin-gpuswitch); None when kwin-gpu is not installed.
        self.compositor_available = not headless and compositor.available()
        self.compositor: compositor.CompositorStatus | None = None
        self.compositor_error = ""
        self.compositor_switching: str | None = None
        self._compositor_lock = threading.Lock()
        self._compositor_read_at = 0.0
        self._auto_switch = compositor.AutoSwitch()
        # Generation speed and recent requests, read from the services' console output.
        self.perf = PerfMonitor()
        # The versions the model configs go through, and how fast each ran (config_history.py).
        self.tracker = ConfigTracker(self)
        self.perf.on_call = self.tracker.finished
        # Gating state per service, written to its log only when it changes.
        self._gate: dict[str, str] = {}
        self._granted_at: dict[str, float] = {}
        self._was_loaded: dict[str, bool] = {}
        self.updater = Updater(self)  # new versions of the orchestrator itself
        self.benchmarks = bench_suite.Suite(self)  # Performance → Benchmarks
        self.apply_config(config)
        # What each service is doing, ten times a second (Performance → Timeline).
        self.timeline = TimelineRecorder(self)
        # CUDA traces of a service run under Nsight Systems (Performance → Timeline).
        self.profiler = CudaProfiler(self)
        # Whole-GPU hardware counters through the root helper, started by the user.
        self.gpu_counters = GpuCounters(self)
        # Files changed outside the orchestrator: config.toml, the presets, models (watch.py).
        # file_versions counts changes per kind (watch.Changed) for the GUI.
        self.file_versions: dict[str, int] = defaultdict(int)
        self.watcher = Watcher(self._files_changed)
        self._watching = False
        self._restarts_pending: set[str] = set()
        self._ungated_why: dict[str, str] = {}  # service -> why its requests are not gated (said once)

    # ----- configuration ----------------------------------------------------------------

    def apply_config(self, config: Config) -> None:
        with self.lock:
            self.config = config
            g = config.general
            # Flags or the master switch may have changed: look at the running services afresh.
            self._auto_switch.reset()
            self.scheduler.safety_margin = g.safety_margin_mb * MiB
            self.scheduler.starvation_seconds = g.starvation_seconds
            self.scheduler.follow_up_seconds, self.scheduler.follow_up_cap = g.scheduler_follow_ups()
            services = [s for s in config.services if s.enabled]
            for sid in list(self.procs):
                if not config.service(sid) or not config.service(sid).enabled:
                    self.procs.pop(sid)
                    if (gone := self.adapters.pop(sid, None)) is not None:
                        gone.close()
            self.perf.configure({s.id: (s.kind, s.name) for s in services})
            for svc in services:
                if sid_proc := self.procs.get(svc.id):
                    sid_proc.cfg = svc
                else:
                    self.procs[svc.id] = ManagedProcess(svc)
                proc = self.procs[svc.id]
                proc.api_url = g.api_url()
                proc.log.full = g.full_tool_logs
                proc.log.on_line = lambda line, sid=svc.id: self.perf.feed(sid, line)
                adapter = self.adapters.get(svc.id)
                if adapter is None or adapter.cfg.kind != svc.kind or adapter.cfg.url != svc.url:
                    if adapter is not None:
                        adapter.close()
                    self.adapters[svc.id] = make_adapter(svc)
                else:
                    adapter.cfg = svc
            self.scheduler.set_services(
                {
                    s.id: (s.idle_timeout, self.adapters[s.id].defers_unload)
                    for s in services
                    if s.manages_memory
                } | {bench_suite.SERVICE: (0, False)}  # it asks for the GPU as they do, and never unloads for them
            )
        self.proxy.sync([r for s in services for r in self._routes(s)])
        self.updater.settings_changed()
        if getattr(self, "_watching", False):  # services (and so their folders) may have changed
            self.watcher.set_rules(self.watch_rules())

    def _routes(self, svc: ServiceConfig) -> list[Route]:
        """Where the orchestrator listens for the service (proxy.py): to start it on demand, and
        its VRAM gate proxy. Both forward to its URL."""
        if not svc.port():
            return []
        routes = []
        for kind, what, address in ((RouteKind.ON_DEMAND, "on-demand address", svc.listen_address),
                                    (RouteKind.GATE, "gate proxy address", svc.gate_address)):
            try:
                at = address()
            except ValueError:
                self.notify(EventLevel.ERROR, f"{svc.name}: invalid {what} "
                                              f"{svc.listen if kind is RouteKind.ON_DEMAND else svc.gate_listen!r}")
                continue
            if at is not None:
                routes.append(Route(svc.id, kind, *at, svc.host(), svc.port(), start_first=svc.on_demand))
        return routes

    # ----- files changed outside the orchestrator ------------------------------------------

    def watch_rules(self) -> list:
        """What to watch: config.toml, and each llama.cpp / PolyStrata service's presets and models."""
        from . import presets as P
        from . import strata_presets as S
        from .config import STRATA_PRESETS_PATH
        from .watch import Rule, exactly, models

        rules = []
        if self.config_path is not None:
            rules.append(Rule(self.config_path.parent, Changed.CONFIG, exactly(self.config_path.name)))
        for svc in self.service_configs():
            if svc.kind == ServiceKind.LLAMACPP:
                preset = P.preset_path(svc)
                rules.append(Rule(preset.parent, Changed.LLAMA, exactly(preset.name)))
                if (folder := P.models_dir(svc)) is not None:
                    rules.append(Rule(folder, Changed.LLAMA, models, subfolders=True))
            elif svc.kind == ServiceKind.POLYSTRATA:
                rules.append(Rule(STRATA_PRESETS_PATH.parent, Changed.STRATA, exactly(STRATA_PRESETS_PATH.name)))
                if svc.models_folder:
                    rules.append(Rule(Path(expand(svc.models_folder)), Changed.STRATA, models, subfolders=True))
                folder = S.profiles_dir(svc)
                if folder is None:
                    continue
                rules.append(Rule(folder, Changed.STRATA, lambda n, d: n.startswith("strata-") and n.endswith(".json")
                                  and S.BENCH_TAG not in n))
                model_folders = {p.parent for paths in S.profiles(folder).values() for path in paths
                                 for p in S.model_files(path)}
                rules += [Rule(f, Changed.STRATA, models) for f in sorted(model_folders)]
        return rules

    def _files_changed(self, kinds: set[str]) -> None:
        """On the watcher's thread: follow what changed on disk."""
        log.info("Changed on disk: %s", ", ".join(sorted(kinds)))
        if Changed.CONFIG in kinds and self.config_path is not None:
            self._reload_config()
        if Changed.LLAMA in kinds:
            for svc in self.service_configs():
                if svc.kind == ServiceKind.LLAMACPP:
                    self._reload_llama(svc)
        self.tracker.sync()
        with self.lock:
            for kind in kinds:
                self.file_versions[kind] += 1

    def _reload_config(self) -> None:
        """config.toml was changed by hand (or by another program): apply it, unless it is what
        the orchestrator itself last wrote or applied."""
        try:
            new = Config.load(self.config_path)
        except Exception as e:  # noqa: BLE001 - a half-written or broken file: keep what runs
            self.notify(EventLevel.WARNING, f"{self.config_path.name} changed but could not be read ({e}); "
                                   "the running settings stay")
            return
        if new == self.config:
            return
        self.apply_config(new)
        self.notify(EventLevel.INFO, f"{self.config_path.name} changed on disk: its settings now apply")

    def _reload_llama(self, svc) -> None:
        """Have a running llama-server re-read its models folder and presets (GET /models?reload=1)."""
        if not svc.url or not listening(svc):
            return
        from .adapters import service_json

        try:
            service_json(svc, "GET", svc.url.rstrip("/") + "/models?reload=1", timeout=60)
        except AdapterError as e:
            log.warning("llama.cpp did not reload its models: %s", e)

    def service_configs(self) -> list[ServiceConfig]:
        return [s for s in self.config.services if s.enabled]

    # ----- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        if not self.gpu.snapshot().available:
            self.notify(EventLevel.ERROR, "The GPU cannot be read (NVML): model loads are not gated, nothing is unloaded "
                                 "to make room. Check the NVIDIA driver and the GPU index in Settings → General.")
        for svc in self.service_configs():
            if svc.autostart:
                try:
                    self.start_service(svc.id)
                except Exception as e:  # noqa: BLE001 - report any launch failure to the user
                    self.notify(EventLevel.ERROR, f"Could not start {svc.name}: {e}")
        self.tracker.sync()
        self._thread = background(self._loop, name="orchestrator")
        self.timeline.start()
        self.watcher.set_rules(self.watch_rules())
        self._watching = self.watcher.start()
        self.updater.start()

    def shutdown(self, stop_services: bool = False) -> None:
        """`stop_services`: stop them whatever the settings say (a restart for an update)."""
        self._stop.set()
        self.updater.stop()
        self.benchmarks.shutdown()
        if self._watching:
            self.watcher.stop()
            self._watching = False
        self.timeline.stop()
        for adapter in list(self.adapters.values()):
            adapter.close()
        self.gpu_counters.stop_helper()
        self.proxy.shutdown()
        if stop_services or self.config.general.stop_services_on_quit or self.headless:
            # Only the services this orchestrator started: one started elsewhere (by hand, by
            # another instance) is left alone, whatever listens on its port.
            flagged_up = any(p.cfg.switch_compositor and p.is_up() for p in self.procs.values())
            for proc in list(self.procs.values()):
                proc.stop(own_only=True)
            g = self.config.general
            if flagged_up and g.auto_switch_compositor and g.compositor_discrete_on_exit and self.compositor_available:
                self.switch_compositor(compositor.DISCRETE, "services stopped on quit")

    def wait_stopped(self, timeout: float) -> None:
        """After shutdown(): wait for the services to exit; kill what is still up after `timeout`."""
        deadline = time.monotonic() + timeout
        while any(p.is_up() and p.proc is not None for p in self.procs.values()):
            if time.monotonic() > deadline:
                for sid, p in self.procs.items():
                    if p.is_up() and p.proc is not None:
                        log.warning("%s did not stop in %.0f s; killing it", p.cfg.name, timeout)
                        self.kill_service(sid)
                return
            time.sleep(0.25)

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
        flagged_running: list[str] = []
        sockets = listening_sockets()
        for sid, proc in list(self.procs.items()):
            st = proc.status()
            self.proc_status[sid] = st
            if st.pid is not None and st.pid != self._run_pid.get(sid):  # (re)started, by anyone
                self._run_pid[sid] = st.pid
                self.request_log.new_run(sid)
            self.addresses[sid] = self._address(proc.cfg, st, sockets)
            if proc.crashed is not None:
                self.notify(EventLevel.WARNING, f"{proc.cfg.name} exited unexpectedly (code {proc.crashed}); see {proc.log_path}")
                proc.crashed = None
            if proc.stuck(self.config.general.stop_timeout):
                self.notify(EventLevel.WARNING, f"{proc.cfg.name} has not stopped yet; use Force stop from the tray")
                proc.stop_requested_at = time.monotonic()  # re-arm instead of repeating every tick
            if proc.cfg.on_demand:
                self._stop_if_idle(proc, st, now)
            if proc.cfg.switch_compositor and st.state != ProcState.STOPPED:
                flagged_running.append(proc.cfg.name)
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
            observed.append((sid, st.state != ProcState.STOPPED, usage, result.busy))
            try:
                model = self.adapters[sid].model_name(self.perf.requested_model(sid), result)
            except AdapterError:
                model = ""
            ctx, n_ctx = result.detail.get("ctx"), result.detail.get("n_ctx")
            self.perf.observe(
                sid,
                result.busy,
                model,
                now,
                ctx=ctx if isinstance(ctx, int) else None,
                n_ctx=n_ctx if isinstance(n_ctx, int) else None,
            )

        with self.lock:
            self.scheduler.observe_gpu(snap.available, snap.total, snap.free)
            self._observe_benchmark(snap, now)
            for sid, running, usage, busy in observed:
                self.scheduler.observe_service(sid, running, usage, busy, now)
                if sid in self.scheduler.services:
                    self._check_ungated_load(sid, now)
                    adapter = self.adapters[sid]
                    adapter.observe_usage(self.scheduler.services[sid].held, busy)
                    # A model swap may not grow usage, so confirm router loads by status instead.
                    if isinstance(adapter, RouterAdapter) and any(
                        r.service == sid and adapter.is_loaded(r.model) for r in self.scheduler.reservations
                    ):
                        self.scheduler.confirm_loaded(sid)
            actions = self.scheduler.tick(now)
        for action in actions:
            background(self._execute, action, name=f"action-{action.service}",
                       on_error=lambda e, a=action: self.notify(EventLevel.ERROR, f"{a.service}: {e}"))
        self._compositor_tick(flagged_running, now)

    # ----- the GPU for a benchmark (benchmarks/framework/suite.py) ----------------------------------------

    def _observe_benchmark(self, snap, now: float) -> None:
        run = bench_suite.Suite.current
        usage = sum(snap.per_pid.get(pid, 0) for pid in run.pids()) if run is not None else 0
        self.scheduler.observe_service(bench_suite.SERVICE, run is not None, usage, run is not None, now)

    def take_card(self, run) -> None:
        """Wait, in the queue with the services, until every other model is off the GPU; then nothing
        else is let on it until give_card(). Raises what `run` raises when it is stopped."""
        said = ""
        with self.lock:
            self._observe_benchmark(self.gpu.snapshot(), time.monotonic())
        while True:
            with self.lock:
                whole = self.scheduler.total or FALLBACK_REQUEST
                decision = self.scheduler.request(bench_suite.SERVICE, "", whole, time.monotonic())
                if decision.status == "granted":
                    self.scheduler.exclusive = bench_suite.SERVICE
                    self.scheduler.confirm_loaded(bench_suite.SERVICE)  # it is held by being exclusive
                    return
            if decision.message != said:
                said = decision.message
                run.say(f"Waiting for the GPU: {said}")
            run.wait(decision.retry_after)

    def memory_of(self, pids: set[int]) -> tuple[int, int]:
        """(VRAM, RAM) these processes hold."""
        per_pid = self.gpu.snapshot().per_pid
        return sum(per_pid.get(p, 0) for p in pids), processes.rss(pids)

    def give_card(self) -> None:
        with self.lock:
            self.scheduler.exclusive = None
            self.scheduler.observe_service(bench_suite.SERVICE, False, 0, False, time.monotonic())
            for key in [k for k in self.scheduler.queue if k[0] == bench_suite.SERVICE]:
                del self.scheduler.queue[key]
        self.tick_soon()

    # ----- gating state in the service logs ---------------------------------------------

    def _gate_note(self, sid: str, state: str, text: str) -> None:
        if self._gate.get(sid) == state:
            return
        self._gate[sid] = state
        if proc := self.procs.get(sid):
            proc.log.note(text)

    def _check_ungated_load(self, sid: str, now: float) -> None:
        """A model that shows up in VRAM without a recent grant did not ask the orchestrator
        (a client talking to the tool directly, or a tool without its plugin)."""
        loaded = self.scheduler.services[sid].loaded
        was = self._was_loaded.get(sid)
        self._was_loaded[sid] = loaded
        if was is None or was or not loaded:
            return  # first look, or no new load
        if now - self._granted_at.get(sid, float("-inf")) > RESERVATION_TTL:
            self._gate_note(sid, "ungated", "a model loaded without asking the orchestrator; that load was NOT gated")

    # ----- compositing GPU --------------------------------------------------------------

    def _compositor_tick(self, flagged_running: list[str], now: float) -> None:
        if not self.compositor_available:
            return
        target = self._auto_switch.update(self.config.general.auto_switch_compositor, bool(flagged_running))
        if target is not None:
            reason = f"{', '.join(flagged_running)} started" if flagged_running else "flagged services stopped"
            background(self.switch_compositor, target, reason, name="compositor-switch",
                       on_error=lambda e: self.notify(EventLevel.ERROR, f"Compositor switch failed: {e}"))
        elif now - self._compositor_read_at >= COMPOSITOR_REFRESH and self.compositor_switching is None:
            self._compositor_read_at = now
            background(self.read_compositor, name="compositor-read")

    def read_compositor(self) -> None:
        try:
            self.compositor, self.compositor_error = compositor.status(), ""
        except compositor.CompositorError as e:
            if str(e) != self.compositor_error:
                log.warning("Compositing GPU: %s", e)
            self.compositor, self.compositor_error = None, str(e)

    def switch_compositor(self, target: str, reason: str = "manual") -> None:
        """Move KWin compositing to `target` (integrated | discrete | PCI address). Blocks."""
        with self._compositor_lock:
            self.read_compositor()
            cur = self.compositor
            if cur is not None and target in (cur.current_kind, cur.current):
                log.info("Compositing already on the %s GPU (%s)", target, reason)
                return
            self.compositor_switching = target
            try:
                log.info("Switching compositing to the %s GPU (%s)", target, reason)
                compositor.switch(target)
            except compositor.CompositorError as e:
                self.notify(EventLevel.ERROR, f"Could not move compositing to the {target} GPU: {e}")
            finally:
                self.compositor_switching = None
                self.read_compositor()
                self._compositor_read_at = time.monotonic()

    def _address(self, cfg: ServiceConfig, st: ProcStatus, sockets: dict) -> str:
        """Where clients reach the service, for the tray: its gate proxy and where that forwards
        ("ALL:8082->8081"; "ALL:8082->lo:8081" when the service listens on another interface), its
        on-demand listener (awake or not), or else where it listens itself."""
        own = ""
        if st.state != ProcState.STOPPED:
            port = cfg.port()
            own = describe_addresses({a for pid in st.pids for a in sockets.get(pid, ()) if a[1] == port})
        parts = []
        gate = self.proxy.listeners(cfg.id).get(RouteKind.GATE)
        if gate and not gate["error"]:
            front = describe_address(*cfg.gate_address())
            interface = front.rsplit(":", 1)[0]
            same = own and all(a.rsplit(":", 1)[0] == interface for a in own.split(", "))
            parts.append(f"{front}->{cfg.port() if same or not own else own}")
        if cfg.on_demand:
            try:
                parts.append(describe_addresses([cfg.listen_address()]))
            except ValueError:
                pass
        elif own and not parts:
            parts.append(own)
        return ", ".join(parts)

    def _stop_if_idle(self, proc: ManagedProcess, st: ProcStatus, now: float) -> None:
        sid = proc.cfg.id
        if st.state not in (ProcState.RUNNING, ProcState.EXTERNAL):
            self._up_since.pop(sid, None)
            return
        up_since = self._up_since.setdefault(sid, now)
        stats = self.proxy.stats(sid)
        if stats is None or proc.cfg.idle_timeout <= 0:
            return
        _connections, last_traffic = stats
        if now - max(last_traffic, up_since) >= proc.cfg.idle_timeout:
            log.info("Stopping %s: no traffic for %ds", proc.cfg.name, proc.cfg.idle_timeout)
            proc.stop(own_only=True)

    def ensure_running(self, sid: str) -> bool:
        """Called by the proxy for each new connection: start the service if needed and
        block until its internal port accepts connections."""
        proc = self.procs.get(sid)
        if proc is None:
            return False
        deadline = time.monotonic() + ON_DEMAND_START_TIMEOUT
        with self._start_locks[sid]:
            # An idle stop may be in progress; let it finish before starting again.
            while proc.status().state == ProcState.STOPPING and time.monotonic() < deadline:
                time.sleep(0.2)
            if listening(proc.cfg):
                return True
            if not proc.is_up():
                log.info("Starting %s on demand", proc.cfg.name)
                try:
                    self._before_start(proc.cfg)
                    proc.start()
                except Exception as e:  # noqa: BLE001 - report any launch failure to the user
                    self.notify(EventLevel.ERROR, f"Could not start {proc.cfg.name}: {e}")
                    return False
                self._up_since[sid] = time.monotonic()
            while time.monotonic() < deadline:
                if listening(proc.cfg):
                    return True
                if not proc.is_up():
                    self.notify(EventLevel.ERROR, f"{proc.cfg.name} exited while starting; see {proc.log_path}")
                    return False
                time.sleep(0.2)
        self.notify(EventLevel.ERROR, f"{proc.cfg.name} did not start within {ON_DEMAND_START_TIMEOUT:.0f}s")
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
            self.notify(EventLevel.ERROR, f"{adapter.cfg.name}: {e}")

    def notify(self, level: EventLevel, message: str) -> None:
        log.log(LOG_LEVEL.get(level, logging.INFO), message)
        with self.lock:
            self.events.append(Event(level, message))
            del self.events[:-MAX_EVENTS]  # nobody may be draining them (headless, no client)

    def drain_events(self) -> list[Event]:
        with self.lock:
            events, self.events = self.events, []
        return events

    # ----- plugin API -------------------------------------------------------------------

    def request(self, sid: str, model: str, nbytes: int | None) -> Decision:
        adapter = self.adapters.get(sid)
        if adapter is None or not adapter.cfg.manages_memory:
            return Decision("unmanaged", message=f"{sid!r} is not a memory-managed service")
        if isinstance(adapter, RouterAdapter):
            # HTTP calls happen outside the lock.
            try:
                resolved = adapter.resolve(model)
            except AdapterError as e:
                return self._unanswered(sid, e)
            if resolved is None:
                return Decision("unmanaged", message=f"{model!r} is not served by {adapter.cfg.name}")
            model = resolved  # an alias or config name queues as the model it names
            with self.lock:
                state = self.scheduler.services.get(sid)
                self._ungated_why.pop(sid, None)  # it answers again
                self.scheduler.asked(sid, time.monotonic())  # calls off an unload held for this follow-up
                loading = self.scheduler.reserved(sid, model)  # granted, on its way in
                if (adapter.is_loaded(model) or loading) and state is not None and state.unload is None:
                    self.scheduler.activity(sid, time.monotonic())
                    self._granted_at[sid] = time.monotonic()
                    self._gate_note(sid, "gated", "model loads are gated")
                    return Decision("granted")
            nbytes = adapter.estimate(model)
        nbytes = nbytes or FALLBACK_REQUEST
        self.perf.note_request(sid, model or "", nbytes)
        with self.lock:
            now = time.monotonic()
            decision = self.scheduler.request(sid, model or "", nbytes, now)
            if decision.status == "granted":
                self._granted_at[sid] = now
            if decision.status in ("granted", "wait"):
                self._gate_note(sid, "gated", "model loads are gated")
            return decision

    def _unanswered(self, sid: str, error: AdapterError) -> Decision:
        """A router the orchestrator cannot ask which models it serves. Not running: one started on
        demand is started (the request waits for it), any other cannot load a model (not ours to
        gate). Starting: the request waits, for a while. Up, and refusing or failing: an error."""
        proc = self.procs[sid]
        name = proc.cfg.name
        state = proc.status().state
        if state == ProcState.STOPPED:
            if proc.cfg.on_demand:
                background(self.ensure_running, sid, name=f"start-{sid}")
                return Decision("wait", retry_after=1.0, message=f"starting {name}")
            return Decision("unmanaged", message=f"{name} is not running")
        if state == ProcState.STARTING:
            since = time.monotonic() - (proc.started_at or time.monotonic())
            if since < STARTING_TOO_LONG:
                return Decision("wait", retry_after=1.0, message=f"{name} is starting")
            return self._ungated(sid, f"{name} was started {since:.0f} s ago and nothing answers at {proc.cfg.url}: "
                                      "the URL in its service settings must be where it listens (its --host and "
                                      "--port); its model loads are not gated")
        return self._ungated(sid, f"{name} did not say which models it serves ({error}); "
                                  "its model loads are not gated")

    def _ungated(self, sid: str, why: str) -> Decision:
        """A request this orchestrator should gate but cannot: said in the log and the tray (once
        until gating works again), and answered "error", which a plugin passes on to its user."""
        with self.lock:
            first = self._ungated_why.get(sid) != why
            self._ungated_why[sid] = why
        if first:
            log.warning("Not gated: %s", why)
            self.notify(EventLevel.ERROR, why)
        return Decision("error", message=why)

    def log_request(self, sid: str, client: str, method: str, path: str, model: str, waited: float | None,
                    gave_up: bool = False) -> None:
        """A request through the service's gate proxy (Settings → Logs → Request logs)."""
        name = self.procs[sid].cfg.name if sid in self.procs else sid
        self.request_log.record(sid, name, client, method, path, model, waited, gave_up)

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

    def _before_start(self, cfg: ServiceConfig) -> None:
        if cfg.kind != ServiceKind.POLYSTRATA:
            return
        from . import strata_presets

        try:
            presets = strata_presets.load()
            if problems := strata_presets.problems(presets):
                self.notify(EventLevel.WARNING, f"Strata presets not applied: {problems[0]}")
                return
            changed = strata_presets.apply(presets.sections.get("*", ""), strata_presets.profiles_dir(cfg))
        except OSError as e:
            self.notify(EventLevel.WARNING, f"Strata presets not applied: {e}")
            return
        if changed:
            log.info("Strata presets re-applied to %s", ", ".join(changed))

    def start_service(self, sid: str) -> None:
        self._before_start(self.procs[sid].cfg)
        self.procs[sid].start()
        self.tick_soon()  # a flagged service switches compositing without waiting for the poll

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
                    self.notify(EventLevel.ERROR, f"{proc.cfg.name} did not stop; not restarting. Use Force stop.")
                    return
                time.sleep(0.25)
        try:
            self._before_start(proc.cfg)
            proc.start()
        except Exception as e:  # noqa: BLE001 - report any launch failure
            self.notify(EventLevel.ERROR, f"{proc.cfg.name} failed to start: {e}")
        self.tick_soon()

    def restart_when_idle(self, sid: str, reason: str, timeout: float = 1800.0) -> None:
        """Restart a service once it has no job running (so none is cut off), on a thread of its own.
        One pending restart per service."""
        with self.lock:
            if sid in self._restarts_pending:
                return
            self._restarts_pending.add(sid)
        name = self.procs[sid].cfg.name if sid in self.procs else sid

        def run() -> None:
            try:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    with self.lock:
                        state = self.scheduler.services.get(sid)
                        busy = bool(state and state.busy)
                    if not busy:
                        break
                    time.sleep(1.0)
                log.info("Restarting %s: %s", name, reason)
                self.notify(EventLevel.INFO, f"Restarting {name}: {reason}")
                self.restart_service(sid)
            finally:
                with self.lock:
                    self._restarts_pending.discard(sid)

        background(run, name=f"restart-{sid}", on_error=lambda e: self.notify(EventLevel.ERROR, f"Restarting {name} failed: {e}"))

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
        background(self.tick, name="tick")

    # ----- for the GUI (remote.RemoteOrchestrator answers the same over the control API) ------

    @staticmethod
    def monotonic() -> float:
        """The clock the timeline and profiler stamp their data with."""
        return time.monotonic()

    def process_info(self, pid: int) -> tuple[str, str, str]:
        from .processes import process_info

        return process_info(pid)

    def rss(self, pids: set[int]) -> int:
        from .processes import rss

        return rss(pids)

    def kill_pid(self, pid: int, force: bool) -> None:
        import os
        import signal

        os.kill(pid, signal.SIGKILL if force else signal.SIGTERM)

    def log_file(self, sid: str):
        """A local file with the service's log (Show log opens it)."""
        return self.procs[sid].log_path

    def log_sources(self) -> list[dict]:
        from . import logs

        return logs.sources(self)

    def read_logs(self, requests: list) -> list[dict]:
        """For the Logs tab: [[sid, raw, offset], ...] -> what logs.read_chunk answers for each."""
        from . import logs
        from .config import STATE_DIR

        return logs.read_logs(self, requests, STATE_DIR)

    def clear_logs(self, sids: list[str]) -> list[str]:
        """For the Logs tab: empty these services' logs (consolidated and raw). Returns what could
        not be emptied."""
        from . import logs
        from .config import STATE_DIR

        return logs.clear_logs(self, sids, STATE_DIR)

    def gguf_header(self, path):
        from . import gguf

        return gguf.header(str(path))

    def models(self, sid: str) -> list[str]:
        adapter = self.adapters.get(sid)
        return adapter.models() if adapter else []

    # ----- reporting --------------------------------------------------------------------

    def status(self) -> dict:
        with self.lock:
            sched = self.scheduler.status(time.monotonic())
        live = self.perf.live()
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
                "address": self.addresses.get(svc.id, ""),
                # Where the orchestrator listens for it (proxy.py): kind -> {address, error}.
                "listeners": self.proxy.listeners(svc.id),
            }
            if svc.on_demand and (stats := self.proxy.stats(svc.id)):
                entry["connections"] = stats[0]
            if svc.id in live:
                entry["live"] = live[svc.id]
            entry.update(sched["services"].get(svc.id, {}))
            services.append(entry)
        return {
            "gpu": {**sched["gpu"], "name": self.gpu.name},
            "services": services,
            "queue": sched["queue"],
            "compositor": self._compositor_status(),
        }

    def _compositor_status(self) -> dict | None:
        if not self.compositor_available:
            return None
        cur = self.compositor
        return {
            "current": cur.current if cur else None,
            "kind": cur.current_kind if cur else None,
            "label": cur.current_gpu.label if cur and cur.current_gpu else (cur.current if cur else None),
            "gpus": [{"pci": g.pci, "label": g.label, "integrated": g.integrated} for g in cur.gpus] if cur else [],
            "error": self.compositor_error,
            "switching": self.compositor_switching,
        }
