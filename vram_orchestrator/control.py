"""Control API: the one way the GUI sees and drives an orchestrator.

The tray and Settings always go through it (client.py): in the same process on a desktop, where
calls still pass through the codec below, and over SSH for a headless orchestrator on another
machine. ControlService lists every call; only methods marked @api can be called.

It is separate from the plugin API (api.py), which stays small and on loopback. For a headless
orchestrator it listens only on a Unix socket that only its user can open:

- $VRAM_ORCH_SOCKET, else $XDG_RUNTIME_DIR/vram-orchestrator.sock (systemd's per-user, 0700
  /run/user/<uid>), else /tmp/vram-orchestrator-<uid>/control.sock in a 0700 folder of its own.
- The socket is 0600. Reaching it from elsewhere takes an SSH login as that user: the GUI
  forwards it with `ssh -L` (remote.py), so SSH is the authentication and nothing listens on
  the network.

The protocol is HTTP on that socket, one route: POST /rpc {"method": name, "args": [...]}, which
answers {"result": ...} or {"error": message}, plus the server's monotonic clock ("now"), so the
client can show the server's timestamps on its own clock. Values travel as JSON through a codec
that knows a fixed list of dataclasses (never pickle): a peer can only send data, not code.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import socket
import socketserver
import stat
import time
import uuid
from collections.abc import Callable
from enum import StrEnum
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from .background import background

log = logging.getLogger(__name__)

PROTOCOL = 1  # raised when a change needs client and server to match
MAX_BODY = 64 * 1024 * 1024
SOCKET_NAME = "vram-orchestrator.sock"


# ----- where the socket is --------------------------------------------------------------------


def socket_path() -> Path:
    if override := os.environ.get("VRAM_ORCH_SOCKET"):
        return Path(override)
    run = os.environ.get("XDG_RUNTIME_DIR")
    if run and Path(run).is_dir():
        return Path(run) / SOCKET_NAME
    return Path(f"/tmp/vram-orchestrator-{os.getuid()}") / "control.sock"


# The same rules as a shell snippet, run over SSH to find a remote daemon's socket.
FIND_SOCKET = (
    'for p in "${VRAM_ORCH_SOCKET:-}" "${XDG_RUNTIME_DIR:+$XDG_RUNTIME_DIR/' + SOCKET_NAME + '}" '
    '"/run/user/$(id -u)/' + SOCKET_NAME + '" "/tmp/vram-orchestrator-$(id -u)/control.sock"; do '
    '[ -n "$p" ] && [ -S "$p" ] && { printf "%s" "$p"; exit 0; }; done; exit 3'
)


# ----- codec ------------------------------------------------------------------------------------

_CLASSES: dict[str, type] = {}


def register(*classes: type) -> None:
    for cls in classes:
        _CLASSES[cls.__name__] = cls


def register_defaults() -> None:
    from . import (
        benchmark,
        completion,
        config_history,
        cuda_profiler,
        estimate,
        gguf,
        gpu,
        gpu_counters,
        memory_report,
        model_manager,
        network_map,
        organize,
        processes,
        scheduler,
        timeline,
        updater,
    )
    from .benchmarks.framework import types as bench_types
    from .config import Config, GlobalConfig, ServiceConfig
    from .events import Event

    register(
        Config, GlobalConfig, ServiceConfig, Event,
        timeline.Sample, timeline.ServiceSample, timeline.Limits,
        gpu.GpuSnapshot, processes.ProcStatus, scheduler.Decision,
        cuda_profiler.Capture, cuda_profiler.KernelStat, cuda_profiler.CopyStat, cuda_profiler.ProfEvent,
        gguf.Header, gguf.TensorInfo, gguf.ArrayInfo,
        completion.Entry, benchmark.Result,
        memory_report.UsageRow, memory_report.Resource, memory_report.WeightPlace, memory_report.WeightRow,
        memory_report.MemoryReport,
        gpu_counters.CounterCapture, gpu_counters.Series, updater.UpdateStatus,
        network_map.NetNode, network_map.NetService,
        bench_types.Setting, bench_types.Column, bench_types.Table, bench_types.ToolInfo, bench_types.BenchState,
        bench_types.RunInfo,
        config_history.Change, estimate.Estimate, estimate.Figure, estimate.Finding,
        organize.Move, organize.ModelPlan, organize.OrganizePlan,
        model_manager.Check, model_manager.ConfigRow, model_manager.ModelRow, model_manager.Overview,
        model_manager.VersionRow, model_manager.ConfigDetails, model_manager.Template, model_manager.NewConfigOptions,
    )


def encode(obj):
    """A value as JSON-able data, tagging what JSON cannot say (tuples, sets, paths, int keys,
    registered dataclasses)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
            return {"__f__": repr(obj)}
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        name = type(obj).__name__
        if _CLASSES.get(name) is not type(obj):
            raise TypeError(f"{name} is not registered for the control API")
        return {"__dc__": name, "f": {f.name: encode(getattr(obj, f.name)) for f in dataclasses.fields(obj)}}
    if isinstance(obj, tuple):
        return {"__t__": [encode(v) for v in obj]}
    if isinstance(obj, (set, frozenset)):
        return {"__s__": [encode(v) for v in obj]}
    if isinstance(obj, Path):
        return {"__p__": str(obj)}
    if isinstance(obj, list):
        return [encode(v) for v in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) and not k.startswith("__") for k in obj):
            return {k: encode(v) for k, v in obj.items()}
        return {"__m__": [[encode(k), encode(v)] for k, v in obj.items()]}
    raise TypeError(f"cannot send a {type(obj).__name__} over the control API")


def decode(data):
    if isinstance(data, list):
        return [decode(v) for v in data]
    if not isinstance(data, dict):
        return data
    if len(data) == 1:
        (tag, value), = data.items()
        if tag == "__t__":
            return tuple(decode(v) for v in value)
        if tag == "__s__":
            return {decode(v) for v in value}
        if tag == "__p__":
            return Path(value)
        if tag == "__f__":
            return float(value)
        if tag == "__m__":
            return {_hashable(decode(k)): decode(v) for k, v in value}
    if "__dc__" in data:
        cls = _CLASSES.get(data["__dc__"])
        if cls is None:
            raise ValueError(f"unknown type {data['__dc__']!r}")
        obj = cls.__new__(cls)  # no __init__ / __post_init__: the fields arrive as they were
        names = {f.name for f in dataclasses.fields(cls)}
        for k, v in data.get("f", {}).items():
            if k in names:
                object.__setattr__(obj, k, decode(v))
        return obj
    return {k: decode(v) for k, v in data.items()}


def _hashable(v):
    return tuple(_hashable(x) for x in v) if isinstance(v, list) else v


def dumps(obj) -> bytes:
    return json.dumps(encode(obj), separators=(",", ":")).encode()


def loads(raw: bytes):
    return decode(json.loads(raw))


# ----- server -----------------------------------------------------------------------------------


class RpcError(Exception):
    """An error to show the client as is (a refusal, a missing service)."""


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = False


def _handler(dispatch: Callable[[str, list], object]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self):  # a Unix socket has no client address
            return "local"

        def log_message(self, fmt, *args):
            log.debug("control: " + fmt, *args)

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/rpc":
                self._send(404, {"error": "not found", "now": time.monotonic()})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= MAX_BODY:
                    raise ValueError("body too large")
                req = json.loads(self.rfile.read(length) or b"{}")
                method = req["method"]
                args = decode(req.get("args") or [])
                if not isinstance(method, str) or not isinstance(args, list):
                    raise ValueError("bad request")
            except (ValueError, KeyError, TypeError) as e:
                self._send(400, {"error": f"bad request: {e}", "now": time.monotonic()})
                return
            try:
                result = encode(dispatch(method, args))
            except RpcError as e:
                self._send(200, {"error": str(e), "now": time.monotonic()})
                return
            except Exception as e:  # noqa: BLE001 - the client gets the reason, the log the trace
                log.exception("control: %s failed", method)
                self._send(200, {"error": f"{type(e).__name__}: {e}", "now": time.monotonic()})
                return
            self._send(200, {"result": result, "now": time.monotonic()})

    return Handler


def _prepare(path: Path) -> None:
    """The socket's folder exists and is ours alone; a stale socket file is removed."""
    parent = path.parent
    if not parent.exists():
        parent.mkdir(mode=0o700, parents=True)
    st = parent.stat()
    if parent.name.startswith("vram-orchestrator-"):  # our own folder in /tmp: must be ours, 0700
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise RuntimeError(f"{parent} is not a private folder of this user; remove it and start again")
    if path.exists() or path.is_symlink():
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()  # nobody listens: left by a daemon that died
        else:
            raise RuntimeError(f"another orchestrator already listens on {path}")
        finally:
            probe.close()


def serve(service: ControlService, path: Path | None = None) -> _UnixHTTPServer:
    """Listen on the control socket in a background thread."""
    register_defaults()
    path = path or socket_path()
    _prepare(path)
    old = os.umask(0o177)  # the socket is created 0600
    try:
        server = _UnixHTTPServer(str(path), _handler(service.dispatch))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    server.path = path
    background(server.serve_forever, name="control-api")
    log.info("Control API on %s", path)
    return server


def stop(server: _UnixHTTPServer) -> None:
    server.shutdown()
    server.server_close()
    try:
        server.path.unlink()
    except OSError:
        pass


# ----- what the API offers ------------------------------------------------------------------------

CALL_TIMEOUT = 15.0


class Feature(StrEnum):
    """What an orchestrator can do besides the calls every one answers: the GUI asks, and greys
    out what is missing (a headless one has no desktop)."""

    COMPOSITOR = "compositor"  # KWin compositing GPU switching
    GPU_COUNTERS = "gpu_counters"  # the root helper, started through a polkit prompt on its desktop
    NSIGHT_UI = "nsight_ui"  # opening a CUDA capture in nsys-ui on its desktop
    STOP_ON_QUIT = "stop_on_quit"  # a choice; a headless one always stops its services
    WORKER = "worker"  # it can restart or stop itself (a headless daemon)


def api(timeout: float = CALL_TIMEOUT):
    """Marks a ControlService method as a call clients can make; `timeout` is how long a client
    waits for its answer."""

    def mark(fn):
        fn.api_timeout = timeout
        return fn

    return mark


class ControlService:
    """The orchestrator's side of the control API. Each @api method is a call a client can make
    (CALLS); client.OrchestratorClient forwards them, so a new call is written once, here."""

    def __init__(self, orch, headless: bool = True, worker_action=None):
        self.orch = orch
        self.headless = headless
        self._worker_action = worker_action  # restart / stop this process (__main__.main_headless)
        self._stores = self._managers = None
        # Which run of the orchestrator this is: a client that sees it change (the orchestrator, or
        # its machine, restarted) forgets what it kept of the old one, whose clock may have restarted.
        self.instance = uuid.uuid4().hex

    def dispatch(self, method: str, args: list):
        if method.count(".") == 2:  # <family>.<kind>.<call>: one of the objects kept per tool
            family, kind, name = method.split(".")
            target = self._family(family).get(kind)
            if target is None or name.startswith("_") or name not in type(target).REMOTE:
                raise RpcError(f"no such call: {method}")
            result = getattr(target, name)(*args)
            if name in type(target).CHANGES:
                self.orch.tracker.sync()  # the configs' history, without waiting for the file watcher
            return result
        if method not in CALLS:
            raise RpcError(f"no such call: {method}")
        return getattr(self, method)(*args)

    def _family(self, family: str) -> dict:
        """The objects whose calls (their REMOTE) clients reach as <family>.<kind>.<call>."""
        if family == "store":
            return self.stores()
        return self.managers() if family == "models" else {}

    def stores(self) -> dict:
        if self._stores is None:
            from .presets_store import make_stores

            self._stores = make_stores(self.orch.config, self.orch)
        return self._stores

    def managers(self) -> dict:
        if self._managers is None:
            from .model_manager import make_managers

            self._managers = make_managers(self.stores(), self.orch.tracker.history)
        return self._managers

    def features(self) -> set[Feature]:
        if self.headless:
            return {Feature.WORKER} if self._worker_action is not None else set()
        found = {Feature.GPU_COUNTERS, Feature.NSIGHT_UI, Feature.STOP_ON_QUIT}
        if self.orch.compositor_available:
            found.add(Feature.COMPOSITOR)
        if self._worker_action is not None:
            found.add(Feature.WORKER)
        return found

    def _require(self, feature: Feature) -> None:
        if feature not in self.features():
            raise RpcError(f"this orchestrator does not offer {feature.value}")

    # --- connecting

    @api()
    def hello(self) -> dict:
        return {
            "protocol": PROTOCOL,
            "instance": self.instance,
            "host": socket.gethostname(),
            "headless": self.headless,
            "features": sorted(f.value for f in self.features()),
            "config": self.orch.config,
            "stores": sorted(self.stores()),
        }

    @api()
    def snapshot(self, since: float, profiler_version: int, counters_version: int = -1) -> dict:
        """Everything the GUI shows, and the timeline samples after `since` (server clock).
        Recordings (CUDA captures, GPU counters) come only when they changed."""
        orch = self.orch
        now = time.monotonic()
        samples = [s for s in orch.timeline.window(max(since, now - 300.0), now) if s.t > since]
        status = orch.status()
        prof = orch.profiler
        svc_ids = [s.id for s in orch.service_configs()]
        profiler = {
            "available": prof.available,
            "state": prof.state,
            "recording": prof.recording,
            "recording_since": prof.recording_since,
            "auto": prof.auto,
            "auto_started": prof.auto_started,
            "message": prof.message,
            "version": prof.version,
            "attached": {sid: prof.attached(sid) for sid in svc_ids},
            "wanted": {sid: prof.wanted(sid) for sid in svc_ids},
        }
        if prof.version != profiler_version:
            profiler["captures"] = dict(prof.captures)
        gc = orch.gpu_counters
        offered = Feature.GPU_COUNTERS in self.features()
        counters = {
            "available": offered and gc.available,
            "missing": "" if offered else "desktop",
            "state": gc.state,
            "auto": gc.auto,
            "recording_since": gc.recording_since,
            "message": gc.message,
            "version": gc.version,
        }
        if offered and not counters["available"]:
            counters["missing"] = gc.missing()
        if gc.version != counters_version:
            counters["captures"] = list(gc.captures)
        return {
            "instance": self.instance,
            "status": status,
            "events": orch.drain_events(),
            "samples": samples,
            "limits": orch.timeline.limits,
            "held": orch.timeline.held,
            "proc_status": dict(orch.proc_status),
            "rss": {sid: orch.rss(set(st.pids)) for sid, st in list(orch.proc_status.items())},
            "procs": {sid: {"up": p.is_up(), "external": p.is_up() and p.proc is None} for sid, p in orch.procs.items()},
            "gpu": orch.gpu.snapshot(),
            "gpu_name": orch.gpu.name,
            "perf_calls": orch.perf.calls(),
            "perf_context": {sid: orch.perf.context(sid) for sid in svc_ids},
            "perf_model": {sid: orch.perf.current_model(sid) for sid in svc_ids},
            "profiler": profiler,
            "counters": counters,
            "config": orch.config,
            "file_versions": dict(orch.file_versions),
            "update": orch.updater.status,
        }

    # --- services (blocking: the GUI calls them from a background thread)

    @api()
    def start_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.start_service(sid)

    @api()
    def stop_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.stop_service(sid)

    @api(timeout=600.0)
    def restart_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.restart_service(sid)

    @api()
    def kill_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.kill_service(sid)

    @api(timeout=600.0)
    def unload(self, sid: str, force: bool) -> None:
        self._known(sid)
        self.orch.unload(sid, bool(force))

    @api(timeout=600.0)
    def force_load(self, sid: str, model: str | None) -> None:
        self._known(sid)
        self.orch.force_load(sid, model)

    @api(timeout=5.0)
    def models(self, sid: str) -> list[str]:
        return self.orch.models(sid)

    def _known(self, sid: str) -> None:
        if sid not in self.orch.procs:
            raise RpcError(f"no service {sid!r}")

    @api()
    def set_hold(self, on: bool) -> None:
        self.orch.timeline.hold = bool(on)

    @api(timeout=120.0)
    def switch_compositor(self, target: str) -> None:
        self._require(Feature.COMPOSITOR)
        self.orch.switch_compositor(target)

    # --- configuration

    @api()
    def set_config(self, config) -> None:
        from .config import Config

        if not isinstance(config, Config):
            raise RpcError("expected a Config")
        if self.orch.config_path is not None:
            config.save(self.orch.config_path)
        self.orch.apply_config(config)
        self._stores = self._managers = None  # services (and so presets files) may have changed
        self.orch.tracker.sync()  # tracking may be on now, or another presets file in use

    @api(timeout=60.0)
    def clear_config_history(self) -> int:
        """Forget the older versions and the averages of every config; returns how many configs had any."""
        cleared = self.orch.tracker.history.clear_all()
        self.orch.tracker.sync()
        return cleared

    @api(timeout=5.0)
    def expand_texts(self, items: list) -> list[str]:
        """[(how, text), ...] -> each text as this orchestrator expands it when a service starts
        (config.Expansion): its ~, ${VRAM_ORCH_ROOT} and environment, not the GUI's machine's."""
        from .config import Expansion, expand_text

        if not isinstance(items, list) or len(items) > 64:
            raise RpcError("expected a list of [how, text]")
        try:
            return [expand_text(str(text), Expansion(how)) for how, text in items]
        except (ValueError, TypeError) as e:
            raise RpcError(f"bad request: {e}") from None

    # --- updates of the orchestrator (updater.py)

    @api()
    def update_in_use(self) -> list[str]:
        """What restarting for an update would interrupt now."""
        from .updater import in_use

        return in_use(self.orch.status())

    @api()
    def update_apply(self, when: str) -> None:
        """Apply the update found, and restart: updater.When. The client sees how it goes in the snapshot."""
        from .updater import When

        try:
            self.orch.updater.apply(When(when))
        except ValueError:
            raise RpcError(f"bad request: {when!r}") from None

    @api()
    def update_cancel(self) -> None:
        """Do not wait any longer to apply the update."""
        self.orch.updater.cancel()

    # --- the worker itself

    @api(timeout=10.0)
    def restart_worker(self) -> None:
        """Stop the services and the orchestrator, and start it again (they come back as set)."""
        self._require(Feature.WORKER)
        self._worker_action("restart")

    @api(timeout=10.0)
    def stop_worker(self) -> None:
        """Stop the services and the orchestrator. Only a reboot, or systemctl --user start, starts
        it again."""
        self._require(Feature.WORKER)
        self._worker_action("stop")

    # --- logs and processes

    @api()
    def log_path(self, sid: str) -> Path:
        """Where the service's log is on the orchestrator's machine."""
        return self.orch.log_file(sid)

    @api(timeout=30.0)
    def read_log(self, sid: str, max_bytes: int = 4 * 1024 * 1024) -> str:
        """The newest `max_bytes` of the service's log (to show a remote one here)."""
        try:
            with open(self.orch.log_file(sid), "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - max_bytes))
                return f.read().decode("utf-8", "replace")
        except FileNotFoundError:
            return ""
        except KeyError:
            raise RpcError(f"no service {sid!r}") from None

    @api(timeout=10.0)
    def log_sources(self) -> list[dict]:
        return self.orch.log_sources()

    @api(timeout=30.0)
    def read_logs(self, requests: list) -> list[dict]:
        if not isinstance(requests, list) or len(requests) > 64:
            raise RpcError("expected a list of [service, raw, offset]")
        return self.orch.read_logs(requests)

    @api(timeout=30.0)
    def clear_logs(self, sids: list) -> list[str]:
        if not isinstance(sids, list) or not all(isinstance(s, str) for s in sids):
            raise RpcError("expected a list of services")
        return self.orch.clear_logs(sids)

    @api(timeout=5.0)
    def process_info(self, pids: list[int]) -> dict[int, tuple[str, str, str]]:
        return {int(pid): self.orch.process_info(int(pid)) for pid in pids}

    @api()
    def kill_pid(self, pid: int, force: bool) -> None:
        """Signal a process that holds GPU memory (the GPU processes tab), as this user may.
        Any other process is refused: the API is not a general way to kill things."""
        pid = int(pid)
        snap = self.orch.gpu.snapshot()
        if pid not in snap.per_pid and pid not in snap.kinds:
            raise RpcError(f"process {pid} does not use the GPU")
        try:
            self.orch.kill_pid(pid, bool(force))
        except ProcessLookupError:
            pass  # already gone
        except PermissionError:
            raise RpcError(f"not allowed to end process {pid}; it belongs to another user") from None

    # --- CUDA profiler

    @api()
    def profiler_set_profiled(self, sid: str, on: bool) -> None:
        self._known(sid)
        self.orch.profiler.set_profiled(sid, bool(on))

    @api()
    def profiler_start(self, sid: str) -> None:
        self.orch.profiler.start(sid)

    @api()
    def profiler_stop(self) -> None:
        self.orch.profiler.stop()

    @api()
    def profiler_set_auto(self, sid: str | None) -> None:
        self.orch.profiler.set_auto(sid)

    @api()
    def profiler_clear(self, sid: str) -> None:
        self.orch.profiler.clear(sid)

    # --- GPU counters (the root helper is started through polkit, on the orchestrator's desktop)

    @api()
    def counters_start_helper(self) -> None:
        self._require(Feature.GPU_COUNTERS)
        self.orch.gpu_counters.start_helper()

    @api()
    def counters_stop_helper(self) -> None:
        self.orch.gpu_counters.stop_helper()

    @api()
    def counters_start(self) -> None:
        self._require(Feature.GPU_COUNTERS)
        self.orch.gpu_counters.start()

    @api()
    def counters_stop(self) -> None:
        self.orch.gpu_counters.stop()

    @api()
    def counters_set_auto(self, on: bool) -> None:
        self._require(Feature.GPU_COUNTERS)
        self.orch.gpu_counters.set_auto(bool(on))

    @api(timeout=30.0)
    def memory_report(self, sid: str) -> list:
        """Where the VRAM and RAM of each model `sid` has loaded go (memory_report.py)."""
        self._known(sid)
        from . import memory_report

        return memory_report.build(self.orch, sid)

    @api()
    def network(self) -> list:
        """What listens for each configured service now (network_map.py)."""
        from . import network_map

        return network_map.build(self.orch)

    # --- benchmarks (benchmarks/framework/suite.py)

    @api()
    def benchmarks(self) -> list:
        """The benchmarks there are, and what each can be set to."""
        return self.orch.benchmarks.infos()

    @api()
    def benchmark_start(self, tool: str, settings: dict) -> None:
        if not isinstance(settings, dict):
            raise RpcError("expected the settings by name")
        self.orch.benchmarks.start(tool, settings)

    @api()
    def benchmark_stop(self) -> None:
        self.orch.benchmarks.stop()

    @api()
    def benchmark_state(self):
        """The benchmark that runs, or ran last."""
        return self.orch.benchmarks.state()

    @api()
    def benchmark_runs(self, tool: str) -> list:
        return self.orch.benchmarks.runs(tool)

    @api()
    def benchmark_result(self, tool: str, run: str):
        return self.orch.benchmarks.result(tool, str(run))

    @api()
    def benchmark_delete(self, tool: str, run: str) -> None:
        self.orch.benchmarks.delete(tool, str(run))

    @api()
    def benchmark_mark(self, tool: str, run: str, row: int, correct: bool):
        """Count a row of the benchmark's table of failures as correct, or not any more; the results then."""
        return self.orch.benchmarks.mark(tool, str(run), int(row), bool(correct))

    @api()
    def benchmark_facts(self, tool: str, model: str) -> dict:
        """What the model's file says, for the settings that are left to it."""
        return self.orch.benchmarks.facts(tool, str(model))

    # --- model files

    @api(timeout=60.0)
    def gguf_header(self, path: str):
        from . import gguf

        return gguf.header(path)


# Every call a client can make, and how long it waits for the answer.
CALLS: dict[str, float] = {
    name: fn.api_timeout for name, fn in vars(ControlService).items() if callable(fn) and hasattr(fn, "api_timeout")
}
