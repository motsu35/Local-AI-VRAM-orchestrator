"""Control API: how a GUI on another machine sees and drives a headless orchestrator.

It is separate from the plugin API (api.py), which stays small and on loopback. This one is
large (status, the timeline, services, config, presets, profiler, benchmarks), so it listens
only on a Unix socket that only its user can open:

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
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path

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


def _register_defaults() -> None:
    from . import benchmark, completion, cuda_profiler, gguf, gpu, processes, scheduler, timeline
    from .config import Config, GlobalConfig, ServiceConfig
    from .orchestrator import Event

    register(
        Config, GlobalConfig, ServiceConfig, Event,
        timeline.Sample, timeline.ServiceSample, timeline.Limits,
        gpu.GpuSnapshot, processes.ProcStatus, scheduler.Decision,
        cuda_profiler.Capture, cuda_profiler.KernelStat, cuda_profiler.CopyStat, cuda_profiler.ProfEvent,
        gguf.Header, gguf.TensorInfo, gguf.ArrayInfo,
        completion.Entry, benchmark.Result,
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
    _register_defaults()
    path = path or socket_path()
    _prepare(path)
    old = os.umask(0o177)  # the socket is created 0600
    try:
        server = _UnixHTTPServer(str(path), _handler(service.dispatch))
    finally:
        os.umask(old)
    os.chmod(path, 0o600)
    server.path = path
    threading.Thread(target=server.serve_forever, name="control-api", daemon=True).start()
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


class ControlService:
    """The orchestrator's side of the control API. Each public method is a call a client can make."""

    def __init__(self, orch, config_path: Path, headless: bool = True, worker_action=None):
        self.orch = orch
        self.config_path = config_path
        self.headless = headless
        self._worker_action = worker_action  # restart / stop this process (__main__.main_headless)
        self._stores = None

    def dispatch(self, method: str, args: list):
        if method.startswith("store."):
            _, kind, name = method.split(".", 2)
            store = self.stores().get(kind)
            if store is None or name.startswith("_") or name not in type(store).REMOTE:
                raise RpcError(f"no such call: {method}")
            return getattr(store, name)(*args)
        fn = getattr(self, method, None) if not method.startswith("_") else None
        if fn is None or method in ("dispatch", "stores") or not callable(fn):
            raise RpcError(f"no such call: {method}")
        return fn(*args)

    def stores(self) -> dict:
        if self._stores is None:
            from .presets_store import make_stores

            self._stores = make_stores(self.orch.config, self.orch)
        return self._stores

    # --- connecting

    def hello(self) -> dict:
        return {
            "protocol": PROTOCOL,
            "host": socket.gethostname(),
            "headless": self.headless,
            "config": self.orch.config,
            "stores": sorted(self.stores()),
        }

    def snapshot(self, since: float, profiler_version: int) -> dict:
        """Everything the GUI shows, and the timeline samples after `since` (server clock)."""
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
            "auto_started": prof._auto_started,
            "message": prof.message,
            "version": prof.version,
            "attached": {sid: prof.attached(sid) for sid in svc_ids},
            "wanted": {sid: prof.wanted(sid) for sid in svc_ids},
        }
        if prof.version != profiler_version:
            profiler["captures"] = dict(prof.captures)
        return {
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
            "config": orch.config,
            "file_versions": dict(orch.file_versions),
        }

    # --- services (the slow ones run on their own thread, as the tray does)

    def _background(self, fn, *args) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    def start_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.start_service(sid)

    def stop_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.stop_service(sid)

    def restart_service(self, sid: str) -> None:
        self._known(sid)
        self._background(self.orch.restart_service, sid)

    def kill_service(self, sid: str) -> None:
        self._known(sid)
        self.orch.kill_service(sid)

    def unload(self, sid: str, force: bool) -> None:
        self._known(sid)
        self.orch.unload(sid, bool(force))

    def force_load(self, sid: str, model: str | None) -> None:
        self._known(sid)
        self.orch.force_load(sid, model)

    def models(self, sid: str) -> list[str]:
        return self.orch.models(sid)

    def _known(self, sid: str) -> None:
        if sid not in self.orch.procs:
            raise RpcError(f"no service {sid!r}")

    def set_hold(self, on: bool) -> None:
        self.orch.timeline.hold = bool(on)

    # --- configuration

    def set_config(self, config) -> None:
        from .config import Config

        if not isinstance(config, Config):
            raise RpcError("expected a Config")
        config.save(self.config_path)
        self.orch.apply_config(config)
        self._stores = None  # services (and so presets files) may have changed

    # --- the worker itself

    def restart_worker(self) -> None:
        """Stop the services and the orchestrator, and start it again (they come back as set)."""
        if self._worker_action is None:
            raise RpcError("this orchestrator cannot restart itself")
        self._worker_action("restart")

    def stop_worker(self) -> None:
        """Stop the services and the orchestrator. Only a reboot, or systemctl --user start, starts
        it again."""
        if self._worker_action is None:
            raise RpcError("this orchestrator cannot stop itself")
        self._worker_action("stop")

    # --- logs and processes

    def read_log(self, sid: str, max_bytes: int = 4 * 1024 * 1024) -> str:
        proc = self.orch.procs.get(sid)
        if proc is None:
            raise RpcError(f"no service {sid!r}")
        try:
            with open(proc.log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - max_bytes))
                return f.read().decode("utf-8", "replace")
        except FileNotFoundError:
            return ""

    def log_sources(self) -> list[dict]:
        return self.orch.log_sources()

    def read_logs(self, requests: list) -> list[dict]:
        if not isinstance(requests, list) or len(requests) > 64:
            raise RpcError("expected a list of [service, raw, offset]")
        return self.orch.read_logs(requests)

    def clear_logs(self, sids: list) -> list[str]:
        if not isinstance(sids, list) or not all(isinstance(s, str) for s in sids):
            raise RpcError("expected a list of services")
        return self.orch.clear_logs(sids)

    def process_info(self, pids: list[int]) -> dict[int, tuple[str, str, str]]:
        return {int(pid): self.orch.process_info(int(pid)) for pid in pids}

    def rss(self, pids: list[int]) -> int:
        return self.orch.rss({int(pid) for pid in pids})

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

    # --- profiler

    def profiler_set_profiled(self, sid: str, on: bool) -> None:
        self._known(sid)
        self.orch.profiler.set_profiled(sid, bool(on))

    def profiler_start(self, sid: str) -> None:
        self.orch.profiler.start(sid)

    def profiler_stop(self) -> None:
        self.orch.profiler.stop()

    def profiler_set_auto(self, sid: str | None) -> None:
        self.orch.profiler.set_auto(sid)

    def profiler_clear(self, sid: str) -> None:
        self.orch.profiler.clear(sid)

    # --- model files

    def gguf_header(self, path: str):
        from . import gguf

        return gguf.header(path)
