"""Stand-ins for the orchestrator, shared by the tests.

The GUI only ever sees an orchestrator through client.View. fake_view() gives every member of it a
harmless default, so a test sets only what it is about; test_view_conformance checks that it, and
the real OrchestratorClient, have everything View lists (so the two cannot drift apart).

Presets stores are not faked: view_stores() runs the real stores behind a real ControlService and
its codec, in this process, for whatever server-side orchestrator stand-in a test gives.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from vram_orchestrator import control
from vram_orchestrator.client import InProcess, Remote, View, remote_manager, remote_store
from vram_orchestrator.config import Config
from vram_orchestrator.config_history import ConfigTracker
from vram_orchestrator.control import Feature
from vram_orchestrator.gpu import GpuSnapshot
from vram_orchestrator.timeline import Limits
from vram_orchestrator.updater import UpdateStatus


def view_members() -> set[str]:
    names = set(getattr(View, "__annotations__", {}))
    names |= {n for n, v in vars(View).items() if callable(v) and not n.startswith("_")}
    return names


def fake_counters(**over) -> SimpleNamespace:
    ns = SimpleNamespace(available=False, state="off", auto=False, recording_since=None, message="",
                         version=0, captures=[], missing=lambda: "not in this test", capture_at=lambda t: None,
                         start_helper=lambda: None, stop_helper=lambda: None, start=lambda: None,
                         stop=lambda: None, set_auto=lambda on: None)
    ns.__dict__.update(over)
    return ns


def fake_profiler(**over) -> SimpleNamespace:
    ns = SimpleNamespace(available=False, state="idle", recording=None, recording_since=None, auto=None,
                         auto_started=False, message="", version=0, captures={},
                         attached=lambda sid: False, wanted=lambda sid: False, set_profiled=lambda sid, on: None,
                         start=lambda sid: None, stop=lambda: None, set_auto=lambda sid: None, clear=lambda sid: None)
    ns.__dict__.update(over)
    return ns


def fake_view(**over) -> SimpleNamespace:
    """An orchestrator as the GUI sees it, on this machine, with a desktop and nothing running."""
    ns = SimpleNamespace(
        config=Config(), host="", browser_host="", local=True, headless=False, connected=True,
        timeline=SimpleNamespace(window=lambda start, end: [], limits=Limits(), held=False, hold=False),
        profiler=fake_profiler(), gpu_counters=fake_counters(),
        gpu=SimpleNamespace(name="GPU", snapshot=lambda: None),
        perf=SimpleNamespace(calls=lambda: [], context=lambda sid: (None, None), current_model=lambda sid: ""),
        procs={}, proc_status={}, file_versions={}, update=UpdateStatus(),
        supports=lambda feature: feature is not Feature.WORKER, monotonic=time.monotonic,  # a desktop's
        status=lambda: {"gpu": {"available": False, "total": 0, "free": 0, "name": ""}, "queue": [], "services": []},
        drain_events=lambda: [], service_configs=lambda: [], store=None, manager=None, apply_config=lambda config: None,
        rss=lambda pids: 0, log_file=lambda sid: None, in_background=lambda method, *args: None,
    )
    for name in control.CALLS:  # every API call: there, but not part of the test unless it sets it
        ns.__dict__.setdefault(name, _not_in_test(name))
    ns.__dict__.update(over)
    if ns.store is None:
        ns.store = view_stores(SimpleNamespace(config=ns.config, adapters={}))
    if ns.manager is None:
        ns.manager = ns.store.manager
    return ns


def _not_in_test(name: str):
    def call(*args):
        raise control.RpcError(f"{name} is not part of this test")

    return call


class _Caller:
    """What client.Remote needs of a client: call(), here through the codec to a ControlService."""

    def __init__(self, server_orch):
        self.service = control.ControlService(server_orch, headless=False)
        self._transport = InProcess(self.service)

    def call(self, method: str, *args, timeout=None):
        return self._transport.call(method, *args)


def view_stores(server_orch):
    """orch.store for a fake_view: the real stores of `server_orch` (a stand-in with .config, and
    what else the store uses: .adapters, .procs, ...), over the control API in this process. Its
    .manager is orch.manager for the same stand-in (the real model managers)."""
    defaults = {"tracker": ConfigTracker(server_orch), "proc_status": {}, "rss": lambda pids: 0,
                "gpu": SimpleNamespace(snapshot=lambda: GpuSnapshot(total=0, free=0, available=False))}
    for name, value in defaults.items():
        server_orch.__dict__.setdefault(name, value)
    caller = _Caller(server_orch)

    def store(kind: str) -> Remote:
        return remote_store(caller, kind)

    store.manager = lambda kind: remote_manager(caller, kind)
    store.server_stores = caller.service.stores  # the real stores behind the API, for tests to look into
    return store


def view_for(config: Config, **server):
    """A fake_view of an orchestrator with `config`, whose stores run on a server-side stand-in
    with `server`'s attributes (adapters={...}, procs={...}); GUI-side overrides: view_kw."""
    view_kw = server.pop("view_kw", {})
    backend = SimpleNamespace(config=config, adapters={}, procs={})
    backend.__dict__.update(server)
    return fake_view(config=config, store=view_stores(backend), **view_kw)
