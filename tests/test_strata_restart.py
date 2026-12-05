"""Saving the profile of the model PolyStrata has now restarts PolyStrata (once idle): it keeps the
profile it read at its start or last switch, even through an unload and reload of that model."""

import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vram_orchestrator import strata_presets as S
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.presets_store import StrataStore


@pytest.fixture
def listening():
    """A port something listens on: PolyStrata is "running"."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    yield s.getsockname()[1]
    s.close()


@pytest.fixture
def setup(tmp_path, monkeypatch, listening):
    monkeypatch.setattr(S, "STRATA_PRESETS_PATH", tmp_path / "strata-presets.ini")
    monkeypatch.setattr(S, "APPLIED_PATH", tmp_path / "applied.json")
    d = tmp_path / "polystrata"
    d.mkdir()
    for name in ("a", "b"):
        (d / f"strata-{name}.json").write_text(json.dumps({"exe": "/x/strata", "args": ["--max-context", "4096"],
                                                            "model_name": name}))
    svc = ServiceConfig("poly", "PolyStrata", "polystrata", f"python launch.py --config {d / 'strata-a.json'}",
                        url=f"http://127.0.0.1:{listening}")
    adapter = SimpleNamespace(_models={}, _refresh=lambda: None)
    restarts = []
    orch = SimpleNamespace(adapters={"poly": adapter},
                           restart_when_idle=lambda sid, reason: restarts.append((sid, reason)))

    def current(name):
        adapter._models = {n: {"id": n, "config": str(d / f"strata-{n}.json"), "current": n == name}
                           for n in ("a", "b")}

    store = StrataStore(Config(services=[svc]), orch)
    return store, current, restarts, svc


def test_changing_the_current_models_profile_restarts_polystrata(setup):
    store, current, restarts, _svc = setup
    current("a")
    sections = store.load()["sections"]
    sections["a"] = "--max-context = 8192"
    note = store.write("", sections)
    assert restarts == [("poly", "the settings of a changed")]
    assert note == "PolyStrata restarts (once idle) to use the new settings of a."


def test_another_models_profile_needs_nothing(setup):
    store, current, restarts, _svc = setup
    current("a")
    sections = store.load()["sections"]
    sections["b"] = "--max-context = 8192"  # read afresh when PolyStrata switches to it
    assert store.write("", sections) is None and restarts == []


def test_defaults_that_change_the_current_profile_restart_too(setup):
    store, current, restarts, _svc = setup
    current("b")
    sections = store.load()["sections"]
    sections["*"] = "sampling.temperature = 0.6"
    assert store.write("", sections) and restarts == [("poly", "the settings of b changed")]


def test_nothing_changed_or_not_running_needs_nothing(setup, monkeypatch):
    store, current, restarts, svc = setup
    current("a")
    assert store.write("", store.load()["sections"]) is None  # saved as it was
    sections = store.load()["sections"]
    sections["a"] = "--max-context = 2048"
    svc.url = "http://127.0.0.1:1"  # stopped: its next start reads the profile anyway
    assert store.write("", sections) is None and restarts == []


def test_restart_waits_until_idle_and_happens_once(tmp_path, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path / "logs")
    cfg = Config(general=GlobalConfig(api_port=0), services=[
        ServiceConfig("poly", "PolyStrata", "polystrata", "true", url="http://127.0.0.1:1")])
    o = Orchestrator(cfg, headless=True)
    done = []
    monkeypatch.setattr(o, "restart_service", lambda sid: done.append(sid))
    try:
        o.scheduler.services["poly"].busy = True  # a request is running
        o.restart_when_idle("poly", "the settings of a changed")
        o.restart_when_idle("poly", "again")  # one pending restart is enough
        time.sleep(1.5)
        assert done == []
        o.scheduler.services["poly"].busy = False
        deadline = time.monotonic() + 5
        while not done and time.monotonic() < deadline:
            time.sleep(0.1)
        time.sleep(0.3)
        assert done == ["poly"]
        assert any("Restarting PolyStrata: the settings of a changed" in e.message for e in o.drain_events())
    finally:
        o.shutdown()


def test_save_says_what_else_happens(tmp_path, monkeypatch):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    import shiboken6

    from vram_orchestrator.presets_tab import LlamaPresetsTab

    ini = tmp_path / "p.ini"
    ini.write_text("version = 1\n\n[*]\nctx-size = 1\n")
    tab = LlamaPresetsTab(Config(services=[ServiceConfig("l", "l", "llamacpp", f"llama-server --models-preset {ini}")]))
    try:
        monkeypatch.setattr(tab.store, "write", lambda header, sections: "PolyStrata restarts (once idle).")
        assert tab.save()
        assert "saved successfully! PolyStrata restarts (once idle)." in tab.hint.text()
    finally:
        shiboken6.delete(tab)
