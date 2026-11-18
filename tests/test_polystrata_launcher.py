import importlib.util
import sys
import types
from pathlib import Path

import pytest

PLUGINS = Path(__file__).resolve().parents[1] / "plugins"


@pytest.fixture
def launcher(monkeypatch):
    """plugins/polystrata/launch.py with its orchestrator client recording calls instead."""
    sys.path.insert(0, str(PLUGINS / "common"))
    spec = importlib.util.spec_from_file_location("ps_launch", PLUGINS / "polystrata" / "launch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = []
    monkeypatch.setattr(mod.client, "acquire", lambda svc, model, n, abort=None: calls.append(("acquire", svc, model)))
    monkeypatch.setattr(mod.client, "loaded", lambda svc: calls.append(("loaded", svc)))
    mod.calls = calls
    return mod


def fake_server():
    """The two things the launcher wraps, shaped like PolyStrata's serve/server.py."""
    server = types.SimpleNamespace(started=[])

    def start_model(cfg, tok, lazy=False):
        server.started.append((cfg["model_name"], lazy))
        return "engine"

    class Service:
        def __init__(self, model, loaded):
            self.model, self._loaded, self.ensured = model, loaded, 0

        def loaded(self):
            return self._loaded

        def ensure_loaded(self):
            self.ensured += 1
            self._loaded = True

    server.start_model, server.Service = start_model, Service
    return server


def test_switch_and_start_are_gated(launcher):
    server = fake_server()
    assert launcher.install(server)
    assert server.start_model({"model_name": "flint"}, None) == "engine"
    assert launcher.calls == [("acquire", "polystrata", "flint"), ("loaded", "polystrata")]
    launcher.calls.clear()
    server.start_model({"model_name": "tiel"}, None, True)  # --lazy start: nothing loads yet
    server.start_model({"model_name": "tiel"}, None, lazy=True)
    assert launcher.calls == [] and server.started[-1] == ("tiel", True)


def test_reload_of_the_current_model_is_gated(launcher):
    server = fake_server()
    launcher.install(server)
    svc = server.Service("tiel", loaded=False)
    svc.ensure_loaded()
    assert launcher.calls == [("acquire", "polystrata", "tiel"), ("loaded", "polystrata")] and svc.ensured == 1
    launcher.calls.clear()
    svc.ensure_loaded()  # already loaded: no request
    assert launcher.calls == [] and svc.ensured == 2


def test_installing_twice_wraps_once(launcher):
    server = fake_server()
    launcher.install(server)
    launcher.install(server)
    server.start_model({"model_name": "a"}, None)
    assert [c[0] for c in launcher.calls] == ["acquire", "loaded"]


def test_missing_functions_leave_the_server_alone(launcher, capsys):
    server = types.SimpleNamespace(start_model=lambda cfg, tok, lazy=False: None)
    assert not launcher.install(server)
    assert "NOT gated" in capsys.readouterr().out


def test_a_load_waiting_at_shutdown_is_abandoned(launcher):
    server = fake_server()
    launcher.install(server)
    launcher._stopping.set()
    with pytest.raises(launcher.ShuttingDown):
        server.start_model({"model_name": "flint"}, None)
    assert server.started == []  # no engine started during shutdown
