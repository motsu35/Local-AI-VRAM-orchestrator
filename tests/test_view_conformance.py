"""The GUI reaches an orchestrator only through client.View (and the control API's calls). This
checks that it uses nothing else, that the real client and the tests' stand-in offer all of it, and
that only @api methods can be called over the API."""

import ast
from pathlib import Path

import pytest

from tests.fakes import fake_view, view_members
from vram_orchestrator import control
from vram_orchestrator.client import OrchestratorClient
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

PACKAGE = Path(__file__).resolve().parent.parent / "vram_orchestrator"
GUI = ["tray", "settings_dialog", "general_tab", "update_section", "services_tab", "timeline_tab", "timeline_graph", "profiler_panel",
       "perf_tab", "memory_tab", "gpu_tab", "logs_tab", "logs_page", "network_view", "presets_tab", "strata_tab", "presets_page",
       "models_tab", "strata_models_tab", "config_view", "bench_tab",
       "bench_fields", "bench_results", "tree_combo"]


def used_on_orch(module: str) -> dict[str, int]:
    """name -> line of each attribute the module reads from an `orch` (self.orch, self.graph.orch, orch)."""
    found = {}
    for node in ast.walk(ast.parse((PACKAGE / f"{module}.py").read_text())):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        if (isinstance(base, ast.Name) and base.id == "orch") or (isinstance(base, ast.Attribute) and base.attr == "orch"):
            found.setdefault(node.attr, node.lineno)
    return found


@pytest.mark.parametrize("module", GUI)
def test_gui_uses_only_the_view_and_the_api(module):
    allowed = view_members() | set(control.CALLS)
    extra = {name: line for name, line in used_on_orch(module).items() if name not in allowed}
    assert not extra, f"{module} uses what client.View does not offer: {extra}"


@pytest.fixture
def client(tmp_path):
    from vram_orchestrator.orchestrator import Orchestrator

    cfg = Config(general=GlobalConfig(api_port=0),
                 services=[ServiceConfig("x", "X", "generic", "true", url="http://127.0.0.1:1")])
    orch = Orchestrator(cfg)
    c = OrchestratorClient.in_process(control.ControlService(orch, headless=False))
    yield c
    orch.shutdown()


def test_the_real_client_offers_the_whole_view_and_every_call(client):
    missing = sorted(n for n in view_members() | set(control.CALLS) if not hasattr(client, n))
    assert not missing


def test_the_tests_stand_in_offers_the_whole_view():
    missing = sorted(n for n in view_members() | set(control.CALLS) if not hasattr(fake_view(), n))
    assert not missing


def test_only_api_methods_can_be_called(client):
    for name in ("stores", "features", "dispatch", "_known", "_require"):
        with pytest.raises(control.RpcError, match="no such call"):
            client.call(name)
    assert client.call("models", "x") == []


def test_features_follow_the_kind_of_orchestrator(client):
    from vram_orchestrator.control import Feature

    assert client.local and not client.headless
    assert {Feature.GPU_COUNTERS, Feature.NSIGHT_UI, Feature.STOP_ON_QUIT} <= client.features
    assert Feature.WORKER not in client.features
    with pytest.raises(control.RpcError, match="does not offer worker"):
        client.call("restart_worker")


def test_the_stand_in_offers_what_a_desktop_orchestrator_does(client):
    """Its defaults are those of the real thing on a desktop (here, the client above)."""
    from vram_orchestrator.control import Feature

    fake = fake_view()
    for feature in Feature:
        if feature is not Feature.COMPOSITOR:  # depends on kwin-gpu being installed
            assert fake.supports(feature) == client.supports(feature), feature
    assert (fake.local, fake.headless) == (client.local, client.headless)
