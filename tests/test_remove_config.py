"""Configs whose model is no longer on disk show as "not installed" and can be removed, in both
the llama.cpp and the Strata presets tab, whether or not the tool is running and whichever of the
Config / Model info tabs is showing."""

import json
import os

import pytest

from vram_orchestrator import presets as P
from vram_orchestrator import strata_presets as S
from vram_orchestrator.adapters import LlamaAdapter
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

INI = """\
version = 1

[*]
ctx-size = 4096

[Kept]
ctx-size = 8192

[Deleted]
ctx-size = 2048

[Elsewhere]
model = {elsewhere}
"""


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def no_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    return warnings


def _entry(source, args):
    return {"id": "x", "source": source, "status": {"value": "unloaded", "args": ["llama-server", *args]}}


class FakeOrch:
    """What the llama tab asks a running orchestrator: the router's model list."""

    def __init__(self, adapter):
        self.adapters = {adapter.cfg.id: adapter}

    def models(self, sid):
        return self.adapters[sid].models()


@pytest.fixture
def llama(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    (models / "Kept.gguf").touch()
    elsewhere = tmp_path / "other" / "Elsewhere-Q4.gguf"
    elsewhere.parent.mkdir()
    elsewhere.touch()
    ini = tmp_path / "presets.ini"
    ini.write_text(INI.format(elsewhere=elsewhere))
    svc = ServiceConfig(id="llama", name="llama", kind="llamacpp", url="http://127.0.0.1:1",
                        command=f"llama-server --models-dir {models} --models-preset {ini}")
    # What llama-server's router lists: every preset section, even one whose model file is gone
    # (no --model at all), and cached downloads.
    adapter = LlamaAdapter(svc)
    adapter._models = {
        "Kept": _entry("models_dir", ["--model", str(models / "Kept.gguf")]),
        "Deleted": _entry("preset", ["--ctx-size", "2048"]),
        "Elsewhere": _entry("preset", ["--model", str(elsewhere)]),
        "org/Repo-GGUF:Q4_K_M": _entry("cache", ["--model", "org/Repo-GGUF:Q4_K_M"]),
    }
    return svc, ini, adapter


def _items(tab):
    from PySide6.QtCore import Qt

    return {tab.models.item(i).data(Qt.UserRole): tab.models.item(i) for i in range(tab.models.count())}


def test_router_lists_preset_sections_whose_model_is_gone(llama):
    _svc, _ini, adapter = llama
    assert "Deleted" in adapter.models()
    assert adapter.models_on_disk() == ["Elsewhere", "Kept", "org/Repo-GGUF:Q4_K_M"]


@pytest.mark.parametrize("running", [False, True], ids=["router-stopped", "router-running"])
@pytest.mark.parametrize("page", ["Config", "Model info"])
def test_llama_config_without_model_is_removed(llama, qapp, no_dialogs, running, page):
    from vram_orchestrator.presets_tab import INSTALLED, LlamaPresetsTab

    svc, ini, adapter = llama
    tab = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]), FakeOrch(adapter) if running else None)
    tab.right_tabs.setCurrentIndex(1 if page == "Model info" else 0)
    items = _items(tab)

    assert items["Deleted"].text() == "Deleted (not installed)" and not items["Deleted"].data(INSTALLED)
    assert items["Kept"].data(INSTALLED)
    # A section naming its file with model = ... is installed while the router can see that file.
    assert items["Elsewhere"].data(INSTALLED) == running
    if running:
        assert items["org/Repo-GGUF:Q4_K_M"].data(INSTALLED)

    tab.models.setCurrentItem(items["Kept"])
    assert tab.remove.isHidden()
    tab.models.setCurrentItem(items["Deleted"])
    assert not tab.remove.isHidden()

    tab.defaults.setPlainText("ctx-size = 1")  # an unsaved edit stays unsaved
    tab.remove.click()

    on_disk = P.Presets.load(ini).sections
    assert "Deleted" not in on_disk and "Kept" in on_disk and "Elsewhere" in on_disk
    assert on_disk["*"] == "ctx-size = 4096"
    assert "Deleted" not in _items(tab) and not no_dialogs
    assert tab.has_changes()
    tab.defaults.setPlainText("ctx-size = 4096")
    assert not tab.has_changes()


def _profile(directory, name, model):
    path = directory / f"strata-{name}.json"
    path.write_text(json.dumps({"exe": "/x/strata-poly", "args": ["--model", str(model)], "cwd": str(directory)}))
    return path


@pytest.mark.parametrize("page", ["Config", "Model info"])
def test_strata_profile_without_model_is_removed(tmp_path, qapp, no_dialogs, monkeypatch, page):
    from vram_orchestrator.presets_tab import INSTALLED
    from vram_orchestrator.strata_tab import StrataPresetsTab

    d = tmp_path / "polystrata"
    d.mkdir()
    model = tmp_path / "here.gguf"
    model.touch()
    here = _profile(d, "here", model)
    gone = _profile(d, "gone", tmp_path / "deleted.gguf")
    monkeypatch.setattr(S, "STRATA_PRESETS_PATH", tmp_path / "strata-presets.ini")
    svc = ServiceConfig(id="polystrata", name="PolyStrata", kind="polystrata",
                        command=f"python launch.py --config {here}")
    tab = StrataPresetsTab(Config(general=GlobalConfig(), services=[svc]))
    tab.right_tabs.setCurrentIndex(1 if page == "Model info" else 0)
    items = _items(tab)

    assert items["gone"].text() == "gone (not installed)" and not items["gone"].data(INSTALLED)
    tab.models.setCurrentItem(items["here"])
    assert tab.remove.isHidden()
    tab.models.setCurrentItem(items["gone"])
    assert not tab.remove.isHidden()

    tab.remove.click()
    assert not gone.exists() and here.exists()
    assert list(_items(tab)) == ["here"] and not no_dialogs
    assert not tab.has_changes()
