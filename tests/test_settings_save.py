"""Settings: Save applies and keeps the dialog open (saying so), the other button reads Close until
something changes; Services: the gate proxy fields, the help area with where the orchestrator
listens, the tooltips; the stop hint on the GPU processes tab."""

import shiboken6
import pytest

from tests.fakes import fake_view
from vram_orchestrator.config import Config, ServiceConfig
from vram_orchestrator.control import RpcError
from vram_orchestrator.form_tools import ERROR_COLOR, SAVED_COLOR


def llama(**over) -> ServiceConfig:
    svc = ServiceConfig("llama", "llama.cpp", "llamacpp", "llama-server --port 8081", url="http://127.0.0.1:8081")
    svc.__dict__.update(over)
    return svc


@pytest.fixture
def dialog(qapp):
    from vram_orchestrator.settings_dialog import SettingsDialog

    made = []

    def make(config: Config, **view):
        orch = fake_view(config=config, **view)
        d = SettingsDialog(config, orch)
        made.append(d)
        return d, orch

    yield make
    for d in made:
        d.reject()
        shiboken6.delete(d)


def test_close_until_something_changes_and_save_keeps_the_dialog_open(dialog):
    applied = []
    d, _ = dialog(Config(services=[llama()]), apply_config=applied.append)
    assert d.close_button.text() == "Close" and d.saved_note.text() == ""

    d.general.margin.setValue(d.general.margin.value() + 1)
    d._update_changed()
    assert d.close_button.text() == "Cancel"
    d.general.margin.setValue(d.general.margin.value() - 1)  # back as it was: nothing to lose
    d._update_changed()
    assert d.close_button.text() == "Close"

    d.services.f_url.setText("http://127.0.0.1:9000")
    d._update_changed()
    assert d.close_button.text() == "Cancel"
    assert d._save()
    assert d.result() == 0 and d.close_button.text() == "Close"  # still open, nothing unsaved
    assert "Settings saved successfully" in d.saved_note.text() and SAVED_COLOR in d.saved_note.text()
    assert applied[0].services[0].url == "http://127.0.0.1:9000"
    assert applied[0] is not d.config  # the dialog goes on editing its own copy

    d.services.f_name.setText("llama 2")
    d._update_changed()
    assert d.close_button.text() == "Cancel" and d.saved_note.text() == ""  # the note goes with the next edit


def test_a_save_the_orchestrator_refuses_is_said_and_stays_unsaved(dialog):
    def refuse(config):
        raise RpcError("lost the connection")

    d, _ = dialog(Config(services=[llama()]), apply_config=refuse)
    d.general.margin.setValue(d.general.margin.value() + 1)
    assert not d._save()
    assert "not saved: lost the connection" in d.saved_note.text() and ERROR_COLOR in d.saved_note.text()
    d._update_changed()
    assert d.close_button.text() == "Cancel"


def test_the_gate_proxy_fields_are_for_routers(dialog, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    d, _ = dialog(Config(services=[llama(), ServiceConfig("comfy", "ComfyUI", "comfyui", url="http://127.0.0.1:8188")]))
    s = d.services
    assert s.form.isRowVisible(s.f_gate) and not s.form.isRowVisible(s.gate_row)
    s.f_gate.setChecked(True)
    assert s.form.isRowVisible(s.gate_row)  # the port appears once it is on

    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: said.append(a[2]))
    assert not s.store_current() and "Give the gate proxy a port" in said[-1]
    s.f_gate_listen.setText("8081")
    assert not s.store_current() and "must differ" in said[-1]
    s.f_gate_listen.setText("8090")
    assert s.store_current()
    assert (d.config.services[0].gate_proxy, d.config.services[0].gate_listen) == (True, "8090")

    s.list.setCurrentRow(1)  # ComfyUI's requests name no model: no gate
    assert not s.form.isRowVisible(s.f_gate) and not s.form.isRowVisible(s.gate_row)
    assert "VRAM gate proxy:" not in s.help.text()


def status_with(listeners: dict) -> dict:
    return {"gpu": {"available": False, "total": 0, "free": 0, "name": ""}, "queue": [],
            "services": [{"id": "llama", "listeners": listeners}]}


def test_the_help_area_says_where_the_orchestrator_listens(dialog):
    config = Config(services=[llama(gate_proxy=True, gate_listen="8090")])
    live = {"gate": {"address": "127.0.0.1:8090", "error": ""}}
    d, orch = dialog(config, status=lambda: status_with(live))
    s = d.services
    s.refresh_help()
    text = s.help.text()
    assert "The VRAM gate proxy is listening on http://127.0.0.1:8090" in text and "use this URL" in text
    for field in ("Command:", "Working directory:", "URL:", "VRAM gate proxy:", "Start on demand at:"):
        assert f"<b>{field}</b>" in text
    assert "pwdx" in text and "SIGTERM" not in text  # the stop hint went to the GPU processes tab

    s.f_gate_listen.setText("8091")  # not saved yet
    assert "will listen on http://127.0.0.1:8091 once saved" in s.help.text()
    s.f_gate_listen.setText("8090")
    live["gate"]["error"] = "[Errno 98] Address already in use"
    s.refresh_help()
    assert "cannot listen on http://127.0.0.1:8090: [Errno 98] Address already in use" in s.help.text()

    live.clear()
    live["on_demand"] = {"address": "127.0.0.1:3000", "error": ""}
    s.f_gate.setChecked(False)
    s.f_listen.setText("127.0.0.1:3000")
    assert "Started on demand at http://127.0.0.1:3000" in s.help.text() and "gate proxy is" not in s.help.text()


def test_a_remote_gate_on_loopback_is_said_to_be_there_only():
    from vram_orchestrator.services_tab import listener_status

    svc = llama(gate_proxy=True, gate_listen="0.0.0.0:8090")
    lines = listener_status(svc, {"gate": {"address": "0.0.0.0:8090", "error": ""}}, "vm")
    assert "http://vm:8090 (open to your network)" in lines[0]
    svc.gate_listen = "8090"
    lines = listener_status(svc, {"gate": {"address": "127.0.0.1:8090", "error": ""}}, "vm")
    assert "http://127.0.0.1:8090 (on vm itself only)" in lines[0]


def test_tooltips_repeat_the_hints(dialog):
    d, _ = dialog(Config(services=[llama()]))
    s = d.services
    assert s.f_listen.toolTip() == s.f_listen.placeholderText() != ""
    assert s.f_gate_listen.toolTip() == s.f_gate_listen.placeholderText() != ""
    assert "http://127.0.0.1:8080" in s.f_url.toolTip() and "0.0.0.0:8080" in s.f_url.toolTip()
    assert "open to your network" in s.f_url.toolTip()


def test_the_stop_hint_is_above_the_gpu_totals(qapp):
    from vram_orchestrator.gpu_tab import GpuProcessesTab

    tab = GpuProcessesTab(fake_view())
    try:
        assert "SIGTERM to its process group" in tab.stop_hint.text()
        notes = tab.stop_hint.parentWidget().layout().itemAt(2).layout().itemAt(0).layout()
        assert notes.itemAt(0).widget() is tab.stop_hint and notes.itemAt(1).widget() is tab.summary
    finally:
        shiboken6.delete(tab)


def test_presets_tabs_follow_the_services_once_saved(qapp, tmp_path):
    from vram_orchestrator.settings_dialog import SettingsDialog

    first, second = tmp_path / "first.ini", tmp_path / "second.ini"
    first.write_text("version = 1\n\n[First-Model]\nctx-size = 4096\n")
    second.write_text("version = 1\n\n[Second-Model]\nctx-size = 4096\n")
    d = SettingsDialog(Config(services=[llama(command=f"llama-server --port 8081 --models-preset {first}")]))
    try:
        old = d.llama_page
        assert old.presets.path == str(first) and d.strata_page is None

        d.general.margin.setValue(d.general.margin.value() + 1)  # not the services: the presets tabs stay as they are
        assert d._save() and d.llama_page is old

        d.tabs.setCurrentWidget(d.services)
        d.services.x_command.set_raw(f"llama-server --port 8081 --models-preset {second}")
        d.services._add()  # a PolyStrata service: its presets tab comes with the save
        d.services.f_kind.setCurrentIndex(d.services.f_kind.findData("polystrata"))
        d.services.f_id.setText("polystrata")
        d.services.f_url.setText("http://127.0.0.1:8090")
        assert d._save()
        assert d.llama_page is old  # flagged, filled again only once shown
        assert d.strata_page is not None and d.tabs.indexOf(d.strata_page) == d.tabs.indexOf(old) + 1

        d.tabs.setCurrentWidget(old)
        assert d.llama_page is not old and d.llama_page.presets.path == str(second)
        assert d.tabs.currentWidget() is d.llama_page and d.tabs.tabText(d.tabs.currentIndex()) == "llama.cpp presets"
        refilled = d.llama_page
        d.tabs.setCurrentWidget(d.services)
        d.tabs.setCurrentWidget(refilled)
        assert d.llama_page is refilled  # once

        d.services.list.setCurrentRow(1)
        d.services._remove()  # no PolyStrata left: no Strata presets tab
        assert d._save() and d.strata_page is None
        assert [d.tabs.tabText(i) for i in range(d.tabs.count())] == ["General", "Services", "llama.cpp presets"]
    finally:
        d.reject()
        shiboken6.delete(d)
