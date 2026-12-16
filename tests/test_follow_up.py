"""Waiting for follow-up requests before a model switch, beyond the scheduler: a follow-up for the
model a router has loaded is granted at once (calling the held unload off), the setting reaches
the scheduler, and Settings saves it."""

import shiboken6

from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.scheduler import MiB


def test_a_follow_up_for_the_loaded_model_is_granted_and_keeps_it(tmp_path, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    cfg = Config(general=GlobalConfig(api_port=0, follow_up=True, follow_up_seconds=15), services=[
        ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url="http://127.0.0.1:1")])
    o = Orchestrator(cfg)
    try:
        assert (o.scheduler.follow_up_seconds, o.scheduler.follow_up_cap) == (15, 300)
        adapter = o.adapters["llama"]
        monkeypatch.setattr(adapter, "resolve", lambda model: model)
        monkeypatch.setattr(adapter, "is_loaded", lambda model: model == "Qwen")
        o.scheduler.observe_service("llama", running=True, usage=8 * 1024 * MiB, busy=False, now=0)
        o.scheduler.request_unload("llama", force=False, reason="making room for poly", after_follow_ups=True)
        assert o.scheduler.services["llama"].unload_held

        assert o.request("llama", "Qwen", None).status == "granted"  # the agent's next tool call
        assert o.scheduler.services["llama"].unload is None
    finally:
        o.shutdown()


def test_what_is_off_reaches_the_scheduler_as_zero():
    g = GlobalConfig()
    assert (g.follow_up, g.follow_up_seconds, g.follow_up_cap, g.follow_up_cap_seconds) == (False, 30, True, 300)
    assert g.scheduler_follow_ups() == (0, 0)  # off by default: unload once the current job is done
    g.follow_up = True
    assert g.scheduler_follow_ups() == (30, 300)
    g.follow_up_cap = False
    assert g.scheduler_follow_ups() == (30, 0)  # no limit


def test_settings_rows_and_what_they_save(qapp):
    from vram_orchestrator.settings_dialog import SettingsDialog

    d = SettingsDialog(Config())
    try:
        tab = d.general
        assert not tab.follow_up.isChecked() and tab.follow_up_seconds.value() == 30
        assert tab.follow_up_cap.isChecked() and tab.follow_up_cap_seconds.value() == 300
        # Off: its value, the cap and the cap's value are grayed out.
        assert not any(w.isEnabled() for w in (tab.follow_up_seconds, tab.follow_up_cap, tab.follow_up_cap_seconds))
        tab.follow_up.setChecked(True)
        assert all(w.isEnabled() for w in (tab.follow_up_seconds, tab.follow_up_cap, tab.follow_up_cap_seconds))
        tab.follow_up_cap.setChecked(False)
        assert tab.follow_up_cap.isEnabled() and not tab.follow_up_cap_seconds.isEnabled()

        # Right under the checkboxes: after the last one, before the safety margin.
        from PySide6.QtWidgets import QFormLayout

        form, role = d.general.layout(), QFormLayout.ItemRole
        rows = [form.itemAt(i, role.SpanningRole) or form.itemAt(i, role.FieldRole) for i in range(form.rowCount())]
        follow_row = next(i for i, r in enumerate(rows) if r.layout() and r.layout().indexOf(tab.follow_up) >= 0)
        assert rows[follow_row - 1].widget() is tab.full_logs
        assert rows[follow_row + 1].layout().indexOf(tab.follow_up_cap) >= 0
        assert rows[follow_row + 1].layout().contentsMargins().left() > 0  # indented
        assert form.itemAt(follow_row + 2, role.FieldRole).widget() is tab.margin

        tab.follow_up_seconds.setValue(15)
        tab.follow_up_cap.setChecked(True)
        tab.follow_up_cap_seconds.setValue(120)
        assert d._save()
        g = d.config.general
        assert (g.follow_up, g.follow_up_seconds, g.follow_up_cap, g.follow_up_cap_seconds) == (True, 15, True, 120)
    finally:
        d.reject()
        shiboken6.delete(d)
