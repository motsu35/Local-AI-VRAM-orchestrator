"""Show log in the tray: the Logs tab, or a text editor chosen in Settings → General."""

import os
import time
from types import SimpleNamespace

import pytest
import shiboken6

from vram_orchestrator import apps


def _entry(d, name, body):
    (d / "applications").mkdir(parents=True, exist_ok=True)
    (d / "applications" / name).write_text("[Desktop Entry]\n" + body)


def test_text_editors_from_desktop_entries(tmp_path, monkeypatch):
    user, system = tmp_path / "user", tmp_path / "system"
    monkeypatch.setenv("XDG_DATA_HOME", str(user))
    monkeypatch.setenv("XDG_DATA_DIRS", str(system))
    _entry(system, "kate.desktop", "Type=Application\nName=Kate\nExec=kate -b %U\nMimeType=text/plain;text/x-c;\n")
    _entry(system, "gimp.desktop", "Type=Application\nName=GIMP\nExec=gimp %U\nMimeType=image/png;\n")
    _entry(system, "hidden.desktop", "Type=Application\nName=Hidden\nExec=h %f\nMimeType=text/plain;\nNoDisplay=true\n")
    _entry(system, "mine.desktop", "Type=Application\nName=System copy\nExec=old %f\nMimeType=text/plain;\n")
    _entry(user, "mine.desktop", "Type=Application\nName=My Editor\nExec=new %f\nMimeType=text/plain;\n")
    found = {a.id: a for a in apps.text_editors()}
    assert set(found) == {"kate.desktop", "mine.desktop"}
    assert found["mine.desktop"].name == "My Editor"  # the user's own entry wins
    assert [a.name for a in apps.text_editors()] == ["Kate", "My Editor"]


def test_exec_lines_get_the_file():
    assert apps.command_for("kate -b %U", "/l/x.log") == ["kate", "-b", "/l/x.log"]
    assert apps.command_for("gedit", "/l/x.log") == ["gedit", "/l/x.log"]
    assert apps.command_for('flatpak run --file-forwarding org.x.Y @@ %F @@ --icon %i', "/a b.log") == [
        "flatpak", "run", "--file-forwarding", "org.x.Y", "@@", "/a b.log", "@@", "--icon"]
    assert apps.command_for("app %% %f", "f") == ["app", "%", "f"]


def test_open_with_a_command(tmp_path):
    out = tmp_path / "opened"
    script = tmp_path / "viewer"
    script.write_text(f"#!/bin/sh\necho \"$@\" > {out}\n")
    script.chmod(0o755)
    apps.open_with(tmp_path / "x.log", command=f"{script} --readonly")
    for _ in range(50):
        if out.exists():
            break
        time.sleep(0.05)
    assert out.read_text().strip() == f"--readonly {tmp_path / 'x.log'}"
    with pytest.raises(ValueError):
        apps.open_with("x", command="  ")
    with pytest.raises(ValueError, match="no longer installed"):
        apps.open_with("x", app_id="gone.desktop")


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_general_tab_log_viewer_choice(qapp, tmp_path, monkeypatch):
    from vram_orchestrator.config import Config
    from vram_orchestrator.settings_dialog import CUSTOM, SettingsDialog

    monkeypatch.setattr(apps, "text_editors", lambda: [apps.App("kate.desktop", "Kate", "kate %U")])
    d = SettingsDialog(Config())
    try:
        box = d.log_viewer
        assert [box.itemText(i) for i in range(box.count())] == ["VRAM Orchestrator log viewer", "Kate", "Custom"]
        assert box.currentData() == "" and d.log_command_row.isHidden()
        box.setCurrentIndex(box.findData(CUSTOM))
        assert not d.log_command_row.isHidden()
        d.log_command.setText("/usr/bin/mousepad")
        d._accept()
        assert d.config.general.log_viewer == "custom" and d.config.general.log_viewer_command == "/usr/bin/mousepad"
    finally:
        d.reject()
        shiboken6.delete(d)  # as the tray does: left to exit, PySide deletes it out of order


def test_a_chosen_app_that_went_away_is_kept(qapp, monkeypatch):
    from vram_orchestrator.config import Config, GlobalConfig
    from vram_orchestrator.settings_dialog import SettingsDialog

    monkeypatch.setattr(apps, "text_editors", lambda: [])
    d = SettingsDialog(Config(general=GlobalConfig(log_viewer="gone.desktop")))
    try:
        assert d.log_viewer.currentText() == "gone.desktop (not found)"
    finally:
        d.reject()
        shiboken6.delete(d)  # as the tray does: left to exit, PySide deletes it out of order


def test_show_log_goes_where_the_setting_says(qapp, monkeypatch, tmp_path):
    from vram_orchestrator.config import Config, GlobalConfig
    from vram_orchestrator.tray import Tray

    tray = Tray.__new__(Tray)  # only what _show_log uses
    tray.orch = SimpleNamespace(log_file=lambda sid: tmp_path / f"{sid}.log")
    tray.icon = SimpleNamespace(showMessage=lambda *a: messages.append(a[1]))
    messages, opened, settings = [], [], []
    tray.open_settings = lambda logs=None: settings.append(logs)
    monkeypatch.setattr(apps, "open_with", lambda path, app_id="", command="": opened.append((path.name, app_id, command)))

    tray.config = Config()
    tray._show_log("llama")
    assert settings == ["llama"] and not opened  # the built-in viewer: Settings → Logs

    tray.config = Config(general=GlobalConfig(log_viewer="kate.desktop"))
    tray._show_log("llama")
    tray.config = Config(general=GlobalConfig(log_viewer="custom", log_viewer_command="mousepad"))
    tray._show_log("comfy")
    assert opened == [("llama.log", "kate.desktop", ""), ("comfy.log", "", "mousepad")]

    def broken(*a, **k):
        raise ValueError("kate.desktop is no longer installed")

    monkeypatch.setattr(apps, "open_with", broken)
    tray._show_log("llama")
    assert messages and "no longer installed" in messages[-1]


def test_settings_open_on_a_services_log(qapp, tmp_path):

    from vram_orchestrator.logs_tab import LogsTab

    orch = SimpleNamespace(procs={"llama": SimpleNamespace(cfg=SimpleNamespace(name="llama.cpp"),
                                                            log_path=tmp_path / "llama.log",
                                                            log=SimpleNamespace(raw_path=tmp_path / "llama.out"))})
    from vram_orchestrator import logs

    orch.log_sources = lambda: logs.sources(orch)
    orch.read_logs = lambda reqs: logs.read_logs(orch, reqs, tmp_path)
    (tmp_path / "llama.log").write_text("[2026-12-04 10:00:01] ===== starting: llama-server\n")
    tab = LogsTab(orch)
    tab.raw.setChecked(True)
    tab.select_source("llama")
    assert tab.sources.currentItem().text() == "llama.cpp" and not tab.raw.isChecked()
    assert "starting: llama-server" in tab.text.toPlainText()


def test_repeated_lines_are_shown_once(qapp, tmp_path):
    from vram_orchestrator import logs
    from vram_orchestrator.logs_tab import LogsTab

    log = tmp_path / "x.log"
    log.write_text(
        "[2026-12-04 10:00:01] WARNING: no API key\n"
        "[2026-12-04 10:00:02] WARNING: no API key\n"
        "[2026-12-04 10:00:03] WARNING: no API key\n"
        "[2026-12-04 10:00:04] started\n"
    )
    orch = SimpleNamespace(procs={"x": SimpleNamespace(cfg=SimpleNamespace(name="X"), log_path=log,
                                                       log=SimpleNamespace(raw_path=tmp_path / "x.out"))})
    orch.log_sources = lambda: logs.sources(orch)
    orch.read_logs = lambda reqs: logs.read_logs(orch, reqs, tmp_path)
    tab = LogsTab(orch)
    tab.select_source("x")
    assert tab.text.toPlainText().splitlines() == [
        "[2026-12-04 10:00:01] WARNING: no API key", "    ↳ repeated 2 more times", "[2026-12-04 10:00:04] started"]
    tab.repeats.setChecked(False)
    assert len(tab.text.toPlainText().splitlines()) == 4


def test_repeated_lines_collapse_in_all_logs_too(qapp, tmp_path):
    from vram_orchestrator import logs
    from vram_orchestrator.logs_tab import LogsTab

    log = tmp_path / "x.log"
    log.write_text("".join(f"[2026-12-04 10:00:0{i}] WARNI [env] no key\n" for i in range(3)))
    orch = SimpleNamespace(procs={"x": SimpleNamespace(cfg=SimpleNamespace(name="X"), log_path=log,
                                                       log=SimpleNamespace(raw_path=tmp_path / "x.out"))})
    orch.log_sources = lambda: logs.sources(orch)
    orch.read_logs = lambda reqs: logs.read_logs(orch, reqs, tmp_path)
    (tmp_path / "orchestrator.log").write_text("2026-12-04 10:00:05,000 INFO a: later\n")
    tab = LogsTab(orch)
    tab.sources.setCurrentRow(tab.sources.count() - 1)  # All logs
    lines = tab.text.toPlainText().splitlines()
    assert len(lines) == 3 and lines[1] == "    ↳ repeated 2 more times" and lines[2].startswith("VRAM Orchestrator")
