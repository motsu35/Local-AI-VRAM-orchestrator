"""Changes made outside the orchestrator (watch.py): config.toml applied, models and presets picked
up by the router and the Settings tabs. Also the tray icon styles."""

import os
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6

from tests.fakes import fake_view, view_for
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.updater import UpdateStatus
from vram_orchestrator.watch import Rule, Watcher, exactly, models


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.fixture
def folder():
    d = Path(tempfile.mkdtemp(prefix="vo-watch-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_watcher_sees_saves_by_rename_and_new_model_folders(folder):
    (folder / "models").mkdir()
    seen = []
    w = Watcher(lambda kinds: seen.append(sorted(kinds)), quiet=0.2)
    w.set_rules([Rule(folder, "config", exactly("config.toml")), Rule(folder / "models", "llama", models, subfolders=True)])
    assert w.start()
    try:
        (folder / "config.toml.tmp").write_text("x")
        os.replace(folder / "config.toml.tmp", folder / "config.toml")  # how editors and Config.save write
        assert wait_for(lambda: seen == [["config"]])
        (folder / "notes.txt").write_text("not watched")
        time.sleep(0.5)
        assert seen == [["config"]]
        (folder / "models" / "Big").mkdir()  # a model folder, then its file, as a download makes them
        assert wait_for(lambda: len(seen) == 2)
        (folder / "models" / "Big" / "m.gguf.part").write_bytes(b"1")
        os.replace(folder / "models" / "Big" / "m.gguf.part", folder / "models" / "Big" / "m.gguf")
        assert wait_for(lambda: len(seen) == 3) and seen[-1] == ["llama"]
        assert folder / "models" / "Big" in w.watching
    finally:
        w.stop()


def test_a_burst_of_changes_is_one_call(folder):
    seen = []
    w = Watcher(lambda kinds: seen.append(sorted(kinds)), quiet=0.3)
    w.set_rules([Rule(folder, "llama", models)])
    assert w.start()
    try:
        for i in range(10):
            (folder / f"m{i}.gguf").write_bytes(b"x")
        assert wait_for(lambda: seen) and (time.sleep(0.6) or seen == [["llama"]])
    finally:
        w.stop()


def test_without_inotify_nothing_is_watched(monkeypatch, folder):
    from vram_orchestrator import watch

    def broken():
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(watch, "_Inotify", broken)
    w = Watcher(lambda kinds: None)
    assert w.start() is False and w.watching == []


# ----- the orchestrator follows them ----------------------------------------------------------


@pytest.fixture
def orch(folder, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", folder / "logs")
    (folder / "models").mkdir()
    (folder / "presets.ini").write_text("version = 1\n\n[*]\nctx-size = 4096\n")
    # Port 1: nothing listens there, so nothing is ever signalled or asked to reload.
    cfg = Config(general=GlobalConfig(api_port=0), services=[ServiceConfig(
        "llama", "llama.cpp", "llamacpp",
        f"llama-server --models-dir {folder / 'models'} --models-preset {folder / 'presets.ini'}",
        url="http://127.0.0.1:1")])
    path = folder / "config.toml"
    cfg.save(path)
    o = Orchestrator(Config.load(path), headless=True)
    o.config_path = path
    o.watcher.quiet = 0.2
    o.watcher.set_rules(o.watch_rules())
    assert o.watcher.start()
    o._watching = True
    yield o, path
    o.shutdown()


def test_config_changed_by_hand_is_applied(orch):
    o, path = orch
    cfg = Config.load(path)
    cfg.general.safety_margin_mb = 1024
    cfg.save(path)
    assert wait_for(lambda: o.config.general.safety_margin_mb == 1024)
    assert wait_for(lambda: any("changed on disk" in e.message for e in o.drain_events()))
    assert o.file_versions["config"] >= 1

    cfg.save(path)  # the same settings written again: nothing to apply
    before = o.file_versions["config"]
    assert wait_for(lambda: o.file_versions["config"] > before)
    assert not o.drain_events()


def test_a_broken_config_keeps_the_running_settings(orch):
    o, path = orch
    path.write_text("[general\nnot toml")
    assert wait_for(lambda: any("could not be read" in e.message for e in o.drain_events()))
    assert o.service_configs()[0].id == "llama"


def test_new_models_and_presets_are_counted(orch, folder):
    o, _path = orch
    (folder / "models" / "New-Q4.gguf").write_bytes(b"x")
    assert wait_for(lambda: o.file_versions["llama"] == 1)
    (folder / "presets.ini").write_text("version = 1\n\n[*]\nctx-size = 8192\n")
    assert wait_for(lambda: o.file_versions["llama"] == 2)


def test_rules_follow_the_services(orch, folder):
    o, path = orch
    (folder / "other").mkdir()
    cfg = Config.load(path)
    cfg.services[0].command = f"llama-server --models-dir {folder / 'other'} --models-preset {folder / 'presets.ini'}"
    o.apply_config(cfg)
    assert folder / "other" in o.watcher.watching and folder / "models" not in o.watcher.watching


# ----- the Settings tab follows them -----------------------------------------------------------


@pytest.fixture
def tab(qapp, folder):
    from vram_orchestrator.presets_tab import LlamaPresetsTab

    (folder / "models").mkdir(exist_ok=True)
    (folder / "models" / "A.gguf").touch()
    ini = folder / "p.ini"
    ini.write_text("version = 1\n\n[*]\nctx-size = 4096\n\n[A]\ntemp = 0.7\n")
    svc = ServiceConfig("l", "l", "llamacpp", f"llama-server --models-dir {folder / 'models'} --models-preset {ini}")
    cfg = Config(services=[svc])
    orch = view_for(cfg)
    t = LlamaPresetsTab(cfg, orch)
    t.models.setCurrentRow(0)
    t.ini, t.fake = ini, orch
    yield t
    shiboken6.delete(t)


def changed(tab):
    tab.fake.file_versions["llama"] = tab.fake.file_versions.get("llama", 0) + 1
    tab._check_disk()


def names(tab):
    return [tab.models.item(i).text() for i in range(tab.models.count())]


def test_tab_reloads_what_changed_on_disk(tab, folder):
    tab.ini.write_text("version = 1\n\n[*]\nctx-size = 8192\n\n[A]\ntemp = 0.2\n")
    changed(tab)
    assert tab.defaults.toPlainText() == "ctx-size = 8192" and tab.override.toPlainText() == "temp = 0.2"
    assert "changed on disk: reloaded" in tab.hint.text() and not tab.has_changes()

    (folder / "models" / "B.gguf").touch()  # a new model: listed, the one shown stays selected
    changed(tab)
    assert names(tab) == ["A", "B"] and tab.models.currentItem().text() == "A"
    (folder / "models" / "A.gguf").unlink()
    changed(tab)
    assert names(tab) == ["A (not installed)", "B"]


def test_tab_keeps_unsaved_edits_and_says_so(tab):
    tab.override.setPlainText("temp = 0.9")
    tab.ini.write_text("version = 1\n\n[*]\nctx-size = 8192\n\n[A]\ntemp = 0.2\n")
    changed(tab)
    assert tab.override.toPlainText() == "temp = 0.9" and tab.defaults.toPlainText() == "ctx-size = 4096"
    assert "changed on disk. Saving overwrites that change" in tab.hint.text()


def test_tab_ignores_changes_while_benchmarking(tab):
    tab.benchmark.state = {"model": "A", "finished": False, "stopping": False}
    tab.ini.write_text("version = 1\n\n[*]\nctx-size = 1\n")
    changed(tab)
    assert tab.defaults.toPlainText() == "ctx-size = 4096"


# ----- tray icon styles --------------------------------------------------------------------------


def test_every_icon_style_draws_and_fills(qapp):
    from vram_orchestrator.tray_icons import ICON_STYLES, draw_icon

    seen = set()
    for style in ICON_STYLES:
        empty = draw_icon(0.0, False, False, style).pixmap(64, 64).toImage()
        full = draw_icon(1.0, False, True, style).pixmap(64, 64).toImage()
        assert empty != full, style  # it fills
        seen.add(bytes(full.constBits()))
    assert len(seen) == len(ICON_STYLES)  # each looks different
    assert draw_icon(0.5, False, True, "nope").pixmap(64, 64).toImage() == \
        draw_icon(0.5, False, True, "chip").pixmap(64, 64).toImage()


def test_icon_choice_is_saved_and_followed(qapp, monkeypatch):
    from vram_orchestrator import tray as tray_mod
    from vram_orchestrator.settings_dialog import SettingsDialog
    from vram_orchestrator.tray_icons import ICON_STYLES

    d = SettingsDialog(Config())
    try:
        assert d.general.tray_icon.currentData() == "chip" and d.general.tray_icon.count() == len(ICON_STYLES)
        d.general.tray_icon.setCurrentIndex(d.general.tray_icon.findData("cloud"))
        d._save()
        assert d.config.general.tray_icon == "cloud"
    finally:
        d.reject()
        shiboken6.delete(d)

    drawn = []
    monkeypatch.setattr(tray_mod, "draw_icon", lambda *a: drawn.append(a[-1]) or tray_mod.QIcon())
    t = tray_mod.Tray.__new__(tray_mod.Tray)
    t.orch = SimpleNamespace(config=Config(general=GlobalConfig(tray_icon="server")),
                             status=lambda: {"gpu": {"available": False, "total": 0, "free": 0}, "queue": [],
                                             "services": []},
                             drain_events=lambda: [], update=UpdateStatus())
    t._blink = tray_mod.UpdateBlink(lambda on: None)
    t.config, t._settings, t._signature, t._speed_actions = Config(), None, None, {}
    t.icon = SimpleNamespace(setIcon=lambda i: None, setToolTip=lambda s: None)
    t.rebuild_menu = lambda status=None: None
    t.refresh()
    assert drawn == ["server"] and t.config.general.tray_icon == "server"  # follows the orchestrator's config


def test_the_tray_blinks_while_an_update_is_waiting(qapp, monkeypatch):
    """The usual icon first (the notification shows the update's), then the update's for a moment, and so on."""
    import time

    from vram_orchestrator.tray import TOAST_MS, UpdateBlink

    assert (UpdateBlink.SHOW_MS, UpdateBlink.REST_MS) == (1000, 9000) and UpdateBlink.REST_MS > TOAST_MS
    monkeypatch.setattr(UpdateBlink, "SHOW_MS", 20)
    monkeypatch.setattr(UpdateBlink, "REST_MS", 60)
    shown = []
    blink = UpdateBlink(shown.append)

    def spin(until):
        deadline = time.monotonic() + 5
        while not until():
            assert time.monotonic() < deadline
            qapp.processEvents()

    blink.set(False)
    assert not blink._timer.isActive()
    blink.set(True)
    blink.set(True)  # every refresh says so: it goes on, it does not start over
    assert not blink.on and shown == []
    spin(lambda: len(shown) >= 4)
    assert shown[:4] == [True, False, True, False]
    spin(lambda: blink.on)
    blink.set(False)  # applied, or checking was turned off
    assert not blink.on and shown[-1] is False and not blink._timer.isActive()


def test_the_tray_shows_the_update_icon_only_for_the_blink(qapp, monkeypatch):
    from vram_orchestrator import tray as tray_mod

    orch = fake_view(update=UpdateStatus(available=True))
    t = tray_mod.Tray(qapp, orch)
    try:
        t.timer.stop()
        icons = []
        monkeypatch.setattr(t.icon, "setIcon", icons.append)
        t.refresh()
        assert icons[-1].cacheKey() == t._usage_icon.cacheKey()
        t._blink._turn()
        t.refresh()  # the figures are refreshed meanwhile; the icon stays
        assert icons[-1].cacheKey() == tray_mod.update_icon().cacheKey()
        orch.update = UpdateStatus()
        t.refresh()
        assert icons[-1].cacheKey() == t._usage_icon.cacheKey()
    finally:
        t._blink.set(False)
        t.icon.hide()
