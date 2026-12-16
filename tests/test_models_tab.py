"""The model management tabs, driven as a user does, over the control API's codec."""

import time
from types import SimpleNamespace

import pytest
import shiboken6

from tests.fakes import fake_view, view_stores
from tests.model_files import CARD, GiB, PolyStrata, llama_config, model
from vram_orchestrator import model_dialogs
from vram_orchestrator.config import Config, GlobalConfig
from vram_orchestrator.config_history import ConfigHistory, ConfigTracker
from vram_orchestrator.form_tools import TokenSpin
from vram_orchestrator.model_manager import ModelManager
from vram_orchestrator.presets_page import LlamaPage, StrataPage
from vram_orchestrator.strata_packs import PackJob


def settle(tab, qapp):
    """Until the calls in hand, and those they led to, are done."""
    deadline = time.monotonic() + 20
    quiet = 0
    while quiet < 3:
        assert time.monotonic() < deadline
        qapp.processEvents()
        quiet = 0 if tab.calls.busy() else quiet + 1
        time.sleep(0.005)


@pytest.fixture
def opened(qapp, tmp_path, monkeypatch):
    """open(page class, config) -> the page, its management tab shown and filled."""
    monkeypatch.setattr(ModelManager, "machine", lambda self: CARD)
    monkeypatch.setattr(PackJob, "current", None)
    pages = []

    def open_page(page_class, cfg, **view):
        backend = SimpleNamespace(config=cfg, adapters={}, procs={})
        backend.tracker = ConfigTracker(backend, ConfigHistory(tmp_path / "history"))
        backend.tracker.sync()
        page = page_class(cfg, fake_view(config=cfg, store=view_stores(backend), **view))
        pages.append(page)
        page.setCurrentWidget(page.models)
        page.show()
        settle(page.models, qapp)
        return page

    yield open_page
    for page in pages:
        shiboken6.delete(page)


@pytest.fixture
def poly(tmp_path):
    poly = PolyStrata(tmp_path)
    weights = model(poly.models / "m-Q8_0.gguf", layers=40, experts=30 * GiB, dense=2 * GiB)
    poly.profile("m", weights, poly.pack(tmp_path / "packs" / "m"), args=("--max-context", "131072"))
    model(poly.models / "bare" / "Q4_0" / "bare-Q4_0.gguf", experts=GiB)
    return poly


def answer(monkeypatch, dialog, reply):
    """`dialog`.exec() is answered by reply(dialog), which may use its widgets first."""
    seen = []
    monkeypatch.setattr(dialog, "exec", lambda self: seen.append(self) or reply(self))
    return seen


def listed(tab) -> list[list[str]]:
    return [[item.text(c) for c in range(tab.list.columnCount())] for item in tab._rows()]


def test_the_list_shows_configs_under_their_models(opened, poly):
    page = opened(StrataPage, poly.config("m"))
    assert [page.tabText(i) for i in range(page.count())] == ["Presets", "Strata model management"]
    assert [row[:3] for row in listed(page.models)] == [["bare (Q4_0)", "none", "missing"], ["m (Q8_0)", "1", "ok"],
                                                        ["m", "ok", ""]]
    assert str(poly.models) in page.models.folder.placeholderText()


def test_organizing_asks_first_and_the_editor_follows(opened, poly, qapp, monkeypatch):
    page = opened(StrataPage, poly.config("m"))
    tab = page.models
    asked = answer(monkeypatch, model_dialogs.OrganizeDialog, lambda d: 0)
    tab.organize.click()
    settle(tab, qapp)
    assert (poly.models / "m-Q8_0.gguf").exists()  # Cancel: nothing moved
    (dialog,) = asked
    assert "1 config will be updated" in dialog.affected.text() and dialog.go.text() == "Move 1 model"
    dialog.tree.topLevelItem(0).setCheckState(0, model_dialogs.Qt.Unchecked)
    assert not dialog.go.isEnabled()
    answer(monkeypatch, model_dialogs.OrganizeDialog, lambda d: 1)
    tab.organize.click()
    settle(tab, qapp)
    assert (poly.models / "m" / "Q8_0" / "m-Q8_0.gguf").exists() and "1 model moved, 1 config updated" in tab.note.text()


def test_unsaved_edits_are_asked_about_before_a_change(opened, poly, qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    page = opened(StrataPage, poly.config("m"))
    page.presets.add_settings("m", "--max-context = 4096")
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.Cancel)
    plans = answer(monkeypatch, model_dialogs.OrganizeDialog, lambda d: 0)
    page.models.organize.click()
    settle(page.models, qapp)
    assert "not saved" in asked[0] and not plans and page.has_changes()


def test_a_fix_goes_to_the_editor_to_be_saved_there(opened, poly, qapp):
    page = opened(StrataPage, poly.config("m"))
    tab = page.models
    tab.select(str(poly.models / "m-Q8_0.gguf"), "m")
    settle(tab, qapp)
    assert tab.pages.currentWidget() is tab.config_view
    tab.config_view.estimate.fix.emit("--kv = q8_0")
    tab.config_view.estimate.fix.emit("--vram-pool")
    tab.config_view.estimate.fix.emit("--max-context = 65536")
    assert page.currentWidget() is page.presets and page.has_changes()
    text = page.presets.override.toPlainText()
    assert "--kv = q8_0\n--vram-pool" in text and "--max-context = 65536" in text and "131072" not in text
    assert page.save()
    tab._load_details()
    settle(tab, qapp)
    tree = tab.config_view.history.tree
    assert tree.topLevelItemCount() == 2 and "--max-context 131072 → 65536" in tree.topLevelItem(0).text(1)


def test_a_llama_fix_replaces_the_setting_however_it_is_spelled(opened, tmp_path):
    ini = tmp_path / "p.ini"
    model(tmp_path / "m" / "a.gguf", "llama")
    ini.write_text("version = 1\n\n[a]\nc = 4096\n")
    page = opened(LlamaPage, llama_config(tmp_path / "m", ini))
    page.presets.add_settings("a", "ctx-size = 8192\nn-cpu-moe = 3")
    assert page.presets.doc.section("a") == "c = 8192\nn-cpu-moe = 3"
    assert "Pack" not in page.models.COLUMNS


def test_versions_are_compared_restored_and_cleared(opened, poly, qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    page = opened(StrataPage, poly.config("m"))
    tab, history = page.models, page.models.config_view.history
    page.presets.add_settings("m", "--threads = 12")
    assert page.save()
    tab.select(str(poly.models / "m-Q8_0.gguf"), "m")
    settle(tab, qapp)
    history.tree.setCurrentItem(history.tree.topLevelItem(0))
    assert not history.restore_button.isEnabled()  # it is the config as it is
    assert [a.isEnabled() for a in history.menu_for(history.selected()).actions() if not a.isSeparator()] == [False] * 3
    history.tree.setCurrentItem(history.tree.topLevelItem(1))
    menu = {a.text(): a for a in history.menu_for(history.selected()).actions()}
    compared = answer(monkeypatch, model_dialogs.CompareDialog, lambda d: 0)
    menu["Compare with current config…"].trigger()
    settle(tab, qapp)
    row = compared[0].table.topLevelItem(0)
    assert [row.text(c) for c in range(3)] == ["--threads", "(not set)", "12"]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    history.restore_button.click()
    settle(tab, qapp)
    assert "--threads" not in page.presets.doc.section("m") and history.tree.topLevelItemCount() == 3
    history.tree.setCurrentItem(history.tree.topLevelItem(1))
    {a.text(): a for a in history.menu_for(history.selected()).actions()}["Delete from history"].trigger()
    settle(tab, qapp)
    assert history.tree.topLevelItemCount() == 2
    history.clear_button.click()
    settle(tab, qapp)
    assert history.tree.topLevelItemCount() == 1


def test_a_new_config_is_made_and_selected(opened, poly, qapp, monkeypatch):
    page = opened(StrataPage, poly.config("m"))
    tab = page.models
    tab.select(str(poly.models / "bare" / "Q4_0" / "bare-Q4_0.gguf"))
    settle(tab, qapp)

    def fill(dialog):
        assert dialog.name.text() == "bare-q4_0"
        dialog.template.setCurrentIndex(2)
        assert dialog.name.text() == "bare-q4_0-max-experts"  # follows the template, until a name is typed
        dialog.name.setText("quick")
        dialog.name.textEdited.emit("quick")
        dialog.template.setCurrentIndex(0)
        assert dialog.chosen() == ("quick", "balanced", "")
        return 1

    answer(monkeypatch, model_dialogs.NewConfigDialog, fill)
    tab.new_config.click()
    settle(tab, qapp)
    assert tab.current_config() == "quick" and (poly.root / "strata-quick.json").exists()
    assert "quick" in page.presets.doc.models()  # the editor has it too


def test_a_pack_is_built_from_the_model_s_page(opened, poly, qapp):
    page = opened(StrataPage, poly.config("m"))
    tab = page.models
    tab.select(str(poly.models / "bare" / "Q4_0" / "bare-Q4_0.gguf"))
    settle(tab, qapp)
    assert tab.pack_button.text() == "Generate pack"
    tab.pack_button.click()
    deadline = time.monotonic() + 20
    while tab.pack_button.text() != "Regenerate pack" or tab.calls.busy():
        assert time.monotonic() < deadline
        qapp.processEvents()
        time.sleep(0.01)
    assert "is ready" in tab.note.text()


def test_the_folder_is_saved_with_the_settings_and_keeps_the_page(qapp, poly):
    from vram_orchestrator.settings_dialog import SettingsDialog

    d = SettingsDialog(poly.config("m"))
    try:
        page = d.strata_page
        assert not d.has_changes()
        page.models.folder.setText("/data/models")
        assert d.has_changes() and d._save()
        assert d.config.services[0].models_folder == "/data/models"
        assert d.strata_page is page and not d._stale_presets  # not a change of what the presets tabs read
    finally:
        d.reject()
        shiboken6.delete(d)


def test_browsing_is_off_for_an_orchestrator_elsewhere(opened, poly):
    page = opened(StrataPage, poly.config("m"), local=False, host="me@vm")
    assert not page.models.browse.isEnabled() and "me@vm" in page.models.browse.toolTip()


# ----- Settings → General ----------------------------------------------------------------------------------


def test_general_tracking_settings(qapp, monkeypatch):
    from PySide6.QtWidgets import QFormLayout, QFrame, QMessageBox

    from vram_orchestrator.general_tab import GeneralTab

    cleared, asked, said = [], [], []
    tab = GeneralTab(GlobalConfig(), True, True, lambda feature: True, lambda: cleared.append(1) or 3)
    try:
        nested = (tab.track_max, tab.clear_history, tab.track_speed, tab.track_context)
        assert tab.track.isChecked() and tab.track_max.value() == 50 and all(w.isEnabled() for w in nested)
        tab.track_speed.setChecked(False)
        assert tab.track_max.isEnabled() and not tab.track_context.isEnabled()
        tab.track.setChecked(False)
        assert not any(w.isEnabled() for w in nested)
        tab.track.setChecked(True)
        form, role = tab.layout(), QFormLayout.ItemRole  # between two lines, right above the tray icon
        rows = [form.itemAt(i, role.SpanningRole) or form.itemAt(i, role.FieldRole) for i in range(form.rowCount())]
        lines = [i for i, r in enumerate(rows) if isinstance(r.widget(), QFrame) and r.widget().frameShape() == QFrame.HLine]
        assert rows[lines[0] + 1].widget() is tab.track and rows[lines[1] + 1].widget() is tab.tray_icon

        reply = [QMessageBox.No]
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or reply[0])
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[2]))
        tab.clear_history.click()
        assert not cleared and "model management" in asked[0]
        reply[0] = QMessageBox.Yes
        tab.clear_history.click()
        assert cleared == [1] and "3 configs" in said[0]

        tab.track_max.setValue(7)
        tab.track_context.setValue(16_000)
        out = Config().general
        tab.into(out)
        assert (out.track_configs_max, out.track_performance, out.track_performance_min_context) == (7, False, 16_000)
    finally:
        shiboken6.delete(tab)


@pytest.mark.parametrize("value, text", [(0, "0"), (8192, "8192"), (8193, "8.193K"), (10_000, "10K"), (12_500, "12.5K"),
                                         (131_072, "131.072K")])
def test_token_numbers_read_in_thousands_and_lose_nothing(qapp, value, text):
    box = TokenSpin(0, 1_000_000, value)
    try:
        assert box.text() == text and box.valueFromText(text) == value
        box.lineEdit().setText("16k")
        box.interpretText()
        assert box.value() == 16_000
        box.lineEdit().setText("4096")
        box.interpretText()
        assert box.value() == 4096 and box.text() == "4096"
    finally:
        shiboken6.delete(box)
