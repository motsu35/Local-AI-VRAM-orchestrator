"""The model management tabs, driven as a user does, over the control API's codec."""

import time
from types import SimpleNamespace

import pytest
import shiboken6

from tests.fakes import fake_view, view_stores
from tests.model_files import CARD, GiB, PolyStrata, llama_config, model
from vram_orchestrator import model_dialogs
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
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


def test_a_header_sorts_the_models_both_ways_and_then_not_at_all(opened, poly, qapp):
    model(poly.models / "Alpha" / "Q8_0" / "Alpha-Q8_0.gguf", dense=64 * 2**20)
    poly.profile("z-second", poly.models / "m-Q8_0.gguf", poly.root.parent / "packs" / "m")
    poly.profile("gone", poly.models / "gone.gguf", poly.root / "nowhere")
    tab = opened(StrataPage, poly.config("m")).models
    tab.select(str(poly.models / "m-Q8_0.gguf"), "m")

    def shown():
        items = [tab.list.topLevelItem(i) for i in range(tab.list.topLevelItemCount())]
        assert items[-1].text(0).startswith("Configs without a model")  # always last
        return [i.text(0).split(" ")[0] for i in items[:-1]]

    def click(column):
        tab.list.header().sectionClicked.emit(tab.COLUMNS.index(column))
        return shown()

    usual = shown()
    assert usual == ["Alpha", "bare", "m"]
    assert [click("Model") for _ in range(3)] == [["Alpha", "bare", "m"], ["m", "bare", "Alpha"], usual]
    assert [click("Size") for _ in range(3)] == [["m", "bare", "Alpha"], ["Alpha", "bare", "m"], usual]
    assert [click("Config") for _ in range(3)] == [["m", "Alpha", "bare"], ["Alpha", "bare", "m"], usual]  # 2, 0, 0
    assert not tab.list.header().isSortIndicatorShown()
    assert click("Pack") == ["Alpha", "bare", "m"]  # those without one first
    assert click("Size") == ["m", "bare", "Alpha"]  # another header starts with its own first order
    assert tab.current_config() == "m" and tab.list.header().isSortIndicatorShown()
    tab.refresh()
    settle(tab, qapp)
    assert shown() == ["m", "bare", "Alpha"] and tab.current_config() == "m"  # a refresh keeps both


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


def test_the_organize_dialog_is_as_large_as_what_it_says(qapp, tmp_path):
    from vram_orchestrator.organize import ModelPlan, Move, OrganizePlan

    move = Move(tmp_path / "a", tmp_path / "b" / "a", "weights")
    dialogs = [model_dialogs.OrganizeDialog(OrganizePlan(tmp_path, models, 8, notes), "its place") for models, notes in (
        ([], []), ([], ["A model: left where it is, for a reason that takes a line or two to tell the user about."]),
        ([ModelPlan("k", "A", "Q8_0", [move])], []))]
    try:
        for d in dialogs:
            d.show()
        qapp.processEvents()
        nothing, with_a_note, work = dialogs
        assert nothing.width() <= 520 and nothing.height() < 160
        assert nothing.height() < with_a_note.height() < 260
        assert work.width() >= 1000
    finally:
        for d in dialogs:
            shiboken6.delete(d)


def test_a_config_s_file_is_under_its_name(opened, poly, qapp):
    page = opened(StrataPage, poly.config("m"))
    tab = page.models
    tab.find("m")
    settle(tab, qapp)
    title = tab.config_view.title
    assert title.text() == f"<b>m</b><br><small>{poly.root / 'strata-m.json'}</small>" and title.wordWrap()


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


def labels(widget) -> list[str]:
    """What the labels that show their text as it is written say."""
    from PySide6.QtGui import Qt
    from PySide6.QtWidgets import QLabel

    return [w.text() for w in widget.findChildren(QLabel)
            if w.textFormat() != Qt.RichText and not Qt.mightBeRichText(w.text())]


def test_escaped_text_never_shows_as_it_is_written(opened, tmp_path, qapp):
    """A model too large for the card: its findings have apostrophes, which reach the label escaped."""
    from PySide6.QtWidgets import QLabel

    ini = tmp_path / "p.ini"
    model(tmp_path / "m" / "big.gguf", "llama", dense=20 * GiB)
    ini.write_text("version = 1\n\n[big]\nctx-size = 4096\n")
    page = opened(LlamaPage, llama_config(tmp_path / "m", ini))
    page.models.find("big")
    settle(page.models, qapp)
    assert any("layer&#x27;s" in f.text() for f in page.findChildren(QLabel))  # there is something to get wrong
    assert not [t for t in labels(page) if "&#x27;" in t]
    page.models.config_view.failed("it's <gone>")
    page.models.hint.setText("it&#x27;s gone")
    page.presets.info.clear("it's gone")
    assert not [t for t in labels(page) if "&#x27;" in t or "&lt;" in t]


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
        dialog.show()
        for i in range(dialog.template.count()):  # the whole description shows, whichever is chosen
            dialog.template.setCurrentIndex(i)
            qapp.processEvents()
            assert dialog.about.height() >= dialog.about.heightForWidth(dialog.about.width())
            assert dialog.about.geometry().bottom() < dialog.from_config.geometry().top()
        dialog.template.setCurrentIndex(0)
        return 1

    answer(monkeypatch, model_dialogs.NewConfigDialog, fill)
    tab.new_config.click()
    settle(tab, qapp)
    assert tab.current_config() == "quick" and (poly.root / "strata-quick.json").exists()
    assert "quick" in page.presets.doc.models()  # the editor has it too


def menu_of(tab) -> dict:
    return {a.text(): a for a in tab.config_menu().actions() if not a.isSeparator()}


def test_a_config_s_menu(opened, poly, qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    poly.profile("other", poly.models / "m-Q8_0.gguf", poly.root.parent / "packs" / "m")
    page = opened(StrataPage, poly.config("other"))
    tab = page.models
    tab.find("m")
    settle(tab, qapp)
    assert list(menu_of(tab)) == ["Edit config", "Copy config…", "Rename config…", "Disable config", "Delete config…"]

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (" better ", True))
    menu_of(tab)["Rename config…"].trigger()
    settle(tab, qapp)
    assert tab.current_config() == "better" and page.presets.doc.models() == {"better", "other"}

    menu_of(tab)["Disable config"].trigger()
    settle(tab, qapp)
    assert tab.current_config() == "better" and tab.pages.currentWidget() is tab.disabled_page
    assert page.presets.doc.models() == {"other"}  # hidden in the editor
    assert ["better", "disabled", "", ""] in listed(tab)
    menu = menu_of(tab)
    assert [t for t, a in menu.items() if a.isEnabled()] == ["Enable config", "Delete config…"]
    tab.enable_button.click()
    settle(tab, qapp)
    assert page.presets.doc.models() == {"better", "other"} and tab.pages.currentWidget() is tab.config_view

    asked, reply = [], [QMessageBox.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or reply[0])
    menu_of(tab)["Delete config…"].trigger()
    settle(tab, qapp)
    assert "strata-better.json" in asked[0] and "better" in page.presets.doc.models()
    reply[0] = QMessageBox.Yes
    menu_of(tab)["Delete config…"].trigger()
    settle(tab, qapp)
    assert page.presets.doc.models() == {"other"} and tab.current_config() == ""


def test_from_the_editor_to_the_management_view(opened, tmp_path, qapp):
    ini = tmp_path / "p.ini"
    a = model(tmp_path / "m" / "a.gguf", "llama")
    model(tmp_path / "m" / "b.gguf", "llama")
    ini.write_text(f"version = 1\n\n[a-long]\nmodel = {a}\nctx-size = 8192\n")
    page = opened(LlamaPage, llama_config(tmp_path / "m", ini))
    assert not page.presets.find.isEnabled() and page.presets.preview.text() == "Preview full config"
    assert "interpreted by llama.cpp" in page.presets.preview.toolTip()

    def find(name):
        page.presets.show_model(name)
        page.presets.find.click()
        settle(page.models, qapp)
        assert page.currentWidget() is page.models

    find("a-long")
    assert page.models.current_config() == "a-long"
    find("b")  # no config of its own: the model
    assert page.models.current_config() == "" and page.models.current_model().tool_name == "b"
    page.models.find("gone")
    settle(page.models, qapp)
    assert "gone has no config here" in page.models.note.text()


def test_a_request_leads_to_its_config(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt

    from vram_orchestrator.settings_dialog import SettingsDialog
    from vram_orchestrator.table_tools import row_menu

    monkeypatch.setattr(ModelManager, "machine", lambda self: CARD)
    ini = tmp_path / "p.ini"
    model(tmp_path / "m" / "a.gguf", "llama")
    ini.write_text("version = 1\n\n[a]\nctx-size = 8192\n")
    cfg = llama_config(tmp_path / "m", ini)
    cfg.services.append(ServiceConfig("comfy", "ComfyUI", "comfyui", "true", url="http://127.0.0.1:1"))
    calls = [{"finished": i, "service": s, "name": s, "model": m, "rate": 1.0, "unit": "tok", "count": 1, "seconds": 1.0}
             for i, (s, m) in enumerate([("llama", "a"), ("comfy", "sdxl")])]
    running = {"id": "llama", "name": "llama.cpp", "kind": "llamacpp", "running": True, "loaded": True,
               "detail": {"loaded": ["a"]}}
    view = fake_view(config=cfg, service_configs=lambda: cfg.services, status=lambda: {"services": [running], "queue": []},
                     perf=SimpleNamespace(calls=lambda: calls, context=lambda sid: (1, 2), current_model=lambda sid: "a"))
    d = SettingsDialog(cfg, view)
    try:
        requests = next(d.tabs.widget(i) for i in range(d.tabs.count()) if d.tabs.tabText(i) == "Performance").requests
        requests.refresh()
        menus = [row_menu(t, t.topLevelItem(i), 0, requests.actions_for)
                 for t, i in ((requests.now, 0), (requests.history, 0), (requests.history, 1))]
        texts = [[a.text() for a in m.actions() if not a.isSeparator()] for m in menus]
        assert texts[0] == texts[1] == ["Show config in model management", "Copy value", "Copy row as JSON"]
        assert texts[2] == ["Copy value", "Copy row as JSON"]  # an image model has no config here
        requests.refresh()  # the rows are new ones by now
        d.show()
        menus[1].actions()[0].trigger()
        settle(d.llama_page.models, qapp)
        assert d.tabs.currentWidget() is d.llama_page and d.llama_page.currentWidget() is d.llama_page.models
        assert d.llama_page.models.current_config() == "a"
        assert requests.history.topLevelItem(0).data(0, Qt.UserRole) == ("llama", "a")
    finally:
        d.reject()
        shiboken6.delete(d)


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
    tab = GeneralTab(GlobalConfig(), True, True, lambda feature: True, fake_view(clear_config_history=lambda: cleared.append(1) or 3))
    try:
        nested = (tab.track_max, tab.clear_history, tab.track_speed, tab.track_context)
        assert tab.track.isChecked() and tab.track_max.value() == 50 and all(w.isEnabled() for w in nested)
        tab.track_speed.setChecked(False)
        assert tab.track_max.isEnabled() and not tab.track_context.isEnabled()
        tab.track.setChecked(False)
        assert not any(w.isEnabled() for w in nested)
        tab.track.setChecked(True)
        form, role = tab.form, QFormLayout.ItemRole  # between two lines, right above the tray icon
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
