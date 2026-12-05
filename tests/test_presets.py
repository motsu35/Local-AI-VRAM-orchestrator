import os

import pytest

from vram_orchestrator import presets as P
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

INI = """\
; header comment
version = 1

[*]
ctx-size = 40960
fit = off
; sampler comment
sampler-seq = ekpmt

[Big-Model]
ctx-size = 8192
"""


def test_round_trip_keeps_comments_and_sections():
    p = P.Presets.parse(INI)
    assert list(p.sections) == ["*", "Big-Model"]
    assert "; sampler comment" in p.sections["*"]
    assert P.Presets.parse(p.dumps()).sections == p.sections
    assert p.dumps().startswith("; header comment\nversion = 1\n\n[*]\n")


def test_empty_override_is_dropped():
    p = P.Presets.parse(INI)
    p.sections["Big-Model"] = "  \n"
    p.sections["New"] = "; just a note"
    out = P.Presets.parse(p.dumps()).sections
    assert "Big-Model" not in out and out["New"] == "; just a note"


def test_inherited_skips_overridden_keys_and_comments():
    p = P.Presets.parse(INI)
    assert P.inherited(p.sections["*"], p.sections["Big-Model"]) == {"fit": "off", "sampler-seq": "ekpmt"}


def test_model_names_follow_llama_server_rules(tmp_path):
    for f in ["a-Q4_K_M.gguf", "mmproj-a.gguf", "mtp-a.gguf", "notes.txt"]:
        (tmp_path / f).touch()
    (tmp_path / "Vision").mkdir()
    (tmp_path / "Vision" / "model-Q6_K.gguf").touch()
    (tmp_path / "Vision" / "mmproj-F16.gguf").touch()
    (tmp_path / "OnlyProjector").mkdir()
    (tmp_path / "OnlyProjector" / "mmproj.gguf").touch()
    assert P.model_names(tmp_path) == ["a-Q4_K_M", "Vision"]


def test_paths_come_from_the_llama_command(tmp_path):
    svc = ServiceConfig(id="llama", name="llama", kind="llamacpp", cwd=str(tmp_path),
                        command="llama-server --models-dir models --models-preset /etc/p.ini")
    assert P.models_dir(svc) == tmp_path / "models"
    assert str(P.preset_path(svc)) == "/etc/p.ini"


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_tab_preview_and_save(tmp_path, qapp):
    from PySide6.QtCore import Qt

    from vram_orchestrator.presets_tab import LlamaPresetsTab

    models = tmp_path / "models"
    models.mkdir()
    (models / "Small.gguf").touch()
    ini = tmp_path / "presets.ini"
    ini.write_text(INI)
    svc = ServiceConfig(id="llama", name="llama", kind="llamacpp",
                        command=f"llama-server --models-dir {models} --models-preset {ini}")
    tab = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]))

    names = [tab.models.item(i).data(Qt.UserRole) for i in range(tab.models.count())]
    assert names == ["Big-Model", "Small"]
    assert tab.models.item(0).text() == "Big-Model (not installed)"

    tab.models.setCurrentRow(1)  # Small: no overrides yet
    tab.override.setPlainText("ctx-size = 65536")
    tab.preview.click()
    text = tab.override.toPlainText()
    assert text.startswith("ctx-size = 65536\n; inherited from defaults:\nfit = off")
    assert "ctx-size = 40960" not in text and tab.override.isReadOnly()

    # Switching models hides the preview, and the composite never leaks into the overrides.
    tab.models.setCurrentRow(0)
    assert not tab.preview.isChecked() and tab.override.toPlainText() == "ctx-size = 8192"
    tab.models.setCurrentRow(1)
    assert tab.override.toPlainText() == "ctx-size = 65536"

    tab.preview.click()
    assert tab.save()
    assert not tab.preview.isChecked() and tab.override.toPlainText() == "ctx-size = 65536"
    saved = P.Presets.load(ini).sections
    assert saved["Small"] == "ctx-size = 65536" and saved["Big-Model"] == "ctx-size = 8192"
    assert not tab.has_changes()


def _llama_tab(tmp_path):
    from vram_orchestrator.presets_tab import LlamaPresetsTab

    models = tmp_path / "models"
    models.mkdir()
    (models / "Small.gguf").touch()
    ini = tmp_path / "presets.ini"
    ini.write_text(INI)
    svc = ServiceConfig(id="llama", name="llama", kind="llamacpp",
                        command=f"llama-server --models-dir {models} --models-preset {ini}")
    return LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc])), ini


def test_preview_is_a_toggle_that_keyboard_selection_keeps(tmp_path, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    tab, _ini = _llama_tab(tmp_path)
    tab.show()
    tab.models.setCurrentRow(0)  # Big-Model: ctx-size = 8192
    tab.preview.click()
    composite = tab.override.toPlainText()
    assert tab.preview.isChecked() and "; inherited from defaults:" in composite

    # Ctrl+A / Ctrl+C and stray typing leave the preview up; it is read-only.
    tab.override.setFocus()
    QTest.keyClick(tab.override, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClick(tab.override, Qt.Key_C, Qt.ControlModifier)
    QTest.keyClick(tab.override, Qt.Key_X)
    QTest.keyClick(tab.override, Qt.Key_Tab)
    assert tab.preview.isChecked() and tab.override.toPlainText() == composite
    assert tab.override.textCursor().selectedText().replace(" ", "\n") == composite
    assert P.Presets.parse(tab.presets.dumps()).sections["Big-Model"] == "ctx-size = 8192"

    # Clicking again turns it off.
    tab.preview.click()
    assert not tab.preview.isChecked() and tab.override.toPlainText() == "ctx-size = 8192"
    assert not tab.override.isReadOnly()

    # Another model, the Model info tab, or another settings tab turn it off too.
    tab.preview.click()
    tab.models.setCurrentRow(1)
    assert not tab.preview.isChecked()
    tab.preview.click()
    tab.right_tabs.setCurrentIndex(1)
    assert not tab.preview.isChecked()
    tab.right_tabs.setCurrentIndex(0)
    tab.preview.click()
    tab.hide()
    assert not tab.preview.isChecked() and not tab.override.isReadOnly()


def test_save_says_every_model_was_saved_then_shows_the_hint_again(tmp_path, qapp):
    from vram_orchestrator.presets_tab import SAVED_MS

    tab, ini = _llama_tab(tmp_path)
    tab.models.setCurrentRow(0)
    tab.override.setPlainText("ctx-size = 1234")
    tab.models.setCurrentRow(1)  # the edit to Big-Model is saved even with Small selected
    tab.override.setPlainText("fit = on")
    assert tab.hint.text() == tab.HINT
    assert tab.save()
    saved = P.Presets.load(ini).sections
    assert saved["Big-Model"] == "ctx-size = 1234" and saved["Small"] == "fit = on"
    assert tab.SAVED_TEXT in tab.hint.text() and "color:" in tab.hint.text()
    assert tab._hint_timer.isActive() and tab._hint_timer.interval() == SAVED_MS == 3000
    tab._hint_timer.timeout.emit()
    assert tab.hint.text() == tab.HINT
