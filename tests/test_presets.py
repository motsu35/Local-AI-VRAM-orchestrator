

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
    assert tab.doc.to_save().sections["Big-Model"] == "ctx-size = 8192"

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


# ----- disabled configs, and what a config comes to ------------------------------------------------------


def test_a_disabled_config_is_a_block_of_comments_that_comes_back_as_it_was():
    from vram_orchestrator.presets import Disabled, Presets

    body = "temperature = 1.0\n;Disable mtp (a comment of its own)\n\nmtp = false"
    p = Presets(sections={"*": "a = 1", "kept": "b = 2"}, disabled={"qwen4 (x), disabled y": Disabled(body, "2026-12-16")})
    text = p.dumps()
    assert text.endswith("""[kept]
b = 2

; ----- BEGIN DISABLED CONFIG BLOCK ----- (qwen4 (x), disabled y, disabled 2026-12-16)
; temperature = 1.0
; ;Disable mtp (a comment of its own)
;
; mtp = false
; ----- END DISABLED CONFIG BLOCK -----
""")
    again = Presets.parse(text)
    assert again == p and again.dumps() == text


def test_a_block_in_the_middle_belongs_to_no_section_and_a_broken_one_is_left_alone():
    from vram_orchestrator.presets import Presets

    begin, end = "; ----- BEGIN DISABLED CONFIG BLOCK ----- (x, disabled 2026-12-16)", "; ----- END DISABLED CONFIG BLOCK -----"
    p = Presets.parse(f"version = 1\n[a]\nk = 1\n{begin}\n; z = 1\n{end}\n[b]\nk = 2\n")
    assert p.sections == {"a": "k = 1", "b": "k = 2"} and p.disabled["x"].body == "z = 1"
    for broken in (f"[a]\n{begin}\n; z = 1\n[b]\nk = 2", f"[a]\n{begin}\nlive = 1\n{end}\n[b]\nk = 2"):
        p = Presets.parse(broken)
        assert not p.disabled and begin in p.sections["a"] and p.sections["b"] == "k = 2"


def test_the_full_config_is_read_as_llama_server_reads_it():
    from vram_orchestrator.estimate_llama import long_name
    from vram_orchestrator.presets import interpret

    got = interpret("c = 4096\ntop-k = 20\nctk = q8_0", "ctx-size = 8192\nngl = 5\nn-gpu-layers = 9", long_name)
    assert got.inherited == {"top-k": "20", "ctk": "q8_0"}
    assert got.notes == ["n-gpu-layers = 9  (this model: ngl = 5 sets the same option, and wins)",  # it sorts last
                         "c = 4096  (defaults: this model's ctx-size sets the same option)"]


def test_the_preview_says_which_settings_do_nothing(tmp_path, qapp):
    import shiboken6

    from vram_orchestrator.presets_tab import LlamaPresetsTab

    ini = tmp_path / "p.ini"
    ini.write_text("version = 1\n\n[*]\nc = 4096\ntop-k = 20\n\n[m]\nctx-size = 8192\n")
    tab = LlamaPresetsTab(Config(services=[ServiceConfig("l", "l", "llamacpp", f"llama-server --models-preset {ini}")]))
    try:
        tab.models.setCurrentRow(0)
        tab.preview.click()
        text = tab.override.toPlainText()
        assert "top-k = 20" in text and "\nc = 4096" not in text
        assert "; set, but not used:\n; c = 4096  (defaults: this model's ctx-size sets the same option)" in text
        tab.preview.click()
        assert tab.override.toPlainText() == "ctx-size = 8192" and not tab.has_changes()
    finally:
        shiboken6.delete(tab)
