import json
import os

import pytest
from test_gguf import str_array, string, u32, write_gguf_tensors

from vram_orchestrator import presets as P
from vram_orchestrator import strata_presets as S
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_llama_model_files(tmp_path):
    (tmp_path / "Single.gguf").touch()
    folder = tmp_path / "Folder"
    folder.mkdir()
    for f in ("mmproj-x.gguf", "Big-00001-of-00002.gguf", "Big-00002-of-00002.gguf", "mtp-draft.gguf", "notes.txt"):
        (folder / f).touch()
    assert P.model_files(tmp_path, "Single") == [tmp_path / "Single.gguf"]
    assert [p.name for p in P.model_files(tmp_path, "Folder")] == [
        "Big-00001-of-00002.gguf", "mmproj-x.gguf", "mtp-draft.gguf",
    ]
    assert P.model_files(tmp_path, "Missing") == [] and P.model_files(None, "x") == []


def test_strata_gguf_files(tmp_path):
    model, mmproj, draft = (tmp_path / n for n in ("m.gguf", "proj.gguf", "d.gguf"))
    for p in (model, mmproj, draft):
        p.touch()
    profile = tmp_path / "strata-x.json"
    profile.write_text(json.dumps({
        "args": ["--pack", str(tmp_path), "--model", "m.gguf", "--draft", str(draft), "--gone", "nope.gguf"],
        "vision": {"mmproj": str(mmproj)},
    }))
    assert S.gguf_files(profile) == [model, draft, mmproj]


def test_tab_shows_model_info(tmp_path, qapp):
    from PySide6.QtCore import Qt

    from vram_orchestrator.presets_tab import LlamaPresetsTab

    models = tmp_path / "models"
    models.mkdir()
    write_gguf_tensors(models / "Small.gguf", [
        string("general.architecture", "llama"),
        u32("llama.context_length", 8192),
        u32("llama.block_count", 1),
        string("tokenizer.chat_template", "{% for m in messages %}{{ m }}{% endfor %}"),
        str_array("tokenizer.ggml.tokens", ["a", "b"]),
    ], [("blk.0.attn_q.weight", (8, 8), 8, 68)])
    (models / "Broken.gguf").write_bytes(b"nope")
    ini = tmp_path / "presets.ini"
    svc = ServiceConfig(id="llama", name="llama", kind="llamacpp",
                        command=f"llama-server --models-dir {models} --models-preset {ini}")
    tab = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]))
    assert tab.right_tabs.currentIndex() == 0  # Config first

    names = [tab.models.item(i).data(Qt.UserRole) for i in range(tab.models.count())]
    tab.models.setCurrentRow(names.index("Small"))
    assert tab.info.tree.topLevelItemCount() == 0  # read only once the tab is shown
    tab.right_tabs.setCurrentWidget(tab.info)
    groups = {tab.info.tree.topLevelItem(i).text(0): tab.info.tree.topLevelItem(i)
              for i in range(tab.info.tree.topLevelItemCount())}
    assert list(groups) == ["Overview", "Chat template", "Tensor types", "Tensors by kind", "Tensors by layer", "Metadata"]
    overview = {groups["Overview"].child(i).text(0): groups["Overview"].child(i).text(1)
                for i in range(groups["Overview"].childCount())}
    assert overview["Context length (trained)"] == "8,192" and overview["Vocabulary"] == "2 tokens"
    assert tab.info.detail.toPlainText().startswith("{% for m in messages %}")  # template preselected
    assert groups["Tensor types"].child(0).text(0) == "Q8_0"

    tab.models.setCurrentRow(names.index("Broken"))
    assert "Could not read" in tab.info.message.text() and tab.info.tree.topLevelItemCount() == 0
