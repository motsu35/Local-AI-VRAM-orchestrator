"""Both preset tabs say what a key does (hover) and flag keys their program does not take."""

import json
import os
from pathlib import Path

import pytest

from vram_orchestrator import completion as C
from vram_orchestrator import strata_presets as S
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def help_from(monkeypatch):
    def use(name_by_binary):
        texts = {b: (FIXTURES / n).read_text() for b, n in name_by_binary.items()}
        monkeypatch.setattr(C, "help_text", lambda b: texts.get(os.path.basename(str(b)), ""))
    return use


def test_llama_tab_flags_unknown_keys(tmp_path, qapp, help_from):
    from vram_orchestrator.presets_tab import LlamaPresetsTab

    help_from({"llama-server": "llama-server-help.txt"})
    ini = tmp_path / "p.ini"
    ini.write_text("version = 1\n\n[*]\nctx-size = 4096\ntop_p = 0.9\n\n[M]\nc = 8192\nLLAMA_ARG_N_GPU_LAYERS = 99\n")
    svc = ServiceConfig(id="l", name="l", kind="llamacpp", command=f"llama-server --models-preset {ini}")
    tab = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]))

    assert tab._key_info(None, "ctx-size").problem is None
    info = tab._key_info(None, "top_p")
    assert info.problem == "llama-server has no setting called top_p. Did you mean top-p?" and info.entry.name == "top-p"
    assert tab._key_info("M", "c").entry.name == "ctx-size"
    assert tab._key_info("M", "LLAMA_ARG_N_GPU_LAYERS").problem is None
    assert tab._key_info(None, "version").problem is None and tab._key_info(None, "load-on-startup").problem is None
    assert tab._key_info(None, "made-up").problem == "llama-server has no setting called made-up."
    # The editors draw it: only the mistyped line is marked.
    marked = [b for b in range(tab.defaults.document().blockCount())
              if tab.defaults.document().findBlockByNumber(b).layout().formats()]
    assert marked == [1]


def test_llama_tab_without_help_judges_nothing(tmp_path, qapp, help_from):
    from vram_orchestrator.presets_tab import LlamaPresetsTab

    help_from({})
    svc = ServiceConfig(id="l", name="l", kind="llamacpp", command=f"llama-server --models-preset {tmp_path / 'p.ini'}")
    tab = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]))
    assert tab._key_info(None, "top_p") == (None, None)


def test_strata_tab_flags_unknown_flags_and_keys(tmp_path, qapp, help_from, monkeypatch):
    from vram_orchestrator.strata_tab import StrataPresetsTab

    help_from({"strata-poly": "strata-poly-help.txt"})
    root = tmp_path / "polystrata"
    (root / "serve").mkdir(parents=True)
    (root / "serve" / "runconfig.py").write_text(
        'EDITABLE = [\n'
        '    ("sampling.temperature", ("float",), "Default temperature"),\n'
        '    ("reasoning_effort", ("enum", ["low", "high"]), "Effort"),\n'
        ']\n'
    )
    (root / "serve" / "server.py").write_text('a = cfg.get("vision")\nb = cfg.get("allowed_hosts")\n')
    (root / "setup.py").write_text('SETUP_KEYS = frozenset({"port", "gpus_asked"})\n')
    model = tmp_path / "m.gguf"
    model.touch()
    profile = root / "strata-m.json"
    profile.write_text(json.dumps({"exe": "/x/strata-poly", "args": ["--model", str(model)], "cwd": str(root),
                                   "model_name": "m", "port": 8080}))
    monkeypatch.setattr(S, "STRATA_PRESETS_PATH", tmp_path / "strata-presets.ini")
    svc = ServiceConfig(id="p", name="p", kind="polystrata", command=f"python launch.py --config {profile}")
    tab = StrataPresetsTab(Config(general=GlobalConfig(), services=[svc]))

    def problem(key):
        return tab._key_info("m", key).problem

    for fine in ("--max-context", "sampling.temperature", "reasoning_effort", "port", "gpus_asked", "vision.gpu",
                 "allowed_hosts", "model_name", "exe"):
        assert problem(fine) is None, fine
    assert problem("--max-ctx") == "The engine has no flag --max-ctx. Did you mean --max-context?"
    assert "Did you mean reasoning_effort?" in problem("reasoning-effort")
    assert "Did you mean sampling.temperature?" in problem("sampling.temprature")  # a documented block
    assert problem("made_up_key").startswith("PolyStrata does not document a key made_up_key")
    assert tab._key_info("m", "reasoning_effort").entry.description == "Effort"
    assert tab._key_info("m", "--max-context").entry.name == "--max-context"
