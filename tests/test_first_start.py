"""A fresh install: this machine's files come from the examples, and paths in them work
wherever the project sits."""

import os
import tomllib
from pathlib import Path

from vram_orchestrator import config as C

ROOT = Path(__file__).resolve().parent.parent


def test_every_machine_file_has_an_example_in_git():
    for path, example in C.EXAMPLES.items():
        assert example.exists(), example
        assert path.name in (ROOT / ".gitignore").read_text(), f"{path.name} is not ignored"


def test_missing_files_are_copied_from_their_examples(tmp_path, monkeypatch):
    targets = {tmp_path / "config.toml": ROOT / "config.example.toml",
               tmp_path / "llama-presets.ini": ROOT / "llama-presets.example.ini",
               tmp_path / "strata-presets.ini": ROOT / "strata-presets.example.ini"}
    monkeypatch.setattr(C, "EXAMPLES", targets)
    (tmp_path / "llama-presets.ini").write_text("mine\n")  # an existing file is never replaced
    written = C.ensure_files()
    assert sorted(p.name for p in written) == ["config.toml", "strata-presets.ini"]
    assert (tmp_path / "llama-presets.ini").read_text() == "mine\n"
    assert (tmp_path / "config.toml").read_text() == (ROOT / "config.example.toml").read_text()
    assert C.ensure_files() == []


def test_config_load_copies_the_example(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    monkeypatch.setattr(C, "EXAMPLES", {path: ROOT / "config.example.toml"})
    cfg = C.Config.load(path)
    assert path.exists() and cfg.service("llama") is not None


def test_example_paths_follow_the_project(monkeypatch):
    monkeypatch.setenv("VRAM_ORCH_ROOT", "/srv/ai")
    monkeypatch.setenv("VRAM_ORCH_APP", "/srv/ai/functionals/vram_orchestrator")
    cfg = C.Config.load(ROOT / "config.example.toml")
    llama = cfg.service("llama")
    assert llama.argv()[0] == "/srv/ai/llama.cpp/build/bin/llama-server"
    assert "/srv/ai/functionals/vram_orchestrator/llama-presets.ini" in llama.argv()
    assert llama.workdir() == "/srv/ai"
    forge = cfg.service("forge")
    assert forge.argv()[0] == "/srv/ai/sm/Data/Packages/Stable Diffusion WebUI Forge - Neo/venv/bin/python"
    assert forge.resolved_env()["VIRTUAL_ENV"].startswith("/srv/ai/sm/")
    # what is saved keeps the variables, so the file still works if the project moves
    assert "${VRAM_ORCH_ROOT}" in llama.command


def test_variables_default_to_where_the_project_is():
    assert os.environ["VRAM_ORCH_APP"] == str(C.APP_DIR)
    assert os.environ["VRAM_ORCH_ROOT"] == str(C.APP_DIR.parent.parent)


def test_examples_parse():
    tomllib.loads((ROOT / "config.example.toml").read_text())
    from vram_orchestrator import presets as P

    for name in ("llama-presets.example.ini", "strata-presets.example.ini"):
        assert P.DEFAULTS in P.Presets.load(ROOT / name).sections
