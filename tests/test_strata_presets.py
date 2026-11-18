import json

import pytest

from vram_orchestrator import strata_presets as S
from vram_orchestrator.config import ServiceConfig
from vram_orchestrator.presets import Presets

PROFILE = {
    "exe": "/x/strata-poly",
    "args": ["--model", "/m/a.gguf", "--max-context", "262144", "--tail-skip", "6", "--no-draft"],
    "cwd": "/x",
    "tokenizer": "/m/tok",
    "model_name": "tiel",
    "port": 8080,
    "vision": {"exe": "/x/strata-vision", "gpu": False, "threads": 12},
}
FLINT = dict(PROFILE, model_name="flint", args=["--model", "/m/f.gguf"], vision={})


@pytest.fixture
def env(tmp_path):
    d = tmp_path / "polystrata"
    d.mkdir()
    (d / "strata-tiel.json").write_text(json.dumps(PROFILE, indent=1))
    (d / "strata-flint.json").write_text(json.dumps(FLINT, indent=1))
    applied = tmp_path / "applied.json"

    def run(defaults="", models=None):
        return S.apply(defaults, d, models, applied)

    def read(name):
        return json.loads((d / f"strata-{name}.json").read_text())

    def own(name):
        return S.own_settings(d / f"strata-{name}.json", applied)

    return run, read, own, d


def test_options_syntax():
    body = "; c\n--max-context = 131072\n--vision\n!--no-draft\nsampling.top_k = 20\n!idle_unload_s\n"
    assert S.options(body) == {
        "--max-context": "131072",
        "--vision": S.SWITCH,
        "--no-draft": S.REMOVE,
        "sampling.top_k": "20",
        "idle_unload_s": S.REMOVE,
    }
    for k, v in S.options(body).items():
        assert S.options(S.render(k, v)) == {k: v}


def test_own_settings_show_what_the_profile_already_has(env):
    *_, own, _ = env
    assert own("tiel") == {
        "--max-context": "262144",
        "--tail-skip": "6",
        "--no-draft": S.SWITCH,
        "port": "8080",
        "vision.gpu": "false",
        "vision.threads": "12",
    }  # paths (--model, exe, tokenizer, vision.exe) and setup's keys are left out
    assert "--model" in S.hidden_settings(env[3] / "strata-tiel.json")


def test_unchanged_settings_write_nothing(env):
    run, *_ = env
    assert run() == []
    lines = "\n".join(S.render(k, v) for k, v in env[2]("tiel").items())
    assert run(models={"tiel": lines}) == []


def test_editing_a_model_writes_its_profile(env):
    run, read, own, _ = env
    assert run(models={"tiel": "--max-context = 65536\n--vision\nsampling.temperature = 0.6\nport = 8080\n"}) == [
        "strata-tiel.json"
    ]
    t = read("tiel")
    # Edited flag keeps its place; deleted lines (--tail-skip, --no-draft, vision.*) are gone; paths stay.
    assert t["args"] == ["--model", "/m/a.gguf", "--max-context", "65536", "--vision"]
    assert t["sampling"] == {"temperature": 0.6} and t["vision"] == {"exe": "/x/strata-vision"}
    assert t["exe"] == PROFILE["exe"] and t["tokenizer"] == PROFILE["tokenizer"]


def test_defaults_fill_only_keys_a_profile_does_not_set(env):
    run, read, own, _ = env
    run("--max-context = 131072\nreasoning_effort = medium\n")
    assert S.get(read("tiel"), "--max-context") == [True, "262144"]  # its own value wins
    assert S.get(read("flint"), "--max-context") == [True, "131072"]
    assert read("tiel")["reasoning_effort"] == "medium"
    # Values from the defaults are not listed as the profile's own.
    assert "reasoning_effort" not in own("tiel") and "--max-context" not in own("flint")
    # Changing a default updates it; removing it takes it out again.
    run("--max-context = 32768\n")
    assert S.get(read("flint"), "--max-context") == [True, "32768"] and "reasoning_effort" not in read("tiel")
    run("")
    assert read("flint")["args"] == ["--model", "/m/f.gguf"]


def test_deleting_a_models_line_falls_back_to_the_default(env):
    run, read, own, _ = env
    run("--tail-skip = 2\n", models={"tiel": "--max-context = 262144\n"})
    assert S.get(read("tiel"), "--tail-skip") == [True, "2"]
    assert "--tail-skip" not in own("tiel")


def test_a_default_value_changed_elsewhere_becomes_the_profiles_own(env):
    run, read, own, d = env
    run("reasoning_effort = medium\n")
    t = read("flint")
    t["reasoning_effort"] = "low"  # e.g. PolyStrata's web page
    (d / "strata-flint.json").write_text(json.dumps(t))
    assert own("flint")["reasoning_effort"] == "low"
    run("reasoning_effort = medium\n")
    assert read("flint")["reasoning_effort"] == "low"


def test_protected_keys_and_bad_lines_are_reported():
    p = Presets.parse("[*]\nargs = []\nsampling\n--ok\n")
    assert len(S.problems(p)) == 2


def test_defaults_file_keeps_only_defaults(tmp_path):
    path = tmp_path / "s.ini"
    S.save_defaults("--max-context = 1", path)
    path.write_text(path.read_text() + "\n[tiel]\n--x = 1\n")
    assert S.load(path).sections == {"*": "--max-context = 1"}


def test_profiles_dir_from_service(tmp_path):
    svc = ServiceConfig(id="p", name="p", kind="polystrata", cwd=str(tmp_path),
                        command="python serve/server.py --config sub/strata-a.json --lazy")
    assert S.profiles_dir(svc) == tmp_path / "sub"


# ----- not installed / removing a profile -----------------------------------------------


def _profile(d, name, model):
    cfg = dict(PROFILE, model_name=name, args=["--model", str(model), "--max-context", "4096"])
    p = d / f"strata-{name}.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def test_installed_follows_the_model_files(tmp_path):
    gguf = tmp_path / "a.gguf"
    gguf.touch()
    here = _profile(tmp_path, "here", gguf)
    gone = _profile(tmp_path, "gone", tmp_path / "missing.gguf")
    assert S.installed(here) and not S.installed(gone)
    # extras (expert profile, draft) do not decide it; the pack does
    cfg = json.loads(here.read_text())
    cfg["args"] += ["--expert-profile", "/nope/x.bin", "--pack", str(tmp_path / "packs")]
    here.write_text(json.dumps(cfg))
    assert not S.installed(here)
    (tmp_path / "packs").mkdir()
    assert S.installed(here)


def test_remove_profile_deletes_it_and_its_copies(tmp_path):
    p = _profile(tmp_path, "gone", tmp_path / "missing.gguf")
    for suffix in (".bak", ".setup-orig", ".bak-131072"):
        (tmp_path / (p.name + suffix)).write_text("{}")
    log = tmp_path / "strata-gone.log"
    log.write_text("x")
    other = _profile(tmp_path, "gone2", tmp_path / "missing.gguf")
    applied = tmp_path / "applied.json"
    applied.write_text(json.dumps({str(p): {"k": {}}, str(other): {"k": {}}}))
    removed = S.remove_profile(p, applied)
    assert len(removed) == 4 and not p.exists()
    assert sorted(x.name for x in tmp_path.iterdir()) == ["applied.json", "strata-gone.log", "strata-gone2.json"]
    assert list(json.loads(applied.read_text())) == [str(other)]


@pytest.fixture
def qapp():
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_tab_marks_and_removes_profiles_without_model_files(tmp_path, qapp, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox

    from vram_orchestrator.config import Config, GlobalConfig
    from vram_orchestrator.strata_tab import StrataPresetsTab

    d = tmp_path / "polystrata"
    d.mkdir()
    gguf = tmp_path / "a.gguf"
    gguf.touch()
    start = _profile(d, "here", gguf)
    gone = _profile(d, "gone", tmp_path / "missing.gguf")
    (d / (gone.name + ".setup-orig")).write_text("{}")
    start_gone = _profile(d, "start-gone", tmp_path / "missing2.gguf")
    monkeypatch.setattr(S, "STRATA_PRESETS_PATH", tmp_path / "strata-presets.ini")
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    svc = ServiceConfig(id="polystrata", name="PolyStrata", kind="polystrata",
                        command=f"python launch.py --config {start_gone}")
    tab = StrataPresetsTab(Config(general=GlobalConfig(), services=[svc]))

    items = {tab.models.item(i).data(Qt.UserRole): tab.models.item(i) for i in range(tab.models.count())}
    assert items["here"].text() == "here"
    assert items["gone"].text() == "gone (not installed)"
    tab.models.setCurrentItem(items["here"])
    assert tab.remove.isHidden()
    tab.models.setCurrentItem(items["gone"])
    assert not tab.remove.isHidden()

    tab.defaults.setPlainText("sampling.top_k = 20")  # an unsaved edit survives the removal
    tab.remove.click()
    assert not gone.exists() and not (d / (gone.name + ".setup-orig")).exists()
    assert start.exists() and "gone" not in [tab.models.item(i).data(Qt.UserRole) for i in range(tab.models.count())]
    assert tab.has_changes()
    tab.defaults.setPlainText("")
    assert not tab.has_changes()

    # the profile PolyStrata starts with is never deleted
    tab.models.setCurrentItem(next(tab.models.item(i) for i in range(tab.models.count())
                                   if tab.models.item(i).data(Qt.UserRole) == "start-gone"))
    tab.remove.click()
    assert start_gone.exists() and warnings and "starts with" in warnings[0]
