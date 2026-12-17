"""Benchmarks are found in their folder, one that is broken harms nothing, and the guides to adding one are right:
the README's example is run as it stands there."""

import re
import sys
from pathlib import Path

import pytest

from tests.test_bench_tools import both  # noqa: F401 (a fixture)
from tests.test_benchmarks import (  # noqa: F401 (the fixture is autouse)
    BUILT_IN,
    finish,
    free_port,
    nothing_left,
    suite_for,
)
from vram_orchestrator import benchmarks
from vram_orchestrator.benchmarks.framework import types as Y
from vram_orchestrator.benchmarks.framework.discovery import Broken, load_tools
from vram_orchestrator.benchmarks.framework.types import Phase
from vram_orchestrator.config import Config

FOLDER = Path(benchmarks.__file__).parent
ROOT = FOLDER.parent.parent
GUIDES = [FOLDER / "README.md", FOLDER / "ADDING_A_BENCHMARK.md", ROOT / "docs" / "BENCHMARKS.md"]


@pytest.fixture
def add(tmp_path, monkeypatch):
    """add(name, code): as if a file were put in the benchmarks' folder. Returns the tools found then."""
    folder = tmp_path / "added"
    folder.mkdir()
    monkeypatch.setattr(benchmarks, "__path__", [*benchmarks.__path__, str(folder)])
    monkeypatch.setattr("vram_orchestrator.benchmarks.framework.discovery.FOLDER", benchmarks.__path__)

    def put(name: str, code: str) -> dict:
        path = folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(code)
        return {t.id: t for t in load_tools()}

    yield put
    for name in [n for n, m in sys.modules.items() if (getattr(m, "__file__", None) or "").startswith(str(folder))]:
        del sys.modules[name]
        vars(benchmarks).pop(name.rpartition(".")[2], None)


TOOL = '''
from {up}framework.suite import Tool
class Mine(Tool):
    id, title, about = "{id}", "Mine", "Says nothing."
    def settings(self, config): return []
    def run(self, run): pass
'''


def test_the_ones_here_are_found_in_their_order():
    tools = [t for t in load_tools() if t.id in BUILT_IN]
    assert [t.id for t in tools] == BUILT_IN and not any(isinstance(t, Broken) for t in tools)


def test_what_is_set_by_default_can_be_run(both, tmp_path):  # noqa: F811
    for info in suite_for(both.config, tmp_path).infos():
        if info.id not in BUILT_IN:
            continue
        assert info.problem == "" and info.settings, info.id
        assert len({s.key for s in info.settings}) == len(info.settings)
        assert all(s.help for s in info.settings), info.id
        Y.checked(info.settings, {})
        assert all(s.default is False for s in info.settings if s.warning), info.id  # a risk is off by default


def test_a_file_or_a_folder_adds_one(add):
    tools = add("my_file.py", TOOL.format(up=".", id="mine"))
    assert set(tools) >= {*BUILT_IN, "mine"} and list(tools)[:len(BUILT_IN)] == BUILT_IN  # after those here
    tools = add("my_folder/__init__.py", TOOL.format(up="..", id="other"))
    assert {"mine", "other"} <= set(tools)
    add("_helper.py", "raise RuntimeError")  # not a benchmark, and not looked at
    assert "_helper.py" not in {t.id for t in load_tools()}


@pytest.mark.parametrize(("code", "said"), [
    ("import there_is_no_such_module", "there_is_no_such_module"),
    ("def f(:", "SyntaxError"),
    ("raise SystemExit(1)", "SystemExit"),
    ("x = 1", "no benchmark"),
    ("from .model_comparison import ModelComparison", "no benchmark"),  # only what a file defines itself is its
    (TOOL.format(up=".", id="models"), "is Model comparison's"),
    (TOOL.format(up=".", id="../x"), "cannot name a folder"),
    (TOOL.format(up=".", id="work"), "cannot name a folder"),
    (TOOL.format(up=".", id=""), "has no id"),
])
def test_a_broken_one_is_listed_with_the_reason(add, tmp_path, code, said):
    tools = add("my_broken.py", code)
    assert set(tools) >= {*BUILT_IN, "my_broken.py"}
    info = tools["my_broken.py"].info(Config())
    assert info.title == "my_broken" and said in info.problem


def test_settings_that_fail_are_a_problem_of_that_one(add, tmp_path):
    tools = add("my_odd.py", TOOL.format(up=".", id="odd").replace("return []", "return 1 / 0"))
    infos = {i.id: i for i in suite_for(Config(), tmp_path, *tools.values()).infos()}
    assert "ZeroDivisionError" in infos["odd"].problem and set(infos) >= set(BUILT_IN)


def test_the_readmes_example_works_as_it_stands(add, both, tmp_path):  # noqa: F811
    code, = re.findall(r"```python\n(.*?)```", GUIDES[0].read_text(), re.S)
    tool = add("my_first_word.py", code)["first-word"]
    (both.llama / "broken").touch()
    suite = suite_for(both.config, tmp_path, tool)
    suite.start("first-word", {"port": free_port(), "runs": 2})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    rows = state.tables[0].rows
    assert len(rows) == 4 and "not enough VRAM" in rows[0][2] and float(rows[3][1]) > 0 and rows[3][2] == ""


@pytest.mark.parametrize("guide", GUIDES, ids=lambda p: p.name)
def test_the_guides_name_what_exists(guide):
    text = guide.read_text()
    links = re.findall(r"\]\((?!http|#)([^)#]+)", text)
    paths = [p for p in re.findall(r"`([\w./-]+(?:\.(?:py|md|cu)|/))`", text)
             if not p.startswith(("my_", "...", "state/"))]  # state/: made when the orchestrator runs
    places = (guide.parent, ROOT, FOLDER, FOLDER.parent, FOLDER / "framework")
    assert paths
    assert [p for p in links if not (guide.parent / p).exists()] == []
    made = {"answers.md", "result.md", "serve/server.py"}  # by a run; PolyStrata's
    assert [p for p in paths if p not in made and not any((at / p).exists() for at in places)] == []


def test_the_agents_guide_names_what_there_is():
    """The calls and fields it tells to use."""
    from vram_orchestrator.benchmarks.framework import client, measure, servers, suite

    text = GUIDES[1].read_text()
    run = suite.Run(None, Y.BenchState("t", "r", {}, 0.0), FOLDER, FOLDER)
    for name in set(re.findall(r"\brun\.(\w+)", text)):
        assert hasattr(run, name), f"run.{name}"
    for name in set(re.findall(r"\bmeasure\.(\w+)", text)) - {"py"}:
        assert hasattr(measure, name), name
    answer = client.Answer(0.0)
    for name in ("speed", "reading", "wait", "text", "calls", "tokens", "prompt_tokens", "drafted", "accepted", "error"):
        assert f"`{name}`" in text and hasattr(answer, name)
    for name in ("models_setting", "model_setting", "port_setting", "chosen_models", "facts_of", "models", "long_prompts", "FACTS", "Step"):
        assert name in text and hasattr(servers, name)
    assert set(re.findall(r"^\| `([A-Z]+)`(?:, `([A-Z]+)`)? \|", text, re.M)) == {("INT", "FLOAT"), ("BOOL", ""), ("TEXT", ""), ("CHOICE", ""), ("PICK", "")}
    assert {k.name for k in Y.Kind} == {"INT", "FLOAT", "BOOL", "TEXT", "CHOICE", "PICK"}
