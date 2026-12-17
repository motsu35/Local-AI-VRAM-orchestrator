"""The benchmarks that run models (comparison, speed by context, drafting, quality), for both engines, and what
they have in common. No GPU and no real tool: tests/bench_files.py's server."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.bench_files import SERVER, right_answer, right_answers
from tests.model_files import PolyStrata, model
from tests.test_benchmarks import (  # noqa: F401 (the fixture is autouse)
    finish,
    free_port,
    nothing_left,
    suite_for,
)
from vram_orchestrator import strata_presets as presets
from vram_orchestrator.benchmarks.framework import servers as V
from vram_orchestrator.benchmarks.framework import types as Y
from vram_orchestrator.benchmarks.framework.client import Answer
from vram_orchestrator.benchmarks.framework.suite import BenchError, Run
from vram_orchestrator.benchmarks.framework.types import (
    BenchState,
    Column,
    Phase,
    Setting,
    Table,
)
from vram_orchestrator.benchmarks.quality import judge, run_code
from vram_orchestrator.benchmarks.quality import tasks as T
from vram_orchestrator.config import Config, ServiceConfig
from vram_orchestrator.control import RpcError

MOE = {"qwen35moe.expert_used_count": 8, "qwen35moe.expert_feed_forward_length": 512}


@pytest.fixture
def both(tmp_path):
    """A llama.cpp service with models l-small and l-moe, and a PolyStrata one with p-poly and p-native."""
    ps = PolyStrata(tmp_path)
    (ps.root / "serve" / "server.py").write_text(SERVER)
    weights = model(ps.models / "p.gguf", context=65536, experts=64 * 1024**2, **MOE)
    pack = ps.pack(ps.models / "p-pack", native=True)
    ps.profile("p-poly", weights, pack)
    ps.profile("p-native", weights, pack, native=True)
    llama = tmp_path / "llama"
    llama.mkdir()
    (llama / "server.py").write_text(SERVER)
    folder = tmp_path / "gguf"
    model(folder / "l-small.gguf", "llama", context=8192)
    model(folder / "l-moe.gguf", **MOE)
    ini = tmp_path / "presets.ini"
    ini.write_text("version = 1\n\n[*]\nc = 4096\nngl = 99\n\n[l-small]\nload-on-startup = true\nspec-type = draft-mtp\nmd = own-mtp.gguf\n")
    config = ps.config("p-poly")
    config.services.append(ServiceConfig(
        "llama", "llama.cpp", "llamacpp", url="http://127.0.0.1:1", cwd=str(tmp_path), env={"LLAMA_API_KEY": "secret", "MINE": "1"},
        command=f"{sys.executable} {llama / 'server.py'} --models-dir {folder} --models-preset {ini} --port 8081 --host 0.0.0.0 "
                "--api-key=secret -c 9999 --models-max 2 --jinja"))
    started = lambda engine: [json.loads(ln) for ln in (  # noqa: E731
        {"llama": llama, "strata": ps.root / "serve"}[engine] / "started.txt").read_text().splitlines()]
    return SimpleNamespace(config=config, ps=ps, llama=llama, ini=ini, started=started, strata=ps.root / "serve")


L_SMALL, L_MOE, P_POLY, P_NATIVE = "l-small (llama.cpp)", "l-moe (llama.cpp)", "p-poly (PolyStrata)", "p-native (PolyStrata)"


# ----- the models -----------------------------------------------------------------------------------------------


def test_the_models_of_both_engines_and_what_their_files_say(both):
    assert list(V.models(both.config)) == [L_MOE, L_SMALL, P_NATIVE, P_POLY]
    assert V.facts_of(both.config, P_POLY) == {"context": 65536, "hidden": 2048, "ff": 512, "experts": 8}
    assert V.facts_of(both.config, L_SMALL) == {"context": 8192, "hidden": 2048}
    assert V.facts_of(both.config, "gone (llama.cpp)") == {}
    only = Config(services=[s for s in both.config.services if s.kind == "llamacpp"])
    assert list(V.models(only)) == [L_MOE, L_SMALL]
    with pytest.raises(RpcError, match="no llama.cpp service.*no PolyStrata service"):
        V.models(Config())


def test_llama_runs_as_its_service_does_but_on_its_own(both, tmp_path):
    before = both.ini.read_bytes()
    run = Run(both.config, BenchState("t", "r", {"port": free_port()}, 0.0), tmp_path, tmp_path)
    m = V.models(both.config)[L_SMALL]
    with m.source.serve(run, m.name, V.Step("x", 2000, 3)) as server:
        assert server.get("/models")["data"][0]["status"]["value"] == "loaded"
    said, = both.started("llama")
    argv = said["argv"]
    assert "--jinja" in argv and "--models-dir" in argv  # its own flags stay
    assert not {"-c", "9999", "8081", "0.0.0.0", "--api-key=secret", "2", str(both.ini)} & set(argv)
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and argv.count("--port") == argv.count("--models-preset") == 1
    # The defaults by whichever name they were set, and the step's over them; only its own model, loaded when asked to.
    assert said["opts"] == {"ctx-size": "6000", "n-gpu-layers": "99", "parallel": "3", "spec-type": "draft-mtp",
                            "model-draft": "own-mtp.gguf"}
    assert both.ini.read_bytes() == before


@pytest.mark.parametrize(("draft", "expected"), [
    (V.Draft(V.Drafter.OFF), {"spec-type": "none"}),
    (V.Draft(V.Drafter.MTP, 4), {"spec-type": "draft-mtp", "spec-draft-n-max": "4", "model-draft": "own-mtp.gguf"}),
    (V.Draft(V.Drafter.DFLASH2, 6, "/d.gguf"), {"spec-type": "draft-dflash2", "spec-draft-n-max": "6", "model-draft": "/d.gguf"}),
    (V.Draft(V.Drafter.DFLASH2), {"spec-type": "draft-dflash2"}),  # another drafter's file is not given to it
])
def test_llama_drafters(both, draft, expected):
    opts = V.LlamaSource(both.config).options("l-small", V.Step("x", 100, draft=draft))
    assert {k: v for k, v in opts.items() if "spec" in k or "draft" in k} == expected


def test_strata_drafters(both, tmp_path):
    poly, native = (both.ps.root / f"strata-p-{n}.json" for n in ("poly", "native"))

    def made(profile, *draft):
        return presets.read(V.copy_profile(profile, tmp_path, V.Step("t", 4096, draft=V.Draft(*draft))))

    cfg = made(native, V.Drafter.MTP, 5)
    assert cfg["drafting"] == "mtp" and cfg["mtp"] is True
    assert cfg["args"][-2:] == ["--spec", "5"] and cfg["user_args"] == ["--spec", "5"]
    cfg = made(native, V.Drafter.OFF)
    assert cfg["drafting"] == "off" and cfg["mtp"] is False and "user_args" not in cfg
    cfg = made(poly, V.Drafter.DFLASH2, None, "/drafter")
    assert cfg["args"][cfg["args"].index("--draft-model") + 1] == "/drafter"
    assert cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1] == "1024"
    # Without its file strata-poly would run MTP and not say so.
    with pytest.raises(BenchError, match="needs DFlash2's own model"):
        made(poly, V.Drafter.DFLASH2)


# ----- comparison ------------------------------------------------------------------------------------------------


def compare(both, tmp_path, **settings):
    suite = suite_for(both.config, tmp_path)
    suite.start("models", {"port": free_port(), "long": 1000, "tokens": 32, "window": 4096, **settings})
    return finish(suite)


def test_model_comparison(both, tmp_path):
    state = compare(both, tmp_path)
    assert state.phase == Phase.DONE, state.error
    (table,) = state.tables
    assert [r[0] for r in table.rows] == [L_MOE, L_SMALL, P_NATIVE, P_POLY]
    for row in table.rows:
        assert all(Y.number(x) is not None for x in row[1:8]) and row[2] == "1,234" and row[6:] == ["3.0", "5.0", ""]
    asked = json.loads((both.llama / "asked.txt").read_text().splitlines()[0])
    assert asked["chat_template_kwargs"] == {"enable_thinking": False} and asked["ignore_eos"] is True
    assert json.loads((both.strata / "asked.txt").read_text().splitlines()[0])["reasoning_effort"] == "none"


@pytest.mark.parametrize(("settings", "models"), [
    ({"models": [P_NATIVE, P_POLY]}, [L_MOE, L_SMALL]),
    ({"models": [L_MOE, P_NATIVE]}, [L_SMALL, P_POLY]),
])
def test_which_models_are_compared(both, tmp_path, settings, models):
    state = compare(both, tmp_path, **settings)
    assert [r[0] for r in state.tables[0].rows] == models
    assert state.subject == "2 of 4: " + ", ".join(m.split(" ")[0] for m in models)


def test_the_models_are_listed_by_engine(both, tmp_path):
    groups = {"llama.cpp": [L_MOE, L_SMALL], "PolyStrata": [P_NATIVE, P_POLY]}
    main = {i.id: next(s for s in i.settings if s.main) for i in suite_for(both.config, tmp_path).infos()}
    assert {k: main[k].groups for k in ("models", "quality", "context", "drafts")} == dict.fromkeys(
        ("models", "quality", "context", "drafts"), groups)
    assert main["parallel"].groups == {"PolyStrata": ["p-native", "p-poly"]}
    assert list(main["formats"].groups) == ["", "llama.cpp", "PolyStrata"]
    assert main["models"].kind == Y.Kind.PICK and main["context"].kind == Y.Kind.CHOICE


def test_no_model_chosen(both, tmp_path):
    with pytest.raises(RpcError, match="Models: choose at least one"):
        compare(both, tmp_path, models=[L_MOE, L_SMALL, P_NATIVE, P_POLY])


def test_a_model_that_fails_does_not_end_the_comparison(both, tmp_path):
    (both.llama / "broken").touch()
    state = compare(both, tmp_path)
    assert state.phase == Phase.DONE
    rows = state.tables[0].rows
    assert rows[0][1] == "–" and "not enough VRAM for the model" in rows[0][-1] and rows[2][-1] == ""
    (both.strata / "broken").touch()
    assert "No model could be measured" in compare(both, tmp_path).error


# ----- speed by context --------------------------------------------------------------------------------------------


def test_speed_by_context(both, tmp_path):
    suite = suite_for(both.config, tmp_path)
    suite.start("context", {"model": L_SMALL, "lengths": "1k, 4k, 16k", "tokens": 32, "port": free_port()})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    assert state.settings["largest"] is None and state.from_model == {"largest": 8192}  # the model's
    (table,) = state.tables
    sizes = [int(r[0].replace(",", "")) for r in table.rows]
    assert len(sizes) == 2 and 950 < sizes[0] < 1100 and 3900 < sizes[1] < 4200  # as the server counts them
    assert any("16,384" in n for n in state.notes)
    assert "largest = 8192 (from the model)" in (Path(state.folder) / "result.md").read_text()


def test_speed_by_context_goes_on_until_it_fails(both, tmp_path):
    suite = suite_for(both.config, tmp_path)
    suite.start("context", {"model": P_POLY, "lengths": "2000 60000", "largest": 100_000, "port": free_port()})
    state = finish(suite)
    assert state.phase == Phase.DONE
    good, bad = state.tables[0].rows
    assert good[-1] == "" and good[-2] == "100%" and bad[-1].startswith("not enough VRAM") and bad[0] == "60,000"


# ----- drafting ------------------------------------------------------------------------------------------------------


def drafts(both, tmp_path, **settings):
    suite = suite_for(both.config, tmp_path)
    suite.start("drafts", {"port": free_port(), "tokens": 64, "runs": 1, **settings})
    state = finish(suite)
    return state, state.tables[0] if state.tables else None


def test_drafting_compares_mtp_and_dflash2(both, tmp_path):
    state, table = drafts(both, tmp_path, model=L_SMALL, mtp="2 8", dflash2="4", file="/d.gguf")
    assert state.phase == Phase.DONE, state.error
    assert [r[:2] for r in table.rows] == [["No drafting", "–"], ["MTP", "2"], ["MTP", "8"], ["DFlash2", "4"]]
    assert [r[6] for r in table.rows] == ["–", "70%", "40%", "60%"]
    main = next(i for i, c in enumerate(table.columns) if c.main)
    assert Y.best_rows(table)[main] == {2} and float(table.rows[2][5][:-1]) > 1.5


def test_drafting_says_when_the_drafter_did_not_run(both, tmp_path):
    (both.strata / "no-dflash2").touch()
    state, table = drafts(both, tmp_path, model=P_NATIVE, mtp="4", dflash2="6", drafters=["No drafting"])
    assert [r[0] for r in table.rows] == ["MTP", "DFlash2"] and table.rows[0][-1] == ""
    assert "isn't downloaded" in table.rows[1][-1] and table.rows[1][2] == "–"


def test_strata_poly_runs_each_drafter_once(both, tmp_path):
    _state, table = drafts(both, tmp_path, model=P_POLY, mtp="2,4,6")
    assert [r[:2] for r in table.rows] == [["No drafting", "–"], ["MTP", "its own"], ["DFlash2", "its own"]]
    assert "needs DFlash2's own model" in table.rows[2][-1]


# ----- quality -------------------------------------------------------------------------------------------------------


@pytest.fixture
def run(tmp_path):
    return Run(Config(), BenchState("quality", "r", {}, 0.0), tmp_path, tmp_path)


@pytest.mark.parametrize("task", T.TASKS, ids=lambda t: t.name)
def test_every_task_can_be_answered(task, run):
    """The right answer passes, and neither nothing nor another task's answer does."""
    def judged(answer: dict) -> str:
        if task.judge is None:
            return "; ".join(map(str, run_code(run, T.code_of(answer.get("text", "")), task.checks)))
        return task.judge(answer.get("text", ""), [{"name": n, "arguments": json.dumps(a)} for n, a in answer.get("calls", [])])

    assert judged(right_answer(task)) == ""
    assert judged({}) and judged({"text": "I do not know. 7"})


def test_quality_check(both, tmp_path):
    answers = right_answers()
    (both.llama / "answers.json").write_text(json.dumps(answers))
    wrong = next(m["content"] for m in T.TASKS[0].messages)
    (both.strata / "answers.json").write_text(json.dumps(answers | {wrong: {"text": "```python\ndef to_roman(n): return 'I'\n```"}}))
    suite = suite_for(both.config, tmp_path)
    suite.start("quality", {"models": [L_MOE, P_NATIVE], "port": free_port(), "code": True})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    table, failed = state.tables
    assert table.rows[0][:5] == [L_SMALL, "100%", "8/8", "7/7", "7/7"] and table.rows[1][:3] == [P_POLY, "95%", "7/8"]
    assert [r[:2] for r in failed.rows] == [[P_POLY, "Code: Roman numerals"]] and "not 'MCMXCIV'" in failed.rows[0][2]
    tip = dict(suite.result("quality", state.run).tables[1].tips[0, 2])  # kept with the results
    assert "to_roman(1994) → 'MCMXCIV'" in tip["Expected"] and "to_roman(1994) → 'I'" in tip["What the model gave"]
    assert "to_roman(0) → raises ValueError" in tip["Expected"] and "Roman numeral" in tip["The task"]
    assert "def to_roman(n): return 'I'" in (Path(state.folder) / "answers.md").read_text()
    assert not list(Path(state.folder).glob("job.*"))


def test_counting_an_answer_as_correct(both, tmp_path):
    """The right answer with other formatting: the user decides, and the figures follow."""
    answers = right_answers()
    locker = next(t for t in T.TASKS if t.name == "Find the fact").messages[0]["content"]
    answers[locker] = {"text": "**Teal-47**"}
    for folder in (both.llama, both.strata):
        (folder / "answers.json").write_text(json.dumps(answers))
    suite = suite_for(both.config, tmp_path)
    suite.start("quality", {"models": [L_MOE, P_NATIVE], "port": free_port()})
    first = finish(suite)
    assert [r[:5] for r in first.tables[0].rows] == [[L_SMALL, "93%", "–", "7/7", "6/7"], [P_POLY, "93%", "–", "7/7", "6/7"]]
    assert next(i for i in suite.infos() if i.id == "quality").markable == first.tables[1].title
    state = suite.mark("quality", first.run, 1, True)
    models, wrong = state.tables
    assert [r[:5] for r in models.rows] == [[L_SMALL, "93%", "–", "7/7", "6/7"], [P_POLY, "100%", "–", "7/7", "7/7"]]
    assert wrong.marked == [1] and models.rows[1][5:] == first.tables[0].rows[1][5:]
    assert state.notes[-1] == f"Counted as correct by hand: {P_POLY}, Answers: Find the fact."
    assert suite.result("quality", first.run) == state == suite.state()  # it is kept
    folder = Path(state.folder)
    assert "✓ counted as correct ('**Teal-47**', not 'Teal-47')" in (folder / "result.md").read_text()
    assert not list(folder.glob("*.new"))
    suite.mark("quality", first.run, 1, True)  # twice is once
    back = suite.mark("quality", first.run, 1, False)
    assert back.tables == first.tables and back.notes == first.notes
    for row in (-1, 2):
        with pytest.raises(RpcError, match="no such row"):
            suite.mark("quality", first.run, row, True)
    with pytest.raises(RpcError, match="no result"):
        suite.mark("quality", "../x", 0, True)


def test_only_a_run_that_ended_can_be_marked(both, tmp_path):
    (both.llama / "hang").touch()
    suite = suite_for(both.config, tmp_path)
    suite.start("quality", {"models": [L_MOE, P_NATIVE, P_POLY], "port": free_port()})
    with pytest.raises(RpcError, match="not ended"):
        suite.mark("quality", suite.state().run, 0, True)
    suite.stop()
    finish(suite)


def test_quality_check_without_running_code(both, tmp_path, monkeypatch):
    from vram_orchestrator.benchmarks import quality

    monkeypatch.setattr(quality, "run_code", lambda *a: pytest.fail("ran code"))
    (both.llama / "answers.json").write_text(json.dumps(right_answers()))
    suite = suite_for(both.config, tmp_path)
    setting = next(s for i in suite.infos() if i.id == "quality" for s in i.settings if s.key == "code")
    assert setting.default is False and "crude" in setting.warning and "abliterated or untrusted" in setting.warning
    assert setting.label in setting.warning  # how to do without
    suite.start("quality", {"models": [L_MOE, P_NATIVE, P_POLY], "port": free_port()})  # as it is by default
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    assert state.tables[0].rows[0][:5] == [L_SMALL, "100%", "–", "7/7", "7/7"] and "7%" in state.tables[0].note
    assert any("Without the code tasks" in n for n in state.notes)
    asked = len((both.llama / "asked.txt").read_text().splitlines())
    assert asked == 1 + 14  # the warm-up, and the tasks that are left


@pytest.mark.parametrize(("code", "stopped"), [
    ("import os\ndef f(): return os.getcwd()", "os is not available"),
    ("def f(): return open('/etc/hostname').read()", "raises NameError"),
    ("def f(): return __import__('os').getcwd()", "it uses __import__"),
    ("import re\ndef f(): return re.enum.sys.modules['os'].getcwd()", "raises AttributeError"),
    ("import collections\ndef f(): return collections._sys.version", "raises AttributeError"),
    ("import math\ndef f(): return math.__loader__", "it uses .__loader__"),
    ("def f(): return ().__class__.__base__.__subclasses__()", "it uses .__"),
    ("def f():\n    g = (g.gi_frame.f_back for _ in [1])\n    return g", "it uses .f_back"),
    ("def f():\n    match ():\n        case object(__class__=c):\n            return c.__name__", "hidden attribute"),
    ("def f(): return eval('1')", "raises NameError"),
    ("def f(): return getattr(1, 'real')", "raises NameError"),
    ("def f(): return type('X', (), {})", "raises TypeError"),
    ("def f():\n    try:\n        1 / 0\n    except Exception as e:\n        return e.__traceback__.tb_frame", "it uses .tb_frame"),
    ("import subprocess\ndef f(): return subprocess.run('id')", "subprocess is not available"),
    ("def f(): return __builtins__", "it uses __builtins__"),
    ("def f():\n    while True: pass", "ran too long"),
    ("def f(): return len([0] * 10**10)", "raises MemoryError"),
    ("def f(): return f()", "raises RecursionError"),
])
def test_code_of_a_model_can_only_compute(code, stopped, run):
    (failed,) = run_code(run, code, [["bool(f()) or True", True]])
    assert stopped in failed.got


def test_what_code_may_use(run):
    code = ("from __future__ import annotations\nimport math, re\nfrom dataclasses import dataclass, field\nfrom typing import *\n"
            "from collections.abc import Iterable\n\n@dataclass\nclass P:\n    x: int\n    y: list[int] = field(default_factory=list)\n\n"
            "    def __init_subclass__(cls): pass\n\n    @property\n    def z(self): return math.floor(self.x / 2)\n\n"
            "def f(n: Optional[int] = 5) -> int:\n    print('hello')\n    return P(n).z if type(n) is int else 0\n\nif __name__ == '__main__':\n"
            "    raise SystemExit(1)\n")
    assert run_code(run, code, [["f()", 2], ["(1, 2)", [1, 2]]]) == []


def test_every_failed_check_is_told(run):
    code = "def f(n):\n    if n == 3: raise KeyError\n    while n == 4: pass\n    return n"
    failed = run_code(run, code, [["f(1)", 1], ["f(2)", "two"], ["f(3)", "raises ValueError"], ["f(4)", 4], ["f(5)", 5]])
    assert [(f.check, f.expected, f.got) for f in failed[:2]] == [("f(2)", "'two'", "2"), ("f(3)", "raises ValueError", "raises KeyError")]
    assert len(failed) == 3 and "ran too long" in failed[2].got  # what came before is not lost
    assert [str(f) for f in failed[:2]] == ["f(2) gives 2, not 'two'", "f(3) raises KeyError, and should raise ValueError"]


@pytest.mark.parametrize(("name", "calls", "text", "problem", "expected", "got"), [
    ("One call", [("get_weather", {"city": "Oslo", "days": 3, "unit": "celsius"})], "", 'get_weather: unit is "celsius", not "fahrenheit"',
     'get_weather(city="Oslo", days=3, unit="fahrenheit")', 'get_weather(city="Oslo", days=3, unit="celsius")'),
    ("Part of a file", [("read_file", {"path": "docs/setup.md", "last_line": 60, "x": 1})], "",
     "read_file: first_line is missing, x was not asked for", 'read_file(path="docs/setup.md", first_line=40, last_line=60)', "x=1"),
    ("The right tool", [("read_file", {"path": "src"})], "", "it called read_file, not search_files", "search_files(", "read_file("),
    ("One call", [], "It is cold <there>.", "no tool was called", "get_weather(", "No tool call. It said:\nIt is cold <there>."),
    ("No tool needed", [("get_weather", {})], "", "it called get_weather, which was not needed", "No tool call", "get_weather()"),
    ("Trains", [], "It is 84 km/h, so 126.", "126, not 252", "252, as the last number", "so 126."),
    ("Extract JSON", [], '{"name": "Mara Lind", "age": 35}', "age is 35, not 34", '"age": 34', '"age": 35'),
    ("Follow the format", [], "fig|plum", "'fig|plum', not 'plum|fig|apple'", "plum|fig|apple", "fig|plum"),
])
def test_what_was_wrong_is_explained(run, name, calls, text, problem, expected, got):
    task = next(t for t in T.TASKS if t.name == name)
    answer = Answer(0.0, text=text, finish="stop", calls=[{"name": n, "arguments": json.dumps(a)} for n, a in calls])
    tip = dict(judge(run, task, answer).explained(task))
    assert list(tip) == ["The task", "Expected", "What the model gave", "What was wrong"]
    assert tip["What was wrong"].startswith(problem) and expected in tip["Expected"] and got in tip["What the model gave"]
    assert tip["The task"][:20] in next(m["content"] for m in task.messages if m["role"] == "user")


def test_code_is_taken_from_the_block_that_has_it():
    text = "Use it so:\n```python\ndef f(): return 1\n```\nand then\n```python\nprint(f())\n```"
    assert T.code_of(text) == "def f(): return 1\n" and T.code_of("def g(): pass") == "def g(): pass"
    assert T.code_of("```python\ndef cut_off(): return 2") == "def cut_off(): return 2"


# ----- tables and settings --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("cell", "n"), [("287,963", 287963), ("288k", 288000), ("1.04×", 1.04), ("17.0 (-50%)", 17), ("5/8", 5),
                                         ("-3", -3), ("–", None), ("", None), ("kernel", None), ("95%", 95)])
def test_numbers_of_cells(cell, n):
    assert Y.number(cell) == n


def test_the_best_of_a_table():
    cols = [Column("Name", text=True), Column("Fast", best="high", main=True), Column("Wait", best="low"), Column("Same", best="high"),
            Column("Size")]
    table = Table("T", cols, [["a", "10", "3", "1", "9"], ["b", "1,000", "–", "1", "8"], ["c", "20", "2", "1", "7"],
                              ["d", "9,999", "1", "1", "6"]], unranked=[3])
    assert Y.best_rows(table) == {1: {1}, 2: {2}}
    assert "| b | **1,000** | – | 1 | 8 |" in Y.markdown(BenchState("t", "r", {}, 0.0, tables=[table]))
    assert Y.best_rows(Table("T", cols, [["a", "10", "3", "1", "9"]])) == {}  # the best of one is nothing


def test_settings_left_to_the_model():
    spec = [Setting("largest", "Largest", Y.Kind.INT, None, low=1, high=1000, from_model="context", manual=5)]
    assert Y.checked(spec, {}) == {"largest": None} and Y.checked(spec, {"largest": 7}) == {"largest": 7}
    assert Y.resolved(spec, {"largest": None}, {"context": 900}) == {"largest": 900}
    assert Y.resolved(spec, {"largest": 7}, {"context": 900}) == {}
    with pytest.raises(RpcError, match="does not say it"):
        Y.resolved(spec, {"largest": None}, {})


def test_weight_formats_lists_moe_models_and_takes_their_shape(both, tmp_path):
    info = next(i for i in suite_for(both.config, tmp_path).infos() if i.id == "formats")
    spec = {s.key: s for s in info.settings}
    assert spec["model"].choices[1:] == [L_MOE, P_NATIVE, P_POLY] and spec["model"].default == L_MOE
    assert Y.resolved(info.settings, Y.checked(info.settings, {}), V.facts_of(both.config, L_MOE)) == {
        "hidden": 2048, "ff": 512, "experts": 8}
    # What was typed for no model does not stand for one that says its own.
    typed = Y.checked(info.settings, {"hidden": 4096, "ff": 640, "experts": 4})
    assert Y.resolved(info.settings, typed, V.facts_of(both.config, L_MOE))["hidden"] == 2048
    assert Y.resolved(info.settings, typed, {}) == {} and Y.resolved(info.settings, typed, {"hidden": 2048}) == {"hidden": 2048}
    import re

    from vram_orchestrator.benchmarks.weight_formats import SOURCE

    known = re.findall(r'\{\d+, "(\w+)"\}', SOURCE.read_text())
    assert sorted(known) == sorted(spec["formats"].choices) and sum(spec["formats"].groups.values(), []) == spec["formats"].choices


def test_a_stream_of_tool_calls():
    a = Answer(0.0)
    for part in ({"index": 0, "function": {"name": "f", "arguments": '{"a"'}}, {"index": 1, "function": {"name": "g"}},
                 {"index": 0, "function": {"arguments": ": 1}"}}):
        a.take({"choices": [{"delta": {"tool_calls": [part]}}]})
    assert a.calls == [{"name": "f", "arguments": '{"a": 1}'}, {"name": "g", "arguments": ""}] and a.first is not None


# ----- deleting --------------------------------------------------------------------------------------------------------


def test_deleting_a_run(both, tmp_path):
    suite = suite_for(both.config, tmp_path)
    folder = suite.results / "models" / "20260101-000000"
    folder.mkdir(parents=True)
    keep = suite.results / "models" / "20260101-000001"
    keep.mkdir()
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "result.json").write_text("{}")
    (suite.results / "models" / "20260101-000002").symlink_to(outside)
    with pytest.raises(RpcError):
        suite.delete("models", "20260101-000000")  # no result: not a run's
    (folder / "result.json").write_text("{}")
    (folder / "log.txt").write_text("x")
    suite.delete("models", "20260101-000000")
    assert not folder.exists() and keep.exists()
    for bad in ("20260101-000002", "20260101-000001", "..", "../models", "", "20260101-000000/../20260101-000001"):
        with pytest.raises(RpcError, match="no result"):
            suite.delete("models", bad)
    assert (outside / "result.json").exists()
