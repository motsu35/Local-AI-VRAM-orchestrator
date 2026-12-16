"""Performance → Benchmarks. No GPU and no real tool: a stand-in PolyStrata server that has room for a
certain number of tokens, and stand-ins for nvcc, cmake and nvidia-smi."""

import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from tests.fakes import fake_view
from tests.model_files import PolyStrata, model
from vram_orchestrator import bench_formats as F
from vram_orchestrator import bench_parallel as B
from vram_orchestrator import bench_suite as S
from vram_orchestrator import control
from vram_orchestrator import strata_presets as presets
from vram_orchestrator.bench_suite import BenchError, Kind, Phase, Setting, Suite, Table, Tool
from vram_orchestrator.config import Config
from vram_orchestrator.control import RpcError
from vram_orchestrator.gpu import GpuSnapshot
from vram_orchestrator.scheduler import MiB

# Answers like PolyStrata's server; all requests together have room for ROOM tokens (the window's size does not matter).
SERVER = """
import json, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
arg = lambda name, default=None: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
cfg = json.loads(pathlib.Path(arg("--config")).read_text())
here = pathlib.Path(__file__).parent
with open(here / "started.txt", "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "args": cfg["args"], "log": cfg.get("log")}) + "\\n")
if (here / "broken").exists():
    print("not enough VRAM for the model"); sys.exit(1)
held, lock = [0], threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"loaded": true}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = int(len(body["messages"][0]["content"]) / 3.3)
        say = lambda event: (self.wfile.write(b"data: " + json.dumps(event).encode() + b"\\n\\n"), self.wfile.flush())
        self.send_response(200); self.end_headers()
        with lock: held[0] += prompt
        time.sleep(0.05)
        if held[0] > ROOM:
            say({"error": {"message": "not enough VRAM to grow the attention cache; existing rows are preserved"}})
        else:
            for i in range(4):
                say({"choices": [{"delta": {"content": "x"}}]}); time.sleep(0.01)
            while (here / "hang").exists(): time.sleep(0.05)
            say({"choices": [{"delta": {}, "finish_reason": "length"}],
                 "usage": {"prompt_tokens": prompt, "completion_tokens": body["max_tokens"]}})
        with lock: held[0] -= prompt
ThreadingHTTPServer(("127.0.0.1", int(arg("--port"))), Handler).serve_forever()
""".replace("ROOM", "40000")


def until(what, seconds: float = 30.0):
    deadline = time.monotonic() + seconds
    while not (found := what()):
        assert time.monotonic() < deadline, "it did not happen"
        time.sleep(0.02)
    return found


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Orch:
    """What a Suite needs of the orchestrator."""

    def __init__(self, config: Config):
        self.config = config
        self.said: list[str] = []
        self.cards = 0  # taken and not given back

    def notify(self, level, message: str) -> None:
        self.said.append(message)

    def take_card(self, run) -> None:
        self.cards += 1

    def give_card(self) -> None:
        self.cards -= 1


@pytest.fixture(autouse=True)
def nothing_left(monkeypatch):
    monkeypatch.setattr(B, "SETTLE", 0.0)
    yield
    if (run := Suite.current) is not None:
        run.stop()
        until(lambda: Suite.current is None)


@pytest.fixture
def poly(tmp_path):
    ps = PolyStrata(tmp_path)
    (ps.root / "serve" / "server.py").write_text(SERVER)
    weights = model(ps.models / "a.gguf")
    pack = ps.pack(ps.models / "a-pack")
    (pack / "expert-profile.txt").write_text("learned")
    ps.file = ps.profile("a", weights, pack)
    ps.profile("b", weights, pack)
    return ps


def suite_for(config: Config, tmp_path: Path, *tools: Tool) -> Suite:
    return Suite(Orch(config), list(tools) or None, tmp_path / "results")


def finish(suite: Suite):
    until(lambda: not suite.state().running)
    return suite.state()


# ----- the framework ------------------------------------------------------------------------------------


class Toy(Tool):
    id, title, about = "toy", "Toy", "Does what the test says."

    def __init__(self, do=lambda run: None):
        self.do = do

    def settings(self, config):
        return [Setting("what", "What", Kind.CHOICE, "x", choices=["x", "y"], main=True),
                Setting("n", "How many", Kind.INT, 3, low=1, high=9), Setting("on", "On", Kind.BOOL, True),
                Setting("part", "Part", Kind.FLOAT, 0.5, low=0, high=1), Setting("text", "Text", Kind.TEXT, "")]

    def run(self, run):
        self.do(run)


def test_settings_are_checked_and_filled_up():
    spec = Toy().settings(None)
    assert S.checked(spec, {"n": "4", "nonsense": 1}) == {"what": "x", "n": 4, "on": True, "part": 0.5, "text": ""}
    for bad in ({"n": 10}, {"n": "many"}, {"what": "z"}, {"part": 1.5}, {"part": float("nan")}):
        with pytest.raises(RpcError, match="not possible"):
            S.checked(spec, bad)


def test_a_run_is_shown_kept_and_gives_the_gpu_back(tmp_path):
    def do(run):
        assert suite.orch.cards == 1
        run.say("half", 0.5)
        run.table(Table("T", [S.Column("A"), S.Column("B")], [["1", "a|b"]]))
        run.note("a note")

    suite = suite_for(Config(), tmp_path, Toy(do))
    suite.start("toy", {"what": "y"})
    state = finish(suite)
    assert (state.phase, state.progress, state.error) == (Phase.DONE, 1.0, "") and suite.orch.cards == 0
    until(lambda: suite.orch.said == ["Benchmark finished: Toy"])
    (kept,) = suite.runs("toy")
    assert kept.subject == "y" and kept.phase == Phase.DONE
    assert suite.result("toy", kept.run) == state  # as it was, from its file
    assert "| 1 | a\\|b |" in (Path(state.folder) / "result.md").read_text()
    for bad in ("../../x", "20200101-000000"):
        with pytest.raises(RpcError, match="no result"):
            suite.result("toy", bad)


def test_one_at_a_time_and_a_failure_is_told(tmp_path):
    def do(run):
        run.table(Table("T", [S.Column("A")], [["1"]]))
        while run.settings["n"] == 1:
            run.wait(0.01)
        raise BenchError("no room\nat all")

    suite = suite_for(Config(), tmp_path, Toy(do))
    suite.start("toy", {"n": 1})
    with pytest.raises(RpcError, match="Toy is running"):
        suite.start("toy", {})
    assert S.in_hand()
    suite.stop()
    assert finish(suite).phase == Phase.STOPPED and suite.orch.said == [] and not S.in_hand()
    suite.start("toy", {"n": 2})
    state = finish(suite)
    assert state.phase == Phase.FAILED and state.error == "no room\nat all" and state.tables  # what it had stays
    until(lambda: suite.orch.said == ["Benchmark failed: Toy: no room"])
    assert suite.orch.cards == 0
    assert len(suite.runs("toy")) == 2


def test_stopping_ends_the_programs_it_started_and_no_others(tmp_path):
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    # A shell that dies at once and leaves a program behind, as a server that crashed leaves its engine.
    left = lambda run: run.start(["sh", "-c", "sleep 61 & exec true"], run.folder / "o")  # noqa: E731
    seen = []

    def do(run):
        p = left(run)
        p.wait()
        seen.extend(pid for pid in psutil.pids() if _group(pid) == p.pid)
        run.output_of(["sleep", "62"], run.folder / "o2")

    suite = suite_for(Config(), tmp_path, Toy(do))
    try:
        suite.start("toy", {})
        until(lambda: len(Suite.current._programs) == 2)
        pids = Suite.current.pids()
        assert len(pids) == 1 and len(seen) == 1
        suite.stop()
        assert finish(suite).phase == Phase.STOPPED
        until(lambda: not any(_alive(p) for p in [*pids, *seen]))
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def _group(pid: int) -> int:
    try:
        return os.getpgid(pid)
    except OSError:
        return 0


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def test_a_tool_that_cannot_run_here_says_why(tmp_path):
    infos = suite_for(Config(), tmp_path).infos()
    assert [i.id for i in infos] == ["parallel", "formats"]
    assert all("PolyStrata" in i.problem and not i.settings for i in infos)


def test_the_gpu_is_the_benchmarks_alone(monkeypatch, tmp_path):
    """A real Orchestrator with a stand-in card: it waits until the card is free, and then nothing else is granted."""
    from vram_orchestrator.config import GlobalConfig, ServiceConfig
    from vram_orchestrator.orchestrator import Orchestrator

    cfg = Config(general=GlobalConfig(api_port=0), services=[ServiceConfig("llama", "llama.cpp", "llamacpp", "x", url="http://127.0.0.1:1")])
    orch = Orchestrator(cfg, headless=True, config_path=tmp_path / "config.toml")
    card = SimpleNamespace(free=2000 * MiB)
    orch.gpu = SimpleNamespace(snapshot=lambda: GpuSnapshot(total=12000 * MiB, free=card.free, available=True), name="GPU",
                               shutdown=lambda: None)
    go = []
    orch.benchmarks = suite = Suite(orch, [Toy(lambda run: [run.wait(0.01) for _ in iter(lambda: bool(go), True)])], tmp_path / "r")
    s = orch.scheduler
    with orch.lock:
        s.observe_service("llama", True, 0, True, time.monotonic())
        s.observe_service("llama", True, 9000 * MiB, True, time.monotonic())  # busy with a model
        s.observe_gpu(True, 12000 * MiB, card.free)
    suite.start("toy", {})
    until(lambda: "available" in suite.state().step)
    assert suite.state().phase == Phase.WAITING and s.services["llama"].unload == "graceful"
    card.free = 11900 * MiB
    with orch.lock:
        s.observe_service("llama", True, 0, False, time.monotonic())
        s.services["llama"].unload = None
        s.observe_gpu(True, 12000 * MiB, card.free)
    until(lambda: suite.state().phase == Phase.RUNNING)
    with orch.lock:
        d = s.request("llama", "m", 100 * MiB, time.monotonic())
    assert d.status == "wait" and "benchmark" in d.message
    go.append(1)
    finish(suite)
    with orch.lock:
        assert s.exclusive is None and s.request("llama", "m", 100 * MiB, time.monotonic()).status == "granted"
        assert not s.services[S.SERVICE].running


# ----- parallel requests ----------------------------------------------------------------------------------


def test_parallel_requests_end_to_end(poly, tmp_path):
    before = {p: p.read_bytes() for p in (poly.file, poly.models / "a-pack" / "expert-profile.txt")}
    suite = suite_for(poly.config("a"), tmp_path)
    info = suite.infos()[0]
    assert info.settings[0].choices == ["a", "b"] and info.settings[0].main
    port = free_port()
    suite.start("parallel", {"model": "a", "levels": "2, 1", "tokens": 64, "first": 8192, "largest": 32768, "port": port})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    speed, context = state.tables
    assert [r[0] for r in speed.rows] == ["1", "2"] and all(float(r[2]) > 0 and r[-1] == "0" for r in speed.rows)
    one, two = context.rows
    assert int(one[1].replace(",", "")) > 30000 and one[-1] == "the largest asked for"
    # Two have 40,000 tokens together: 8k and 16k pass, 32k fails, and half way between does too.
    assert 16000 < int(two[1].replace(",", "")) < 20000 and two[-1].startswith("not enough VRAM")
    assert {p: p.read_bytes() for p in before} == before  # the engine writes to copies
    started = [json.loads(line) for line in (poly.root / "serve" / "started.txt").read_text().splitlines()]
    for s in started:
        assert s["argv"][s["argv"].index("--port") + 1] == str(port) and s["argv"][s["argv"].index("--host") + 1] == "127.0.0.1"
        assert s["args"][s["args"].index("--expert-profile") + 1].startswith(state.folder) and s["log"].startswith(state.folder)
    assert started[0]["args"][started[0]["args"].index("--max-context") + 1] == "32768" and "--parallel" not in started[0]["argv"]
    assert started[1]["argv"][-2:] == ["--parallel", "2"]


def test_stopping_in_the_middle_of_the_requests(poly, tmp_path):
    (poly.root / "serve" / "hang").touch()
    suite = suite_for(poly.config("a"), tmp_path)
    suite.start("parallel", {"levels": "2", "port": free_port(), "context": False})
    until(lambda: "warming up" in suite.state().step)
    pids = until(Suite.current.pids)
    suite.stop()
    assert finish(suite).phase == Phase.STOPPED
    assert not any(_alive(p) for p in pids)


def test_a_server_that_does_not_start(poly, tmp_path):
    (poly.root / "serve" / "broken").touch()
    suite = suite_for(poly.config("a"), tmp_path)
    suite.start("parallel", {"levels": "1", "port": free_port()})
    state = finish(suite)
    assert state.phase == Phase.FAILED and "not enough VRAM for the model" in state.error


def test_a_port_in_use_is_left_alone(poly, tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        suite = suite_for(poly.config("a"), tmp_path)
        suite.start("parallel", {"levels": "1", "port": s.getsockname()[1]})
        assert "in use" in finish(suite).error
    assert not (poly.root / "serve" / "started.txt").exists()


def test_running_out_of_ram_ends_the_step(poly, tmp_path, monkeypatch):
    (poly.root / "serve" / "hang").touch()
    monkeypatch.setattr(B, "ram_available", lambda: 0)
    suite = suite_for(poly.config("a"), tmp_path)
    suite.start("parallel", {"levels": "1", "port": free_port(), "speed": False, "first": 4096})
    state = finish(suite)
    assert state.tables[0].rows == [["1", "–", "–", "–", "the PC ran out of RAM"]]


@pytest.mark.parametrize("text", ["", "x", "0", "65", "1,2,a"])
def test_bad_levels(text):
    with pytest.raises(BenchError, match="Requests at once"):
        B.parse_levels(text)


def test_levels_and_prompts():
    assert B.parse_levels("8, 1 2,2") == [1, 2, 8]
    prompts = B.long_prompts(3, 1000, "some text. " * 500)
    assert len({p[:200] for p in prompts}) == 3 and all(3300 < len(p) < 3500 for p in prompts)


def test_the_profiles_copy_has_nothing_that_is_the_users(poly, tmp_path):
    cfg = presets.read(poly.file)
    cfg.update(port=8095, parallel=4, idle_unload_s=60, log="/somewhere/engine.log")
    poly.file.write_text(presets.dumps(cfg))
    copy = presets.read(B.copy_profile(poly.file, tmp_path, "t", 4096))
    assert not {"port", "parallel", "idle_unload_s"} & set(copy) and copy["log"] == str(tmp_path / "engine-t.log")
    assert (tmp_path / "expert-profile.txt").read_text() == "learned"


# ----- weight formats ---------------------------------------------------------------------------------------

PRINTS = """INFO,device,Some GPU
INFO,experts,8
INFO,hidden,2048
INFO,ff,512
WARN,the pool is small
SKIP,Q4_K,its blocks do not divide 512
CHECK,IQ2_XXS,2.0625,0.005,0.005,1
CHECK,IQ4_XS,4.25,0.2,0.005,0
CSV,format,bpw,mib_per_expert,gate_us,gateup_us,down_us,step_us,gate4_us,gateup4_us,down4_us,step4_us
CSV,IQ4_XS,4.25,1.59,9,14,20,STEP,30,40,50,90
CSV,IQ2_XXS,2.0625,0.77,7,11,11,22,23,40,50,88"""


@pytest.fixture
def compiler(poly, tmp_path, monkeypatch):
    """Stand-ins for the CUDA toolkit; .calls lists what was run."""
    (poly.root / "engine" / "include" / "strata" / "kernels").mkdir(parents=True)
    (poly.root / "engine" / "include" / "strata" / "kernels" / "native_mmvq.hpp").touch()
    ggml = poly.root / "engine" / "third_party" / "strata-ggml" / "ggml"
    ggml.mkdir(parents=True)
    (ggml / "CMakeLists.txt").touch()
    tools, calls = tmp_path / "bin", tmp_path / "calls.txt"
    tools.mkdir()
    bench = ('#!/bin/sh\necho "bench warp=$STRATA_SLOTS_WARP other=$STRATA_OTHER $@" >> ' + str(calls)
             + '\nif [ -n "$STRATA_SLOTS_WARP" ]; then s=17; else s=34; fi\ncat <<X\n' + PRINTS.replace("STEP", "$s") + "\nX\n")
    (tmp_path / "bench.sh").write_text(bench)
    scripts = {
        "nvidia-smi": "echo 8.6",
        "nm": 'echo "T strata::kernels::native_mmvq_ids(int)"',
        "nvcc": f'while [ "$1" != -o ]; do shift; done; cp {tmp_path / "bench.sh"} "$2"; chmod +x "$2"',
        "cmake": 'case "$*" in *"--target help"*) echo "strata_kernels: phony";; *"--target ggml-base"*) mkdir -p "$2/src"; '
                 'touch "$2/src/libggml-base.a";; *"--target strata_kernels"*) mkdir -p "$2"; '
                 '[ -f "$2/libstrata_kernels.a" ] || touch "$2/libstrata_kernels.a";; esac',
    }
    for name, script in scripts.items():
        (tools / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {calls}\n{script}\n')
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.setenv("STRATA_OTHER", "1")
    return SimpleNamespace(poly=poly, tools=tools, calls=lambda: calls.read_text().splitlines())


def test_weight_formats_end_to_end(compiler, tmp_path):
    suite = suite_for(compiler.poly.config("a"), tmp_path)
    suite.start("formats", {"formats": "iq2_xxs, IQ4_XS", "runs": 2})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    (table,) = state.tables
    assert [r[0] for r in table.rows] == ["IQ2_XXS", "IQ4_XS (wrong results)"]  # fastest first
    assert table.rows[1][5:7] == ["34.0", "1.55×"] and table.rows[1][-1] == "17.0 (-50%)"
    assert "the pool is small" in state.notes and any("Q4_K was left out" in n for n in state.notes)
    runs = [c for c in compiler.calls() if c.startswith("bench ")]
    # In turns, and without switches of the orchestrator's own environment.
    assert [re.match(r"bench warp=(1?) other= ", c)[1] for c in runs] == ["", "1", "", "1"]
    assert all("--formats IQ2_XXS,IQ4_XS" in c for c in runs)
    suite.start("formats", {"runs": 1, "warp": False})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    assert len(state.tables[0].columns) == 8 and "--formats" not in compiler.calls()[-1]
    assert sum(c.startswith("nvcc") for c in compiler.calls()) == 1  # what was built is used again
    assert sum("--target ggml-base" in c for c in compiler.calls()) == 1


def test_weight_formats_says_what_is_missing(compiler, tmp_path, monkeypatch):
    (compiler.tools / "nvcc").unlink()
    monkeypatch.setattr(F, "toolkit_path", lambda: str(compiler.tools))
    suite = suite_for(compiler.poly.config("a"), tmp_path)
    suite.start("formats", {})
    assert "nvcc not found" in finish(suite).error
    suite.start("formats", {"formats": "IQ2;rm"})
    assert "is not a format's name" in finish(suite).error


def test_the_bench_source_is_shipped_and_prints_what_is_parsed():
    text = F.SOURCE.read_text()
    for kind in ("INFO", "WARN", "SKIP", "CHECK", "CSV"):
        assert f'"{kind},' in text
    for name in ("bpw", "mib_per_expert", "gate_us", "down_us", "step_us", "step4_us"):
        assert name in text


# ----- over the control API, and in the tab -------------------------------------------------------------------


def served(suite: Suite) -> SimpleNamespace:
    """A fake_view whose benchmark calls go through the real API and its codec to `suite`."""
    from vram_orchestrator.client import InProcess

    suite.orch.benchmarks = suite
    service = control.ControlService(suite.orch, headless=False)
    transport = InProcess(service)
    names = ("benchmarks", "benchmark_start", "benchmark_stop", "benchmark_state", "benchmark_runs", "benchmark_result")
    return fake_view(**{n: (lambda *a, n=n: transport.call(n, *a)) for n in names})


@pytest.fixture
def tab(qapp, tmp_path):
    from vram_orchestrator.bench_tab import BenchmarksTab

    made = []

    def make(*tools, orch=None):
        suite = suite_for(orch or Config(), tmp_path, *tools)
        t = BenchmarksTab(served(suite))
        t.suite = suite
        t.resize(900, 700)
        t.show()
        made.append(t)
        spin(qapp, lambda: t.page() is not None)
        return t

    yield make
    for t in made:
        t.close()
        t.deleteLater()


def spin(qapp, what):
    deadline = time.monotonic() + 15
    while not what():
        assert time.monotonic() < deadline, "it did not happen"
        qapp.processEvents()
        time.sleep(0.005)


def test_the_tab_starts_a_benchmark_and_shows_its_results(qapp, tab):
    go = []

    def do(run):
        run.say("Working <hard>", 0.4)
        while not go:
            run.wait(0.01)
        run.table(Table("Speeds", [S.Column("A", "what <A> is"), S.Column("B")], [["1", "2"], ["3", "4"]], "careful"))

    t = tab(Toy(do))
    page = t.page()
    assert t.list.count() == 1 and not page.settings.content.isVisible()  # folded
    page.settings.header.click()
    assert page.settings.content.isVisible()
    assert page.values() == {"what": "x", "n": 3, "on": True, "part": 0.5, "text": ""}
    page.fields["n"].widget.setValue(5)
    page.start.click()
    spin(qapp, lambda: page.start.text() == "Stop benchmark" and "hard" in page.step.text())
    assert t.suite.state().settings["n"] == 5 and page.bar.isVisible() and "&lt;hard&gt;" in page.step.text()
    go.append(1)
    spin(qapp, lambda: page.tables.count() == 1 and page.start.text() == "Start benchmark")
    from vram_orchestrator.bench_tab import TableView

    (view,) = page.findChildren(TableView)
    assert view.tree.topLevelItemCount() == 2 and "&lt;A&gt;" in view.tree.headerItem().toolTip(0)
    spin(qapp, lambda: page.earlier.count() == 1 and page.results_row.isVisible())
    page.copy.click()
    assert "| 3 | 4 |" in qapp.clipboard().text()


def test_the_tab_stops_one_and_shows_earlier_ones(qapp, tab):
    def do(run):
        run.table(Table("T", [S.Column("n")], [[str(run.settings["n"])]]))
        while run.settings["n"] == 1:
            run.wait(0.01)

    t = tab(Toy(do))
    page = t.page()
    t.suite.start("toy", {"n": 7, "what": "y"})  # from elsewhere (another client)
    spin(qapp, lambda: page.earlier.count() == 1 and page.tables.count() == 1)
    assert page.values()["n"] == 7 and page.values()["what"] == "y"  # goes on from the last run's settings
    page.fields["n"].widget.setValue(1)
    page.start.click()
    spin(qapp, lambda: page.start.text() == "Stop benchmark" and page.start.isEnabled())
    page.start.click()
    spin(qapp, lambda: page.earlier.count() == 2 and "Stopped" in page.step.text())
    page.earlier.setCurrentIndex(1)
    spin(qapp, lambda: page._state is not None and page._state.settings["n"] == 7)
    assert page.values()["n"] == 1  # looking does not change the settings


def test_the_tab_says_why_it_cannot_run(qapp, tab):
    t = tab()
    assert t.list.count() == 2
    for row in range(2):
        t.list.setCurrentRow(row)
        assert not t.page().start.isEnabled() and "PolyStrata" in t.page().info.problem


def test_the_real_tools_draw(qapp, tab, poly):
    t = tab(orch=poly.config("a"))
    page = t.page()
    assert page.start.isEnabled() and page.values() == S.checked(page.info.settings, {})
    t.list.setCurrentRow(1)
    assert t.page() is not page and t.page().values() == S.checked(t.page().info.settings, {})


def test_a_reused_pid_is_never_signalled(monkeypatch):
    """A pid that is in use again belongs to someone else."""
    p = subprocess.Popen(["true"], start_new_session=True)
    p.wait()
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("signalled"))
    monkeypatch.setattr(os, "killpg", lambda *a: pytest.fail("signalled"))
    assert S._left_behind(p) == []
