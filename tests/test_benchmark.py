"""Benchmarking setting values: the value helpers, measuring, both tools' backends (against fake
servers) and the presets tab's ranges, button and write-back."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fakes import view_for


def server_store(tab):
    """The real store behind the tab's (which reaches it over the control API)."""
    return tab.orch.store.server_stores()[tab.KIND]

from vram_orchestrator import benchmark as B
from vram_orchestrator import presets as P
from vram_orchestrator import strata_presets as S
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.scheduler import Decision

# ----- values -----------------------------------------------------------------------------


def test_parse_values():
    assert B.parse_values("0.0,0.2, 0.3,,0.5 ,0.2") == ["0.0", "0.2", "0.3", "0.5"]
    assert B.parse_values(" , ") == []


def test_combinations_cover_every_pair():
    combos = B.combinations({"a": ["1", "2"], "b": ["x", "y", "z"]})
    assert len(combos) == 6 and combos[0] == {"a": "1", "b": "x"} and combos[-1] == {"a": "2", "b": "z"}


def test_value_of_and_with_values():
    body = "; note\nctx-size = 4096\n  min-p = 0.0,0.1\n!--no-draft\nmin-p = 0.05"
    assert B.value_of(body, "min-p") == "0.05"  # the last line wins, as the programs read it
    assert B.value_of(body, "ctx-size") == "4096" and B.value_of(body, "top-k") is None
    out = B.with_values(body, {"ctx-size": "8192", "--no-draft": "x", "top-k": "40"})
    assert out.splitlines() == ["; note", "ctx-size = 8192", "  min-p = 0.0,0.1", "--no-draft = x", "min-p = 0.05",
                                "top-k = 40"]


def test_settled_speed_runs_until_two_agree():
    speeds = iter([10.0, 14.0, 15.0, 15.2, 99.0])
    seen = []
    speed, runs = B.settled_speed(lambda: next(speeds), seen.append)
    assert runs == [10.0, 14.0, 15.0, 15.2] and speed == pytest.approx(15.1) and seen == [1, 2, 3, 4]
    growing = iter(range(10, 1000, 10))  # never settles: stops at MAX_RUNS
    speed, runs = B.settled_speed(lambda: float(next(growing)))
    assert len(runs) == B.MAX_RUNS and speed == pytest.approx(55.0)


# ----- fake servers --------------------------------------------------------------------------


class Server:
    def __init__(self, handler_cls):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.httpd.app = self
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    @property
    def app(self):
        return self.server.app

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def send(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def stream(self, speed, n, timings=True, delay=0.0):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for _ in range(n):
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n')
            if delay:
                time.sleep(delay)
        last = {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"completion_tokens": n}}
        if timings:
            last["timings"] = {"predicted_per_second": speed, "predicted_n": n}
        self.wfile.write(f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode())


def speed_of(opts):
    return 20.0 + 10.0 * float(opts.get("x", 0))


class Router(Handler):
    """llama-server in router mode: reads the presets file, loads a section, streams at a speed
    that depends on its x."""

    def do_GET(self):
        app = self.app
        if self.path.startswith("/models"):
            presets = P.Presets.load(app.ini)
            if "reload=1" in self.path:
                app.reloads += 1
                for name in list(app.loaded):
                    if presets.sections.get(name) != app.loaded[name]:
                        del app.loaded[name]  # a changed preset is unloaded
            data = []
            for name in presets.sections:
                if name == "*":
                    continue
                args = ["llama-server"] + (["--model", f"/m/{name}.gguf", "--mmproj", "/m/proj.gguf"]
                                           if name == "M" else [])
                value = "loaded" if name in app.loaded else "unloaded"
                st = {"value": value, "args": args}
                if name in app.fail:
                    st = {"value": "unloaded", "args": args, "failed": True, "exit_code": 1}
                data.append({"id": name, "status": st})
            self.send(200, {"data": data})

    def do_POST(self):
        app = self.app
        body = self.body()
        if self.path == "/models/load":
            app.loaded = {body["model"]: P.Presets.load(app.ini).sections[body["model"]]}
            self.send(200, {"success": True})
        elif self.path == "/v1/chat/completions":
            app.chats.append(body)
            opts = {**P.options(P.Presets.load(app.ini).sections.get("*", "")), **P.options(app.loaded[body["model"]])}
            self.stream(speed_of(opts), body["max_tokens"])


class FakeOrch:
    def __init__(self):
        self.requests, self.activity_calls, self.restarts = [], 0, []
        self.procs = {}

    def request(self, sid, model, nbytes):
        self.requests.append((sid, model))
        return Decision("wait", retry_after=0.01) if len(self.requests) == 1 else Decision("granted")

    def activity(self, sid):
        self.activity_calls += 1

    def restart_service(self, sid):
        self.restarts.append(sid)


@pytest.fixture
def router(tmp_path):
    srv = Server(Router)
    srv.ini = tmp_path / "presets.ini"
    srv.ini.write_text("version = 1\n\n[*]\nctx-size = 4096\n\n[M]\nx = 0.1\ntop-k = 40\n\n[Other]\nx = 9\n")
    srv.loaded, srv.reloads, srv.chats, srv.fail = {}, 0, [], set()
    yield srv
    srv.close()


def run(job):
    job._run()  # on this thread
    assert job.finished
    return {"results": job.results, "stopped": job.stopped, "error": job.error}


def test_llama_backend_finds_the_fastest_value(router):
    orch = FakeOrch()
    svc = ServiceConfig(id="llama", name="llama.cpp", kind="llamacpp", url=router.url)
    backend = B.LlamaBackend(orch, svc, router.ini, "M", defaults="ctx-size = 8192\nfit = on",
                             own="x = 0.1\ntop-k = 40\nmodel-draft = /m/d.gguf")
    combos = B.combinations({"x": ["0.0", "0.5", "0.2"]})
    job = B.Job("M", backend, combos)
    done = run(job)

    assert not done["stopped"] and not done["error"]
    assert [r.speed for r in done["results"]] == [20.0, 25.0, 22.0]
    assert B.best(done["results"]).values == {"x": "0.5"}
    # Each test: warm-up, then two runs that agree; the same prompt and seed every time.
    assert [c["max_tokens"] for c in router.chats[:3]] == [B.WARMUP_TOKENS, B.RUN_TOKENS, B.RUN_TOKENS]
    assert len(router.chats) == 9 and {c["seed"] for c in router.chats} == {B.SEED}
    assert {c["model"] for c in router.chats} == {"M~bench"}
    # Queued for VRAM like any client (it had to wait once), and kept from idling out.
    assert orch.requests[:2] == [("llama", "M~bench")] * 2 and orch.activity_calls == 9
    assert (job.state()["done"], job.state()["total"], job.state()["frac"]) == (3, 3, 0.0)
    # The bench section is gone again and the rest of the file is as it was.
    after = P.Presets.load(router.ini).sections
    assert list(after) == ["*", "M", "Other"] and after["M"] == "x = 0.1\ntop-k = 40"


def test_llama_bench_section_is_what_the_editor_shows(router):
    svc = ServiceConfig(id="llama", name="llama.cpp", kind="llamacpp", url=router.url)
    backend = B.LlamaBackend(FakeOrch(), svc, router.ini, "M", "ctx-size = 8192\nload-on-startup = M",
                             "x = 0.0,0.5\ntop-k = 40\nmodel-draft = /m/d.gguf")
    backend.begin()
    section = P.options(backend.section({"x": "0.5"}))
    # editor defaults, then the model's own settings with the tested value, then its files
    assert section == {"ctx-size": "8192", "x": "0.5", "top-k": "40", "model-draft": "/m/d.gguf",
                       "model": "/m/M.gguf", "mmproj": "/m/proj.gguf"}


def test_llama_failed_load_is_one_failed_test(router):
    router.fail.add("M~bench")
    svc = ServiceConfig(id="llama", name="llama.cpp", kind="llamacpp", url=router.url)
    backend = B.LlamaBackend(FakeOrch(), svc, router.ini, "M", "", "x = 1")
    done = run(B.Job("M", backend, B.combinations({"x": ["0", "1"]})))
    assert [r.error for r in done["results"]] == ["llama-server could not load it (exit code 1); see its log"] * 2
    assert B.best(done["results"]) is None and "M~bench" not in P.Presets.load(router.ini).sections


def test_llama_unknown_model_stops_before_any_test(router):
    svc = ServiceConfig(id="llama", name="llama.cpp", kind="llamacpp", url=router.url)
    done = run(B.Job("Nope", B.LlamaBackend(FakeOrch(), svc, router.ini, "Nope", "", ""), [{"x": "1"}]))
    assert "does not list Nope" in done["error"] and done["results"] == []


def test_stop_ends_it_and_cleans_up(router):
    svc = ServiceConfig(id="llama", name="llama.cpp", kind="llamacpp", url=router.url)
    backend = B.LlamaBackend(FakeOrch(), svc, router.ini, "M", "", "x = 1")
    job = B.Job("M", backend, B.combinations({"x": ["0", "1", "2"]}))
    prepare = backend.prepare

    def prepare_then_stop(values):
        if job.results:  # the second test: the user presses Stop
            job.request_stop()
        prepare(values)

    backend.prepare = prepare_then_stop
    done = run(job)
    assert done["stopped"] and len(done["results"]) == 1
    assert "M~bench" not in P.Presets.load(router.ini).sections


class Poly(Handler):
    """PolyStrata: lists the strata-*.json beside it, switches by reading the profile."""

    def models(self):
        app = self.app
        out = []
        for p in sorted(app.dir.glob("strata-*.json")):
            cfg = json.loads(p.read_text())
            current = p == app.current
            out.append({"id": cfg.get("model_name") or p.stem, "config": str(p), "current": current,
                        "status": ("loaded" if app.loaded else "unloaded") if current else "available"})
        return out

    def do_GET(self):
        if self.path == "/api/models":
            self.send(200, {"models": self.models()})

    def do_POST(self):
        app = self.app
        body = self.body()
        if self.path == "/api/models/load":
            entry = next(m for m in self.models() if m["id"] == body["model"])
            app.current, app.loaded = Path(entry["config"]), True
            app.cfg = json.loads(app.current.read_text())  # read at the switch, as PolyStrata does
            app.switches.append(entry["id"])
            self.send(200, entry)
        elif self.path == "/api/models/unload":
            app.loaded = False
            self.send(200, {})
        elif self.path == "/v1/chat/completions":
            self.stream(speed_of(app.cfg), body["max_tokens"])


@pytest.fixture
def poly(tmp_path, monkeypatch):
    d = tmp_path / "polystrata"
    d.mkdir()
    profile = d / "strata-m.json"
    profile.write_text(json.dumps({"exe": "/x/strata-poly", "args": ["--model", "/m/m.gguf"], "model_name": "m",
                                   "aliases": ["mm"], "x": 0.1}))
    monkeypatch.setattr(S, "APPLIED_PATH", tmp_path / "applied.json")
    srv = Server(Poly)
    srv.dir, srv.current, srv.loaded, srv.cfg, srv.switches = d, profile, True, {}, []
    srv.profile = profile
    yield srv
    srv.close()


def test_strata_backend_switches_between_test_profiles(poly):
    orch = FakeOrch()
    svc = ServiceConfig(id="poly", name="PolyStrata", kind="polystrata", url=poly.url)
    backend = B.StrataBackend(orch, svc, poly.profile, "m", defaults="y = 1", own="x = 0.1")
    done = run(B.Job("m", backend, B.combinations({"x": ["0.3", "0.0", "0.6"]})))

    assert not done["error"] and [r.speed for r in done["results"]] == [23.0, 20.0, 26.0]
    # Alternating copies, so every switch reads its profile; then back to the model it had.
    assert poly.switches == ["m~bench-a", "m~bench-b", "m~bench-a", "m"]
    assert sorted(p.name for p in poly.dir.iterdir()) == ["strata-m.json"]
    assert json.loads(poly.profile.read_text())["x"] == 0.1 and orch.restarts == []


def test_strata_test_profile_has_defaults_and_values_but_not_the_names(poly):
    svc = ServiceConfig(id="poly", name="PolyStrata", kind="polystrata", url=poly.url)
    backend = B.StrataBackend(FakeOrch(), svc, poly.profile, "m", defaults="y = 1\nx = 5", own="x = 0.1")
    cfg = backend.profile_for({"x": "0.4"}, "m~bench-a")
    assert cfg["x"] == 0.4 and cfg["y"] == 1 and cfg["model_name"] == "m~bench-a" and "aliases" not in cfg


def test_strata_restarts_when_nothing_was_loaded_before(poly):
    poly.loaded = False
    orch = FakeOrch()
    orch.procs = {"poly": object()}
    svc = ServiceConfig(id="poly", name="PolyStrata", kind="polystrata", url=poly.url)
    backend = B.StrataBackend(orch, svc, poly.profile, "m", "", "x = 0")
    run(B.Job("m", backend, B.combinations({"x": ["0", "1"]})))
    assert orch.restarts == ["poly"] and not poly.loaded
    assert sorted(p.name for p in poly.dir.iterdir()) == ["strata-m.json"]


def test_bench_profiles_are_not_the_users():
    assert S.BENCH_TAG == B.BENCH_TAG


def test_profiles_skip_bench_copies(tmp_path):
    (tmp_path / "strata-m.json").write_text(json.dumps({"args": [], "model_name": "m"}))
    (tmp_path / "strata-m~bench-a.json").write_text(json.dumps({"args": [], "model_name": "m~bench-a"}))
    assert list(S.profiles(tmp_path)) == ["m"]
    assert [p.name for p in B.stale_files(tmp_path)] == ["strata-m~bench-a.json"]
    B.remove_stale(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["strata-m.json"]


# ----- measuring -------------------------------------------------------------------------------


class Plain(Handler):
    def do_POST(self):
        body = self.body()
        mode = self.server.app.mode
        if mode == "no-timings":
            self.stream(0, body["max_tokens"], timings=False, delay=0.002)
        elif mode == "short":
            self.stream(50, 10)
        elif mode == "refused":
            self.send(503, {"error": "loading"})


@pytest.fixture
def plain():
    srv = Server(Plain)
    yield srv
    srv.close()


def test_chat_speed_without_timings_times_the_stream(plain):
    plain.mode = "no-timings"
    speed = B.chat_speed(plain.url, "m", 100, threading.Event())
    assert 50 < speed < 2000  # ~2 ms a token, the first token's wait left out


def test_chat_speed_errors(plain):
    plain.mode = "short"
    with pytest.raises(B.BenchError, match="stopped after 10 tokens"):
        B.chat_speed(plain.url, "m", 100, threading.Event())
    plain.mode = "refused"
    with pytest.raises(B.BenchError, match="refused the request \\(503\\)"):
        B.chat_speed(plain.url, "m", 100, threading.Event())
    stop = threading.Event()
    stop.set()
    plain.mode = "no-timings"
    with pytest.raises(B.Stopped):
        B.chat_speed(plain.url, "m", 100, stop)


# ----- the tab ---------------------------------------------------------------------------------


class FakeBackend(B.Backend):
    def __init__(self, gate=None):
        self.values = {}
        self.gate = gate
        self.ended = False

    def prepare(self, values):
        if self.gate is not None:
            self.gate.wait(5)
        self.values = values

    def generate(self, max_tokens):
        return 10.0 + float(self.values["min-p"]) * 100 + float(self.values.get("top-k", 0))

    def end(self):
        self.ended = True


@pytest.fixture
def tab(tmp_path, qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from vram_orchestrator.presets_tab import LlamaPresetsTab

    models = tmp_path / "models"
    models.mkdir()
    (models / "M.gguf").touch()
    ini = tmp_path / "p.ini"
    ini.write_text("version = 1\n\n[*]\nctx-size = 4096\n\n[M]\nmin-p = 0.05\ntop-k = 40\n")
    svc = ServiceConfig(id="l", name="l", kind="llamacpp",
                        command=f"llama-server --models-dir {models} --models-preset {ini}")
    cfg = Config(general=GlobalConfig(), services=[svc])
    t = LlamaPresetsTab(cfg, orch=view_for(cfg))
    answers = {}
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: (answers.pop("text"), True))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: messages.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: messages.append(a[2]))
    t.answers, t.messages, t.ini = answers, messages, ini
    t.models.setCurrentRow(0)
    t.show()
    return t


def wait_for(cond, qapp, timeout=10):
    deadline = time.monotonic() + timeout
    while not cond():
        qapp.processEvents()
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


def menu_texts(tab, line_no):
    from PySide6.QtGui import QTextCursor
    from PySide6.QtWidgets import QMenu

    menu = QMenu()
    tab._editor_menu(menu, QTextCursor(tab.override.document().findBlockByNumber(line_no)))
    return [(a.text(), a.isEnabled()) for a in menu.actions() if not a.isSeparator()], menu


def test_range_is_typed_in_shaded_and_saved_as_it_was(tab, qapp):
    texts, _menu = menu_texts(tab, 0)
    assert texts == [("Benchmark value range…", True)]
    assert not tab.bench.isVisibleTo(tab)

    tab.answers["text"] = "0.0, 0.1,0.05"
    tab.benchmark.ask_range("min-p")
    assert tab.override.toPlainText() == "min-p = 0.0,0.1,0.05\ntop-k = 40"
    assert "min-p" in tab.override.shaded and tab.bench.isVisibleTo(tab) and tab.bench.text() == "Start benchmark"
    texts, _menu = menu_texts(tab, 0)
    assert texts[1] == ("Remove benchmark range (back to 0.05)", True)

    # Saving writes the value it had; the range stays in the editor.
    assert not tab.has_changes()
    tab.defaults.setPlainText("ctx-size = 8192")
    assert tab.save()
    assert P.Presets.load(tab.ini).sections["M"] == "min-p = 0.05\ntop-k = 40"
    assert tab.override.toPlainText() == "min-p = 0.0,0.1,0.05\ntop-k = 40" and not tab.has_changes()

    # It goes with the model: another model shows none, coming back shows it again.
    tab.models.setCurrentRow(-1)
    assert not tab.bench.isVisibleTo(tab)
    tab.models.setCurrentRow(0)
    assert "min-p" in tab.override.shaded and tab.bench.isVisibleTo(tab)

    tab.benchmark.remove_range("min-p")
    assert tab.override.toPlainText() == "min-p = 0.05\ntop-k = 40" and not tab.override.shaded
    assert not tab.bench.isVisibleTo(tab)


def test_benchmark_puts_the_fastest_values_in(tab, qapp, monkeypatch):
    gate = threading.Event()
    backend = FakeBackend(gate)
    monkeypatch.setattr(server_store(tab), "backend", lambda model, defaults, own: backend)
    tab.answers["text"] = "0.0,0.2,0.1"
    tab.benchmark.ask_range("min-p")
    tab.answers["text"] = "40,20"
    tab.benchmark.ask_range("top-k")
    tab.bench.click()

    assert tab.benchmark.state is not None and tab.bench.text() == "Stop benchmark - 0% (0/6 tests done)"
    assert not tab.save() and "is running" in tab.messages[-1]  # no saving while it runs
    texts, _menu = menu_texts(tab, 0)
    assert texts[0] == ("Benchmark value range…", False)
    gate.set()
    wait_for(lambda: tab.benchmark.state is None, qapp)

    assert tab.override.toPlainText() == "min-p = 0.2\ntop-k = 40"  # 10 + 20 + 40: the fastest
    assert not tab.override.shaded and not tab.bench.isVisibleTo(tab) and backend.ended
    assert "fastest with min-p = 0.2, top-k = 40 at 70.0 tokens/s" in tab.hint.text()
    assert "min-p = 0.0, top-k = 20: 30.00 tokens/s" in tab.hint.toolTip()
    assert tab.has_changes()  # put in the settings, not saved


def test_progress_text_and_stop(tab, qapp, monkeypatch):
    gate = threading.Event()
    backend = FakeBackend(gate)
    monkeypatch.setattr(server_store(tab), "backend", lambda model, defaults, own: backend)
    tab.answers["text"] = "0.0,0.2,0.1,0.3"
    tab.benchmark.ask_range("min-p")
    tab.bench.click()
    server_store(tab)._job._progress(1, 0.5)
    tab.benchmark.poll()
    assert tab.bench.text() == "Stop benchmark - 37% (1/4 tests done)"
    tab.bench.click()
    assert tab.bench.text() == "Stopping benchmark…" and not tab.bench.isEnabled()
    assert tab.save()  # stopping: saving is fine again
    gate.set()
    wait_for(lambda: tab.benchmark.state is None, qapp)
    assert "stopped" in tab.hint.text() and tab.override.toPlainText().startswith("min-p = 0.0,0.2,0.1,0.3")
    assert tab.bench.text() == "Start benchmark" and tab.bench.isVisibleTo(tab)


def test_one_value_is_not_a_benchmark(tab, qapp):
    tab.answers["text"] = "0.3"
    tab.benchmark.ask_range("min-p")
    tab.bench.click()
    assert tab.benchmark.state is None and "at least two values" in tab.messages[-1]


def test_stale_bench_sections_are_dropped(tmp_path, qapp):
    from vram_orchestrator.presets_tab import LlamaPresetsTab

    ini = tmp_path / "p.ini"
    ini.write_text("version = 1\n\n[*]\n\n[M]\nx = 1\n\n[M~bench]\nx = 2\n")
    svc = ServiceConfig(id="l", name="l", kind="llamacpp", command=f"llama-server --models-preset {ini}")
    t = LlamaPresetsTab(Config(general=GlobalConfig(), services=[svc]))
    assert [t.models.item(i).data(256) for i in range(t.models.count())] == ["M"]
    assert t.save() and "M~bench" not in P.Presets.load(ini).sections


def test_strata_tab_saves_the_value_a_range_replaced(tmp_path, qapp, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from vram_orchestrator.strata_tab import StrataPresetsTab

    d = tmp_path / "polystrata"
    d.mkdir()
    model = tmp_path / "m.gguf"
    model.touch()
    profile = d / "strata-m.json"
    profile.write_text(json.dumps({"exe": "/x/strata-poly", "args": ["--model", str(model), "--tail-skip", "6"],
                                   "cwd": str(d), "model_name": "m"}))
    monkeypatch.setattr(S, "STRATA_PRESETS_PATH", tmp_path / "strata-presets.ini")
    monkeypatch.setattr(S, "APPLIED_PATH", tmp_path / "applied.json")
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("2,4,6,8", True))
    svc = ServiceConfig(id="p", name="p", kind="polystrata", command=f"python launch.py --config {profile}")
    tab = StrataPresetsTab(Config(general=GlobalConfig(), services=[svc]))
    tab.models.setCurrentRow(0)
    assert tab.override.toPlainText() == "--tail-skip = 6"
    tab.benchmark.ask_range("--tail-skip")
    tab.defaults.setPlainText("sampling.top_k = 20")
    assert tab.save()
    cfg = json.loads(profile.read_text())
    assert cfg["args"][-2:] == ["--tail-skip", "6"] and cfg["sampling"] == {"top_k": 20}
    assert tab.override.toPlainText() == "--tail-skip = 2,4,6,8" and "--tail-skip" in tab.override.shaded
    assert not tab.has_changes()
    backend = tab.store.backend("m", tab.defaults.toPlainText(), tab.doc.section("m"))
    assert isinstance(backend, B.StrataBackend) and backend.profile == profile
