"""Performance → Memory: the weights by kind, what llama.cpp and PolyStrata report, the event
stream llama.cpp reports on, the report through the control API, and the tab."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import shiboken6
from test_gguf import string, write_gguf_tensors

from vram_orchestrator import memory_report as M
from vram_orchestrator.llama_events import RouterEvents

GiB, MiB = 1024**3, 1024**2


# ----- weights by kind --------------------------------------------------------------------------------


@pytest.mark.parametrize("name, kind", [
    ("token_embd.weight", "Token embeddings"),
    ("per_layer_token_embd.weight", "Per-layer embeddings (PLE)"),
    ("blk.3.ple_key.weight", "Per-layer embeddings (PLE)"),
    ("blk.3.inp_gate.weight", "Per-layer embeddings (PLE)"),
    ("blk.0.attn_q.weight", "Attention"),
    ("blk.0.indexer.k_proj.weight", "Attention"),
    ("blk.0.attn_norm.weight", "Norms"),
    ("blk.0.ffn_up.weight", "Dense feed-forward"),
    ("blk.0.ffn_down_exps.weight", "Routed experts (MoE)"),
    ("blk.0.ffn_gate_up_exps.weight", "Routed experts (MoE)"),
    ("blk.0.ffn_up_shexp.weight", "Shared experts"),
    ("blk.0.ffn_gate_inp.weight", "Expert router"),
    ("blk.0.ssm_conv1d.weight", "Recurrent / SSM layers"),
    ("blk.0.hc_attn_up.weight", "Hyper-connections"),
    ("output_hc_down.weight", "Hyper-connections"),
    ("blk.47.nextn.eh_proj.weight", "Built-in draft layers (MTP)"),
    ("output.weight", "Output head"),
    ("rope_freqs.weight", "Other"),
])
def test_each_tensor_has_its_kind(name, kind):
    assert M.weight_kind(name) == kind


def test_files_give_weights_by_kind_and_the_projector_and_draft(tmp_path):
    write_gguf_tensors(tmp_path / "m.gguf", [string("general.architecture", "llama")], [
        ("token_embd.weight", (8, 8), 8, 2048), ("blk.0.attn_q.weight", (8, 8), 8, 1024),
        ("blk.0.ffn_up.weight", (8, 8), 8, 4096), ("blk.0.ffn_down.weight", (8, 8), 8, 4096)])
    write_gguf_tensors(tmp_path / "mmproj.gguf", [string("general.architecture", "clip")],
                       [("v.patch_embd.weight", (8, 8), 8, 512)])
    write_gguf_tensors(tmp_path / "draft.gguf", [string("general.architecture", "llama")],
                       [("token_embd.weight", (8, 8), 8, 256)])
    rows, extra = M.file_weights([tmp_path / "m.gguf", tmp_path / "mmproj.gguf", tmp_path / "draft.gguf"])
    assert [(r.label, r.tensors) for r in rows] == [
        ("Dense feed-forward", 2), ("Token embeddings", 1), ("Attention", 1),
        ("Vision projector (mmproj.gguf)", 1), ("Draft model (draft.gguf)", 1)]
    assert rows[0].size >= 8192 and extra[M.VISION] >= 512 and extra[M.DRAFT] >= 256


# ----- what the tools report ------------------------------------------------------------------------------


LLAMA_MEMORY = {"n_ctx": 32768, "devices": [
    {"kind": "device", "name": "CUDA0", "model": 6 * GiB, "context": 2 * GiB, "compute": 300 * MiB,
     "total": 12 * GiB, "free": 3 * GiB},
    {"kind": "host", "name": "Host", "model": 1 * GiB, "context": 0, "compute": 20 * MiB},
    {"kind": "buffer_type", "name": "CUDA_Host", "model": 0, "context": 0, "compute": 8 * MiB},
]}


def by_label(rows):
    return {r.label: r for r in rows}


def test_llama_report_rows():
    rows = by_label(M.llama_rows(LLAMA_MEMORY, ["--cache-type-k", "q8_0", "-ctv", "q8_0"], vision=600 * MiB)[0])
    assert (rows["Model weights"].vram, rows["Model weights"].ram) == (6 * GiB, 1 * GiB)
    kv = rows["KV cache (context)"]
    assert kv.vram == 2 * GiB and kv.ram is None and "32,768 tokens" in kv.note and "q8_0 / q8_0" in kv.note
    assert "64.0 KiB per token" in kv.note
    assert rows["Compute buffers"].vram == 300 * MiB and rows["Other buffers (CUDA_Host)"].ram == 8 * MiB
    assert rows[M.VISION].vram == 600 * MiB and rows[M.VISION].source == M.Source.FILE
    on_cpu = by_label(M.llama_rows(LLAMA_MEMORY, ["--no-mmproj-offload"], vision=600 * MiB)[0])
    assert (on_cpu[M.VISION].vram, on_cpu[M.VISION].ram) == (None, 600 * MiB)


STRATA_LOG = """\
[strata] 2026-12-05 engine started: strata-poly --serve --model a.gguf
strata-poly: loaded in 20.0 s; 100 of 200 routed experts in VRAM (1.0 GiB), 8 CPU threads
[strata] 2026-12-06 02:05:10 engine started: strata-poly --serve --model b.gguf
strata-poly: VRAM pool: 6202 MiB claimed for the run (the card had 6458 MiB free)
strata-poly: the 8330 experts outside VRAM in 15.4 GiB of pinned memory in 4.7 s
strata-poly: loaded in 24.9 s; 2914 of 10496 routed experts in VRAM (5.3 GiB), 24 CPU threads
strata-poly: cold T-MAC LUT (native, avx512vbmi): repacked 7582 cold experts in 12.02 s (13.98 GiB -> 12.49 GiB, 10.6% RAM saved)
strata-poly: the expert cache 2914 -> 2800 experts (5.10 GiB) for the VRAM free now, 256 MiB left
"""


def test_strata_report_rows_from_the_last_start():
    rows, notes = M.strata_rows(STRATA_LOG)
    rows = by_label(rows)
    cached = rows["Routed experts cached in VRAM"]
    assert cached.vram == int(5.10 * GiB) and cached.note == "2,800 of 10,496 experts"  # resized since loading
    outside = rows["Routed experts outside VRAM"]
    assert outside.ram == int(15.4 * GiB) and "8,330 experts" in outside.note and "13.98 to 12.49 GiB" in outside.note
    assert notes == ["The engine claimed a VRAM pool of 6,202 MiB for the run (its weights, KV cache and buffers "
                     "are allocated from it)."]
    assert M.strata_rows("nothing about memory") == ([], [])


def test_totals_and_what_is_not_accounted_for():
    report = M.MemoryReport("S", "m", placement=[M.MemoryRow("Model weights", 6 * GiB, 1 * GiB)])
    M._finish(report, 7 * GiB, 512 * MiB, "the rest")
    rows = by_label(report.placement)
    assert (rows["Not accounted for"].vram, rows["Not accounted for"].ram) == (1 * GiB, -512 * MiB)
    assert rows["Total (measured)"].vram == 7 * GiB and "negative" in report.notes[0]


# ----- llama.cpp's event stream ----------------------------------------------------------------------


class Events(BaseHTTPRequestHandler):
    events: list = []
    asked_with: list = []
    missing = False

    def do_GET(self):
        type(self).asked_with.append(self.headers.get("Authorization"))
        if self.missing:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for e in self.events:
            self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
            self.wfile.flush()
        time.sleep(0.5)  # then the router goes quiet; the follower keeps the connection

    def log_message(self, *a):
        pass


@pytest.fixture
def events():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Events)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Events.events, Events.asked_with, Events.missing = [], [], False
    yield f"http://127.0.0.1:{srv.server_address[1]}/models/sse"
    srv.shutdown()
    srv.server_close()


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_events_keep_each_models_memory_report(events):
    Events.events = [
        {"model": "a", "event": "status_change", "data": {"status": "loaded", "memory": LLAMA_MEMORY}},
        {"model": "b", "event": "model_status", "data": {"status": "loading"}},
        {"model": "b", "event": "status_change", "data": {"status": "loaded", "memory": {"n_ctx": 1, "devices": []}}},
        {"model": "b", "event": "status_change", "data": {"status": "unloaded", "exit_code": 0}},
    ]
    follower = RouterEvents(events, lambda: {"Authorization": "Bearer k"})
    follower.ensure_running()
    try:
        wait_for(lambda: follower.memory("a") is not None)
        assert follower.memory("a")["n_ctx"] == 32768 and follower.memory("b") is None
        assert Events.asked_with[0] == "Bearer k"  # with the service's API key
    finally:
        follower.close()


def test_an_old_llama_cpp_without_events_is_not_asked_again(events):
    Events.missing = True
    follower = RouterEvents(events, dict)
    follower.ensure_running()
    wait_for(lambda: follower.unsupported)
    follower.ensure_running()
    time.sleep(0.2)
    assert len(Events.asked_with) == 1


# ----- the whole report, through the control API, and the tab ---------------------------------------------


def test_report_for_a_loaded_llama_model_through_the_api(tmp_path, monkeypatch):
    from vram_orchestrator import control
    from vram_orchestrator.adapters import LlamaAdapter
    from vram_orchestrator.client import InProcess
    from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
    from vram_orchestrator.gpu import GpuSnapshot
    from vram_orchestrator.orchestrator import Orchestrator
    from vram_orchestrator.processes import ProcState, ProcStatus

    write_gguf_tensors(tmp_path / "m.gguf", [string("general.architecture", "llama")],
                       [("blk.0.ffn_up_exps.weight", (8, 8), 8, 4096), ("blk.0.attn_k.weight", (8, 8), 8, 1024)])
    cfg = Config(general=GlobalConfig(api_port=0), services=[
        ServiceConfig("llama", "llama.cpp", "llamacpp", "llama-server", url="http://127.0.0.1:1")])
    orch = Orchestrator(cfg)
    try:
        adapter: LlamaAdapter = orch.adapters["llama"]
        adapter._models = {"m": {"status": {"value": "loaded", "args": ["llama-server", "--model", str(tmp_path / "m.gguf")]}}}
        adapter.events.take(json.dumps({"model": "m", "event": "status_change",
                                        "data": {"status": "loaded", "memory": LLAMA_MEMORY}}))
        orch.proc_status["llama"] = ProcStatus(ProcState.RUNNING, 4242, {4242}, True)
        monkeypatch.setattr(orch.gpu, "snapshot", lambda: GpuSnapshot(12 * GiB, 3 * GiB, per_pid={4242: 9 * GiB}))
        monkeypatch.setattr(orch, "rss", lambda pids: 2 * GiB)
        [report] = InProcess(control.ControlService(orch, headless=False)).call("memory_report", "llama")
        assert report.model == "m" and isinstance(report.placement[0], M.MemoryRow)
        rows = by_label(report.placement)
        assert rows["Not accounted for"].vram == 9 * GiB - (6 * GiB + 2 * GiB + 300 * MiB)
        assert rows["Total (measured)"].ram == 2 * GiB and rows["Total (measured)"].source == M.Source.MEASURED
        assert [w.label for w in report.weights] == ["Routed experts (MoE)", "Attention"]

        adapter.events.take(json.dumps({"model": "m", "event": "status_change", "data": {"status": "unloaded"}}))
        [report] = M.build(orch, "llama")  # loaded, not reported: say how to get it
        assert "Unload the model and load it again" in report.notes[0]
    finally:
        orch.shutdown()


def test_tab_shows_the_report(qapp):
    from tests.fakes import fake_view
    from vram_orchestrator.config import ServiceConfig
    from vram_orchestrator.memory_tab import MemoryView

    report = M.MemoryReport("llama.cpp", "Qwen", placement=[
        M.MemoryRow("Model weights", 6 * GiB, None), M.MemoryRow("Not accounted for", -50 * MiB, None, M.Source.DERIVED),
        M.MemoryRow("Total (measured)", 6 * GiB, 1 * GiB, M.Source.MEASURED)],
        weights=[M.WeightRow("Attention", 1 * GiB, 10), M.WeightRow("Dense feed-forward", 3 * GiB, 20)],
        notes=["a note"])
    svc = ServiceConfig("llama", "llama.cpp", "llamacpp", "x")
    asked = []
    orch = fake_view(service_configs=lambda: [svc], procs={},
                     memory_report=lambda sid: asked.append(sid) or [report])
    view = MemoryView(orch)
    try:
        view.show()
        wait_until = time.monotonic() + 5
        while view.placement.topLevelItemCount() == 0:
            assert time.monotonic() < wait_until
            qapp.processEvents()
            time.sleep(0.02)
        assert asked[0] == "llama" and "Qwen" in view.title.text()
        cells = [[view.placement.topLevelItem(i).text(c) for c in range(4)] for i in range(3)]
        assert cells[0][:2] == ["Model weights", "6.00 GB"] and cells[1][1] == "−50 MB"
        assert cells[2][3] == "measured"
        weights = [view.weights.topLevelItem(i).text(0) for i in range(view.weights.topLevelItemCount())]
        assert weights == ["Attention", "Dense feed-forward", "Total"]
        assert view.weights.topLevelItem(0).text(2) == "25.0%" and "a note" in view.notes.text()
    finally:
        view.close()
        shiboken6.delete(view)
