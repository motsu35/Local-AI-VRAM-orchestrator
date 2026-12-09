"""Performance → Memory: the weights by kind, what llama.cpp and PolyStrata report, the event
stream llama.cpp reports on, the report through the control API, and the tab."""

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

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
        ("Vision projector", 1), ("Draft model", 1)]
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
    assert kv.vram == 2 * GiB and kv.ram == 0 and "32,768 tokens" in kv.note and "q8_0 / q8_0" in kv.note
    assert "64.0 KiB per token" in kv.note
    assert rows["Compute buffers"].vram == 300 * MiB and rows["Other buffers (CUDA_Host)"].ram == 8 * MiB
    assert rows[M.VISION].vram == 600 * MiB and rows[M.VISION].source == M.Source.FILE
    on_cpu = by_label(M.llama_rows(LLAMA_MEMORY, ["--no-mmproj-offload"], vision=600 * MiB)[0])
    assert (on_cpu[M.VISION].vram, on_cpu[M.VISION].ram) == (0, 600 * MiB)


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


def measured(**over):
    m = M.Measured(vram=7 * GiB, ram=512 * MiB, disk_rate=50 * MiB, card_used=11 * GiB, card_total=12 * GiB,
                   ram_used=40 * GiB, ram_total=64 * GiB, disk_now=200 * MiB, disk_limit=7 * GiB)
    m.__dict__.update(over)
    return m


def test_resources_add_what_is_not_accounted_for_and_other_programs():
    parts = [M.MemoryRow("Model weights", 6 * GiB, 1 * GiB), M.MemoryRow("KV cache (context)", 0, 0)]
    places = [M.WeightPlace("Attention", 2 * GiB, 1 * GiB, 0, 1 * GiB, 3)]
    vram, ram, disk = M.resources("llama", parts, measured(), None, places, "the rest")
    assert (vram.name, vram.used, vram.total) == ("VRAM", 11 * GiB, 12 * GiB)
    rows = {r.label: r for r in vram.rows}
    assert rows["KV cache (context)"].size == 0  # every place shows, empty ones too
    assert rows["Not accounted for"].size == 1 * GiB and rows["Not accounted for"].source == M.Source.DERIVED
    assert rows["Other programs and services"].size == 4 * GiB
    assert {r.label: r.size for r in ram.rows}["Not accounted for"] == -512 * MiB
    assert (disk.used, disk.total, disk.rate) == (200 * MiB, 7 * GiB, True)
    drows = {r.label: r for r in disk.rows}
    assert drows["Read by llama now"].size == 50 * MiB and drows["Read by other programs now"].size == 150 * MiB
    assert drows["Weights only on disk (read when first used)"].size == 1 * GiB


def test_a_service_without_parts_shows_its_totals():
    vram, _ram, _disk = M.resources("comfy", [], measured(), None, [], "")
    assert [(r.label, r.size) for r in vram.rows] == [("comfy (all of it)", 7 * GiB),
                                                      ("Other programs and services", 4 * GiB)]


def test_strata_placement_has_the_experts_and_unknowns():
    files = M.ModelFiles(kinds={
        M.EXPERTS: [SimpleNamespace(nbytes=25 * GiB, name="e", file="f")],
        "Attention": [SimpleNamespace(nbytes=1 * GiB, name="a", file="f")]})
    rows, _notes = M.strata_rows(STRATA_LOG)
    places = {p.label: p for p in M.strata_placement(files, rows)}
    experts = places[M.EXPERTS]
    assert (experts.vram, experts.ram) == (int(5.10 * GiB), int(15.4 * GiB)) and experts.source == M.Source.REPORTED
    assert experts.disk == 25 * GiB - int(5.10 * GiB) - int(15.4 * GiB)
    assert (places["Attention"].vram, places["Attention"].ram, places["Attention"].disk) == (None, None, None)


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
        assert report.model == "m" and [r.name for r in report.resources] == ["VRAM", "RAM", "Disk"]
        vram = {r.label: r for r in report.resources[0].rows}
        assert vram["Not accounted for"].size == 9 * GiB - (6 * GiB + 2 * GiB + 300 * MiB)
        assert report.resources[0].used == 9 * GiB and report.resources[0].total == 12 * GiB
        assert [w.label for w in report.weights] == ["Routed experts (MoE)", "Attention"]
        # nobody maps the file here: where each weight is cannot be read, and the tab says so
        assert all(p.vram is None for p in report.placement) and "cannot be read" in " ".join(report.notes)

        adapter.events.take(json.dumps({"model": "m", "event": "status_change", "data": {"status": "unloaded"}}))
        [report] = M.build(orch, "llama")  # loaded, not reported: say how to get it
        assert "Unload the model and load it again" in " ".join(report.notes)
    finally:
        orch.shutdown()


def test_tab_shows_the_report(qapp):
    from tests.fakes import fake_view
    from vram_orchestrator.config import ServiceConfig
    from vram_orchestrator.memory_tab import MemoryView

    report = M.MemoryReport("llama.cpp", "Qwen", resources=[
        M.Resource("VRAM", 11 * GiB, 12 * GiB, False, [M.UsageRow("Model weights", 6 * GiB),
                                                        M.UsageRow("Not accounted for", -50 * MiB, M.Source.DERIVED)]),
        M.Resource("Disk", 120 * MiB, 7 * GiB, True, [M.UsageRow("Read by llama.cpp now", 20 * MiB, M.Source.MEASURED,
                                                                 rate=True)]),
    ], placement=[M.WeightPlace("Attention", 1 * GiB, 1 * GiB, 0, 0, 10),
                  M.WeightPlace("Dense feed-forward", 3 * GiB, None, None, None, 20, M.Source.FILE)],
        weights=[M.WeightRow("Dense feed-forward", 3 * GiB, 20), M.WeightRow("Attention", 1 * GiB, 10)],
        notes=["a note"])
    svc = ServiceConfig("llama", "llama.cpp", "llamacpp", "x")
    asked = []
    orch = fake_view(service_configs=lambda: [svc], procs={},
                     memory_report=lambda sid: asked.append(sid) or [report])
    view = MemoryView(orch)
    try:
        view.show()
        wait_until = time.monotonic() + 5
        while view.usage.topLevelItemCount() == 0:
            assert time.monotonic() < wait_until
            qapp.processEvents()
            time.sleep(0.02)
        assert asked[0] == "llama" and "Qwen" in view.title.text()
        vram, disk = view.usage.topLevelItem(0), view.usage.topLevelItem(1)
        assert (vram.text(0), vram.text(1)) == ("VRAM", "11.00 GB / 12.00 GB") and vram.isExpanded()
        assert vram.child(1).text(1) == "−50 MB" and vram.child(1).font(0).italic()
        assert disk.text(1) == "120 MB/s / 7.00 GB/s" and disk.child(0).text(1) == "20 MB/s"
        cells = [[view.placement.topLevelItem(i).text(c) for c in range(7)] for i in range(3)]
        assert cells[0] == ["Attention", "1.00 GB", "1.00 GB", "0 MB", "0 MB", "25.0%", "10"]
        assert cells[1][2:5] == ["?", "?", "?"] and cells[2][0] == "Total" and cells[2][2] == "1.00 GB + ?"
        assert view.weights.topLevelItem(2).text(0) == "Total" and "a note" in view.notes.text()

        view.clear()  # empties the tab, and it stays empty until Refresh
        for _ in range(20):
            qapp.processEvents()
            time.sleep(0.02)
        assert view.usage.topLevelItemCount() == 0 and "Refresh" in view.notes.text()
        view.refresh()
        wait_until = time.monotonic() + 5
        while view.usage.topLevelItemCount() == 0:
            assert time.monotonic() < wait_until
            qapp.processEvents()
            time.sleep(0.02)
    finally:
        view.close()
        shiboken6.delete(view)


# ----- engine flags, and the weights under Disk -----------------------------------------------------------


def test_flags_text_shows_what_is_set_and_what_is_not():
    args = ["llama-server", "-c", "65536", "--cache-type-k=q8_0", "-nkvo", "--fit", "--port", "1"]
    text = M.flags_text([M._CTX, M._CTK, M._CTV, M._KVO, M._KVU, M._FIT], args)
    assert text == ("Flags set: --ctx-size 65536, --cache-type-k q8_0, -nkvo, --fit; "
                    "not set: --cache-type-v, --kv-unified")
    assert M.flags_text([], args) == ""


def test_every_flag_in_the_tables_is_spelled_as_the_tools_help_says():
    fixtures = Path(__file__).resolve().parent / "fixtures"
    llama = (fixtures / "llama-server-help.txt").read_text()
    strata = (fixtures / "strata-poly-help.txt").read_text()
    for table, text in ((M.LLAMA_FLAGS, llama), (M.STRATA_FLAGS, strata)):
        for flags in table.values():
            for flag in flags:
                assert any(re.search(rf"(^|[\s,]){re.escape(n)}([\s,=]|$)", text, re.M) for n in flag.names), flag


def test_disk_lists_weights_not_read_and_those_that_could_go_back():
    places = [M.WeightPlace(M.EXPERTS, 15 * GiB, 3 * GiB, 10 * GiB, 2 * GiB, 144),
              M.WeightPlace("Attention", 1 * GiB, 1 * GiB, 0, 0, 10),
              M.WeightPlace("Token embeddings", 300 * MiB, 0, 300 * MiB, 0, 1)]
    flags = M.flag_lookup(M.LLAMA_FLAGS, ["llama-server", "--n-cpu-moe", "30"])
    parts = [M.MemoryRow("KV cache (context)", 1 * GiB, 0)]
    vram, _ram, disk = M.resources("llama", parts, measured(), None, places, "", flags, locked=False)
    assert "--n-cpu-moe" not in vram.rows[0].flags and "--ctx-size" in vram.rows[0].flags  # KV: its own flags
    rows = {r.label: r for r in disk.rows}
    only = rows["Weights only on disk (read when first used)"]
    assert only.size == 2 * GiB and [(c.label, c.size) for c in only.children] == [(M.EXPERTS, 2 * GiB)]
    assert "set: --n-cpu-moe 30" in only.flags
    back = rows["Weights in RAM that could go back to disk"]
    assert back.size == 10 * GiB + 300 * MiB
    assert [c.label for c in back.children] == [M.EXPERTS, "Token embeddings"]

    _v, _r, disk = M.resources("llama", parts, measured(), None, places, "", flags, locked=True)  # --load-mode mlock
    back = {r.label: r for r in disk.rows}["Weights in RAM that could go back to disk"]
    assert back.size == 0 and back.children == [] and "locked" in back.note


def test_weights_a_tool_does_not_place_show_as_unknown_on_disk():
    places = [M.WeightPlace(M.EXPERTS, 25 * GiB, 5 * GiB, 15 * GiB, 5 * GiB, 1, M.Source.REPORTED),
              M.WeightPlace("Attention", 1 * GiB, None, None, None, 1, M.Source.FILE)]
    _v, _r, disk = M.resources("poly", [], measured(), None, places, "")
    only = {r.label: r for r in disk.rows}["Weights only on disk (read when first used)"]
    assert [(c.label, c.size) for c in only.children] == [(M.EXPERTS, 5 * GiB), ("Attention", None)]
    assert only.size == 5 * GiB and "? for weights the tool does not place" in only.note
    assert "Weights in RAM that could go back to disk" not in {r.label for r in disk.rows}  # it does not say


def test_tab_shows_nested_rows_and_flags_under_the_note(qapp):
    from tests.fakes import fake_view
    from vram_orchestrator.config import ServiceConfig
    from vram_orchestrator.memory_tab import MemoryView

    group = M.UsageRow("Weights only on disk (read when first used)", 2 * GiB, M.Source.MAP, "not read yet",
                       flags="Flags set: --load-mode mmap",
                       children=[M.UsageRow(M.EXPERTS, 2 * GiB, M.Source.MAP)])
    report = M.MemoryReport("llama.cpp", "Qwen", resources=[M.Resource("Disk", 0, 7 * GiB, True, [group])])
    orch = fake_view(service_configs=lambda: [ServiceConfig("llama", "llama.cpp", "llamacpp", "x")], procs={},
                     memory_report=lambda sid: [report])
    view = MemoryView(orch)
    try:
        view.show()
        deadline = time.monotonic() + 5
        while view.usage.topLevelItemCount() == 0:
            assert time.monotonic() < deadline
            qapp.processEvents()
            time.sleep(0.02)
        row = view.usage.topLevelItem(0).child(0)
        assert row.text(3) == "not read yet\nFlags set: --load-mode mmap" and row.isExpanded()
        assert (row.child(0).text(0), row.child(0).text(1)) == (M.EXPERTS, "2.00 GB")
        assert view.usage.wordWrap()
    finally:
        view.close()
        shiboken6.delete(view)
