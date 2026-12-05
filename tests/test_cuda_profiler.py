"""CUDA profiler (vram_orchestrator.cuda_profiler): capture analysis, the nsys launch hook, and the
table <-> timeline links. The SQLite file mimics the tables `nsys export --type=sqlite` writes."""

import os
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vram_orchestrator import cuda_profiler as cp
from vram_orchestrator.config import ServiceConfig

MB = 1024**2
BASE = 1_000_000_000_000  # session start on CLOCK_MONOTONIC, ns
MS = 1_000_000


def make_capture(path: Path) -> Path:
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INT, utcTime TEXT, localTime TEXT, systemClockNs INT);
        CREATE TABLE ANALYSIS_DETAILS (globalVid INT, duration INT, startTime INT, stopTime INT);
        CREATE TABLE StringIds (id INT PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT, demangledName INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, bytes INT, copyKind INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INT, end INT);
        CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS (start INT, bytes INT, memoryOperationType INT);
        """
    )
    db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (0, '', '', ?)", (BASE,))
    db.execute("INSERT INTO ANALYSIS_DETAILS VALUES (0, 0, ?, ?)", (BASE, BASE + 1000 * MS))
    db.executemany("INSERT INTO StringIds VALUES (?, ?)", [(1, "matmul"), (2, "matmul<float>(float*)"), (3, "norm"), (4, "norm(float*)")])
    kernels = [(0, 10), (10, 20), (20, 30)]  # matmul: 0-30 ms, back to back
    kernels += [(80, 90)]  # after a 50 ms gap (the copy below sits in it)
    rows = [(s * MS, e * MS, 1, 2) for s, e in kernels]
    rows += [(31 * MS, 32 * MS, 3, 4)]  # norm, 1 ms gap after matmul: not an event
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", rows)
    # Two 20 MB host->GPU copies 1 ms apart form one 40 MB burst; a lone 8 MB one is no event.
    db.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?)",
        [(40 * MS, 44 * MS, 20 * MB, 1), (45 * MS, 49 * MS, 20 * MB, 1), (200 * MS, 201 * MS, 8 * MB, 2)],
    )
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?, ?)", (60 * MS, 75 * MS))
    db.executemany(
        "INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES (?, ?, ?)",
        [(-5 * MS, 512 * MB, 0), (5 * MS, 256 * MB, 0), (6 * MS, 256 * MB, 1), (7 * MS, 1 * MB, 0)],
    )
    db.commit()
    db.close()
    return path


def test_analyze(tmp_path):
    cap = cp.analyze(make_capture(tmp_path / "c.sqlite"), "svc")
    assert (cap.start, cap.end) == (BASE / 1e9, (BASE + 1000 * MS) / 1e9)
    assert [(k.name, k.launches) for k in cap.kernels] == [("matmul", 4), ("norm", 1)]
    assert cap.kernels[0].total == pytest.approx(0.040)
    assert cap.kernels[0].full == "matmul<float>(float*)"
    [h2d, d2h] = cap.copies
    assert (h2d.kind, h2d.count, h2d.bytes) == ("Host → GPU", 2, 40 * MB)
    assert d2h.kind == "GPU → host"
    assert cap.sync_time == pytest.approx(0.015)

    kinds = [(e.kind, round((e.t - cap.start) * 1000, 3)) for e in cap.events]
    assert ("copy", 40.0) in kinds and ("copy", 200.0) not in kinds
    assert ("alloc", 5.0) in kinds  # big enough and inside the capture; the earlier and freed ones are not
    assert sum(1 for k, _ in kinds if k == "alloc") == 1
    assert [k for k, _ in kinds if k == "first"] == ["first", "first"]
    # Busy: 0-30, 31-32 (kernels), 40-44, 45-49 (copies), 80-90, 200-201. Gaps >= 2 ms: 32-40, 49-80, 90-200.
    gaps = [(round((e.t - cap.start) * 1000), round(e.dur * 1000)) for e in cap.events if e.kind == "gap"]
    assert gaps == [(32, 8), (49, 31), (90, 110)]
    # Each gap belongs to what finished last before it: norm (31-32), the copy burst (45-49), matmul (80-90).
    owners = [e.owner for e in cap.events if e.kind == "gap"]
    assert owners == [("kernel", "norm"), ("copy", "Host → GPU"), ("kernel", "matmul")]
    assert cap.idle_after[("kernel", "matmul")] == (1, pytest.approx(0.110))
    assert {e.owner for e in cap.events if e.kind == "first"} == {("kernel", "matmul"), ("kernel", "norm")}
    assert [e.owner for e in cap.events if e.kind == "copy"] == [("copy", "Host → GPU")]
    assert [e.owner for e in cap.events if e.kind == "alloc"] == [("alloc", "")]
    assert cap.gaps == 3 and cap.gap_time == pytest.approx(0.149)
    assert cap.gpu_busy == pytest.approx(0.030 + 0.001 + 0.004 + 0.004 + 0.010 + 0.001)
    assert cap.events == sorted(cap.events, key=lambda e: e.t)
    assert "GPU busy 5%" in cap.summary()

    launches = cap.launches("matmul")
    assert [round((t - cap.start) * 1000) for t, _ in launches] == [0, 10, 20, 80]


def test_gap_events_are_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "MAX_GAP_EVENTS", 2)
    cap = cp.analyze(make_capture(tmp_path / "c.sqlite"), "svc")
    gaps = [round(e.dur * 1000) for e in cap.events if e.kind == "gap"]
    assert gaps == [31, 110]  # the longest, still in time order
    assert cap.gaps == 3  # the summary counts all of them


def test_missing_capture_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        cp.analyze(tmp_path / "nope.sqlite", "svc")
    assert not (tmp_path / "nope.sqlite").exists()


def test_launch_argv():
    argv = cp.launch_argv("/usr/bin/nsys", "llama", ["llama-server", "--port", "8081"])
    assert argv[:2] == ["/usr/bin/nsys", "launch"]
    assert "--session-new=vram_orch_llama" in argv and "--trace=cuda" in argv
    assert argv[-3:] == ["llama-server", "--port", "8081"]


def test_process_starts_under_the_hook_and_forgets_it_after_exit(tmp_path, monkeypatch):
    from vram_orchestrator import processes, toollog

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    monkeypatch.setattr(toollog, "RAW_LIMIT", 1 << 20, raising=False)
    svc = ServiceConfig(id="t", name="T", kind="generic", command="true", cwd=str(tmp_path), url="")
    proc = processes.ManagedProcess(svc)
    seen = []
    proc.profile_session = "vram_orch_t"
    proc.profile_argv = lambda argv: seen.append(argv) or ["/bin/sh", "-c", 'exec "$@"', "sh", *argv]
    proc.start()
    assert seen == [["true"]]
    assert proc.running_session == "vram_orch_t"
    deadline = time.monotonic() + 5
    while proc.is_up() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert proc.running_session is None
    proc.profile_argv = None
    proc.start()
    assert proc.running_session is None
    proc.log.detach(wait=True)


# ----- table <-> timeline -------------------------------------------------------------------


@pytest.fixture
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.test_timeline import _APP
    from PySide6.QtWidgets import QApplication

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    return _APP


def test_rows_and_dots_select_each_other(tmp_path, app):
    from tests.test_timeline import fake_orch
    from vram_orchestrator.timeline import TimelineRecorder
    from vram_orchestrator.timeline_tab import TimelineGraph, ProfilerPanel

    cap = cp.analyze(make_capture(tmp_path / "c.sqlite"), "svc")
    # Move the capture to "a second ago" on this machine's clock.
    shift = time.monotonic() - 1.0 - cap.start
    cap.start += shift
    cap.end += shift
    for ev in cap.events:
        ev.t += shift
    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    proc = SimpleNamespace(is_up=lambda: True, proc=object(), cfg=SimpleNamespace(name="Service"))
    orch.procs = {"svc": proc}
    orch.profiler = SimpleNamespace(
        available=True, state="idle", recording=None, message="", version=1, captures={"svc": cap},
        attached=lambda sid: True, wanted=lambda sid: True, auto=None, _auto_started=False,
    )
    cap.launches = lambda name: [(cap.start, 0.01)]
    graph = TimelineGraph(orch)
    panel = ProfilerPanel(orch, graph)
    app.extend([graph, panel])
    graph.resize(800, 300)
    assert graph.capture is cap
    assert panel.table.topLevelItem(0).text(0) == "Kernels (2)"

    tops = [panel.table.topLevelItem(i).text(0) for i in range(panel.table.topLevelItemCount())]
    assert tops[:3] == ["Kernels (2)", "Memory copies (2)", "Allocations (1)"]
    assert not any(t.startswith("Events") for t in tops)  # events sit under their kernels now
    matmul = panel.table.topLevelItem(0).child(0)
    assert matmul.text(1) == "matmul" and "GPU idle after it 1×" in matmul.text(5)
    children = [matmul.child(i).text(1) for i in range(matmul.childCount())]
    assert children == ["First launch", "GPU idle 110.0 ms"]
    gap_row = matmul.child(1)
    panel.table.setCurrentItem(gap_row)
    assert graph.selected.kind == "gap" and graph.selected.dur == pytest.approx(0.110)
    assert graph.paused_at is not None and graph.seconds == 1.0  # zoomed to the shortest view that fits

    # Click its dot on the CUDA lane: the same row is selected.
    _, samples, sids = graph._data()
    _, _, cuda = graph._layout(sids)
    start = graph._now() - graph.seconds
    x = cuda.left() + (graph.selected.t + 0.05 - start) / graph.seconds * cuda.width()
    panel.table.setCurrentItem(None)
    matmul.setExpanded(False)
    hit = graph._event_at(x, cuda.center().y())
    assert hit is graph.selected
    graph.eventClicked.emit(hit)
    assert panel.table.currentItem() is gap_row
    assert matmul.isExpanded()  # opened to show the clicked event

    kernel_row = panel.table.topLevelItem(0).child(0)
    panel.table.setCurrentItem(kernel_row)
    assert graph.marks == [(cap.start, 0.01)]
    assert graph.selected.kind == "first" and graph.selected.kernel == "matmul"
    graph.grab()  # paints the lane, the marks and the selection without errors


def test_auto_record_starts_and_stops_with_a_request(monkeypatch):
    """Auto record follows the selected service's requests the way Capture single request does."""
    from vram_orchestrator.timeline import Sample, ServiceSample

    samples: list = []
    orch = SimpleNamespace(timeline=SimpleNamespace(window=lambda a, b: [s for s in samples if a <= s.t <= b]))
    prof = cp.CudaProfiler(orch)
    calls = []
    monkeypatch.setattr(prof, "attached", lambda sid: True)

    def start(sid):
        calls.append(("start", sid))
        prof.state, prof.recording = "recording", sid

    def stop(manual=True):
        calls.append(("stop", manual))
        prof.state, prof.recording, prof._auto_started = "idle", None, False

    monkeypatch.setattr(prof, "start", start)
    monkeypatch.setattr(prof, "stop", stop)
    prof.auto = "llama"  # what set_auto does, without its background thread
    prof._auto_armed = 0.0

    def at(t, llama=None, comfy=None):
        samples.append(Sample(t, {}, {"llama": ServiceSample(llama, (), {}), "comfy": ServiceSample(comfy, (), {})}))

    for k in range(10):
        at(k / 10, comfy="generating")  # another service's request: not ours
    prof.auto_step(1.0)
    assert calls == []
    for k in range(10, 20):
        at(k / 10, llama="prompt" if k < 12 else "generating")
    prof.auto_step(2.0)
    assert calls == [("start", "llama")]
    prof.auto_step(2.1)  # still running
    assert calls == [("start", "llama")]
    for k in range(20, 30):
        at(k / 10)  # idle for a second
    prof.auto_step(3.0)
    assert calls == [("start", "llama"), ("stop", False)]
    prof.auto_step(3.1)  # the request that was recorded does not start it again
    assert len(calls) == 2
    for k in range(31, 36):
        at(k / 10, llama="generating")  # the next request
    prof.auto_step(3.6)
    assert calls[-1] == ("start", "llama")


def test_manual_stop_during_auto_recording_waits_for_the_next_request(monkeypatch):
    from vram_orchestrator.timeline import Sample, ServiceSample

    samples = [Sample(k / 10, {}, {"svc": ServiceSample("generating", (), {})}) for k in range(30)]
    orch = SimpleNamespace(timeline=SimpleNamespace(window=lambda a, b: [s for s in samples if a <= s.t <= b]))
    prof = cp.CudaProfiler(orch)
    monkeypatch.setattr(prof, "attached", lambda sid: True)
    monkeypatch.setattr(prof, "_stop", lambda sid: None)
    started = []
    monkeypatch.setattr(prof, "start", lambda sid: (started.append(sid), setattr(prof, "state", "recording"),
                                                    setattr(prof, "recording", sid)))
    prof.auto, prof._auto_armed = "svc", 0.0
    prof.auto_step(2.95)
    assert started == ["svc"] and prof._auto_started
    real_time = time.monotonic
    monkeypatch.setattr(cp.time, "monotonic", lambda: 3.0)
    prof.stop()  # by hand, mid-request
    monkeypatch.setattr(cp.time, "monotonic", real_time)
    prof.state, prof.recording = "idle", None
    prof.auto_step(3.0)  # the same request is still running: no new recording
    assert started == ["svc"]


def test_clear_empties_the_table_and_the_graph(tmp_path, app):
    from tests.test_timeline import fake_orch
    from vram_orchestrator.timeline import TimelineRecorder
    from vram_orchestrator.timeline_tab import ProfilerPanel, TimelineGraph

    cap = cp.analyze(make_capture(tmp_path / "c.sqlite"), "svc")
    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.procs = {"svc": SimpleNamespace(is_up=lambda: True, proc=object(), cfg=SimpleNamespace(name="Service"))}
    orch.profiler = SimpleNamespace(
        available=True, state="idle", recording=None, message=cap.summary(), version=1, captures={"svc": cap},
        attached=lambda sid: True, wanted=lambda sid: True, auto=None, _auto_started=False,
    )
    orch.profiler.clear = lambda sid: cp.CudaProfiler.clear(orch.profiler, sid)
    orch.profiler._lock = __import__("threading").Lock()
    graph = TimelineGraph(orch)
    panel = ProfilerPanel(orch, graph)
    app.extend([graph, panel])
    assert panel.table.topLevelItemCount() > 0 and graph.capture is cap and panel.clear.isEnabled()
    panel.clear.click()
    assert panel.table.topLevelItemCount() == 0 and graph.capture is None
    assert "svc" not in orch.profiler.captures and orch.profiler.message == ""
    assert not panel.clear.isEnabled()
