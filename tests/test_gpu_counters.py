"""GPU counters: the root helper's checks and command loop (run here as a normal user with a fake
nsys), the orchestrator side talking to it, reading a capture, auto record, and drawing."""

import importlib.util
import io
import json
import os
import pwd
import sqlite3
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from vram_orchestrator import gpu_counters as gc
from vram_orchestrator.timeline import Sample, ServiceSample

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gpu_counters_helper", ROOT / "helpers" / "gpu_counters_helper.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

BASE = 2_000_000_000_000


# ----- the helper -----------------------------------------------------------------------------


def test_helper_accepts_only_root_owned_nsys(tmp_path):
    fake = tmp_path / "nsys"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    with pytest.raises(ValueError, match="owned by root"):
        helper.safe_root_file(str(fake))  # yours, so a root helper must not run it
    with pytest.raises(ValueError, match="absolute"):
        helper.safe_root_file("nsys")
    assert helper.safe_root_file("/usr/bin/true") == os.path.realpath("/usr/bin/true")


def test_helper_runs_the_session_as_the_pkexec_user(monkeypatch):
    monkeypatch.delenv("PKEXEC_UID", raising=False)
    with pytest.raises(ValueError, match="pkexec"):
        helper.target_user()
    monkeypatch.setenv("PKEXEC_UID", "0")
    with pytest.raises(ValueError, match="root"):
        helper.target_user()
    monkeypatch.setenv("PKEXEC_UID", str(os.getuid()))
    assert helper.target_user().pw_uid == os.getuid()


def test_helper_refuses_to_run_without_root(capsys):
    assert helper.main(["--nsys", "/usr/bin/true"]) == 2
    assert "must run as root" in capsys.readouterr().out
    assert helper.main(["--anything"]) == 2


def test_helper_command_loop(tmp_path, capsys):
    calls = []

    def run(argv):
        calls.append(argv[1:])
        if argv[1:3] == ["sessions", "list"]:
            return 0, helper.SESSION
        if argv[1] == "stop":
            (tmp_path / f"gpu-counters-{h.count}.nsys-rep").write_bytes(b"report")
        return 0, ""

    spawned = []
    me = pwd.getpwuid(os.getuid())
    h = helper.Helper("/usr/bin/nsys", me, str(tmp_path), run=run,
                      spawn=lambda argv: spawned.append(argv) or SimpleNamespace(poll=lambda: None, kill=lambda: None))
    h.open_session()
    assert spawned[0][1] == "launch" and f"--run-as={me.pw_name}" in spawned[0]
    h.serve(io.StringIO("start\nstart\nbogus\nstop\nquit\nstart\n"))  # nothing after quit
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in events] == ["recording", "error", "error", "stopped"]
    assert "already recording" in events[1]["message"] and "unknown command" in events[2]["message"]
    report = Path(events[3]["report"])
    assert report.parent == tmp_path and report.stat().st_mode & 0o777 == 0o644
    start = next(c for c in calls if c[0] == "start")
    assert "--gpu-metrics-devices=0" in start and f"--session={helper.SESSION}" in start
    h.close()
    assert ["shutdown", f"--session={helper.SESSION}", "--kill=sigkill"] in calls


# ----- reading a capture ---------------------------------------------------------------------


def make_capture(path: Path, seconds: float = 2.0) -> Path:
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INT, utcTime TEXT, localTime TEXT, systemClockNs INT);
        CREATE TABLE ANALYSIS_DETAILS (globalVid INT, duration INT, startTime INT, stopTime INT);
        CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INT, sourceId INT, typeName TEXT, metricId INT, metricName TEXT);
        CREATE TABLE GPU_METRICS (rawTimestamp INT, timestamp INT, typeId INT, metricId INT, value REAL);
        """
    )
    db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (0, '', '', ?)", (BASE,))
    db.execute("INSERT INTO ANALYSIS_DETAILS VALUES (0, 0, ?, ?)", (BASE, BASE + int(seconds * 1e9)))
    db.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1, 0, '', ?, ?)",
                   [(0, "SMs Active [Throughput %]"), (1, "GPC Clock Frequency [MHz]"), (2, "Something else")])
    rows = []
    for k in range(int(seconds * 1000)):
        ts = k * 1_000_000  # 1 ms
        rows += [(ts, ts, 1, 0, 50.0 if k % 2 else 100.0), (ts, ts, 1, 1, 1_800_000_000.0), (ts, ts, 1, 2, 1.0)]
    db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()
    return path


def test_read_capture(tmp_path):
    cap = gc.read_capture(make_capture(tmp_path / "c.sqlite"))
    assert (cap.start, cap.end) == (BASE / 1e9, BASE / 1e9 + 2)
    assert set(cap.series) == {"sm_active", "clock"}
    sm = cap.series["sm_active"]
    assert len(sm.times) == 2000 and sm.times[0] == BASE / 1e9
    assert cap.series["clock"].values[0] == 1800  # Hz in the file, MHz here
    t, mean, lo, hi = sm.buckets[0]  # 10 ms buckets: the average and the spread
    assert (mean, lo, hi) == (75.0, 50.0, 100.0)
    assert cap.value("sm_active", BASE / 1e9 + 0.0101) in (50.0, 100.0)
    assert cap.value("sm_active", BASE / 1e9 + 5) is None  # outside the recording


# ----- the orchestrator side -----------------------------------------------------------------


FAKE_HELPER = textwrap.dedent(
    """
    import json, sys
    def emit(e, **f):
        print(json.dumps({"event": e, **f}), flush=True)
    emit("ready", user="me")
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "start":
            emit("recording", since=0)
        elif cmd == "stop":
            emit("stopped", report=sys.argv[1])
        elif cmd == "quit":
            break
    emit("bye")
    """
)


def wait_for(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert cond()


def test_orchestrator_side_drives_the_helper(tmp_path, monkeypatch):
    script = tmp_path / "fake_helper.py"
    script.write_text(FAKE_HELPER)
    sqlite = make_capture(tmp_path / "c.sqlite")
    counters = gc.GpuCounters(SimpleNamespace(), command=[sys.executable, str(script), str(sqlite)])
    monkeypatch.setattr(counters, "_load", lambda report: (counters.captures.append(gc.read_capture(Path(report))),
                                                          setattr(counters, "state", "ready")))
    assert counters.available
    counters.start_helper()
    wait_for(lambda: counters.state == "ready")
    counters.start()
    wait_for(lambda: counters.state == "recording")
    counters.stop()
    wait_for(lambda: counters.captures and counters.state == "ready")
    assert counters.capture_at(BASE / 1e9 + 1) is counters.captures[0]
    counters.stop_helper()
    wait_for(lambda: counters.state == "off")


def test_cancelled_password_prompt(tmp_path):
    counters = gc.GpuCounters(SimpleNamespace(), command=[sys.executable, "-c", "import sys; sys.exit(126)"])
    counters.start_helper()
    wait_for(lambda: counters.state == "off" and counters.message)
    assert "cancelled" in counters.message


def test_auto_record_follows_any_service():
    samples = []
    orch = SimpleNamespace(timeline=SimpleNamespace(window=lambda a, b: [s for s in samples if a <= s.t <= b]))
    counters = gc.GpuCounters(orch, command=["true"])
    sent = []
    counters._send = sent.append
    counters.state = "ready"
    counters.auto = True

    def at(t, phase):
        samples.append(Sample(t, {}, {"comfy": ServiceSample(phase, (), {})}))

    for k in range(10):
        at(k / 10, None)
    counters.auto_step(1.0)
    assert sent == []
    for k in range(10, 15):
        at(k / 10, "generating")
    counters.auto_step(1.5)
    assert sent == ["start"] and counters.state == "recording"
    for k in range(15, 25):
        at(k / 10, None)
    counters.auto_step(2.5)
    assert sent == ["start", "stop"]


# ----- drawing --------------------------------------------------------------------------------


def test_timeline_draws_a_counter(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tests.test_timeline import _APP, fake_orch
    from vram_orchestrator.timeline import TimelineRecorder
    from vram_orchestrator.timeline_tab import ALL_MEASURES, TimelineGraph

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    cap = gc.read_capture(make_capture(tmp_path / "c.sqlite"))
    shift = time.monotonic() - 3 - cap.start  # recorded three seconds ago
    cap.start += shift
    cap.end += shift
    for s in cap.series.values():
        s.times[:] = [t + shift for t in s.times]
        s.buckets[:] = [(t + shift, m, lo, hi) for t, m, lo, hi in s.buckets]
    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.gpu_counters = SimpleNamespace(captures=[cap], capture_at=lambda t: cap if cap.start <= t <= cap.end else None)
    graph = TimelineGraph(orch)
    _APP.append(graph)
    graph.resize(800, 300)
    graph.measure = ALL_MEASURES["gc:sm_active"]
    for seconds in (1.0, 15.0, 300.0):  # raw samples on short views, 10 ms buckets on long ones
        graph.seconds = seconds
        graph.grab()
    orch.timeline.record(time.monotonic() - 2)
    graph.seconds = 15.0
    _, _, sids = graph._data()
    plot, _, _ = graph._layout(sids)
    x = plot.left() + (13.0 / 15.0) * plot.width()  # two seconds ago: inside the recording
    tip = graph._tooltip(x)
    assert "GPU counters" in tip and "<b>SMs active</b>" in tip


def test_counter_measures_listed_only_when_recorded(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from tests.test_timeline import _APP, fake_orch
    from vram_orchestrator.timeline import TimelineRecorder
    from vram_orchestrator.timeline_tab import TimelineView

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    orch.gpu_counters = SimpleNamespace(captures=[], capture_at=lambda t: None, available=False,
                                        missing=lambda: "not installed")
    view = TimelineView(orch)
    _APP.append(view)

    def keys():
        return [view.metric_box.itemData(i) for i in range(view.metric_box.count()) if view.metric_box.itemData(i)]

    assert not any(k.startswith("gc:") for k in keys())  # nothing recorded: no counter choices
    orch.gpu_counters.captures.append(gc.read_capture(make_capture(tmp_path / "c.sqlite")))
    view._refresh_measures()
    assert [k for k in keys() if k.startswith("gc:")] == ["gc:sm_active", "gc:clock"]  # what the recording holds
    view.metric_box.setCurrentIndex(view.metric_box.findData("gc:clock"))
    assert view.graph.measure.key == "gc:clock"
    orch.gpu_counters.captures.clear()
    view._refresh_measures()
    assert view.graph.measure.key == "gpu"  # back to GPU compute when the counter is gone


def test_brackets_mark_recorded_stretches(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.test_timeline import _APP, fake_orch
    from vram_orchestrator.timeline import TimelineRecorder
    from vram_orchestrator.timeline_tab import COUNTER_COLOR, CUDA_COLOR, TimelineGraph

    cap = gc.read_capture(make_capture(tmp_path / "c.sqlite"))
    shift = time.monotonic() - 5 - cap.start
    cap.start += shift
    cap.end += shift
    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.gpu_counters = SimpleNamespace(captures=[cap], capture_at=lambda t: None)
    graph = TimelineGraph(orch)
    _APP.append(graph)
    graph.capture = SimpleNamespace(start=cap.start + 0.5, end=cap.end + 1, events=[])
    assert [c for _, _, c in graph.recorded_spans()] == [CUDA_COLOR, COUNTER_COLOR]
    graph.resize(800, 300)
    image = graph.grab().toImage()
    _, _, sids = graph._data()
    plot, _, _ = graph._layout(sids)
    x = int(plot.left() + (cap.start - (time.monotonic() - graph.seconds)) / graph.seconds * plot.width())
    y = int(plot.bottom() + 6)
    found = {image.pixelColor(xx, y).name() for xx in range(x - 2, x + 3)}
    assert COUNTER_COLOR in found  # the [ of the counter recording, under the graph
