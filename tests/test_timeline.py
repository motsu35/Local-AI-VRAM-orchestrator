"""Performance timeline (vram_orchestrator.timeline): phases, shared readings, axis ranges, recording."""

import os
from collections import deque
import threading
from types import SimpleNamespace

import psutil
import pytest

from vram_orchestrator.gpu import GpuSnapshot
from vram_orchestrator.timeline import (
    METRICS,
    DISK_ACTIVE,
    METRIC,
    MB,
    PCIE_ACTIVE,
    VRAM_GROWING,
    Limits,
    Sample,
    ServiceSample,
    TimelineRecorder,
    axis_max,
    classify,
    format_value,
    nice_ceiling,
    share_system,
)

IDLE = dict(queued=False, reserved=False, unloading=False, live=None, busy=False, disk=0.0, vram_growth=0.0, pcie_rx=0.0)


def phase(**kw):
    return classify(**{**IDLE, **kw})


def test_classify_phases():
    assert phase() == (None, ())
    assert phase(queued=True, busy=True, live="generating") == ("waiting", ())
    assert phase(unloading=True, busy=True) == ("unloading", ())
    assert phase(reserved=True) == ("loading", ())
    assert phase(reserved=True, disk=DISK_ACTIVE * 2) == ("loading_disk", ())
    assert phase(busy=True, disk=DISK_ACTIVE * 2) == ("loading_disk", ())
    assert phase(disk=DISK_ACTIVE * 2) == (None, ())  # an idle service reading files is not loading a model
    assert phase(vram_growth=VRAM_GROWING * 2) == ("loading_vram", ())
    assert phase(reserved=True, pcie_rx=PCIE_ACTIVE * 2) == ("loading_vram", ())
    assert phase(busy=True) == ("working", ())
    assert phase(busy=True, live="prompt") == ("prompt", ())


def test_generating_keeps_extra_activity():
    # PolyStrata reading experts from the SSD while it writes: generating, hatched "disk".
    assert phase(busy=True, live="generating", disk=DISK_ACTIVE * 4) == ("generating", ("disk",))
    # llama.cpp copying CPU layers to the GPU for a big prompt batch.
    assert phase(busy=True, live="prompt", pcie_rx=PCIE_ACTIVE * 4) == ("prompt", ("pcie",))
    # ComfyUI streaming offloaded weights during a job it reports no speed for.
    assert phase(busy=True, pcie_rx=PCIE_ACTIVE * 4) == ("working", ("pcie",))


def test_share_system_splits_whole_gpu_readings():
    services = {
        "a": ServiceSample("generating", (), {"gpu": 60.0}),
        "b": ServiceSample("loading_vram", (), {"gpu": 10.0}),
        "c": ServiceSample(None, (), {"gpu": 0.0}),
    }
    share_system(services, {"pcie_rx": 900.0, "power": 300.0, "gpu": 80.0})
    assert services["a"].values["pcie_rx"] == services["b"].values["pcie_rx"] == 450.0
    assert services["c"].values["pcie_rx"] == 0.0
    assert services["a"].values["power"] == 150.0
    assert services["a"].values["gpu"] == 60.0  # per-process readings are left alone


def test_axis_ranges():
    assert [nice_ceiling(x) for x in (0.7, 3, 120, 999, 1001)] == [1, 5, 200, 1000, 2000]
    limits = Limits(vram=12 * 1024**3, ram=64 * 1024**3, power=385)
    assert axis_max(METRIC["gpu"], [], limits) == 100
    assert axis_max(METRIC["vram"], [], limits) == 12 * 1024**3
    assert axis_max(METRIC["power"], [], limits) == 385
    busy = Sample(0, {"disk": 300 * MB}, {"a": ServiceSample("loading_disk", (), {"disk": 250 * MB})})
    assert axis_max(METRIC["disk"], [busy], limits) == 500 * MB  # 330 MB/s rounds up to an even 500
    assert axis_max(METRIC["disk"], [], limits) == 100 * MB  # the 64 MB/s floor when idle
    fast = Sample(0, {"pcie_rx": 9 * 1024**3}, {})
    assert axis_max(METRIC["pcie_rx"], [fast], limits) == 10 * 1024**3


def test_format_value():
    assert format_value(METRIC["gpu"], 80.4) == "80%"
    assert format_value(METRIC["vram"], 10.5 * 1024**3) == "10.5 GB"
    assert format_value(METRIC["disk"], 3.2 * 1024**3) == "3.2 GB/s"
    assert format_value(METRIC["pcie_rx"], 512 * MB) == "512 MB/s"
    assert format_value(METRIC["power"], 212.6) == "213 W"
    assert format_value(METRIC["gpu"], None) == "—"


class FakeGpu:
    """A machine without NVML readings, whose VRAM the test sets."""

    def __init__(self):
        self.vram = 0

    def snapshot(self):
        return GpuSnapshot(total=0, free=0, per_pid={os.getpid(): self.vram})

    def limits(self):
        from vram_orchestrator.gpu import GpuLimits

        return GpuLimits()

    def readings(self):
        return {}

    def process_utilization(self, since):
        return []


def fake_orch(**sched):
    """What the recorder reads of the orchestrator, and the GUI's view of it (the tests give the
    same object to both)."""
    from tests.fakes import fake_view

    svc = SimpleNamespace(id="svc", name="Service", manages_memory=True)
    scheduler = SimpleNamespace(
        queue=sched.get("queue", {}),
        reservations=sched.get("reservations", []),
        services={"svc": SimpleNamespace(unload=None, busy=sched.get("busy", False))},
    )
    perf = SimpleNamespace(live=lambda now: sched.get("live", {}), calls=lambda: [],
                           context=lambda sid: (None, None), current_model=lambda sid: "")
    return fake_view(
        gpu=FakeGpu(),
        lock=threading.RLock(),
        scheduler=scheduler,
        perf=perf,
        service_configs=lambda: [svc],
        proc_status={"svc": SimpleNamespace(pids={os.getpid()})},
    )


def test_recorder_samples_this_process():
    orch = fake_orch(busy=True, live={"svc": {"rate": 12.0, "phase": ""}})
    rec = TimelineRecorder(orch)
    rec.record(10.0)
    start = psutil.Process().cpu_times()
    while sum(psutil.Process().cpu_times()[:2]) - sum(start[:2]) < 0.05:  # some CPU time to measure
        sum(i * i for i in range(20_000))
    orch.gpu.vram = 2 * 1024**3
    rec.record(10.1)
    first, second = rec.window(9.0, 11.0)
    s = second.services["svc"]
    assert s.phase == "generating"
    assert s.values["vram"] == 2 * 1024**3
    assert s.values["ram"] > 0
    assert s.values["cpu"] > 0
    assert "cpu" in second.system and "ram" in second.system
    assert rec.window(10.05, 11.0) == [first, second]  # one sample before the window's start
    assert rec.window(10.15, 11.0) == [second]


def test_recorder_sees_vram_growth_as_loading():
    orch = fake_orch(reservations=[SimpleNamespace(service="svc")])
    rec = TimelineRecorder(orch)
    rec.record(0.0)
    assert rec.samples[-1].services["svc"].phase == "loading"
    orch.gpu.vram = 1024**3  # 1 GB in 0.1 s
    rec.record(0.1)
    assert rec.samples[-1].services["svc"].phase == "loading_vram"


def test_waiting_service_without_process_is_recorded():
    orch = fake_orch(queue={("svc", "model"): object()})
    orch.proc_status = {}
    rec = TimelineRecorder(orch)
    rec.record(0.0)
    assert rec.samples[-1].services["svc"].phase == "waiting"


@pytest.mark.parametrize("window", [1.0, 15.0, 60.0, 300.0])
def test_graph_paints_every_window_and_metric(qapp, window):
    """Draw off screen with recorded samples: no exceptions for any window or measure."""
    from vram_orchestrator.timeline import METRICS
    from vram_orchestrator.timeline_graph import RIGHT, TimelineGraph

    orch = fake_orch(busy=True, live={"svc": {"rate": 3.0, "phase": ""}})
    orch.timeline = TimelineRecorder(orch)
    import time

    now = time.monotonic()
    for k in range(40):
        orch.gpu.vram = k * 100 * MB
        orch.timeline.record(now - 4 + k * 0.1)
    graph = TimelineGraph(orch)
    _APP.append(graph)  # keep it alive with the application
    graph.resize(700, 300)
    graph.seconds = window
    for m in METRICS:
        graph.measure = m
        graph.grab()
    assert graph._tooltip(graph.width() - RIGHT - 1)  # hovering near "now" finds a sample


_APP = []  # widgets kept alive until the session ends: garbage collection mid-run crashes Qt


# ----- capture single request ---------------------------------------------------------------


def samples_with(active_ranges, start, end, step=0.1):
    """Samples from start to end; the service is generating inside any (a, b) of active_ranges."""
    out = []
    t = start
    while t <= end + 1e-9:
        on = any(a <= t <= b for a, b in active_ranges)
        out.append(Sample(t, {}, {"svc": ServiceSample("generating" if on else None, (), {})}))
        t = round(t + step, 6)
    return out


def test_request_span():
    from vram_orchestrator.timeline import request_span

    assert request_span(samples_with([], 0, 5), now=5) is None
    # Busy 1-3 with a 0.3 s idle dip at 2: one request; idle since 3, so it is over at now = 5.
    s = samples_with([(1, 2), (2.3, 3)], 0, 5)
    start, end = request_span(s, now=5)
    assert start == pytest.approx(0.9) and end == pytest.approx(3)
    # Only 0.3 s idle so far: still running.
    assert request_span(samples_with([(1, 3)], 0, 3.3), now=3.3)[1] is None
    # A pause longer than settle splits requests: the latest one counts.
    start, _ = request_span(samples_with([(1, 2), (3, 4)], 0, 6), now=6)
    assert start == pytest.approx(2.9)


def test_capture_single_request_widens_pauses_and_returns(qapp):
    import time as _time

    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    now = _time.monotonic()
    view._window_changed(1.0)  # the user picked 1 s
    view.single.setChecked(True)
    view._armed_since = now - 10

    # A 3 s request that is still running: the view widens to fit it and keeps scrolling.
    orch.timeline.samples.extend(samples_with([(now - 3, now)], now - 6, now))
    view._watch()
    assert view.graph.paused_at is None
    assert view.graph.seconds > 3.0
    assert not any(b.isChecked() for b in view.windows.buttons())

    # It ended 0.6 s ago: pause 0.5 s after its end, with all of it in view.
    orch.timeline.samples.clear()
    orch.timeline.samples.extend(samples_with([(now - 3, now - 0.6)], now - 6, now))
    view._watch()
    assert view.graph.paused_at == pytest.approx(now - 0.1, abs=0.15)  # one sample of rounding
    assert view.graph.seconds >= 3.0
    assert view.pause.isChecked() and view.pause.text() == "Continue"

    # Continue: back to 1 s, and the request already shown does not pause it again.
    view.pause.setChecked(False)
    assert view.graph.paused_at is None and view.graph.seconds == 1.0
    assert view.pause.text() == "Pause"
    assert [b.isChecked() for b in view.windows.buttons()] == [True, False, False, False]
    view._watch()
    assert view.graph.paused_at is None


def test_pause_button_text(qapp):
    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    view.pause.setChecked(True)
    assert view.pause.text() == "Continue"
    view.pause.setChecked(False)
    assert view.pause.text() == "Pause"


# ----- wheel, grid labels, hover text, legend -------------------------------------------------


def wheel(widget, dy=0, dx=0, ctrl=False):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    pos = QPointF(widget.width() / 2, widget.height() / 3)
    ev = QWheelEvent(pos, widget.mapToGlobal(pos), QPoint(), QPoint(dx, dy), Qt.NoButton,
                     Qt.ControlModifier if ctrl else Qt.NoModifier, Qt.NoScrollPhase, False)
    widget.wheelEvent(ev)


def test_wheel_zooms_and_pans(qapp):
    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    view.resize(900, 600)
    g = view.graph
    wheel(g, dy=120)  # zoom in, live: the scale the user picked follows
    assert g.paused_at is None and g.seconds == pytest.approx(15 * 0.85)
    assert view.chosen == g.seconds
    wheel(g, dx=120)  # horizontal wheel: earlier in time, paused
    assert g.paused_at is not None and view.pause.text() == "Continue"
    at = g.paused_at
    wheel(g, dy=-120, ctrl=True)  # Ctrl + wheel down: later
    assert g.paused_at > at
    before = g.seconds
    wheel(g, dy=-120)  # zoom out while paused: a temporary zoom
    assert g.seconds > before and view.chosen == before
    view.pause.setChecked(False)
    assert g.seconds == before  # Continue goes back to the picked scale
    for _ in range(60):
        g.zoom(5)
    assert g.seconds == 0.5  # the zoom limits
    for _ in range(60):
        g.zoom(-5)
    assert g.seconds == 300


def test_grid_labels():
    from vram_orchestrator.timeline_graph import _ago_label

    assert _ago_label(0, 5) == "now"
    assert _ago_label(10, 5) == "-10 s"
    assert _ago_label(120, 60) == "-2 min"
    assert _ago_label(12.34, 5) == "-12.3 s"  # paused: the grid stays, the labels count on
    assert _ago_label(0.25, 0.25) == "-0.25 s"


def test_hover_text_puts_each_reading_on_its_own_line(qapp):
    from PySide6.QtGui import QPalette

    from vram_orchestrator.timeline_text import hover_html

    s = Sample(0.0, {"gpu": 90.0, "vram": 11 * 1024**3}, {
        "svc": ServiceSample("loading_disk", (), {"gpu": 5.0, "disk": 400 * MB, "vram": 2 * 1024**3, "pcie_rx": 0.0},
                             {"phase": ("granted 8.0 GB for SDXL",), "disk": ("reading sdxl.safetensors (2.0 GB of 6.5 GB, 400 MB/s)",)}),
    })
    html = hover_html(s, ["svc"], {"svc": "ComfyUI"}, METRIC["disk"], 2.0, QPalette())
    assert "Loading from disk" in html and "2.0 s ago" in html
    assert html.count("<tr>") >= 10  # one row per reading, plus headings and notes
    assert "reading sdxl.safetensors" in html and "padding-left:16px" in html  # indented note
    assert "<b>Disk read</b>" in html  # the measure on the vertical axis stands out
    assert "share of the whole GPU" in html  # PCIe is split among services


def test_file_watch_names_the_file_being_read(tmp_path):
    from vram_orchestrator.timeline import FileWatch

    big = tmp_path / "model.gguf"
    with open(big, "wb") as f:
        f.truncate(100 * MB)  # sparse: no disk space used
    watch = FileWatch()
    with open(big, "rb") as f:
        f.read(MB)
        first = watch.reading({os.getpid()}, 0.0)
        assert any("model.gguf" in line and line.startswith("open:") for line in first)
        f.seek(50 * MB)
        lines = watch.reading({os.getpid()}, 1.0)
    assert any(line.startswith("reading model.gguf") and "50.0 MB of 100 MB" in line for line in lines), lines


def test_legend_tooltips(qapp):
    from PySide6.QtWidgets import QLabel

    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    tips = {w.text(): w.toolTip() for w in view.findChildren(QLabel) if w.toolTip()}
    assert "progress" in tips["Working"] and "speed" in tips["Generating"]
    assert "NVML utilization" in tips["Whole system"]
    view.metric_box.setCurrentIndex([m.key for m in METRICS].index("disk"))
    tips = {w.text(): w.toolTip() for w in view.findChildren(QLabel) if w.toolTip()}
    assert "diskstats" in tips["Whole system"]


def test_unloading_is_not_a_request():
    from vram_orchestrator.timeline import request_span

    # ComfyUI with an unload pending for minutes (its idle timeout keeps asking): not a request.
    samples = [Sample(t / 10, {}, {"svc": ServiceSample("unloading", (), {})}) for t in range(100)]
    assert request_span(samples, now=10.0) is None


def test_continue_forgets_the_captured_request(qapp):
    """The reported bug: ComfyUI's idle-timeout unload stays pending (re-sent every 90 s) right after a
    request. Re-arming after Continue must not treat that as a request reaching back to the old one."""
    import time as _time

    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    now = _time.monotonic()
    view.single.setChecked(True)
    view._armed_since = now - 100

    def sample(t, phase):
        return Sample(round(t, 3), {}, {"svc": ServiceSample(phase, (), {})})

    # Generating 40-20 s ago, then "Unloading" without a break until now.
    timeline = [sample(now - 60 + k * 0.1, "generating" if now - 40 <= now - 60 + k * 0.1 <= now - 20 else None)
                for k in range(401)]
    orch.timeline.samples.extend(timeline)
    view._watch()
    assert view.graph.paused_at == pytest.approx(now - 19.5, abs=0.15)
    assert view._forget_before == view.graph.paused_at

    orch.timeline.samples.extend(sample(now - 19.9 + k * 0.1, "unloading") for k in range(200))
    view.pause.setChecked(False)  # Continue
    view.single.setChecked(False)
    view.single.setChecked(True)  # and arm again
    view._watch()
    assert view.graph.paused_at is None
    assert view.graph.seconds == view.chosen  # nothing widens: no request is running


def test_profiler_section_collapses_and_the_graph_makes_room(qapp):
    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.procs = {}
    orch.profiler = SimpleNamespace(available=True, state="idle", recording=None, message="", version=0,
                                    captures={}, attached=lambda sid: False, wanted=lambda sid: False,
                                    auto=None, _auto_started=False)
    view = TimelineView(orch)
    _APP.append(view)
    view.resize(1360, 800)
    view.show()
    qapp.processEvents()
    assert not view.profiler.expanded and not view.profiler.body.isVisible()
    assert view.legend.isVisible()
    usual = view.graph.height()
    view.profiler.header.click()
    qapp.processEvents()
    assert view.profiler.expanded and view.profiler.body.isVisible()
    assert not view.legend.isVisible()
    assert abs(view.graph.height() - usual / 2) < 0.1 * usual  # about half its usual height at first

    # Drag the handle up 100 px: the graph gets smaller, the profiler bigger.
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    handle = view.split.handle(1)
    half = view.graph.height()
    mid = QPoint(handle.width() // 2, handle.height() // 2)
    QTest.mousePress(handle, Qt.LeftButton, Qt.NoModifier, mid)
    QTest.mouseMove(handle, mid - QPoint(0, 100))
    QTest.mouseRelease(handle, Qt.LeftButton, Qt.NoModifier, mid - QPoint(0, 100))
    qapp.processEvents()
    dragged = view.graph.height()
    assert abs(dragged - (half - 100)) < 15

    view.profiler.header.click()
    qapp.processEvents()
    assert view.legend.isVisible() and abs(view.graph.height() - usual) <= 8
    assert not view.split.handle(1).isEnabled()  # nothing to drag while it is closed
    view.profiler.header.click()  # reopened where the handle was left
    qapp.processEvents()
    assert abs(view.graph.height() - dragged) <= 2
    view.profiler.header.click()
    assert "mouse wheel zooms" in view.info.toolTip()
    view.hide()


def test_paused_full_history_stops_recording_until_continue(qapp):
    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    rec = orch.timeline
    rec.samples = deque(maxlen=5)
    view = TimelineView(orch)
    _APP.append(view)
    for k in range(5):
        rec.record(float(k))
    view.pause.setChecked(True)
    assert rec.hold
    rec.record(5.0)  # full and paused: nothing is pushed out
    assert [s.t for s in rec.samples] == [0, 1, 2, 3, 4] and rec.held
    view.pause.setChecked(False)  # Continue: recording again, the oldest falls off
    assert not rec.hold
    rec.record(6.0)
    assert [s.t for s in rec.samples] == [1, 2, 3, 4, 6]  # 5.0 was never recorded
    assert not rec.held


def test_hold_only_once_the_history_is_full():
    orch = fake_orch()
    rec = TimelineRecorder(orch)
    rec.samples = deque(maxlen=5)
    rec.hold = True
    for k in range(3):
        rec.record(float(k))
    assert len(rec.samples) == 3  # paused but not full: recording goes on


def test_graph_can_be_dragged_down_to_half_the_old_minimum(qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from vram_orchestrator.timeline_graph import GRAPH_MIN_H

    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.procs = {}
    orch.profiler = SimpleNamespace(available=True, state="idle", recording=None, message="", version=0,
                                    captures={}, attached=lambda sid: False, wanted=lambda sid: False,
                                    auto=None, _auto_started=False)
    view = TimelineView(orch)
    _APP.append(view)
    view.resize(1360, 800)
    view.show()
    view.profiler.header.click()
    qapp.processEvents()
    handle = view.split.handle(1)
    mid = QPoint(handle.width() // 2, handle.height() // 2)
    QTest.mousePress(handle, Qt.LeftButton, Qt.NoModifier, mid)
    QTest.mouseMove(handle, mid - QPoint(0, 1000))
    QTest.mouseRelease(handle, Qt.LeftButton, Qt.NoModifier, mid - QPoint(0, 1000))
    qapp.processEvents()
    assert GRAPH_MIN_H == 110
    assert view.graph.height() <= GRAPH_MIN_H + 2  # about half the old 220 px limit
    view.graph.grab()  # still draws at that size
    view.hide()


def test_hover_shows_idle_services_as_one_line(qapp):
    from PySide6.QtGui import QPalette

    from vram_orchestrator.timeline_text import hover_html

    def busy(phase):
        return ServiceSample(phase, (), {"gpu": 80.0, "vram": 6 * 1024**3, "cpu": 5.0, "disk": 0.0},
                             {"phase": ("model: SDXL",)})

    def idle(gb):
        return ServiceSample(None, (), {"gpu": 0.0, "vram": gb * 1024**3, "cpu": 0.0, "disk": 0.0})

    s = Sample(0.0, {"gpu": 90.0}, {"a": busy("generating"), "b": idle(0.4), "c": idle(2.0), "d": busy("prompt")})
    names = {"a": "A", "b": "B", "c": "C", "d": "D"}
    html = hover_html(s, ["a", "b", "c", "d"], names, METRIC["gpu"], 0.0, QPalette())
    # A in full, B and C one line each with their VRAM, D in full, in that order.
    pos = [html.index(f"<b>{n}</b>") for n in "ABCD"]
    assert pos == sorted(pos)
    assert "<b>B</b> — idle" in html and "VRAM 410 MB" in html
    assert "<b>C</b> — idle" in html and "VRAM 2.0 GB" in html
    assert html.count("model: SDXL") == 2  # details only for the active ones
    b_part = html[pos[1]:pos[2]]
    assert "CPU compute" not in b_part and "GPU compute" not in b_part  # nothing else for idle B


# ----- bottlenecks -----------------------------------------------------------------------------

from vram_orchestrator.timeline import bottlenecks, sample_bottlenecks  # noqa: E402

GB = 1024**3
LIMITS = Limits(vram=24 * GB, ram=64 * GB, power=350.0, pcie=31.5e9, cpu_full=50.0)


def working(t=0.0, phase_="generating", mods=(), cpu=5.0, **system):
    sysv = {"gpu": 40.0, "gpu_bw": 20.0, "ram": 8 * GB, "power": 150.0, "pcie_rx": 0.0, "pcie_tx": 0.0, **system}
    return Sample(t, sysv, {"svc": ServiceSample(phase_, tuple(mods), {"cpu": cpu})})


@pytest.mark.parametrize("sample, expected", [
    (working(), set()),
    (working(gpu=100.0, gpu_bw=85.0), {"gpu_bw"}),  # LLM decode: kernels always running, VRAM busy
    (working(gpu=99.0, gpu_bw=40.0, phase_="prompt"), {"gpu"}),  # prefill: compute bound
    (working(phase_="loading_disk"), {"disk"}),
    (working(mods=("disk",)), {"disk"}),
    (working(pcie_rx=25e9, mods=("pcie",)), {"pcie_rx"}),
    (working(pcie_rx=2e9, mods=("pcie",)), set()),  # some PCIe traffic is not a limit
    (working(cpu=48.0), {"cpu"}),  # every physical core of a 2-way SMT CPU busy, GPU waiting
    (working(cpu=48.0, gpu=97.0), {"gpu"}),  # CPU busy, but the GPU is the one at its limit
    (working(ram=63 * GB), {"ram"}),
    (working(power=345.0, gpu=99.0), {"gpu", "power"}),
])
def test_sample_bottlenecks(sample, expected):
    busy, found = sample_bottlenecks(sample, LIMITS)
    assert busy and found == expected


def test_waiting_for_vram_is_a_vram_bottleneck_and_idle_is_none():
    waiting = Sample(0, {"gpu": 0.0}, {"svc": ServiceSample("waiting", (), {})})
    assert sample_bottlenecks(waiting, LIMITS) == (True, {"vram"})
    for phase_ in (None, "unloading"):
        idle = Sample(0, {"gpu": 100.0, "gpu_bw": 100.0}, {"svc": ServiceSample(phase_, (), {})})
        assert sample_bottlenecks(idle, LIMITS) == (False, set())


def test_gpu_counters_decide_compute_or_memory_over_nvml():
    s = working(gpu=100.0, gpu_bw=40.0)  # NVML alone would say compute
    busy, found = sample_bottlenecks(s, LIMITS, {"dram_read": 82.0, "dram_write": 3.0, "sm_issue": 30.0})
    assert found == {"gpu_bw", "gc:dram_read"}
    busy, found = sample_bottlenecks(s, LIMITS, {"dram_read": 20.0, "sm_issue": 75.0, "tensor": 90.0, "pcie_rx": 80.0})
    assert found == {"gpu", "gc:sm_issue", "gc:tensor", "pcie_rx", "gc:pcie_rx"}


def test_bottlenecks_over_a_window():
    samples = [working(t=i / 10, gpu=100.0, gpu_bw=90.0) for i in range(7)]
    samples += [working(t=0.7 + i / 10, phase_="loading_disk") for i in range(3)]
    samples += [Sample(2.0, {}, {"svc": ServiceSample(None, (), {})})] * 5  # idle: not counted
    assert bottlenecks(samples, LIMITS) == {"gpu_bw": pytest.approx(0.7)}
    assert bottlenecks(samples, LIMITS, share=0.25) == {"gpu_bw": pytest.approx(0.7), "disk": pytest.approx(0.3)}
    assert bottlenecks(samples[:2], LIMITS) == {}  # too few busy samples to say
    calls = []
    bottlenecks(samples[:3], LIMITS, counters_at=lambda t: calls.append(t))
    assert calls == [0.0, 0.1, 0.2]


def test_bottleneck_shows_next_to_the_axis_and_reddens_the_measure(qapp):
    import time as _time

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor

    from vram_orchestrator.timeline_tab import TimelineView

    from vram_orchestrator.timeline_text import BOTTLENECK_COLOR

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.timeline.limits = LIMITS
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)

    def color(key):
        return view.metric_box.itemData(view.metric_box.findData(key), Qt.ForegroundRole)

    view._refresh_bottleneck()
    assert view.bottleneck.isHidden() and color("gpu_bw") is None

    now = _time.monotonic()
    orch.timeline.samples.extend(working(t=now - 0.9 + i / 10, gpu=100.0, gpu_bw=88.0) for i in range(10))
    view._refresh_bottleneck()
    assert not view.bottleneck.isHidden()
    assert "Bottleneck:" in view.bottleneck.text() and "GPU memory bandwidth" in view.bottleneck.text()
    assert "GPU compute" not in view.bottleneck.text()
    assert QColor(color("gpu_bw")) == QColor(BOTTLENECK_COLOR) and color("gpu") is None

    # Hover text names it for that moment too.
    view.graph.resize(800, 300)
    x = view.graph._layout(["svc"])[0].right() - 1
    assert "Bottleneck: GPU memory bandwidth" in view.graph._tooltip(x)

    # Paused: over the time shown, with each one's share of the busy time.
    view.pause.setChecked(True)
    assert "(100%)" in view.bottleneck.text()
    view.pause.setChecked(False)

    # Once the work is gone the measure is back to the normal colour at once; the label keeps it,
    # yellow turning green over LINGER seconds, then fading out over VANISH seconds, then hides.
    from vram_orchestrator.timeline_graph import LINGER, VANISH
    from vram_orchestrator.timeline_tab import LINGER_FROM, LINGER_TO

    clock = [1000.0]
    view._clock = lambda: clock[0]
    orch.timeline.samples.clear()
    view._refresh_bottleneck()
    assert color("gpu_bw") is None
    assert not view.bottleneck.isHidden() and view._fade_timer.isActive()
    assert "GPU memory bandwidth" in view.bottleneck.text() and LINGER_FROM in view.bottleneck.text()
    assert BOTTLENECK_COLOR not in view.bottleneck.text()
    clock[0] += LINGER
    view._fade_timer.timeout.emit()
    assert not view.bottleneck.isHidden() and "rgba(58,166,85,1.00)" in view.bottleneck.text()
    assert QColor(LINGER_TO).name() == "#3aa655"
    clock[0] += VANISH - 0.01
    view._fade_timer.timeout.emit()
    assert not view.bottleneck.isHidden() and "rgba(58,166,85,0.02)" in view.bottleneck.text()
    clock[0] += 0.02
    view._fade_timer.timeout.emit()
    assert view.bottleneck.isHidden() and not view._fade_timer.isActive()


def test_ended_bottleneck_lingers_beside_current_ones(qapp):
    import time as _time

    from vram_orchestrator.timeline_graph import LINGER, VANISH

    from vram_orchestrator.timeline_tab import LINGER_FROM, TimelineView

    from vram_orchestrator.timeline_text import BOTTLENECK_COLOR

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.timeline.limits = LIMITS
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    clock = [50.0]
    view._clock = lambda: clock[0]

    def feed(**kw):
        now = _time.monotonic()
        orch.timeline.samples.clear()
        orch.timeline.samples.extend(working(t=now - 0.9 + i / 10, **kw) for i in range(10))
        view._refresh_bottleneck()

    feed(phase_="loading_disk")
    feed(gpu=100.0, gpu_bw=90.0)  # the load ended, generation is memory bound
    text = view.bottleneck.text()
    assert text.index("GPU memory bandwidth") < text.index("Disk read")  # current first
    assert f"color:{BOTTLENECK_COLOR}'>GPU memory bandwidth" in text
    assert f"color:{LINGER_FROM}'>, Disk read" in text  # its comma fades with it

    # Back to a bottleneck while it fades: red again, no longer fading.
    clock[0] += 1.0
    feed(gpu=100.0, gpu_bw=90.0, mods=("disk",))
    assert f"color:{BOTTLENECK_COLOR}'>, Disk read" in view.bottleneck.text() and not view._fading

    # Everything ends: both fade together and the label goes after LINGER + VANISH.
    feed()
    clock[0] += LINGER + VANISH
    view._fade_timer.timeout.emit()
    assert view.bottleneck.isHidden()


def test_fade_color_goes_yellow_to_green_then_transparent():
    from vram_orchestrator.timeline_graph import LINGER, VANISH
    from vram_orchestrator.timeline_tab import LINGER_FROM, LINGER_TO, fade_color

    assert fade_color(0) == LINGER_FROM == "#d9c200"
    assert fade_color(LINGER / 2) not in (LINGER_FROM, LINGER_TO)
    assert fade_color(LINGER - 1e-9) == LINGER_TO
    assert fade_color(LINGER) == "rgba(58,166,85,1.00)"
    assert fade_color(LINGER + VANISH / 2) == "rgba(58,166,85,0.50)"
    assert fade_color(LINGER + VANISH) == fade_color(LINGER * 5) == "rgba(58,166,85,0.00)"


def test_time_controls_sit_right_next_to_pause(qapp):
    from vram_orchestrator.timeline_tab import TimelineView

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.profiler = SimpleNamespace(available=False)
    view = TimelineView(orch)
    _APP.append(view)
    row = view.layout().itemAt(0).layout()
    widgets = [row.itemAt(i).widget() for i in range(row.count())]
    stretch = next(i for i in range(row.count()) if row.itemAt(i).spacerItem() and row.stretch(i))
    assert widgets.index(view.metric_box) < widgets.index(view.bottleneck) < stretch
    assert stretch < widgets.index(view.single) < widgets.index(view.pause)


# ----- the vertical axis tops out at what the machine can do --------------------------------------

from vram_orchestrator.timeline import axis_note, disk_interface, limit_of  # noqa: E402

FULL = Limits(vram=12 * GB, ram=64 * GB, power=385.0, pcie=31.5e9, disk=7.876e9, gpu_clock=2160.0,
              notes={"pcie_rx": "the GPU's link, PCIe 4.0 ×16", "disk": "the fastest disk's interface (nvme0n1, PCIe 4.0 ×4)"})


def _samples(key, value, n=5):
    return [Sample(i * 0.1, {key: value}, {"svc": ServiceSample("generating", (), {key: value})}) for i in range(n)]


@pytest.mark.parametrize("metric", METRICS, ids=[m.key for m in METRICS])
def test_every_measure_has_a_hardware_top(metric):
    """With the machine's limits known, no measure scales to its readings: a line at half height is
    half of what the hardware can do, whichever measure is shown."""
    limit = limit_of(metric.key, FULL)
    assert limit > 0, f"{metric.key} has no hardware limit"
    low = limit * 0.1
    assert axis_max(metric, _samples(metric.key, low), FULL) == limit
    assert axis_max(metric, [], FULL) == limit


def test_a_reading_above_the_limit_raises_the_top_instead_of_being_cut():
    power = METRIC["power"]
    assert axis_max(power, _samples("power", 400.0), FULL) == pytest.approx(408.0)
    assert axis_max(power, _samples("power", 300.0), FULL) == 385.0


def test_unknown_limits_fall_back_to_the_readings_and_say_so():
    pcie = METRIC["pcie_rx"]
    assert axis_max(pcie, _samples("pcie_rx", 2.5e9), Limits()) == 5 * 1024**3  # 2.5e9 * 1.1, to a 1-2-5 step
    assert "could not be read" in axis_note(pcie, Limits())
    assert axis_note(pcie, FULL) == "29.3 GB/s: the GPU's link, PCIe 4.0 ×16"
    assert axis_note(METRIC["gpu"], FULL) == "100%"


def test_disk_interfaces_from_sysfs(tmp_path):
    sys_block, links = tmp_path / "block", tmp_path / "ata_link"
    # NVMe: the controller's PCI link
    pci = tmp_path / "devices" / "0000:02:00.0"
    (pci / "nvme" / "nvme0").mkdir(parents=True)
    (pci / "current_link_speed").write_text("16.0 GT/s PCIe\n")
    (pci / "current_link_width").write_text("4\n")
    (pci / "nvme" / "nvme0" / "device").symlink_to(pci)
    (sys_block / "nvme0n1").mkdir(parents=True)
    (sys_block / "nvme0n1" / "device").symlink_to(pci / "nvme" / "nvme0")
    assert disk_interface("nvme0n1", sys_block, links) == (4 * 1969e6, "nvme0n1, PCIe 4.0 ×4")
    # SATA: the ata port's link speed
    port = tmp_path / "devices" / "ata3" / "host2" / "target2:0:0" / "2:0:0:0"
    port.mkdir(parents=True)
    (sys_block / "sda").mkdir()
    (sys_block / "sda" / "device").symlink_to(port)
    (links / "link3").mkdir(parents=True)
    (links / "link3" / "sata_spd").write_text("6.0 Gbps\n")
    assert disk_interface("sda", sys_block, links) == (600e6, "sda, SATA 6.0 Gbps")
    # A virtual disk says nothing
    (sys_block / "vda").mkdir()
    (sys_block / "vda" / "device").symlink_to(tmp_path / "devices")
    assert disk_interface("vda", sys_block, links) == (0.0, "")


def test_gpu_clock_counter_tops_out_at_the_highest_clock(qapp):
    from vram_orchestrator.gpu_counters import COUNTER
    from vram_orchestrator.timeline_graph import TimelineGraph

    orch = fake_orch()
    orch.timeline = TimelineRecorder(orch)
    orch.timeline.limits = FULL
    graph = TimelineGraph(orch)
    _APP.append(graph)
    assert graph._counter_top(COUNTER["clock"], 0.0, 1.0) == 2160.0
    orch.timeline.limits = Limits()
    assert graph._counter_top(COUNTER["clock"], 0.0, 1.0) == 200.0  # not known: the readings decide
