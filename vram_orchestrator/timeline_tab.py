"""Performance tab → Timeline: a scrolling graph of what each service is doing.

Each service's phase (loading, generating, …) is a shaded region whose height is the
service's value of the chosen measure (GPU compute, VRAM, disk reads, …); several services
stack. A dashed line is the whole-system reading, so the gap above the regions is what
other programs use. Below the graph, one lane per service shows its phase whatever the
height, so a phase with a value of zero still shows.

Below the graph, the CUDA profiler (cuda_profiler.py) records a service under Nsight Systems;
its events are dots on a CUDA lane under the service lanes, and its kernels, copies and events
fill a table. Clicking a row shows it on the graph, and clicking a dot selects its row.
"""

from __future__ import annotations

import subprocess
import threading
import time
from bisect import bisect_left
from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFontMetrics, QPainter, QPainterPath, QPalette, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStyle,
    QToolButton,
    QToolTip,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .cuda_profiler import EVENT_KINDS, Capture, ProfEvent, nsys_ui_path
from .gpu_counters import COUNTERS, MEASURES, PREFIX, counter_of
from .table_tools import inspectable
from .timeline import (
    BOTTLENECK_HELP,
    INTERVAL,
    KEEP,
    METRIC,
    METRICS,
    MOD_HELP,
    MODS,
    PHASE,
    PHASES,
    SYSTEM_HELP,
    Metric,
    Sample,
    axis_max,
    axis_note,
    bottlenecks,
    format_value,
    nice_ceiling,
    request_span,
    sample_bottlenecks,
)

WINDOWS = (("1 s", 1.0), ("15 s", 15.0), ("1 min", 60.0), ("5 min", 300.0))
SETTLE = 0.5  # capture single request: idle this long ends the request, and is shown after it
MIN_SECONDS = 0.5  # the most the wheel zooms in
ZOOM_STEP = 0.85  # time shown per wheel notch in


def _repaint_ms(seconds: float) -> int:
    """Repaint often enough that the short windows scroll smoothly."""
    for limit, ms in ((1.0, 33), (15.0, 66), (60.0, 250)):
        if seconds <= limit:
            return ms
    return 500
HATCH = {"disk": Qt.BDiagPattern, "pcie": Qt.DiagCrossPattern}

LEFT, RIGHT, TOP, BOTTOM = 64, 10, 10, 22  # plot margins (px)
LANE_H, LANE_GAP = 9, 3
ALL_MEASURES = {**METRIC, **{m.key: m for m in MEASURES}}
COUNTER_COLOR = "#5b8bd6"
CUDA_COLOR = "#d64545"  # brackets around a CUDA trace
BOTTLENECK_COLOR = "#e5484d"
# Live, a bottleneck is what held the work up for at least half of the last second; paused, what
# held it up for at least a quarter of the busy time shown.
LIVE_BOTTLENECK = 1.0
LIVE_SHARE, PAUSED_SHARE = 0.5, 0.25
# A bottleneck that is over stays in the label, so it can be read even when it only lasted a
# moment: yellow turning green over LINGER seconds, then fading out over VANISH seconds.
LINGER, VANISH = 2.0, 0.6
LINGER_FROM, LINGER_TO = "#d9c200", "#3aa655"
FADE_MS = 50


def fade_color(age: float) -> str:
    """The colour of a bottleneck that ended `age` seconds ago: yellow turning green over LINGER,
    then the green turning transparent over VANISH (rgba, which Qt's rich text understands)."""
    a, b = QColor(LINGER_FROM), QColor(LINGER_TO)
    if age < LINGER:
        f = max(0.0, age / LINGER)
        return QColor(*(round(x + (y - x) * f) for x, y in
                        ((a.red(), b.red()), (a.green(), b.green()), (a.blue(), b.blue())))).name()
    alpha = max(0.0, 1.0 - (age - LINGER) / VANISH)
    return f"rgba({b.red()},{b.green()},{b.blue()},{alpha:.2f})"
BRACKET_W = 5  # px: the arms of the [ ] marks
GRAPH_MIN_H = 110  # px: how small the handle may make the graph (was 220)
QWIDGETSIZE_MAX = (1 << 24) - 1  # Qt's "no maximum" for widget sizes
LANES_TOP = 10  # gap between the plot and the lanes, so the 0 label stays clear
CUDA_H = 14  # the CUDA profiler lane
ALIGN_R = Qt.AlignRight | Qt.AlignVCenter
DOT_R = 3.5
HIT_PX = 6  # how close a click must be to a dot


def _tick_step(window: float) -> float:
    for step in (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60):
        if window / step <= 6:
            return step
    return 60.0


def _time_label(seconds: float) -> str:
    if seconds == 0:
        return "now"
    if seconds >= 60 and seconds % 60 == 0:
        return f"-{seconds / 60:.0f} min"
    return f"-{seconds:g} s"


def _ago_label(ago: float, step: float) -> str:
    """A grid label: "now", "-5 s", "-2 min", or with decimals while paused between round values."""
    if ago < step / 100:
        return "now"
    if ago >= 60 and abs(ago / 60 - round(ago / 60)) < 1e-6:
        return f"-{round(ago / 60)} min"
    decimals = 2 if step < 1 else (1 if step < 10 else 0)
    text = f"{ago:.{decimals}f}"
    if decimals:
        text = text.rstrip("0").rstrip(".")
    return f"-{text} s"


def _swatch(color: str, pattern=None, dashed=False, bracket=False) -> QPixmap:
    pm = QPixmap(14, 14)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    if bracket:  # a small "[ ]"
        p.setPen(QPen(QColor(color), 2))
        for x, sign in ((2, 1), (12, -1)):
            p.drawLine(x, 2, x, 12)
            p.drawLine(x, 2, x + 3 * sign, 2)
            p.drawLine(x, 12, x + 3 * sign, 12)
    elif dashed:
        p.setPen(QPen(QColor(color), 2, Qt.DashLine))
        p.drawLine(1, 7, 13, 7)
    else:
        c = QColor(color)
        c.setAlpha(190)
        p.fillRect(1, 1, 12, 12, c)
        if pattern is not None:
            p.fillRect(1, 1, 12, 12, QBrush(QColor(0, 0, 0, 150), pattern))
    p.end()
    return pm


class TimelineGraph(QWidget):
    eventClicked = Signal(object)  # ProfEvent
    viewMoved = Signal()  # paused_at or seconds changed by the graph itself (focus, wheel)

    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.measure: Metric = METRICS[0]
        self.seconds = 15.0
        self.paused_at: float | None = None
        self._hover_x: float | None = None
        # CUDA profiler: the capture shown, the selected event, and a kernel's launches to mark.
        self.capture: Capture | None = None
        self.selected: ProfEvent | None = None
        self.marks: list[tuple[float, float]] = []
        self.setMouseTracking(True)
        self.setMinimumHeight(GRAPH_MIN_H)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    # ----- geometry ---------------------------------------------------------------------

    def _names(self) -> dict[str, str]:
        return {s.id: s.name for s in self.orch.service_configs()}

    def _layout(self, sids: list[str]) -> tuple[QRectF, QRectF, QRectF | None]:
        """Plot area, the service lanes below it, and the CUDA lane below those (with a capture)."""
        lanes_h = len(sids) * (LANE_H + LANE_GAP)
        cuda_h = CUDA_H + LANE_GAP if self.capture else 0
        w, h = self.width(), self.height()
        plot = QRectF(LEFT, TOP, max(10, w - LEFT - RIGHT), max(10, h - TOP - BOTTOM - lanes_h - cuda_h - LANES_TOP))
        lanes = QRectF(LEFT, plot.bottom() + LANES_TOP, plot.width(), lanes_h)
        cuda = QRectF(LEFT, lanes.bottom() + LANE_GAP, plot.width(), CUDA_H) if self.capture else None
        return plot, lanes, cuda

    def _bottom(self, lanes: QRectF, cuda: QRectF | None) -> float:
        return cuda.bottom() if cuda is not None else lanes.bottom()

    def _now(self) -> float:
        return self.paused_at if self.paused_at is not None else self.orch.monotonic()

    def _data(self) -> tuple[float, list[Sample], list[str]]:
        now = self._now()
        samples = self.orch.timeline.window(now - self.seconds, now)
        sids = [sid for sid in self._names() if any(sid in s.services for s in samples)]
        return now, samples, sids

    # ----- painting ---------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        now, samples, sids = self._data()
        plot, lanes, cuda = self._layout(sids)
        bottom = self._bottom(lanes, cuda)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        pal = self.palette()
        text = pal.color(QPalette.Text)
        grid = QColor(text)
        grid.setAlpha(40)
        p.fillRect(plot, pal.color(QPalette.Base))

        counter = counter_of(self.measure.key)
        if counter is not None:
            top = 100.0 if counter.unit == "%" else self._counter_top(counter, now - self.seconds, now)
        else:
            top = axis_max(self.measure, samples, self.orch.timeline.limits)
        start = now - self.seconds

        def x_of(t: float) -> float:
            return plot.left() + (t - start) / self.seconds * plot.width()

        def y_of(v: float) -> float:
            return plot.bottom() - min(1.0, max(0.0, v / top)) * plot.height()

        # Grid and axes
        fm = QFontMetrics(self.font())
        p.setPen(QPen(grid, 1))
        for i in range(5):
            y = plot.bottom() - i / 4 * plot.height()
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(text)
            label = format_value(self.measure, top * i / 4)
            p.drawText(QRectF(0, y - fm.height() / 2, LEFT - 6, fm.height()), Qt.AlignRight | Qt.AlignVCenter, label)
            p.setPen(QPen(grid, 1))
        step = _tick_step(self.seconds)
        # Paused: how far the right edge is from the present (live, the edge is "now").
        behind = self.orch.monotonic() - now if self.paused_at is not None else 0.0
        # The grid stays put relative to the graph (also while paused); only the labels count on.
        k = 0
        while k * step <= self.seconds + 1e-9:
            x = plot.right() - k * step / self.seconds * plot.width()
            p.setPen(QPen(grid, 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, bottom))
            p.setPen(text)
            label = _ago_label(k * step + behind, step)
            p.drawText(QRectF(x - 40, bottom + 3, 80, fm.height()), Qt.AlignHCenter | Qt.AlignTop, label)
            k += 1

        p.save()
        p.setClipRect(plot.adjusted(0, -1, 0, 1))
        if counter is not None:
            drawn = self._paint_counter(p, counter, plot, x_of, y_of, now - self.seconds, now)
            if not drawn:
                p.setPen(text)
                p.drawText(plot, Qt.AlignCenter, "No GPU counter recording in this time range.\n"
                           "Start the GPU counter helper in the CUDA profiler section and record a request.")
        else:
            self._paint_regions(p, samples, sids, x_of, y_of, fm)
            self._paint_total(p, samples, x_of, y_of, text)
        p.restore()

        p.save()
        p.setClipRect(lanes)
        self._paint_lanes(p, samples, sids, lanes, x_of)
        p.restore()
        names = self._names()
        p.setPen(text)
        small = QFontMetrics(p.font())
        for i, sid in enumerate(sids):
            y = lanes.top() + i * (LANE_H + LANE_GAP)
            name = small.elidedText(names.get(sid, sid), Qt.ElideRight, LEFT - 8)
            p.drawText(QRectF(0, y - 3, LEFT - 6, LANE_H + 6), Qt.AlignRight | Qt.AlignVCenter, name)

        if cuda is not None:
            self._paint_cuda(p, cuda, x_of, text)
            p.setPen(text)
            p.drawText(QRectF(0, cuda.top() - 3, LEFT - 6, CUDA_H + 6), Qt.AlignRight | Qt.AlignVCenter, "CUDA")
        self._paint_selection(p, plot, bottom, x_of)
        self._paint_brackets(p, plot, bottom, x_of, now - self.seconds, now)

        if counter is not None:
            pass  # the counter view says itself when there is nothing to draw
        elif not samples:
            p.setPen(text)
            p.drawText(plot, Qt.AlignCenter, "No samples here." if self.paused_at else "No samples yet.")
        elif not sids:
            p.setPen(text)
            p.drawText(plot, Qt.AlignCenter, "No memory-managed service is running.")

        if self._hover_x is not None and plot.left() <= self._hover_x <= plot.right():
            p.setPen(QPen(text, 1, Qt.DotLine))
            p.drawLine(QPointF(self._hover_x, plot.top()), QPointF(self._hover_x, bottom))
        if self.paused_at is not None:
            p.setPen(text)
            held = getattr(self.orch.timeline, "held", False)
            label = "paused · recording stopped to keep this history (Continue resumes)" if held else "paused"
            p.drawText(plot.adjusted(0, 4, -6, 0), Qt.AlignRight | Qt.AlignTop, label)
        p.end()

    def _counter_captures(self, start: float, end: float):
        gc = getattr(self.orch, "gpu_counters", None)
        return [c for c in (gc.captures if gc else []) if c.end >= start and c.start <= end]

    def _counter_top(self, counter, start: float, end: float) -> float:
        """The clock counter's axis: the card's highest clock (NVML), or the highest reading shown
        when that is not known."""
        peak = 0.0
        for cap in self._counter_captures(start, end):
            series = cap.series.get(counter.key)
            if series:
                peak = max(peak, max(series.values))
        limit = self.orch.timeline.limits.gpu_clock
        if limit:
            return limit if peak <= limit else peak * 1.02
        return nice_ceiling(max(peak, 100.0) * 1.1)

    def _paint_counter(self, p: QPainter, counter, plot: QRectF, x_of, y_of, start: float, end: float) -> bool:
        """A GPU counter: per pixel column, the average as a line inside a band from the lowest to
        the highest sample (1000 samples a second, so a column often holds many)."""
        drawn = False
        color = QColor(COUNTER_COLOR)
        band = QColor(color)
        band.setAlpha(70)
        for cap in self._counter_captures(start, end):
            series = cap.series.get(counter.key)
            if not series:
                continue
            i0, i1 = bisect_left(series.times, start), bisect_left(series.times, end)
            if i1 - i0 <= 4 * plot.width():
                points = [(series.times[i], series.values[i], series.values[i], series.values[i]) for i in range(i0, i1)]
            else:
                b0 = bisect_left(series.buckets, (start,))
                b1 = bisect_left(series.buckets, (end,))
                points = [(t, mean, lo, hi) for t, mean, lo, hi in series.buckets[b0:b1]]
            cols: dict[int, list[float]] = {}  # column -> [sum, n, low, high]
            for t, mean, lo, hi in points:
                c = cols.setdefault(int(x_of(t)), [0.0, 0, lo, hi])
                c[0] += mean
                c[1] += 1
                c[2], c[3] = min(c[2], lo), max(c[3], hi)
            if not cols:
                continue
            xs = sorted(cols)
            upper = [QPointF(x, y_of(cols[x][3])) for x in xs]
            lower = [QPointF(x, y_of(cols[x][2])) for x in reversed(xs)]
            p.setPen(Qt.NoPen)
            p.setBrush(band)
            p.drawPolygon(QPolygonF(upper + lower))
            p.setPen(QPen(color, 1.5))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF([QPointF(x, y_of(cols[x][0] / cols[x][1])) for x in xs]))
            drawn = True
        return drawn

    def _paint_cuda(self, p: QPainter, cuda: QRectF, x_of, text: QColor) -> None:
        cap = self.capture
        p.save()
        p.setClipRect(cuda.adjusted(-DOT_R, 0, DOT_R, 0))
        span = QColor(self.palette().color(QPalette.Highlight))
        span.setAlpha(35)
        p.fillRect(QRectF(QPointF(x_of(cap.start), cuda.top()), QPointF(x_of(cap.end), cuda.bottom())), span)
        # A selected kernel's launches: one tick per pixel column.
        if self.marks:
            tick = QColor(text)
            tick.setAlpha(150)
            p.setPen(QPen(tick, 1))
            seen: set[int] = set()
            for t, _ in self.marks:
                x = int(x_of(t))
                if cuda.left() <= x <= cuda.right() and x not in seen:
                    seen.add(x)
                    p.drawLine(QPointF(x + 0.5, cuda.top()), QPointF(x + 0.5, cuda.top() + 4))
        p.setRenderHint(QPainter.Antialiasing, True)
        y = cuda.center().y() + 1
        for ev in cap.events:
            x0, x1 = x_of(ev.t), x_of(ev.t + ev.dur)
            if x1 < cuda.left() - DOT_R or x0 > cuda.right() + DOT_R:
                continue
            color = QColor(EVENT_KINDS[ev.kind][1])
            if x1 - x0 >= 2:
                bar = QColor(color)
                bar.setAlpha(110)
                p.fillRect(QRectF(x0, y - 2, x1 - x0, 4), bar)
            p.setPen(QPen(color.darker(150), 1))
            p.setBrush(color)
            p.drawEllipse(QPointF(x0, y), DOT_R, DOT_R)
        if self.selected is not None:
            p.setPen(QPen(self.palette().color(QPalette.Highlight), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(x_of(self.selected.t), y), DOT_R + 2.5, DOT_R + 2.5)
        p.restore()

    def recorded_spans(self) -> list[tuple[float, float, str]]:
        """(start, end, colour) of what was profiled: the CUDA trace shown, and GPU counter recordings."""
        spans = []
        if self.capture is not None:
            spans.append((self.capture.start, self.capture.end, CUDA_COLOR))
        gc = getattr(self.orch, "gpu_counters", None)
        for cap in (gc.captures if gc else []):
            spans.append((cap.start, cap.end, COUNTER_COLOR))
        return spans

    def _paint_brackets(self, p: QPainter, plot: QRectF, bottom: float, x_of, start: float, end: float) -> None:
        """[ ] on the bar under the graph around each stretch with profiled data. A side that is out
        of view is not drawn, so a bracket open to one side means the recording goes on there."""
        top = plot.bottom() + 2
        foot = max(bottom, top + 10) + 2
        p.save()
        p.setRenderHint(QPainter.Antialiasing, False)
        for i, (t0, t1, color) in enumerate(self.recorded_spans()):
            if t1 < start or t0 > end:
                continue
            p.setPen(QPen(QColor(color), 2))
            inset = 2 * (i % 2)  # two recordings at the same moment stay apart
            for t, sign in ((t0, 1), (t1, -1)):
                if not start <= t <= end:
                    continue
                x = x_of(t)
                p.drawLine(QPointF(x, top + inset), QPointF(x, foot - inset))
                p.drawLine(QPointF(x, top + inset), QPointF(x + sign * BRACKET_W, top + inset))
                p.drawLine(QPointF(x, foot - inset), QPointF(x + sign * BRACKET_W, foot - inset))
        p.restore()

    def _paint_selection(self, p: QPainter, plot: QRectF, bottom: float, x_of) -> None:
        ev = self.selected
        if ev is None:
            return
        x0, x1 = x_of(ev.t), x_of(ev.t + ev.dur)
        if x1 < plot.left() or x0 > plot.right():
            return
        x0, x1 = max(plot.left(), x0), min(plot.right(), max(x1, x0 + 2))
        band = QColor(self.palette().color(QPalette.Highlight))
        band.setAlpha(45)
        p.fillRect(QRectF(x0, plot.top(), x1 - x0, bottom - plot.top()), band)
        edge = QColor(self.palette().color(QPalette.Highlight))
        p.setPen(QPen(edge, 1))
        p.drawLine(QPointF(x0, plot.top()), QPointF(x0, bottom))

    # ----- moving the view ----------------------------------------------------------------

    def focus(self, t: float, dur: float = 0.0) -> None:
        """Pause with [t, t + dur] in the middle, zoomed to the shortest time shown that fits it."""
        self.seconds = next((s for _, s in WINDOWS if s >= dur * 1.25), WINDOWS[-1][1])
        self.paused_at = min(self.orch.monotonic(), t + dur / 2 + self.seconds / 2)
        self.viewMoved.emit()
        self.update()

    def wheelEvent(self, event) -> None:
        """Vertical wheel: zoom the time shown (around the pointer when paused). Horizontal wheel,
        or Ctrl + vertical wheel: move through time (pausing). Up / left is earlier."""
        d = event.angleDelta()
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        if d.x() and not d.y():
            self.pan(d.x() / 120)
        elif d.y() and ctrl:
            self.pan(d.y() / 120)
        elif d.y():
            self.zoom(d.y() / 120, event.position().x())
        event.accept()

    def pan(self, steps: float) -> None:
        now = self.orch.monotonic()
        at = self.paused_at if self.paused_at is not None else now
        self.paused_at = min(now, at - steps * self.seconds * 0.1)
        self.viewMoved.emit()
        self.update()

    def zoom(self, steps: float, x: float | None = None) -> None:
        """Steps > 0 zooms in (less time shown). Live, the right edge stays at now; paused, the
        moment under the pointer stays put."""
        old = self.seconds
        new = min(KEEP, max(MIN_SECONDS, old * ZOOM_STEP**steps))
        if new == old:
            return
        if self.paused_at is not None and x is not None:
            _, _, sids = self._data()
            plot, _, _ = self._layout(sids)
            frac = min(1.0, max(0.0, (x - plot.left()) / plot.width()))
            anchor = self.paused_at - old + frac * old
            self.paused_at = min(self.orch.monotonic(), anchor + (1 - frac) * new)
        self.seconds = new
        self.viewMoved.emit()
        self.update()

    def _event_at(self, x: float, y: float) -> ProfEvent | None:
        if self.capture is None:
            return None
        now, samples, sids = self._data()
        _, _, cuda = self._layout(sids)
        if cuda is None or not cuda.top() - HIT_PX <= y <= cuda.bottom() + HIT_PX:
            return None
        start = now - self.seconds

        def x_of(t: float) -> float:
            return cuda.left() + (t - start) / self.seconds * cuda.width()

        best, best_d = None, HIT_PX + 1.0
        for ev in self.capture.events:
            x0, x1 = x_of(ev.t), x_of(ev.t + ev.dur)
            d = 0.0 if x0 <= x <= x1 else min(abs(x - x0), abs(x - x1))
            if d < best_d or (d == best_d == 0.0 and best is not None and ev.dur < best.dur):
                best, best_d = ev, d
        return best if best_d <= HIT_PX else None

    def mousePressEvent(self, event) -> None:
        ev = self._event_at(event.position().x(), event.position().y())
        if ev is not None:
            self.selected = ev
            self.eventClicked.emit(ev)
            self.update()

    def _span(self, i: int, samples: list[Sample], x_of) -> tuple[float, float]:
        """Each sample covers from the previous sample's time to its own (its readings are
        averages over that interval)."""
        t = samples[i].t
        t0 = samples[i - 1].t if i > 0 else t - INTERVAL
        return x_of(max(t0, t - 3 * INTERVAL)), x_of(t)

    def _paint_regions(self, p: QPainter, samples, sids, x_of, y_of, fm) -> None:
        key = self.measure.key
        base = [0.0] * len(samples)
        for sid in sids:
            run: list[int] = []
            run_key = None
            for i, s in enumerate(samples):
                ss = s.services.get(sid)
                k = (ss.phase, ss.mods) if ss and ss.phase else None
                if k != run_key and run:
                    self._fill_run(p, samples, run, sid, run_key, base, x_of, y_of, fm)
                    run = []
                run_key = k
                if k is not None:
                    run.append(i)
            if run:
                self._fill_run(p, samples, run, sid, run_key, base, x_of, y_of, fm)
            for i, s in enumerate(samples):
                ss = s.services.get(sid)
                if ss and ss.phase:
                    base[i] += ss.values.get(key, 0.0)

    def _fill_run(self, p, samples, run, sid, run_key, base, x_of, y_of, fm) -> None:
        phase, mods = run_key
        key = self.measure.key
        top_pts, bottom_pts = [], []
        for i in run:
            x0, x1 = self._span(i, samples, x_of)
            v = samples[i].services[sid].values.get(key, 0.0)
            yt, yb = y_of(base[i] + v), y_of(base[i])
            top_pts += [QPointF(x0, yt), QPointF(x1, yt)]
            bottom_pts += [QPointF(x0, yb), QPointF(x1, yb)]
        poly = QPolygonF(top_pts + bottom_pts[::-1])
        color = QColor(PHASE[phase].color)
        fill = QColor(color)
        fill.setAlpha(170)
        p.setPen(Qt.NoPen)
        p.setBrush(fill)
        p.drawPolygon(poly)
        for m in mods:
            p.setBrush(QBrush(QColor(0, 0, 0, 120), HATCH[m]))
            p.drawPolygon(poly)
        edge = QPainterPath()
        edge.moveTo(top_pts[0])
        for pt in top_pts[1:]:
            edge.lineTo(pt)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color.darker(140), 1))
        p.drawPath(edge)
        # Name the region where there is room for it.
        left, right = top_pts[0].x(), top_pts[-1].x()
        label = PHASE[phase].label
        height = min(b.y() for b in bottom_pts) - max(t.y() for t in top_pts)
        if right - left > fm.horizontalAdvance(label) + 8 and height > fm.height() + 2:
            p.setPen(self.palette().color(QPalette.Text))
            y = max(t.y() for t in top_pts)
            p.drawText(QRectF(left + 4, y + 1, right - left - 4, fm.height()), Qt.AlignLeft | Qt.AlignTop, label)

    def _paint_total(self, p, samples, x_of, y_of, text: QColor) -> None:
        key = self.measure.key
        pts = []
        for i, s in enumerate(samples):
            if key not in s.system:
                continue
            x0, x1 = self._span(i, samples, x_of)
            y = y_of(s.system[key])
            pts += [QPointF(x0, y), QPointF(x1, y)]
        if len(pts) < 2:
            return
        c = QColor(text)
        c.setAlpha(170)
        p.setPen(QPen(c, 1.5, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF(pts))

    def _paint_lanes(self, p, samples, sids, lanes: QRectF, x_of) -> None:
        for row, sid in enumerate(sids):
            y = lanes.top() + row * (LANE_H + LANE_GAP)
            for i, s in enumerate(samples):
                ss = s.services.get(sid)
                if not ss or not ss.phase:
                    continue
                x0, x1 = self._span(i, samples, x_of)
                p.fillRect(QRectF(x0, y, max(1.0, x1 - x0), LANE_H), QColor(PHASE[ss.phase].color))
                for m in ss.mods:
                    p.fillRect(QRectF(x0, y, max(1.0, x1 - x0), LANE_H), QBrush(QColor(0, 0, 0, 140), HATCH[m]))

    # ----- hover ------------------------------------------------------------------------

    def mouseMoveEvent(self, event) -> None:
        self._hover_x = event.position().x()
        self.update()
        ev = self._event_at(self._hover_x, event.position().y())
        if ev is not None:
            name, _, _ = EVENT_KINDS[ev.kind]
            when = f"{ev.t - self.capture.start:+.3f} s into the capture"
            detail = f"<br>{ev.detail}" if ev.detail else ""
            QToolTip.showText(event.globalPosition().toPoint(), f"<b>{ev.label}</b><br>{when}{detail}<br><i>Click to select it in the table</i>", self)
            return
        tip = self._tooltip(self._hover_x)
        if tip:
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()

    def leaveEvent(self, event) -> None:
        self._hover_x = None
        QToolTip.hideText()
        self.update()

    def _tooltip(self, x: float) -> str:
        now, samples, sids = self._data()
        plot, _, _ = self._layout(sids)
        if not samples or not plot.left() <= x <= plot.right():
            return ""
        t = now - self.seconds + (x - plot.left()) / plot.width() * self.seconds
        s = min(samples, key=lambda smp: abs(smp.t - t))
        # Within a few samples, or a couple of pixels on the long windows.
        if abs(s.t - t) > max(3 * INTERVAL, 2 * self.seconds / plot.width()):
            return ""
        counters = []
        gc = getattr(self.orch, "gpu_counters", None)
        cap = gc.capture_at(t) if gc else None
        if cap is not None:
            for c in COUNTERS:
                value = cap.value(c.key, t)
                if value is not None:
                    counters.append((c.key, c.label, f"{value:.0f} MHz" if c.unit == "MHz" else f"{value:.0f}%"))
        _busy, limiting = sample_bottlenecks(s, self.orch.timeline.limits, self.counters_at(s.t))
        return hover_html(s, sids, self._names(), self.measure, self.orch.monotonic() - s.t, self.palette(), counters,
                          limiting)

    def counters_at(self, t: float) -> dict[str, float] | None:
        """GPU counter key -> value at `t`, where a counter recording covers it."""
        gc = getattr(self.orch, "gpu_counters", None)
        cap = gc.capture_at(t) if gc else None
        if cap is None:
            return None
        return {k: v for k in cap.series if (v := cap.value(k, t)) is not None}


def bottleneck_labels(keys) -> list[str]:
    """Vertical-axis labels for the bottlenecks in `keys`. GPU counters are left out: one only
    ever confirms a reading that is listed with it (GPU compute, memory bandwidth, PCIe); the
    vertical-axis list still shows it in red."""
    return [METRIC[k].label for k in keys if k in METRIC]


def hover_html(s: Sample, sids: list[str], names: dict[str, str], measure: Metric, ago: float, pal: QPalette,
               counters: list[tuple[str, str, str]] = (), limiting=()) -> str:
    """The hover text: one line per reading, extra detail indented and lighter beneath it."""
    fg, bg = pal.color(QPalette.ToolTipText), pal.color(QPalette.ToolTipBase)
    dim = QColor(
        (fg.red() + bg.red()) // 2, (fg.green() + bg.green()) // 2, (fg.blue() + bg.blue()) // 2
    ).name()
    rows: list[str] = []

    def heading(html: str, top_gap: bool = True) -> None:
        pad = "padding-top:6px;" if top_gap else ""
        rows.append(f"<tr><td colspan='2' style='{pad}'>{html}</td></tr>")

    def note(text: str) -> None:
        rows.append(
            f"<tr><td colspan='2' style='color:{dim}; font-size:small; padding-left:16px'>{escape(text)}</td></tr>"
        )

    def stat(m: Metric, value: float | None, extra: str = "") -> None:
        label, val = m.label.split(" (")[0], format_value(m, value)
        if m.key == measure.key:
            label, val = f"<b>{label}</b>", f"<b>{val}</b>"
        tail = f" <span style='color:{dim}'>{extra}</span>" if extra else ""
        rows.append(f"<tr><td style='padding-left:8px'>{label}</td><td align='right'>&nbsp;&nbsp;{val}{tail}</td></tr>")

    when = "now" if ago < 0.05 else f"{ago:.1f} s ago"
    heading(f"<b>{when}</b>", top_gap=False)
    ordered = [k for k in ALL_MEASURES if k in set(limiting)]
    if ordered:
        heading(f"<span style='color:{BOTTLENECK_COLOR}'>Bottleneck: {escape(', '.join(bottleneck_labels(ordered)))}"
                "</span>", top_gap=False)
    for sid in sids:
        ss = s.services.get(sid)
        if ss is None:
            continue
        name = escape(names.get(sid, sid))
        if not ss.phase:
            # Idle: one line, just what it holds on the GPU (services stay in their usual order).
            vram = format_value(METRIC["vram"], ss.values.get("vram"))
            rows.append(f"<tr><td style='padding-top:6px'><b>{name}</b> — idle</td>"
                        f"<td align='right' style='padding-top:6px'>&nbsp;&nbsp;VRAM {vram}</td></tr>")
            continue
        ph = PHASE[ss.phase]
        heading(f"<b>{name}</b> — <span style='color:{ph.color}'>■</span> {ph.label}")
        for line in ss.notes.get("phase", ()):
            note(line)
        for m in ss.mods:
            note(MODS[m])
        for m in METRICS:
            if m.key not in ss.values:
                continue
            stat(m, ss.values[m.key], "" if m.per_service else "(share of the whole GPU)")
            for line in ss.notes.get(m.key, ()):
                note(line)
    if counters:
        heading("<b>GPU counters</b> <span style='font-size:small'>(whole GPU, 1000 samples/s)</span>")
        for key, label, text in counters:
            if PREFIX + key == measure.key:
                label, text = f"<b>{label}</b>", f"<b>{text}</b>"
            rows.append(f"<tr><td style='padding-left:8px'>{label}</td><td align='right'>&nbsp;&nbsp;{text}</td></tr>")
    heading("<b>Whole system</b>")
    for m in METRICS:
        if m.key in s.system:
            stat(m, s.system[m.key])
    return "<table cellspacing='0' cellpadding='1'>" + "".join(rows) + "</table>"


def _help(title: str, text: str, escaped: bool = False) -> str:
    """Rich text, so Qt wraps the tooltip instead of drawing one very long line."""
    body = text if escaped else escape(text)
    return f"<p style='white-space:normal'><b>{escape(title)}</b></p><p>{body}</p>"


def _ms(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 0.001:
        return f"{seconds * 1000:.1f} ms"
    return f"{seconds * 1e6:.0f} µs"


def _bytes(n: int) -> str:
    return f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / 1024**2:.1f} MB"


class ProfilerPanel(QWidget):
    """Start a service under Nsight Systems, record, and list what the capture found.
    Collapsed to its title until the arrow next to it is clicked."""

    COLUMNS = ("Time", "Event / kernel", "Duration", "Launches / size", "Share of GPU time", "Detail")
    expandedChanged = Signal(bool)

    def __init__(self, orch, graph: TimelineGraph, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.prof = orch.profiler
        self.graph = graph
        self._shown: tuple[str | None, int] = (None, -1)  # (service, profiler.version) in the table
        self._items: dict[int, QTreeWidgetItem] = {}  # id(ProfEvent) -> row

        self.service = QComboBox()
        self.service.setToolTip("Memory-managed services the orchestrator starts")
        self.service.currentIndexChanged.connect(self._service_changed)
        self.launch = QPushButton()
        self.launch.clicked.connect(self._toggle_launch)
        self.record = QPushButton("Record")
        self.record.setCheckable(True)
        self.record.setToolTip("Start recording, run your request, then press Stop to see the results")
        self.record.clicked.connect(self._toggle_record)
        self.auto = QCheckBox("Auto record")
        self.auto.setToolTip(
            "Start recording when this service starts working on a request, and stop once it has been idle for "
            "half a second, as Capture single request finds requests. Stays on for the next request; each "
            "recording replaces the last. nsys takes about half a second to start, so the very start of a "
            "request is missed."
        )
        self.auto.clicked.connect(self._toggle_auto)
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Empty the table and remove the capture's dots from the graph (the files stay in state/profiles/)")
        self.clear.clicked.connect(self._clear_capture)
        self.open_ui = QPushButton("Open in Nsight Systems")
        self.open_ui.setToolTip("Open the full capture in nsys-ui")
        self.open_ui.clicked.connect(self._open_ui)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)

        row = QHBoxLayout()
        row.addWidget(QLabel("<b>CUDA trace</b> · Service:"))
        row.addWidget(self.service)
        row.addWidget(self.launch)
        row.addSpacing(12)
        row.addWidget(self.record)
        row.addWidget(self.auto)
        row.addStretch(1)
        row.addWidget(self.clear)
        row.addWidget(self.open_ui)

        legend = QHBoxLayout()
        legend.setSpacing(12)
        for kind, (name, color, help_) in EVENT_KINDS.items():
            icon = QLabel()
            icon.setPixmap(_dot(color))
            label = QLabel(name)
            for w in (icon, label):
                w.setToolTip(_help(name, help_[0].upper() + help_[1:] + "."))
            cell = QHBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(icon)
            cell.addWidget(label)
            legend.addLayout(cell)
        legend.addStretch(1)

        self.table = QTreeWidget()
        self.table.setHeaderLabels(self.COLUMNS)
        self.table.setUniformRowHeights(True)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        header = self.table.header()
        header.setStretchLastSection(True)
        for col in range(len(self.COLUMNS) - 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        self.table.setColumnWidth(1, 320)
        for col in (2, 3, 4):
            self.table.headerItem().setTextAlignment(col, ALIGN_R)
        self.table.currentItemChanged.connect(self._row_selected)
        inspectable(self.table)

        self.header = QToolButton()
        self.header.setText("CUDA profiler (Nsight Systems)")
        self.header.setAutoRaise(True)
        self._expanded = False
        self.header.setArrowType(Qt.RightArrow)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        bold = self.header.font()
        bold.setBold(True)
        self.header.setFont(bold)
        self.header.setToolTip("Show or hide the CUDA profiler")
        self.header.clicked.connect(lambda: self.set_expanded(not self._expanded))

        self.body = QFrame()
        self.body.setFrameShape(QFrame.StyledPanel)
        # GPU counters: the root helper, started and stopped by hand (one password prompt).
        self.gc = getattr(orch, "gpu_counters", None)
        self.gc_helper = QPushButton("Start helper…")
        self.gc_helper.setToolTip(
            "Starts the GPU counter helper as root (pkexec asks for your password once). It only records the "
            "GPU's hardware counters while told to, and stops when you press Stop helper or close the orchestrator."
        )
        self.gc_helper.clicked.connect(self._toggle_helper)
        self.gc_record = QPushButton("Record")
        self.gc_record.setCheckable(True)
        self.gc_record.clicked.connect(self._toggle_gc_record)
        self.gc_auto = QCheckBox("Auto record")
        self.gc_auto.setToolTip(
            "Record the counters from when any service starts working on a request until it has been idle for half "
            "a second (as Capture single request finds requests). The counters cover the whole GPU."
        )
        self.gc_auto.clicked.connect(lambda on: self.gc.set_auto(on))
        self.gc_status = QLabel()
        self.gc_status.setWordWrap(True)
        gc_row = QHBoxLayout()
        gc_row.addWidget(QLabel("<b>GPU counters</b> (whole GPU):"))
        gc_row.addWidget(self.gc_helper)
        gc_row.addWidget(self.gc_record)
        gc_row.addWidget(self.gc_auto)
        gc_row.addWidget(self.gc_status, 1)

        body = QVBoxLayout(self.body)
        body.addLayout(row)
        body.addLayout(gc_row)
        body.addWidget(self.status)
        body.addLayout(legend)
        body.addWidget(self.table, 1)
        self.body.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.header, 0, Qt.AlignLeft)
        layout.addWidget(self.body, 1)

        graph.eventClicked.connect(self._dot_clicked)
        self._fill_services()
        self.refresh()

    # ----- state ------------------------------------------------------------------------

    @property
    def expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, on: bool) -> None:
        if on == self._expanded:
            return
        self._expanded = on
        self.header.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)
        self.expandedChanged.emit(on)

    def _sid(self) -> str | None:
        return self.service.currentData()

    def _fill_services(self) -> None:
        current = self._sid()
        self.service.blockSignals(True)
        self.service.clear()
        for svc in self.orch.service_configs():
            if svc.manages_memory:
                self.service.addItem(svc.name, svc.id)
        if current is not None and (i := self.service.findData(current)) >= 0:
            self.service.setCurrentIndex(i)
        self.service.blockSignals(False)

    def refresh(self) -> None:
        """Called by the view's timer: buttons, status and, after a capture, the table."""
        self._refresh_counters()
        sid = self._sid()
        prof = self.prof
        if not prof.available:
            self.body.setEnabled(False)
            self.status.setText("Nsight Systems (nsys) was not found. Install it (it comes with the CUDA toolkit) to profile services.")
            return
        proc = self.orch.procs.get(sid) if sid else None
        up = bool(proc and proc.is_up())
        attached = prof.attached(sid) if sid else False
        wanted = prof.wanted(sid) if sid else False
        busy = prof.state != "idle"
        external = bool(proc and up and proc.proc is None)

        self.launch.setText("Restart without profiler" if wanted else ("Restart under profiler" if up else "Start under profiler"))
        self.launch.setEnabled(bool(sid) and not busy and not external)
        self.launch.setToolTip(
            "This service was started outside the orchestrator, so it cannot be restarted under the profiler."
            if external else "nsys cannot attach to a running process: the service restarts with the tracing hooks loaded"
        )
        recording_this = prof.recording == sid and prof.state in ("starting", "recording")
        self.record.setEnabled(attached and (not busy or recording_this))
        self.record.setChecked(recording_this)
        self.record.setText("Stop" if recording_this else "Record")
        auto_this = prof.auto == sid and sid is not None
        self.auto.setEnabled(attached or auto_this)
        self.auto.setChecked(auto_this)
        cap = prof.captures.get(sid) if sid else None
        if getattr(self.orch, "remote", False):  # the capture and nsys-ui are on the other machine
            self.open_ui.setEnabled(False)
            self.open_ui.setToolTip("This feature is intended for desktop use only: the capture is on "
                                    f"{self.orch.host}. Open it there with nsys-ui.")
        else:
            self.open_ui.setEnabled(cap is not None and nsys_ui_path() is not None)
        self.clear.setEnabled(cap is not None and not (prof.state == "processing" and prof.recording == sid))

        if prof.state == "starting" and prof.recording == sid:
            text = "Starting the recording…"
        elif prof.state == "recording" and prof.recording == sid:
            how = "it stops when the request is done" if prof._auto_started else "run your request, then press Stop"
            text = f"<b>Recording</b> {self.orch.monotonic() - prof.recording_since:.1f} s — {how}."
        elif prof.state == "processing" and prof.recording == sid:
            text = "Reading the capture (nsys writes and exports it; a long one takes a while)…"
        elif busy:
            text = f"Recording {self.orch.procs[prof.recording].cfg.name} (one service at a time)."
        elif prof.message and (cap is None or prof.message != cap.summary()):
            text = prof.message
        elif cap is not None:
            text = cap.summary()
        elif attached and auto_this:
            text = "Auto record: waiting for this service's next request."
        elif attached:
            text = "Running under the profiler. Press Record, run your request, then press Stop (or tick Auto record)."
        elif wanted and not up:
            text = "Will start under the profiler the next time it starts."
        else:
            text = "Restart the service under the profiler to record its CUDA activity (a few percent slower while hooked)."
        self.status.setText(text)

        if (sid, prof.version) != self._shown:
            self._shown = (sid, prof.version)
            self._fill_table(cap)

    def _refresh_counters(self) -> None:
        gc = self.gc
        if gc is None:
            for w in (self.gc_helper, self.gc_record, self.gc_auto):
                w.setEnabled(False)
            return
        if not gc.available:
            for w in (self.gc_helper, self.gc_record, self.gc_auto):
                w.setEnabled(False)
            self.gc_status.setText(gc.missing())
            return
        on = gc.state != "off"
        self.gc_helper.setText("Stop helper" if on else "Start helper…")
        self.gc_helper.setEnabled(gc.state != "starting")
        recording = gc.state == "recording"
        self.gc_record.setEnabled(gc.state in ("ready", "recording"))
        self.gc_record.setChecked(recording)
        self.gc_record.setText("Stop" if recording else "Record")
        self.gc_auto.setEnabled(on)
        self.gc_auto.setChecked(gc.auto)
        if gc.state == "starting":
            text = "Waiting for the password…"
        elif recording:
            since = f" {self.orch.monotonic() - gc.recording_since:.1f} s" if gc.recording_since else ""
            text = f"<b>Recording</b>{since}"
        elif gc.state == "processing":
            text = "Reading the recording…"
        elif gc.message:
            text = gc.message
        elif gc.state == "ready":
            text = "Helper running (as root). " + ("Waiting for a request." if gc.auto else "Press Record.")
        else:
            text = "Off. The counters need root, so the helper asks for your password."
        if gc.message and gc.state in ("ready", "off") and text != gc.message:
            text += f" · {gc.message}"
        self.gc_status.setText(text)
        if getattr(self, "_gc_version", None) != gc.version:
            self._gc_version = gc.version
            self.graph.update()

    def _toggle_helper(self) -> None:
        if self.gc.state == "off":
            self.gc.start_helper()
        else:
            self.gc.set_auto(False)
            self.gc.stop_helper()
        self._refresh_counters()

    def _toggle_gc_record(self, checked: bool) -> None:
        if checked:
            self.gc.start()
        else:
            self.gc.stop()
        self._refresh_counters()

    # ----- actions ----------------------------------------------------------------------

    def _service_changed(self) -> None:
        self._shown = (None, -1)
        self.refresh()

    def _toggle_launch(self) -> None:
        sid = self._sid()
        if not sid:
            return
        on = not self.prof.wanted(sid)
        self.launch.setEnabled(False)
        threading.Thread(target=self._set_profiled, args=(sid, on), daemon=True).start()

    def _set_profiled(self, sid: str, on: bool) -> None:
        try:
            self.prof.set_profiled(sid, on)
        except Exception as e:  # noqa: BLE001 - shown in the panel
            self.prof.message = str(e)

    def _toggle_record(self, checked: bool) -> None:
        sid = self._sid()
        if checked and sid:
            self.prof.start(sid)
        else:
            self.prof.stop()
        self.refresh()

    def _toggle_auto(self, checked: bool) -> None:
        self.prof.set_auto(self._sid() if checked else None)
        self.refresh()

    def _clear_capture(self) -> None:
        sid = self._sid()
        if sid:
            self.prof.clear(sid)  # the table and the graph's CUDA lane empty on the next refresh
        self.refresh()

    def _open_ui(self) -> None:
        cap = self.prof.captures.get(self._sid())
        ui = nsys_ui_path()
        if cap and ui:
            subprocess.Popen([ui, str(cap.report)], start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ----- table ------------------------------------------------------------------------

    def _fill_table(self, cap: Capture | None) -> None:
        self.table.clear()
        self._items.clear()
        self.graph.capture, self.graph.selected, self.graph.marks = cap, None, []
        self.graph.update()
        if cap is None:
            return

        def row(parent, values, data) -> QTreeWidgetItem:
            item = QTreeWidgetItem(parent, [str(v) for v in values])
            item.setData(0, Qt.UserRole, data)
            for col in (2, 3, 4):
                item.setTextAlignment(col, ALIGN_R)
            return item

        busy = cap.gpu_busy or 1.0
        by_owner: dict[tuple[str, str], list[ProfEvent]] = {}
        for ev in cap.events:
            by_owner.setdefault(ev.owner, []).append(ev)

        def idle_text(owner) -> str:
            n, total = cap.idle_after.get(owner, (0, 0.0))
            return f"; GPU idle after it {n:,}× ({_ms(total)})" if n else ""

        def add_events(parent: QTreeWidgetItem, owner) -> None:
            """The owner's events beneath its row, in time order."""
            for ev in by_owner.get(owner, ()):
                name = EVENT_KINDS[ev.kind][0]
                label = ev.label if ev.kind == "gap" else f"{name}: {ev.label.removeprefix('First launch: ')}"
                if ev.kind == "first":
                    label = name
                item = row(parent, (f"{ev.t - cap.start:+.3f} s", label, _ms(ev.dur) if ev.dur else "", "", "",
                                    ev.detail if ev.kind != "gap" else ""), ("event", ev))
                item.setForeground(0, QColor(EVENT_KINDS[ev.kind][1]))
                item.setForeground(1, QColor(EVENT_KINDS[ev.kind][1]))
                self._items[id(ev)] = item

        tops = []
        kernels = QTreeWidgetItem(self.table, [f"Kernels ({len(cap.kernels):,})"])
        tops.append(kernels)
        for k in cap.kernels:
            owner = ("kernel", k.name)
            events = len(by_owner.get(owner, ()))
            item = row(
                kernels,
                ("", k.name, _ms(k.total), f"{k.launches:,}", f"{100 * k.total / busy:.1f}%",
                 f"avg {_ms(k.total / k.launches)}, longest {_ms(k.longest)}{idle_text(owner)}"),
                ("kernel", k.name),
            )
            item.setToolTip(1, f"{k.full}\n{events:,} event(s) beneath" if events else k.full)
            add_events(item, owner)
        copies = QTreeWidgetItem(self.table, [f"Memory copies ({len(cap.copies)})"])
        tops.append(copies)
        for c in cap.copies:
            rate = f"{c.bytes / c.total / 1024**3:.1f} GB/s" if c.total else ""
            owner = ("copy", c.kind)
            item = row(copies, ("", c.kind, _ms(c.total), _bytes(c.bytes), f"{100 * c.total / busy:.1f}%",
                                f"{c.count:,} copies, {rate}{idle_text(owner)}"), None)
            add_events(item, owner)
        for owner, title in ((("alloc", ""), "Allocations"), (("other", ""), "Other events")):
            if by_owner.get(owner):
                group = QTreeWidgetItem(self.table, [f"{title} ({len(by_owner[owner]):,})"])
                tops.append(group)
                add_events(group, owner)
        kept = sum(1 for e in cap.events if e.kind == "gap")
        if kept < cap.gaps:
            note = QTreeWidgetItem(self.table, ["", f"Idle gaps listed: the {kept:,} longest of {cap.gaps:,}"])
            note.setToolTip(1, "The kernel and copy rows still count every gap")
        if cap.sync_time:
            sync = QTreeWidgetItem(self.table, ["", f"Host waited for the GPU: {_ms(cap.sync_time)}"])
            sync.setToolTip(1, "Time the CPU side spent in cudaDeviceSynchronize / stream or event syncs")
        for top in tops:
            top.setExpanded(True)
            top.setFirstColumnSpanned(True)

    def _row_selected(self, item: QTreeWidgetItem | None, _prev=None) -> None:
        data = item.data(0, Qt.UserRole) if item else None
        if not data:
            return
        kind, value = data
        if kind == "event":
            self.graph.selected = value
            self.graph.marks = []
            self.graph.focus(value.t, value.dur)
        elif kind == "kernel":
            cap = self.graph.capture
            self.graph.marks = cap.launches(value)
            first = next((e for e in cap.events if e.kind == "first" and e.kernel == value), None)
            self.graph.selected = first
            if self.graph.marks:
                self.graph.focus(self.graph.marks[0][0], 0.0)

    def _dot_clicked(self, ev: ProfEvent) -> None:
        item = self._items.get(id(ev))
        if item is not None:
            parent = item.parent()
            while parent is not None:  # open the kernel (or copy) row the event sits under
                parent.setExpanded(True)
                parent = parent.parent()
            self.table.blockSignals(True)
            self.table.setCurrentItem(item)
            self.table.blockSignals(False)
            self.table.scrollToItem(item, QAbstractItemView.PositionAtCenter)


def _dot(color: str) -> QPixmap:
    pm = QPixmap(12, 12)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    c = QColor(color)
    p.setPen(QPen(c.darker(150), 1))
    p.setBrush(c)
    p.drawEllipse(QPointF(6, 6), 4, 4)
    p.end()
    return pm


class TimelineView(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.graph = TimelineGraph(orch)
        self.graph.viewMoved.connect(self._view_moved)

        self.metric_box = QComboBox()
        for m in METRICS:
            self.metric_box.addItem(m.label, m.key)
        self._measure_keys: tuple[str, ...] = ()
        self._bottleneck: dict[str, float] = {}  # measure key -> share of the busy time it held up
        self._bottleneck_live = True
        self._clock = time.monotonic  # for the fade (tests replace it)
        self._current: dict[str, str] = {}  # bottleneck key -> its text in the label, now
        self._fading: dict[str, tuple[float, str]] = {}  # ended bottleneck -> (when, its last text)
        self._refresh_measures()
        self.metric_box.currentIndexChanged.connect(self._metric_changed)
        self.metric_box.setToolTip("What the height of the shaded regions shows")

        self.windows = QButtonGroup(self)
        win_row = QHBoxLayout()
        win_row.setSpacing(0)
        for label, seconds in WINDOWS:
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            b.setChecked(seconds == self.graph.seconds)
            b.setProperty("seconds", seconds)
            b.clicked.connect(lambda _=False, s=seconds: self._window_changed(s))
            self.windows.addButton(b)
            win_row.addWidget(b)
        self.chosen = self.graph.seconds  # the time shown the user picked; zooms return to it

        self.single = QToolButton()
        self.single.setText("Capture single request")
        self.single.setCheckable(True)
        self.single.setToolTip(
            "Widen the time shown so the whole request fits, then pause half a second after it ends.\n"
            "A request: from when a service starts loading or working until every service has been idle for "
            f"{SETTLE:g} s.\nContinue waits for the next request."
        )
        self.single.toggled.connect(self._single_toggled)
        self._armed_since = self.graph.orch.monotonic()
        # The end (plus the half second shown after it) of the last captured request: nothing before
        # it counts towards the next request, so a captured request is never picked up again.
        self._forget_before = float("-inf")

        self.pause = QToolButton()
        self.pause.setText("Pause")
        self.pause.setCheckable(True)
        self.pause.setToolTip("Freeze the graph to look at it; recording goes on.\nWheel: zoom. Horizontal wheel or Ctrl + wheel: move through time.")
        self.pause.toggled.connect(self._paused)

        self.info = QLabel()
        self.info.setPixmap(self.style().standardIcon(QStyle.SP_MessageBoxInformation).pixmap(16, 16))
        self.info.setToolTip(_help(
            "Reading the timeline",
            "Hover over the graph for every reading at that moment. The mouse wheel zooms; the horizontal wheel "
            "or Ctrl + wheel moves through time. GPU compute and bandwidth per service come from NVML's "
            "per-process samples; PCIe traffic and power exist only for the whole GPU, so they are shared among "
            "the services that are active. NVML averages its readings over up to a second, so the 1 s view "
            "shows when things happen more than how much. Hover over a colour in the key for what it means.",
        ))

        # Shown only while something holds the work up: what, in the vertical axis's words.
        self.bottleneck = QLabel()
        self.bottleneck.setVisible(False)
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(FADE_MS)
        self._fade_timer.timeout.connect(self._show_bottleneck)

        controls = QHBoxLayout()
        controls.addWidget(self.info)
        controls.addWidget(QLabel("Vertical axis:"))
        controls.addWidget(self.metric_box)
        controls.addSpacing(12)
        controls.addWidget(self.bottleneck)
        controls.addStretch(1)
        controls.addWidget(QLabel("Time shown:"))
        controls.addLayout(win_row)
        controls.addSpacing(16)
        controls.addWidget(self.single)
        controls.addSpacing(16)
        controls.addWidget(self.pause)

        self.legend = QWidget()
        legend = QGridLayout(self.legend)
        legend.setContentsMargins(0, 0, 0, 0)
        legend.setHorizontalSpacing(14)
        items = [(_swatch(ph.color), ph.label, _help(ph.label, ph.help)) for ph in PHASES]
        items += [(_swatch("#888888", HATCH[k]), f"Hatched: {text}", _help(f"Hatched: {text}", MOD_HELP[k]))
                  for k, text in MODS.items()]
        items.append((_swatch(self.palette().color(QPalette.Text).name(), dashed=True), "Whole system", ""))
        items.append((_swatch(CUDA_COLOR, bracket=True), "CUDA trace recorded",
                      _help("CUDA trace recorded", "Where the CUDA trace shown in the profiler table starts and ends.")))
        items.append((_swatch(COUNTER_COLOR, bracket=True), "GPU counters recorded",
                      _help("GPU counters recorded", "Where a GPU counter recording starts and ends: the GPU counter "
                            "choices under Vertical axis show data inside these.")))
        self._system_legend: list[QLabel] = []
        for n, (pm, text, help_) in enumerate(items):
            icon = QLabel()
            icon.setPixmap(pm)
            label = QLabel(text)
            if text == "Whole system":
                self._system_legend = [icon, label]
            for w in (icon, label):
                w.setToolTip(help_)
            cell = QHBoxLayout()
            cell.setSpacing(4)
            cell.addWidget(icon)
            cell.addWidget(label)
            cell.addStretch(1)
            legend.addLayout(cell, n // 4, n % 4)

        self._system_help()

        self.profiler = ProfilerPanel(orch, self.graph)
        self.profiler.expandedChanged.connect(lambda _on: self._fit_graph())

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.addWidget(self.graph, 1)
        top_layout.addWidget(self.legend)
        # Drag the handle between the graph and the profiler to share the space as you like.
        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(top)
        self.split.addWidget(self.profiler)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(8)
        self._split_sizes: list[int] | None = None  # where the user left the handle while open
        self.split.splitterMoved.connect(lambda *_a: self._remember_split())

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.split, 1)
        self._fit_graph()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.slow = QTimer(self)
        self.slow.timeout.connect(self.profiler.refresh)
        self.slow.timeout.connect(self._refresh_measures)
        self.slow.timeout.connect(self._refresh_bottleneck)

    def _fit_graph(self) -> None:
        """Profiler open: hide the key, and split the page between graph and profiler (half each at
        first, then wherever the handle was left). Closed: the graph takes everything."""
        handle = self.split.handle(1)
        if self.profiler.expanded:
            self.legend.setVisible(False)
            self.profiler.setMaximumHeight(QWIDGETSIZE_MAX)
            handle.setEnabled(True)
            handle.setCursor(Qt.SplitVCursor)
            total = sum(self.split.sizes()) or self.split.height()
            self.split.setSizes(self._split_sizes or [total // 2, total - total // 2])
        else:
            self.legend.setVisible(True)
            self.profiler.setMaximumHeight(self.profiler.header.sizeHint().height() + 4)
            handle.setEnabled(False)
            handle.unsetCursor()
            total = sum(self.split.sizes()) or self.split.height()
            self.split.setSizes([total, 0])

    def _remember_split(self) -> None:
        if self.profiler.expanded:
            self._split_sizes = self.split.sizes()

    def _refresh_measures(self) -> None:
        """The vertical axis lists GPU counters only when a recording holds them."""
        gc = getattr(self.graph.orch, "gpu_counters", None)
        present = {key for cap in (gc.captures if gc else []) for key in cap.series}
        keys = tuple(m.key for m in METRICS) + tuple(m.key for m in MEASURES if counter_of(m.key).key in present)
        if keys == self._measure_keys:
            return
        self._measure_keys = keys
        current = self.metric_box.currentData() or self.graph.measure.key
        box = self.metric_box
        box.blockSignals(True)
        box.clear()
        for m in METRICS:
            box.addItem(m.label, m.key)
        counters = [m for m in MEASURES if m.key in keys]
        if counters:
            box.insertSeparator(box.count())
            for m in counters:  # recorded by the GPU counter helper (CUDA profiler section)
                box.addItem(m.label, m.key)
        index = box.findData(current)
        box.setCurrentIndex(max(0, index))
        box.blockSignals(False)
        self._color_measures()
        if index < 0:  # the counter shown is no longer recorded anywhere
            self._metric_changed()

    def _refresh_bottleneck(self) -> None:
        """What holds the work up: live, over the last second; paused, over the time shown."""
        graph = self.graph
        timeline = graph.orch.timeline
        end = graph._now()
        live = graph.paused_at is None
        start = end - (LIVE_BOTTLENECK if live else graph.seconds)
        found = bottlenecks(timeline.window(start, end), timeline.limits, graph.counters_at,
                            LIVE_SHARE if live else PAUSED_SHARE)
        # In the vertical axis's order, the most frequent first.
        order = list(ALL_MEASURES)
        found = dict(sorted(found.items(), key=lambda kv: (-round(kv[1], 1), order.index(kv[0]))))
        if (found, live) == (self._bottleneck, self._bottleneck_live):
            return
        self._bottleneck, self._bottleneck_live = found, live
        self._color_measures()
        current = {}
        for key in found:
            if key in METRIC:  # GPU counters only confirm a measure listed with them
                label = METRIC[key].label
                current[key] = label if live else f"{label} ({found[key]:.0%})"
        now = self._clock()
        for key, text in self._current.items():
            if key not in current:
                self._fading[key] = (now, text)
        for key in current:
            self._fading.pop(key, None)
        self._current = current
        when = (
            "In the last second." if live else
            "Paused: over the time shown, with the share of the busy time each one held the work up "
            "(hover over the graph for any moment)."
        )
        self.bottleneck.setToolTip(_help(
            "Bottleneck",
            f"{when} Red: holding the work up now. Yellow turning green, then fading out: was, until a "
            f"moment ago (shown for {LINGER + VANISH:g} s). {BOTTLENECK_HELP}",
        ))
        self._show_bottleneck()

    def _show_bottleneck(self) -> None:
        """The label: current bottlenecks in red, ended ones fading for LINGER + VANISH seconds."""
        now = self._clock()
        self._fading = {k: v for k, v in self._fading.items() if now - v[0] < LINGER + VANISH}
        if self._fading:
            if not self._fade_timer.isActive():
                self._fade_timer.start()
        else:
            self._fade_timer.stop()
        items = [(BOTTLENECK_COLOR, text) for text in self._current.values()]
        items += [(fade_color(now - since), text)
                  for since, text in sorted(self._fading.values(), key=lambda v: -v[0])]
        if not items:
            self.bottleneck.setVisible(False)
            return
        head = items[0][0]  # red while anything is a bottleneck now
        # Each comma takes the colour of the item after it, so it fades out with that item.
        body = "".join(
            f"<span style='color:{color}'>{', ' if i else ''}{escape(text)}</span>"
            for i, (color, text) in enumerate(items)
        )
        self.bottleneck.setText(f"<span style='color:{head}'><b>Bottleneck:</b></span> {body}")
        self.bottleneck.setVisible(True)

    def _color_measures(self) -> None:
        """Bottlenecked measures are red in the vertical-axis list."""
        box = self.metric_box
        red = QColor(BOTTLENECK_COLOR)
        for i in range(box.count()):
            key = box.itemData(i)
            if key is not None:
                box.setItemData(i, red if key in self._bottleneck else None, Qt.ForegroundRole)

    def _metric_changed(self) -> None:
        self.graph.measure = ALL_MEASURES[self.metric_box.currentData()]
        self._system_help()
        self.graph.update()

    def _counter_note(self, counter) -> str:
        if counter.unit == "%":
            return "100%"
        clock = self.graph.orch.timeline.limits.gpu_clock
        return f"{clock:.0f} MHz: the card's highest clock" if clock else "the highest reading shown"

    def _system_help(self) -> None:
        """The dashed line's legend says how the chosen measure is taken for the whole system."""
        m = self.graph.measure
        counter = counter_of(m.key)
        if counter is not None:
            text = _help(
                m.label,
                escape(counter.help) + "<br><br>Recorded by the GPU counter helper (Nsight Systems, as root) for the "
                "whole GPU, 1000 times a second. The line is the average per pixel column; the band spans the lowest "
                "to the highest sample in it.<br><br>Top of the graph: " + escape(self._counter_note(counter)) + ".",
                escaped=True,
            )
            for w in self._system_legend:
                w.setToolTip(text)
            return
        top = axis_note(m, self.graph.orch.timeline.limits)
        text = _help(
            f"Whole system: {m.label}",
            "The dashed line: the reading for the whole PC or GPU, not one service, so the space between the "
            "shaded regions and the line is what other programs use.<br><br>" + escape(SYSTEM_HELP[m.key])
            + f"<br><br>Top of the graph: {escape(top)}.",
            escaped=True,
        )
        for w in self._system_legend:
            w.setToolTip(text)

    def _window_changed(self, seconds: float) -> None:
        self.chosen = seconds
        self.graph.seconds = seconds
        self._watch()  # a request in progress keeps the time shown wide enough for it
        self._sync()
        self.graph.update()

    def _paused(self, on: bool) -> None:
        if on:
            self.graph.paused_at = self.graph.orch.monotonic()
        else:
            self.graph.paused_at = None
            self.graph.seconds = self.chosen  # back to the time scale the user picked
            self._armed_since = self.graph.orch.monotonic()  # capture single request: wait for the next one
        self._sync()
        self.graph.update()

    def _single_toggled(self, on: bool) -> None:
        self._armed_since = self.graph.orch.monotonic()
        if not on and self.graph.paused_at is None:
            self.graph.seconds = self.chosen
            self._sync()

    def _view_moved(self) -> None:
        """The graph paused or zoomed itself (a row was clicked, or the wheel was used)."""
        if self.graph.paused_at is None:
            self.chosen = self.graph.seconds  # zooming the live graph picks a new time scale
        self._sync()

    def _sync(self) -> None:
        """Pause button and time buttons follow the graph."""
        paused = self.graph.paused_at is not None
        self.pause.blockSignals(True)
        self.pause.setChecked(paused)
        self.pause.blockSignals(False)
        self.pause.setText("Continue" if paused else "Pause")
        # While paused, a full history stops recording instead of dropping what is being looked at.
        self.graph.orch.timeline.hold = paused
        # Light the button of the time shown; none while a request has widened it.
        self.windows.setExclusive(False)
        for b in self.windows.buttons():
            b.setChecked(b.property("seconds") == self.graph.seconds)
        self.windows.setExclusive(True)
        if self.timer.isActive():
            self.timer.start(_repaint_ms(self.graph.seconds))
        self._refresh_bottleneck()

    def _tick(self) -> None:
        self._watch()
        self.graph.update()

    def _watch(self) -> None:
        """Capture single request: widen the view to the running request, pause once it is over."""
        if not self.single.isChecked() or self.graph.paused_at is not None:
            return
        now = self.graph.orch.monotonic()
        since = max(now - KEEP, self._forget_before)
        samples = [smp for smp in self.graph.orch.timeline.window(since, now) if smp.t > self._forget_before]
        span = request_span(samples, now, SETTLE)
        if span is None:
            return
        start, end = span
        if end is not None and end < self._armed_since:
            return  # finished before the capture was armed (or before Continue): already seen
        right = now if end is None else end + SETTLE
        needed = min(KEEP, (right - start) * 1.08)  # a little room before the request starts
        seconds = max(self.chosen, needed)
        changed = seconds != self.graph.seconds
        self.graph.seconds = seconds
        if end is not None:
            self.graph.paused_at = right
            self._forget_before = right  # Continue looks only at what comes after this capture
            changed = True
        if changed:
            self._sync()

    def showEvent(self, event) -> None:
        self.timer.start(_repaint_ms(self.graph.seconds))
        self.slow.start(500)
        self.profiler.refresh()
        self._show_bottleneck()  # finish (or drop) a fade the hide interrupted
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        self.slow.stop()
        self._fade_timer.stop()
        if not self.window().isVisible():
            self.graph.orch.timeline.hold = False  # Settings closed: nobody is looking at the paused history
        super().hideEvent(event)
