"""Performance tab → Timeline: the graph itself (TimelineGraph).

Each service's phase (loading, generating, …) is a shaded region whose height is the service's
value of the chosen measure (GPU compute, VRAM, disk reads, …); several services stack. A dashed
line is the whole-system reading, so the gap above the regions is what other programs use. Below
the graph, one lane per service shows its phase whatever the height, so a phase with a value of
zero still shows; under them, a CUDA lane with the profiler's events as dots.
"""

from __future__ import annotations

from bisect import bisect_left

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QSizePolicy,
    QToolTip,
    QWidget,
)

from .cuda_profiler import EVENT_KINDS, Capture, ProfEvent
from .gpu_counters import COUNTERS, counter_of
from .timeline import (
    INTERVAL,
    KEEP,
    METRICS,
    PHASE,
    Metric,
    Sample,
    axis_max,
    format_value,
    nice_ceiling,
    sample_bottlenecks,
)
from .timeline_text import hover_html

WINDOWS = (("1 s", 1.0), ("15 s", 15.0), ("1 min", 60.0), ("5 min", 300.0))
MIN_SECONDS = 0.5  # the most the wheel zooms in
ZOOM_STEP = 0.85  # time shown per wheel notch in


HATCH = {"disk": Qt.BDiagPattern, "pcie": Qt.DiagCrossPattern}

LEFT, RIGHT, TOP, BOTTOM = 64, 10, 10, 22  # plot margins (px)
LANE_H, LANE_GAP = 9, 3
COUNTER_COLOR = "#5b8bd6"
CUDA_COLOR = "#d64545"  # brackets around a CUDA trace
# A bottleneck that is over stays in the label, so it can be read even when it only lasted a
# moment: yellow turning green over LINGER seconds, then fading out over VANISH seconds.
LINGER, VANISH = 2.0, 0.6


BRACKET_W = 5  # px: the arms of the [ ] marks
GRAPH_MIN_H = 110  # px: how small the handle may make the graph (was 220)
LANES_TOP = 10  # gap between the plot and the lanes, so the 0 label stays clear
CUDA_H = 14  # the CUDA profiler lane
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
            held = self.orch.timeline.held
            label = "paused · recording stopped to keep this history (Continue resumes)" if held else "paused"
            p.drawText(plot.adjusted(0, 4, -6, 0), Qt.AlignRight | Qt.AlignTop, label)
        p.end()

    def _counter_captures(self, start: float, end: float):
        gc = self.orch.gpu_counters
        return [c for c in gc.captures if c.end >= start and c.start <= end]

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
        gc = self.orch.gpu_counters
        for cap in gc.captures:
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
        gc = self.orch.gpu_counters
        cap = gc.capture_at(t)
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
        gc = self.orch.gpu_counters
        cap = gc.capture_at(t)
        if cap is None:
            return None
        return {k: v for k in cap.series if (v := cap.value(k, t)) is not None}
