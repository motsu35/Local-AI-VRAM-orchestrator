"""Performance tab → Timeline: the view (TimelineView) that puts the graph (timeline_graph.py),
its controls and key, and the profiler panel (profiler_panel.py) together."""

from __future__ import annotations

import time
from html import escape

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .gpu_counters import MEASURES, counter_of
from .profiler_panel import ProfilerPanel
from .timeline import (
    BOTTLENECK_HELP,
    KEEP,
    METRIC,
    METRICS,
    MOD_HELP,
    MODS,
    PHASES,
    SYSTEM_HELP,
    axis_note,
    bottlenecks,
    request_span,
)
from .timeline_graph import (
    COUNTER_COLOR,
    CUDA_COLOR,
    HATCH,
    LINGER,
    VANISH,
    WINDOWS,
    TimelineGraph,
)
from .timeline_text import ALL_MEASURES, BOTTLENECK_COLOR, help_html

SETTLE = 0.5  # capture single request: idle this long ends the request, and is shown after it
def repaint_ms(seconds: float) -> int:
    """Repaint often enough that the short windows scroll smoothly."""
    for limit, ms in ((1.0, 33), (15.0, 66), (60.0, 250)):
        if seconds <= limit:
            return ms
    return 500


# Live, a bottleneck is what held the work up for at least half of the last second; paused, what
# held it up for at least a quarter of the busy time shown.
LIVE_BOTTLENECK = 1.0
LIVE_SHARE, PAUSED_SHARE = 0.5, 0.25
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


QWIDGETSIZE_MAX = (1 << 24) - 1  # Qt's "no maximum" for widget sizes
def swatch(color: str, pattern=None, dashed=False, bracket=False) -> QPixmap:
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
        self.info.setToolTip(help_html(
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
        items = [(swatch(ph.color), ph.label, help_html(ph.label, ph.help)) for ph in PHASES]
        items += [(swatch("#888888", HATCH[k]), f"Hatched: {text}", help_html(f"Hatched: {text}", MOD_HELP[k]))
                  for k, text in MODS.items()]
        items.append((swatch(self.palette().color(QPalette.Text).name(), dashed=True), "Whole system", ""))
        items.append((swatch(CUDA_COLOR, bracket=True), "CUDA trace recorded",
                      help_html("CUDA trace recorded", "Where the CUDA trace shown in the profiler table starts and ends.")))
        items.append((swatch(COUNTER_COLOR, bracket=True), "GPU counters recorded",
                      help_html("GPU counters recorded", "Where a GPU counter recording starts and ends: the GPU counter "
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
        gc = self.graph.orch.gpu_counters
        present = {key for cap in gc.captures for key in cap.series}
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
        self.bottleneck.setToolTip(help_html(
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
            text = help_html(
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
        text = help_html(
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
            self.timer.start(repaint_ms(self.graph.seconds))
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
        self.timer.start(repaint_ms(self.graph.seconds))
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
