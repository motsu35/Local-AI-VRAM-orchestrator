"""Performance tab → Timeline: the CUDA profiler and GPU counter panel under the graph.

The CUDA profiler (cuda_profiler.py) records a service under Nsight Systems; its kernels, copies
and events fill a table. Clicking a row shows it on the graph, and clicking a dot on the graph
selects its row. The GPU counter helper (gpu_counters.py) is started and recorded from here too.
"""

from __future__ import annotations

import subprocess
import threading

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .control import Feature
from .cuda_profiler import EVENT_KINDS, Capture, ProfEvent, nsys_ui_path
from .table_tools import inspectable
from .timeline_graph import TimelineGraph
from .timeline_text import format_bytes, format_ms, help_html

ALIGN_R = Qt.AlignRight | Qt.AlignVCenter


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
                w.setToolTip(help_html(name, help_[0].upper() + help_[1:] + "."))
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
        self.gc = orch.gpu_counters
        self._gc_version = None  # the counter recordings the measures list was made for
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
        if not (self.orch.local and self.orch.supports(Feature.NSIGHT_UI)):  # the capture is elsewhere
            self.open_ui.setEnabled(False)
            self.open_ui.setToolTip("This feature is intended for desktop use only: the capture is on "
                                    f"{self.orch.host}. Open it there with nsys-ui.")
        else:
            self.open_ui.setEnabled(cap is not None and nsys_ui_path() is not None)
        self.clear.setEnabled(cap is not None and not (prof.state == "processing" and prof.recording == sid))

        if prof.state == "starting" and prof.recording == sid:
            text = "Starting the recording…"
        elif prof.state == "recording" and prof.recording == sid:
            how = "it stops when the request is done" if prof.auto_started else "run your request, then press Stop"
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
        if self._gc_version != gc.version:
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
            return f"; GPU idle after it {n:,}× ({format_ms(total)})" if n else ""

        def add_events(parent: QTreeWidgetItem, owner) -> None:
            """The owner's events beneath its row, in time order."""
            for ev in by_owner.get(owner, ()):
                name = EVENT_KINDS[ev.kind][0]
                label = ev.label if ev.kind == "gap" else f"{name}: {ev.label.removeprefix('First launch: ')}"
                if ev.kind == "first":
                    label = name
                item = row(parent, (f"{ev.t - cap.start:+.3f} s", label, format_ms(ev.dur) if ev.dur else "", "", "",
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
                ("", k.name, format_ms(k.total), f"{k.launches:,}", f"{100 * k.total / busy:.1f}%",
                 f"avg {format_ms(k.total / k.launches)}, longest {format_ms(k.longest)}{idle_text(owner)}"),
                ("kernel", k.name),
            )
            item.setToolTip(1, f"{k.full}\n{events:,} event(s) beneath" if events else k.full)
            add_events(item, owner)
        copies = QTreeWidgetItem(self.table, [f"Memory copies ({len(cap.copies)})"])
        tops.append(copies)
        for c in cap.copies:
            rate = f"{c.bytes / c.total / 1024**3:.1f} GB/s" if c.total else ""
            owner = ("copy", c.kind)
            item = row(copies, ("", c.kind, format_ms(c.total), format_bytes(c.bytes), f"{100 * c.total / busy:.1f}%",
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
            sync = QTreeWidgetItem(self.table, ["", f"Host waited for the GPU: {format_ms(cap.sync_time)}"])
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
