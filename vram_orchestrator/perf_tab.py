"""Settings → Performance: four subtabs.

Requests: what each service is running now (model, memory, speed) and its recent requests.
Timeline: a scrolling graph of what each service is doing (timeline_tab.py).
Memory: where a loaded model's VRAM and RAM go (memory_tab.py).
Benchmarks: measurements to start, and their results (bench_tab.py).
"""

from __future__ import annotations

import time
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHeaderView,
    QLabel,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .bench_tab import BenchmarksTab
from .config import ROUTER_KINDS, ServiceKind
from .memory_tab import MemoryView
from .perf import HISTORY, STEP, format_context, format_duration, format_speed
from .table_tools import RowActions, inspectable, inspecting
from .timeline_tab import TimelineView

GB = 1024**3
REFRESH_MS = 1000

NOW_COLUMNS = ("Service", "Model", "VRAM", "System RAM", "Context", "Speed", "ETA")
HISTORY_COLUMNS = ("Finished", "Service", "Model", "Speed", "Total time", "Tokens / steps", "Context")
RIGHT = Qt.AlignRight | Qt.AlignVCenter
MODEL_OF = Qt.UserRole  # (service id, model) of a row


def _gb(n: int) -> str:
    return f"{n / GB:.2f} GB"




def _table(columns: tuple[str, ...], right: tuple[int, ...], actions: RowActions) -> QTreeWidget:
    t = QTreeWidget()
    t.setHeaderLabels(columns)
    t.setRootIsDecorated(False)
    t.setAlternatingRowColors(True)
    t.setUniformRowHeights(True)
    t.setSelectionMode(QAbstractItemView.NoSelection)
    header = t.header()
    header.setStretchLastSection(False)
    for col in range(len(columns)):
        header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
    header.setSectionResizeMode(columns.index("Model"), QHeaderView.Stretch)
    for col in right:
        t.headerItem().setTextAlignment(col, RIGHT)
    return inspectable(t, actions)


class PerformanceTab(QTabWidget):
    show_config = Signal(str, str)  # RequestsView.show_config

    def __init__(self, orch, per_unit: Callable[[], bool], parent=None):
        """per_unit: whether to show seconds per step / token (the General tab's checkbox)."""
        super().__init__(parent)
        self.requests = RequestsView(orch, per_unit)
        self.requests.show_config.connect(self.show_config)
        self.timeline = TimelineView(orch)
        self.addTab(self.requests, "Requests")
        self.addTab(self.timeline, "Timeline")
        self.memory = MemoryView(orch)
        self.addTab(self.memory, "Memory")
        self.benchmarks = BenchmarksTab(orch)
        self.addTab(self.benchmarks, "Benchmarks")


class RequestsView(QWidget):
    show_config = Signal(str, str)  # a service's id and a model: show its config in model management

    def __init__(self, orch, per_unit: Callable[[], bool], parent=None):
        """per_unit: whether to show seconds per step / token (the General tab's checkbox)."""
        super().__init__(parent)
        self.orch = orch
        self.per_unit = per_unit

        self.now = _table(NOW_COLUMNS, (2, 3, 4, 5, 6), self.actions_for)
        self.now.setToolTip(
            "Services with a model loaded or a job running.\n"
            "VRAM: GPU memory held by the service's processes (NVML).\n"
            "Context: tokens in the LLM's context window (prompt + generated) / the window size.\n"
            "System RAM: resident memory of the service's processes: offloaded weights, caches,\n"
            "memory-mapped model files and the program itself."
        )
        self.idle = QLabel("No model loaded.")
        self.idle.setAlignment(Qt.AlignCenter)
        now_box = QGroupBox("Now")
        now_layout = QVBoxLayout(now_box)
        now_layout.addWidget(self.now)
        now_layout.addWidget(self.idle)

        self.history = _table(HISTORY_COLUMNS, (3, 4, 5, 6), self.actions_for)
        hist_box = QGroupBox(f"Last {HISTORY} requests")
        hist_layout = QVBoxLayout(hist_box)
        hist_layout.addWidget(self.history)
        self.note = QLabel(
            "Read from each tool's console output, so only services started by the orchestrator are measured."
        )
        self.note.setWordWrap(True)
        self.note.setEnabled(False)
        hist_layout.addWidget(self.note)

        layout = QVBoxLayout(self)
        layout.addWidget(now_box, 1)
        layout.addWidget(hist_box, 3)

        self._history_key = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def actions_for(self, item: QTreeWidgetItem) -> list:
        """A row whose model has a config to show (llama.cpp, PolyStrata) offers to."""
        sid, model = item.data(0, MODEL_OF)
        kind = next((s.kind for s in self.orch.service_configs() if s.id == sid), "")
        if not model or kind not in ROUTER_KINDS:
            return []
        return [("Show config in model management", lambda: self.show_config.emit(sid, model))]

    # Only poll while the tab is on screen.
    def showEvent(self, event) -> None:
        self._history_key = None
        self.refresh()
        self.timer.start(REFRESH_MS)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        super().hideEvent(event)

    # ----- data -------------------------------------------------------------------------

    def refresh(self) -> None:
        per_unit = self.per_unit()
        status = self.orch.status()
        rows, about = [], []
        for s in status["services"]:
            if "loaded" not in s or not s.get("running"):
                continue  # not memory-managed, or not running
            live = s.get("live")
            if not s.get("loaded") and not s.get("busy") and not live:
                continue
            pids = self.orch.proc_status.get(s["id"]).pids if s["id"] in self.orch.proc_status else set()
            model = (live or {}).get("model") or self._model(s)
            speed = eta = ""
            if live:
                speed = format_speed(live.get("rate"), live.get("unit", STEP), per_unit)
                if speed and live.get("phase") == "prompt":
                    speed = f"prompt {speed}"
                eta = format_duration(live.get("eta"))
            elif s.get("busy"):
                speed = "working…"
            ctx = ""
            if s.get("kind") in (ServiceKind.LLAMACPP, ServiceKind.POLYSTRATA):
                ctx = format_context(*self.orch.perf.context(s["id"])).removeprefix("ctx: ")
            rows.append((s["name"], model, _gb(s.get("usage", 0)), _gb(self.orch.rss(pids)), ctx, speed, eta))
            about.append((s["id"], model.split(", ")[0].replace("—", "")))  # of several loaded, the first

        if inspecting(self.now):
            rows = None  # a cell is open for reading: leave the table as it is until it closes
        else:
            self.now.clear()
        for row, which in zip(rows or (), about):
            item = QTreeWidgetItem(self.now, list(row))
            item.setData(0, MODEL_OF, which)
            for col in (2, 3, 4, 5, 6):
                item.setTextAlignment(col, RIGHT)
            item.setToolTip(1, row[1])
        if rows is not None:
            self.now.setVisible(bool(rows))
            self.idle.setVisible(not rows)

        calls = self.orch.perf.calls()
        key = (per_unit, tuple(c["finished"] for c in calls))
        if key == self._history_key or inspecting(self.history):
            return
        self._history_key = key
        self.history.clear()
        for c in calls:
            count = ""
            if c["count"]:
                count = f"{c['count']:,} {'steps' if c['unit'] == STEP else 'tok'}"
            item = QTreeWidgetItem(
                self.history,
                [
                    time.strftime("%H:%M:%S", time.localtime(c["finished"])),
                    c["name"],
                    c["model"] or "—",
                    format_speed(c["rate"], c["unit"], per_unit) or "—",
                    format_duration(c["seconds"]) or "—",
                    count,
                    format_context(c.get("ctx"), c.get("n_ctx")).removeprefix("ctx: "),
                ],
            )
            item.setData(0, MODEL_OF, (c["service"], c["model"]))
            for col in (3, 4, 5, 6):
                item.setTextAlignment(col, RIGHT)
            item.setToolTip(2, c["model"])

    def _model(self, s: dict) -> str:
        loaded = s.get("detail", {}).get("loaded")
        if isinstance(loaded, list) and loaded:
            return ", ".join(loaded)
        return self.orch.perf.current_model(s["id"]) or "—"
