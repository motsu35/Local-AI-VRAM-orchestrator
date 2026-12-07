"""Performance → Memory: where a loaded model's VRAM and RAM go (memory_report.py).

Two tables per model: where its memory lives (VRAM and RAM, each figure with its source), and what
its weights are (by kind, from its files). The report comes from the orchestrator over the control
API, on a background thread (the call may read model files or ask the tool), every few seconds
while the tab shows.
"""

from __future__ import annotations

import html
import logging
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .background import background
from .memory_report import MemoryReport, Source
from .table_tools import inspectable

log = logging.getLogger(__name__)

REFRESH_MS = 3000
RIGHT = Qt.AlignRight | Qt.AlignVCenter
TOTAL_ROWS = ("Total (measured)",)


def size_text(n: int | None) -> str:
    if n is None:
        return ""
    sign = "−" if n < 0 else ""
    n = abs(n)
    return f"{sign}{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{sign}{n / 1024**2:.0f} MB"


def _table(columns: list[str], right: list[int], stretch_last: bool = True) -> QTreeWidget:
    """`stretch_last`: the last column takes the rest of the width (notes); else the figures stay
    next to their labels."""
    t = QTreeWidget()
    t.setRootIsDecorated(False)
    t.setUniformRowHeights(True)
    t.setHeaderLabels(columns)
    t.header().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.header().setStretchLastSection(stretch_last)
    for col in right:
        t.headerItem().setTextAlignment(col, RIGHT)
    return inspectable(t)


class _Fetch:
    """A report being fetched: plain data the thread fills and the timer reads."""

    def __init__(self, sid: str):
        self.sid = sid
        self.reports: list[MemoryReport] | None = None
        self.error = ""
        self.done = False


class MemoryView(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self._fetch: _Fetch | None = None
        self._reports: list[MemoryReport] = []

        self.service = QComboBox()
        self.service.currentIndexChanged.connect(lambda _i: self.refresh())
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(lambda _i: self._show())
        self.model.setVisible(False)
        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        top = QHBoxLayout()
        top.addWidget(QLabel("Service:"))
        top.addWidget(self.service)
        top.addWidget(self.model)
        top.addStretch(1)
        top.addWidget(refresh)

        self.title = QLabel()
        self.title.setTextFormat(Qt.RichText)
        self.placement = _table(["Part", "VRAM", "RAM", "Source", "Notes"], [1, 2])
        self.placement.setToolTip(
            "Where the model's memory lives. Source: <b>reported</b> by the tool, read from the <b>model file</b>, "
            "<b>measured</b> for the service's processes, or <b>measured − reported</b>: what the tool holds but "
            "does not report (CUDA context, driver, memory reserved but unused).")
        self.weights = _table(["Weights by kind", "Size", "Share", "Tensors"], [1, 2, 3], stretch_last=False)
        self.weights.setToolTip("What the model's weights are, from its GGUF files (size on disk; the same in "
                                "memory, wherever each part is placed).")
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextFormat(Qt.RichText)

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.placement)
        split.addWidget(self.weights)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.title)
        layout.addWidget(split, 1)
        layout.addWidget(self.notes)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(250)
        self._next_at = 0.0
        self._fill_services()

    # ----- services ------------------------------------------------------------------------------

    def _fill_services(self) -> None:
        current = self.service.currentData()
        self.service.blockSignals(True)
        self.service.clear()
        for svc in self.orch.service_configs():
            self.service.addItem(svc.name, svc.id)
        index = self.service.findData(current)
        self.service.setCurrentIndex(index if index >= 0 else self._first_up())
        self.service.blockSignals(False)

    def _first_up(self) -> int:
        """Start on a service that runs (the first one with a model, else any up)."""
        for i in range(self.service.count()):
            proc = self.orch.procs.get(self.service.itemData(i))
            if proc is not None and proc.is_up():
                return i
        return 0

    # ----- fetching --------------------------------------------------------------------------------

    def refresh(self) -> None:
        sid = self.service.currentData()
        if not sid or (self._fetch is not None and not self._fetch.done):
            return
        fetch = self._fetch = _Fetch(sid)
        call = self.orch.memory_report  # not the widget: the thread must not hold it

        def run() -> None:
            try:
                fetch.reports = call(sid)
            except Exception as e:  # noqa: BLE001 - shown in the tab
                fetch.error = str(e)
            finally:
                fetch.done = True

        background(run, name="memory-report")

    def _tick(self) -> None:
        fetch = self._fetch
        if fetch is not None and fetch.done:
            self._fetch = None
            if fetch.sid == self.service.currentData():  # not one for a service no longer shown
                self._take(fetch)
        if self.isVisible() and self._fetch is None and time.monotonic() >= self._next_at:
            self._next_at = time.monotonic() + REFRESH_MS / 1000
            if self.service.count() != len(self.orch.service_configs()):
                self._fill_services()
            self.refresh()

    def _take(self, fetch: _Fetch) -> None:
        if fetch.error:
            self._reports = []
            self._clear(f"Could not get the memory report: {fetch.error}")
            return
        self._reports = fetch.reports or []
        models = [r.model or "(no model)" for r in self._reports]
        if models != [self.model.itemText(i) for i in range(self.model.count())]:
            self.model.blockSignals(True)
            self.model.clear()
            self.model.addItems(models)
            self.model.blockSignals(False)
        self.model.setVisible(len(models) > 1)
        self._show()

    # ----- showing -------------------------------------------------------------------------------

    def _clear(self, message: str) -> None:
        self.title.setText("")
        self.placement.clear()
        self.weights.clear()
        self.notes.setText(html.escape(message))

    def _show(self) -> None:
        if not self._reports:
            name = self.service.currentText()
            self._clear(f"{name} holds no memory now (it is not running)." if name else "")
            return
        report = self._reports[max(0, self.model.currentIndex())]
        self.title.setText(f"<b>{html.escape(report.model)}</b> on {html.escape(report.service)}" if report.model
                           else f"<b>{html.escape(report.service)}</b>, no model loaded")
        self._fill_placement(report)
        self._fill_weights(report)
        self.notes.setText("<br>".join(html.escape(n) for n in report.notes))

    def _fill_placement(self, report: MemoryReport) -> None:
        keep = self.placement.verticalScrollBar().value()
        self.placement.clear()
        for row in report.placement:
            item = QTreeWidgetItem([row.label, size_text(row.vram), size_text(row.ram), str(row.source), row.note])
            for col in (1, 2):
                item.setTextAlignment(col, RIGHT)
            item.setToolTip(4, row.note)
            if row.label in TOTAL_ROWS or row.source == Source.DERIVED:
                font = item.font(0)
                font.setBold(row.label in TOTAL_ROWS)
                font.setItalic(row.source == Source.DERIVED)
                for col in range(5):
                    item.setFont(col, font)
            self.placement.addTopLevelItem(item)
        self.placement.verticalScrollBar().setValue(keep)

    def _fill_weights(self, report: MemoryReport) -> None:
        keep = self.weights.verticalScrollBar().value()
        self.weights.clear()
        total = sum(r.size for r in report.weights) or 1
        for row in report.weights:
            item = QTreeWidgetItem([row.label, size_text(row.size), f"{100 * row.size / total:.1f}%",
                                    f"{row.tensors:,}" if row.tensors else ""])
            for col in (1, 2, 3):
                item.setTextAlignment(col, RIGHT)
            self.weights.addTopLevelItem(item)
        if report.weights:
            item = QTreeWidgetItem(["Total", size_text(sum(r.size for r in report.weights)), "", ""])
            font = item.font(0)
            font.setBold(True)
            for col in range(4):
                item.setFont(col, font)
            item.setTextAlignment(1, RIGHT)
            self.weights.addTopLevelItem(item)
        self.weights.verticalScrollBar().setValue(keep)
