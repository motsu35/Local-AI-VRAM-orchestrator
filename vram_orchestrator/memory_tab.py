"""Performance → Memory: where a loaded model's VRAM, RAM and disk go (memory_report.py).

Top: a tree with VRAM, RAM and Disk, each with how much of the whole is in use (Disk: its read
bandwidth now, of the most it can do) and the parts that take it. Bottom left: each kind of
weight and where it is (VRAM, RAM, only on disk); bottom right: the kinds of weights.

The report comes from the orchestrator over the control API, on a background thread (it reads
model files and process maps), every few seconds while the tab shows. Clear empties the tab and
stops the updates; Refresh asks at once and starts them again.
"""

from __future__ import annotations

import html
import logging
import time

from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .background import background
from .memory_report import MemoryReport, Resource, Source, UsageRow
from .table_tools import inspectable

log = logging.getLogger(__name__)

REFRESH_MS = 3000
RIGHT = Qt.AlignRight | Qt.AlignVCenter
UNKNOWN = "?"


def size_text(n: int | None, rate: bool = False) -> str:
    if n is None:
        return UNKNOWN
    sign = "−" if n < 0 else ""
    n = abs(n)
    text = f"{n / 1024**3:.2f} GB" if n >= 1024**3 else f"{n / 1024**2:.0f} MB"
    return sign + text + ("/s" if rate else "")


def usage_text(r: Resource) -> str:
    """"11.20 GB / 12.00 GB": in use of the whole."""
    return f"{size_text(r.used, r.rate)} / {size_text(r.total, r.rate)}"


def _table(columns: list[str], right: list[int], stretch_last: bool = True, tree: bool = False) -> QTreeWidget:
    """`stretch_last`: the last column takes the rest of the width (notes); else the figures stay
    next to their labels."""
    t = QTreeWidget()
    t.setRootIsDecorated(tree)
    t.setUniformRowHeights(True)
    t.setHeaderLabels(columns)
    t.header().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.header().setStretchLastSection(stretch_last)
    for col in right:
        t.headerItem().setTextAlignment(col, RIGHT)
    return inspectable(t)


def _style(item: QTreeWidgetItem, columns: int, bold: bool = False, italic: bool = False) -> None:
    font = item.font(0)
    font.setBold(bold)
    font.setItalic(italic)
    for col in range(columns):
        item.setFont(col, font)


class WrapDelegate(QStyledItemDelegate):
    """A column whose text wraps at its width, rows as tall as it needs (a tree view does not
    measure wrapped text by itself: it keeps rows one line per line break, and cuts the rest)."""

    def __init__(self, view: QTreeWidget):
        super().__init__(view)
        self.view = view

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        option.features |= QStyleOptionViewItem.WrapText
        option.textElideMode = Qt.ElideNone

    def sizeHint(self, option, index) -> QSize:
        size = super().sizeHint(option, index)
        width = max(50, self.view.header().sectionSize(index.column()) - 8)
        text = str(index.data() or "")
        font = index.data(Qt.FontRole) or option.font
        height = QFontMetrics(font).boundingRect(QRect(0, 0, width, 100_000), Qt.TextWordWrap, text).height()
        return QSize(size.width(), max(size.height(), height + 4))


def _path(item: QTreeWidgetItem) -> str:
    """"Disk/Weights only on disk": which row, to keep it open or closed across refreshes."""
    names = []
    while item is not None:
        names.insert(0, item.text(0))
        item = item.parent()
    return "/".join(names)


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
        self._paused = False  # after Clear, until Refresh
        self._collapsed: set[str] = set()  # resources the user closed in the tree

        self.service = QComboBox()
        self.service.currentIndexChanged.connect(lambda _i: self.refresh())
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(lambda _i: self._show())
        self.model.setVisible(False)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setToolTip(f"The tab updates every {REFRESH_MS // 1000} s while it shows; this asks now "
                                       "(and starts the updates again after Clear).")
        self.refresh_button.clicked.connect(self.refresh)
        self.clear_button = QPushButton("Clear")
        self.clear_button.setToolTip("Empty the tables and stop updating them until you press Refresh.")
        self.clear_button.clicked.connect(self.clear)
        top = QHBoxLayout()
        top.addWidget(QLabel("Service:"))
        top.addWidget(self.service)
        top.addWidget(self.model)
        top.addStretch(1)
        top.addWidget(self.refresh_button)
        top.addWidget(self.clear_button)

        self.title = QLabel()
        self.title.setTextFormat(Qt.RichText)
        self.usage = _table(["Resource", "Size", "Source", "Notes"], [1], tree=True)
        # Notes wrap, and rows grow to fit them: the note, then on its own line the flags that change it.
        self.usage.setWordWrap(True)
        self.usage.setUniformRowHeights(False)
        self.usage.header().setSectionResizeMode(3, QHeaderView.Stretch)
        self.usage.setItemDelegateForColumn(3, WrapDelegate(self.usage))
        self.usage.header().sectionResized.connect(lambda *_: self.usage.doItemsLayout())
        self.usage.setToolTip(
            "What takes VRAM, RAM and disk, and how much of each is in use. Source: <b>reported</b> by the tool, "
            "read from the <b>model file</b> or the process's <b>memory map</b>, <b>measured</b>, or "
            "<b>measured − reported</b>: what the tool holds but does not report (CUDA context, driver, memory "
            "reserved but unused).")
        self.usage.itemExpanded.connect(lambda item: self._collapsed.discard(_path(item)))
        self.usage.itemCollapsed.connect(lambda item: self._collapsed.add(_path(item)))
        self.placement = _table(["Weights", "Total", "VRAM", "RAM", "Disk", "Share", "Tensors"],
                                [1, 2, 3, 4, 5, 6], stretch_last=False)
        self.placement.setToolTip("Each kind of weight and where it is: in VRAM, in RAM, or still only on disk "
                                  "(memory-mapped, not read yet). ? : the tool does not say.")
        self.weights = _table(["Weights by kind", "Size", "Share", "Tensors"], [1, 2, 3], stretch_last=False)
        self.weights.setToolTip("What the model's weights are, from its GGUF files.")
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextFormat(Qt.RichText)

        bottom = QSplitter(Qt.Horizontal)
        bottom.addWidget(self.placement)
        bottom.addWidget(self.weights)
        bottom.setStretchFactor(0, 3)
        bottom.setStretchFactor(1, 2)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.usage)
        split.addWidget(bottom)
        split.setStretchFactor(0, 5)  # the tree has the most rows, and wrapped notes
        split.setStretchFactor(1, 2)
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
        """Start on a service that runs."""
        for i in range(self.service.count()):
            proc = self.orch.procs.get(self.service.itemData(i))
            if proc is not None and proc.is_up():
                return i
        return 0

    # ----- fetching --------------------------------------------------------------------------------

    def refresh(self) -> None:
        """Ask now, and keep updating (after Clear too)."""
        self._paused = False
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

    def clear(self) -> None:
        """Empty the tab and stop updating it until Refresh."""
        self._paused = True
        self._reports = []
        self._clear("Cleared. Press Refresh to show the memory again.")

    def _tick(self) -> None:
        fetch = self._fetch
        if fetch is not None and fetch.done:
            self._fetch = None
            if fetch.sid == self.service.currentData() and not self._paused:
                self._take(fetch)
        if self.isVisible() and not self._paused and self._fetch is None and time.monotonic() >= self._next_at:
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
        for table in (self.usage, self.placement, self.weights):
            table.clear()
        self.notes.setText(html.escape(message))

    def _show(self) -> None:
        if not self._reports:
            name = self.service.currentText()
            self._clear(f"{name} is not running." if name else "")
            return
        report = self._reports[max(0, self.model.currentIndex())]
        self.title.setText(f"<b>{html.escape(report.model)}</b> on {html.escape(report.service)}" if report.model
                           else f"<b>{html.escape(report.service)}</b>, no model loaded")
        self._fill_usage(report)
        self._fill_placement(report)
        self._fill_weights(report)
        self.notes.setText("<br>".join(html.escape(n) for n in report.notes))

    def _fill_usage(self, report: MemoryReport) -> None:
        keep = self.usage.verticalScrollBar().value()
        self.usage.clear()
        for res in report.resources:
            top = QTreeWidgetItem([res.name, usage_text(res), "", res.note])
            top.setTextAlignment(1, RIGHT)
            _style(top, 4, bold=True)
            self.usage.addTopLevelItem(top)
            for row in res.rows:
                self._add_row(top, row)
            top.setExpanded(_path(top) not in self._collapsed)
        self.usage.verticalScrollBar().setValue(keep)

    def _add_row(self, parent: QTreeWidgetItem, row: UsageRow) -> None:
        notes = "\n".join(t for t in (row.note, row.flags) if t)
        item = QTreeWidgetItem([row.label, size_text(row.size, row.rate), str(row.source), notes])
        item.setTextAlignment(1, RIGHT)
        item.setToolTip(3, notes)
        _style(item, 4, italic=row.source == Source.DERIVED)
        parent.addChild(item)
        for child in row.children:
            self._add_row(item, child)
        item.setExpanded(_path(item) not in self._collapsed)

    def _fill_placement(self, report: MemoryReport) -> None:
        keep = self.placement.verticalScrollBar().value()
        self.placement.clear()
        total = sum(p.total for p in report.placement) or 1
        for p in report.placement:
            item = QTreeWidgetItem([p.label, size_text(p.total), size_text(p.vram), size_text(p.ram), size_text(p.disk),
                                    f"{100 * p.total / total:.1f}%", f"{p.tensors:,}" if p.tensors else ""])
            for col in range(1, 7):
                item.setTextAlignment(col, RIGHT)
            item.setToolTip(0, f"Where it is: from the {p.source}")
            self.placement.addTopLevelItem(item)
        if report.placement:
            sums = [sum(getattr(p, k) or 0 for p in report.placement) for k in ("total", "vram", "ram", "disk")]
            unknown = [any(getattr(p, k) is None for p in report.placement) for k in ("total", "vram", "ram", "disk")]
            item = QTreeWidgetItem(["Total", *(size_text(s) + (" + ?" if u else "") for s, u in zip(sums, unknown)),
                                    "", ""])
            for col in range(1, 5):
                item.setTextAlignment(col, RIGHT)
            _style(item, 7, bold=True)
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
            item.setTextAlignment(1, RIGHT)
            _style(item, 4, bold=True)
            self.weights.addTopLevelItem(item)
        self.weights.verticalScrollBar().setValue(keep)
