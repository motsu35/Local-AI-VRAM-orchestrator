"""Performance → Benchmarks: the benchmarks on the left; for the one selected its settings (folded away),
the Start button and its results, as they come in or of an earlier run.

Nothing here knows a particular benchmark: the form and the tables are drawn from what each declares
(bench_suite.Setting, Table), and the runs are the orchestrator's.
"""

from __future__ import annotations

import html
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .bench_suite import BenchState, Kind, Phase, Setting, Table, ToolInfo, markdown
from .form_tools import ERROR_COLOR, keep_wheel_for_scrolling, rich_label
from .gui_calls import Calls
from .perf import format_duration
from .table_tools import inspectable

POLL_MS = 700
NEWEST = ""  # the results list's first row: the run in hand, or the newest


class Fold(QWidget):
    """A header that opens and closes what is under it."""

    def __init__(self, title: str, content: QWidget, parent=None):
        super().__init__(parent)
        self.content = content
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setAutoRaise(True)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.toggled.connect(self._toggled)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.header, 0, Qt.AlignLeft)
        layout.addWidget(content)
        self._toggled(False)

    def _toggled(self, on: bool) -> None:
        self.header.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.content.setVisible(on)


class SettingField:
    """The widget for one Setting."""

    def __init__(self, s: Setting):
        self.setting = s
        if s.kind == Kind.BOOL:
            w = QCheckBox(s.label)
        elif s.kind == Kind.CHOICE:
            w = QComboBox()
            w.addItems(s.choices)
        elif s.kind == Kind.INT:
            w = QSpinBox()
            w.setRange(int(s.low), int(s.high))
            w.setGroupSeparatorShown(s.high >= 100_000)
        elif s.kind == Kind.FLOAT:
            w = QDoubleSpinBox()
            w.setRange(s.low, s.high)
            w.setSingleStep(0.05)
        else:
            w = QLineEdit()
            w.setPlaceholderText(s.help)
        w.setToolTip(s.help)
        self.widget = w
        self.set(s.default)

    def value(self):
        w = self.widget
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QComboBox):
            return w.currentText()
        return w.text() if isinstance(w, QLineEdit) else w.value()

    def set(self, value) -> None:
        w = self.widget
        if isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QComboBox):
            if (i := w.findText(str(value))) >= 0:  # a model that is gone: what is chosen stays
                w.setCurrentIndex(i)
        elif isinstance(w, QLineEdit):
            w.setText(str(value))
        else:
            w.setValue(value)


class TableView(QWidget):
    """A result table, as high as its rows."""

    def __init__(self, table: Table, parent=None):
        super().__init__(parent)
        self.tree = tree = QTreeWidget()
        tree.setRootIsDecorated(False)
        tree.setAlternatingRowColors(True)
        tree.setUniformRowHeights(True)
        tree.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tree.setHeaderLabels([c.name for c in table.columns])
        tree.header().setStretchLastSection(table.columns[-1].text)
        for col, c in enumerate(table.columns):
            tree.headerItem().setToolTip(col, f"<p>{html.escape(c.help)}</p>" if c.help else "")
            if not c.text:
                tree.headerItem().setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
        for row in table.rows:
            item = QTreeWidgetItem(tree, row)
            for col, c in enumerate(table.columns):
                if not c.text:
                    item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
                item.setToolTip(col, row[col] if len(row[col]) > 20 else "")
        for col in range(len(table.columns)):
            tree.resizeColumnToContents(col)
            tree.setColumnWidth(col, tree.columnWidth(col) + 18)
        inspectable(tree)
        rows = max(1, len(table.rows)) * (tree.sizeHintForRow(0) if table.rows else tree.fontMetrics().height())
        tree.setFixedHeight(rows + tree.header().sizeHint().height() + 2 * tree.frameWidth()
                            + tree.horizontalScrollBar().sizeHint().height())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(rich_label(f"<b>{html.escape(table.title)}</b>"))
        layout.addWidget(tree)
        if table.note:
            layout.addWidget(rich_label(html.escape(table.note)))


class ToolPage(QWidget):
    """One benchmark."""

    def __init__(self, tab: BenchmarksTab, info: ToolInfo):
        super().__init__()
        self.tab = tab
        self.info = info
        self.calls = Calls(self)
        self.fields = {s.key: SettingField(s) for s in info.settings}
        self._shown: tuple | None = None  # what the results show
        self._filled = False  # the fields have the last run's settings

        self.start = QPushButton("Start benchmark")
        self.start.clicked.connect(self._clicked)
        row = QHBoxLayout()
        for s in info.settings:
            if s.main:
                row.addWidget(QLabel(f"{s.label}:"))
                row.addWidget(self.fields[s.key].widget, 1)
        row.addWidget(self.start)
        if not any(s.main for s in info.settings):
            row.addStretch(1)

        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(24, 0, 0, 0)
        for s in info.settings:
            if not s.main:
                w = self.fields[s.key].widget
                form.addRow(w) if s.kind == Kind.BOOL else form.addRow(f"{s.label}:", w)
        defaults = QPushButton("Restore defaults")
        defaults.clicked.connect(self._defaults)
        form.addRow(defaults)
        form.setAlignment(defaults, Qt.AlignLeft)
        keep_wheel_for_scrolling(box)
        self.settings = Fold("Settings", box)
        self.settings.setVisible(bool(info.settings))

        self.step = rich_label()
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(8)
        self.earlier = QComboBox()
        self.earlier.setToolTip("The runs that are kept, newest first.")
        self.earlier.currentIndexChanged.connect(lambda _i: self._look_up())
        self.copy = QPushButton("Copy as Markdown")
        self.copy.setToolTip("The tables as text, to post or to keep.")
        self.copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(markdown(self._state)))
        self._state: BenchState | None = None
        self.results_row = QWidget()
        results = QHBoxLayout(self.results_row)
        results.setContentsMargins(0, 0, 0, 0)
        results.addWidget(QLabel("Results:"))
        results.addWidget(self.earlier, 1)
        results.addWidget(self.copy)

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.output.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.output.setMinimumHeight(180)
        self.log = Fold("Output", self.output)
        self.tables = QVBoxLayout()
        self.notes = rich_label()
        self.notes.setTextInteractionFlags(Qt.TextSelectableByMouse)

        problem = rich_label(f'<span style="color:{ERROR_COLOR}">{html.escape(info.problem)}</span>')
        problem.setVisible(bool(info.problem))
        self.start.setEnabled(not info.problem)
        layout = QVBoxLayout(self)
        layout.addWidget(rich_label(f"<b>{html.escape(info.title)}</b><br>{html.escape(info.about)}"))
        layout.addWidget(problem)
        layout.addLayout(row)
        layout.addWidget(self.settings)
        layout.addWidget(self.step)
        layout.addWidget(self.bar)
        layout.addWidget(self.results_row)
        layout.addLayout(self.tables)
        layout.addWidget(self.notes)
        layout.addWidget(self.log)
        layout.addStretch(1)
        self.show_state(None)
        self.load_runs()

    # ----- settings ------------------------------------------------------------------------------

    def values(self) -> dict:
        return {key: f.value() for key, f in self.fields.items()}

    def _defaults(self) -> None:
        for f in self.fields.values():
            if not f.setting.main:
                f.set(f.setting.default)

    def _fill(self, settings: dict) -> None:
        """Start from what was run last: the same model, the same settings."""
        self._filled = True
        for key, value in settings.items():
            if key in self.fields:
                self.fields[key].set(value)

    # ----- running ---------------------------------------------------------------------------------

    def _clicked(self) -> None:
        if self.tab.running_here(self.info.id):
            self.calls.start("run", self.tab.orch.benchmark_stop, failed=self._failed)
            self.start.setEnabled(False)
            return
        self._filled = True
        self.earlier.setCurrentIndex(0)
        self.start.setEnabled(False)
        self.calls.start("run", self.tab.orch.benchmark_start, self.info.id, self.values(),
                         done=lambda _: self.tab.poll(), failed=self._failed)

    def _failed(self, error: str) -> None:
        self.start.setEnabled(not self.info.problem)
        self.step.setText(f'<span style="color:{ERROR_COLOR}">{html.escape(error)}</span>'.replace("\n", "<br>"))
        self.step.setVisible(True)

    def update_button(self, state: BenchState | None) -> None:
        """The Start button, by what runs now (anywhere)."""
        here = self.tab.running_here(self.info.id)
        self.start.setText("Stop benchmark" if here else "Start benchmark")
        self.start.setToolTip("" if here or state is None or not state.running else "Another benchmark is running.")
        self.start.setEnabled(not self.info.problem and not self.calls.busy("run") and (
            (here and state.step != "Stopping") or state is None or not state.running))

    # ----- results -----------------------------------------------------------------------------------

    def load_runs(self) -> None:
        self.calls.start("runs", self.tab.orch.benchmark_runs, self.info.id, done=self._runs)

    def _runs(self, runs: list) -> None:
        chosen = self.earlier.currentData()
        self.earlier.blockSignals(True)
        self.earlier.clear()
        for i, r in enumerate(runs):
            how = "" if r.phase == Phase.DONE else f" ({r.phase})"
            text = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.started)) + (f"  {r.subject}" if r.subject else "") + how
            self.earlier.addItem(text, NEWEST if i == 0 else r.run)
            self.earlier.setItemData(i, r.run, Qt.UserRole + 1)
        self.earlier.setCurrentIndex(max(0, self.earlier.findData(chosen)))
        self.earlier.blockSignals(False)
        self.results_row.setVisible(bool(runs) and not self.tab.running_here(self.info.id))
        self._look_up()

    def _look_up(self) -> None:
        """Show the run chosen in the list, unless one is running here."""
        run = self.earlier.currentData(Qt.UserRole + 1)
        if run and not self.tab.running_here(self.info.id):
            self.calls.start("result", self.tab.orch.benchmark_result, self.info.id, run, done=self._result,
                             failed=self._failed)

    def _result(self, state: BenchState) -> None:
        if not self.tab.running_here(self.info.id):
            self.show_state(state)

    def show_state(self, state: BenchState | None) -> None:
        self._state = state
        running = state is not None and state.running
        self.bar.setVisible(running)
        self.copy.setEnabled(state is not None and bool(state.tables))
        self.log.setVisible(state is not None)
        self.step.setVisible(state is not None)
        if state is None:
            return
        if not self._filled:
            self._fill(state.settings)
        self.bar.setValue(round(1000 * state.progress))
        took = format_duration(state.seconds)
        if running:
            self.step.setText(f"{html.escape(state.step)} <small>({took} so far)</small>")
        elif state.phase == Phase.FAILED:
            self.step.setText(f'<span style="color:{ERROR_COLOR}"><b>Failed</b> after {took}: '
                              f'{html.escape(state.error)}</span>'.replace("\n", "<br>"))
        else:
            self.step.setText(f"{'Stopped' if state.phase == Phase.STOPPED else 'Finished'} after {took}.")
        notes = [f"• {html.escape(n)}" for n in state.notes]
        if not running:
            notes.append(f"<small>Everything of this run is in {html.escape(state.folder)}</small>")
        self.notes.setText("<br>".join(notes))
        shown = (state.run, repr(state.tables))
        if shown != self._shown:  # a table being read is not drawn anew for nothing
            self._shown = shown
            while (item := self.tables.takeAt(0)) is not None:
                item.widget().deleteLater()
            for t in state.tables:
                self.tables.addWidget(TableView(t))
        text = "\n".join(state.log)
        if text != self.output.toPlainText():
            bar = self.output.verticalScrollBar()
            at_end = bar.value() >= bar.maximum() - 2
            self.output.setPlainText(text)
            if at_end:
                bar.setValue(bar.maximum())


class BenchmarksTab(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.calls = Calls(self)
        self.state: BenchState | None = None  # of the run in hand, or the last one
        self.pages: dict[str, ToolPage] = {}
        self.list = QListWidget()
        self.list.currentItemChanged.connect(lambda *_: self._select())
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.message = rich_label("Asking which benchmarks there are…")
        self.message.setAlignment(Qt.AlignTop)
        self._right = QVBoxLayout()
        self._right.addWidget(self.message)
        self._right.addWidget(self.scroll, 1)
        self.scroll.setVisible(False)
        layout = QHBoxLayout(self)
        layout.addWidget(self.list)
        layout.addLayout(self._right, 1)
        self.list.setFixedWidth(160)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.pages:
            self.calls.start("tools", self.orch.benchmarks, done=self._tools, failed=self._no_tools)
        self.timer.start(POLL_MS)

    def hideEvent(self, event) -> None:
        self.timer.stop()  # the benchmark goes on
        super().hideEvent(event)

    def _no_tools(self, error: str) -> None:
        self.message.setText(f"The benchmarks could not be listed: {html.escape(error)}")

    def _tools(self, infos: list[ToolInfo]) -> None:
        self.message.setVisible(False)
        self.scroll.setVisible(True)
        self.list.clear()
        for info in infos:
            self.pages[info.id] = ToolPage(self, info)
            item = QListWidgetItem(info.title)
            item.setData(Qt.UserRole, info.id)
            item.setToolTip(info.about)
            self.list.addItem(item)
        self.list.setFixedWidth(self.list.sizeHintForColumn(0) + 36)
        self.list.setCurrentRow(0)
        self.poll()

    def page(self) -> ToolPage | None:
        item = self.list.currentItem()
        return self.pages.get(item.data(Qt.UserRole)) if item is not None else None

    def _select(self) -> None:
        if (page := self.page()) is not None and self.scroll.widget() is not page:
            if self.scroll.widget() is not None:
                self.scroll.takeWidget().setParent(self)  # kept: its fields, and what it shows
            self.scroll.setWidget(page)
            page.show()
            page.update_button(self.state)

    def running_here(self, tool: str) -> bool:
        return self.state is not None and self.state.running and self.state.tool == tool

    def poll(self) -> None:
        if self.pages and not self.calls.busy("state"):
            self.calls.start("state", self.orch.benchmark_state, done=self._is)

    def _is(self, state: BenchState | None) -> None:
        was, self.state = self.state, state
        for page in self.pages.values():
            page.update_button(state)
        if state is None:
            return
        page = self.pages.get(state.tool)
        if page is None:
            return
        if state.running:
            page.results_row.setVisible(False)
            page.show_state(state)
        elif was is None or was.running or was.run != state.run:  # it ended: list it with the others
            page.load_runs()
