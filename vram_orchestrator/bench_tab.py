"""Performance → Benchmarks: the benchmarks on the left; for the one selected its settings (folded away),
the Start button and its results, as they come in or of an earlier run.

Nothing here knows a particular benchmark: the form and the tables are drawn from what each declares
(types.Setting, Table), and the runs are the orchestrator's.
"""

from __future__ import annotations

import html
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .bench_fields import ModelNumber, field_for
from .bench_results import Order, TableView
from .benchmarks.framework.types import (
    MODEL,
    BenchState,
    Kind,
    Phase,
    RunInfo,
    ToolInfo,
    markdown,
)
from .form_tools import ERROR_COLOR, keep_wheel_for_scrolling, rich_label
from .gui_calls import Calls
from .perf import format_duration

POLL_MS = 700
NEWEST = ""  # the results list's first row: the run in hand, or the newest
RUN = Qt.UserRole + 1  # a row's run
ENDED = {Phase.DONE: "finished", Phase.STOPPED: "stopped", Phase.FAILED: "failed"}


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


class ToolPage(QWidget):
    """One benchmark."""

    def __init__(self, tab: BenchmarksTab, info: ToolInfo):
        super().__init__()
        self.tab = tab
        self.info = info
        self.calls = Calls(self)
        self.fields = {s.key: field_for(s) for s in info.settings}
        self._shown: tuple | None = None  # what the results show
        self._orders: dict[str, Order] = {}  # table title -> how the user sorted it
        self._filled = False  # the fields have the last run's settings

        self.start = QPushButton("Start benchmark")
        self.start.clicked.connect(self._clicked)
        row = QHBoxLayout()
        for s in info.settings:
            if s.main:
                row.addWidget(QLabel(f"{s.label}:"))
                row.addWidget(self.fields[s.key], 1)
        row.addWidget(self.start)
        if not any(s.main for s in info.settings):
            row.addStretch(1)

        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(24, 0, 0, 0)
        for s in info.settings:
            if not s.main:
                w = self.fields[s.key]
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
        self.delete = QPushButton("Delete")
        self.delete.setToolTip("Delete the run shown: its results, its log and its folder.")
        self.delete.clicked.connect(self._delete)
        self._state: BenchState | None = None
        self.results_row = QWidget()
        results = QHBoxLayout(self.results_row)
        results.setContentsMargins(0, 0, 0, 0)
        results.addWidget(QLabel("Results:"))
        results.addWidget(self.earlier, 1)
        results.addWidget(self.copy)
        results.addWidget(self.delete)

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
        if MODEL in self.fields and any(isinstance(f, ModelNumber) for f in self.fields.values()):
            self.fields[MODEL].changed.connect(self._ask_model)
            self._ask_model()
        self.load_runs()

    # ----- settings ------------------------------------------------------------------------------

    def values(self) -> dict:
        return {key: f.value() for key, f in self.fields.items()}

    def _ask_model(self) -> None:
        """What the model's file says, for the settings that are left to it."""
        model = self.fields[MODEL].value()
        self.calls.start("facts", self.tab.orch.benchmark_facts, self.info.id, model, done=lambda facts: self._says(model, facts),
                         failed=lambda _e: self._says(model, {}))

    def _says(self, model: str, facts: dict) -> None:
        if model != self.fields[MODEL].value():  # another was chosen meanwhile
            self._ask_model()
            return
        for f in self.fields.values():
            if isinstance(f, ModelNumber):
                f.model_says(facts.get(f.setting.from_model))

    def _defaults(self) -> None:
        for f in self.fields.values():
            if not f.setting.main:
                f.set(f.setting.default)

    def _fill(self, settings: dict) -> None:
        """Start from what was run last: the same model, the same settings."""
        self._filled = True
        for key, value in settings.items():
            if key in self.fields and not self.fields[key].setting.warning:  # a risk is taken anew each time
                self.fields[key].set(value)

    # ----- running ---------------------------------------------------------------------------------

    def _clicked(self) -> None:
        if self.tab.running_here(self.info.id):
            self.calls.start("run", self.tab.orch.benchmark_stop, failed=self._failed)
            self.start.setEnabled(False)
            return
        if not self._agreed():
            return
        self._filled = True
        self.earlier.setCurrentIndex(0)
        self.start.setEnabled(False)
        self.calls.start("run", self.tab.orch.benchmark_start, self.info.id, self.values(),
                         done=lambda _: self.tab.poll(), failed=self._failed)

    def _agreed(self) -> bool:
        """The user accepts the risks of the settings that are on."""
        risks = [f.setting.warning for f in self.fields.values() if f.setting.warning and f.value()]
        return not risks or QMessageBox.warning(
            self, self.info.title, "\n\n".join([*risks, "Run it anyway?"]), QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel) == QMessageBox.Yes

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
            self.earlier.addItem(run_text(r), NEWEST if i == 0 else r.run)
            self.earlier.setItemData(i, r.run, RUN)
        self.earlier.setCurrentIndex(max(0, self.earlier.findData(chosen)))
        self.earlier.blockSignals(False)
        here = self.tab.running_here(self.info.id)
        self.results_row.setVisible(bool(runs) and not here)
        if not runs and not here:
            self.show_state(None)
        self._look_up()

    def _look_up(self) -> None:
        """Show the run chosen in the list, unless one is running here."""
        run = self.earlier.currentData(RUN)
        if run and not self.tab.running_here(self.info.id):
            self.calls.start("result", self.tab.orch.benchmark_result, self.info.id, run, done=self._result,
                             failed=self._failed)

    def _delete(self) -> None:
        run = self.earlier.currentData(RUN)
        if not run:
            return
        ask = QMessageBox.question(self, "Delete results", f"Delete the results of {self.earlier.currentText()}?\n\nIts folder, with "
                                   "its log, is deleted too. This cannot be undone.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if ask == QMessageBox.Yes:
            self.calls.start("delete", self.tab.orch.benchmark_delete, self.info.id, run, done=lambda _: self.load_runs(),
                             failed=self._failed)

    def _mark(self, row: int, correct: bool) -> None:
        self.calls.start("mark", self.tab.orch.benchmark_mark, self.info.id, self._state.run, row, correct, done=self._result,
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
        # How a run ended is said in the list of them; here only what went wrong.
        self.step.setVisible(running or (state is not None and bool(state.error)))
        if state is None:
            self._draw([])
            self.notes.setText("")
            return
        if not self._filled:
            self._fill(state.settings)
        self.bar.setValue(round(1000 * state.progress))
        if running:
            self.step.setText(f"{html.escape(state.step)} <small>({format_duration(state.seconds)} so far)</small>")
        elif state.error:
            self.step.setText(f'<span style="color:{ERROR_COLOR}"><b>Failed:</b> {html.escape(state.error)}</span>'
                              .replace("\n", "<br>"))
        notes = [f"• {html.escape(n)}" for n in state.notes]
        if said := state.from_model:
            labels = {key: f.setting.label for key, f in self.fields.items()}
            notes.append("• From the model: " + html.escape(", ".join(f"{labels.get(k, k)} {v:,}" for k, v in said.items())))
        if not running:
            notes.append(f"<small>Everything of this run is in {html.escape(state.folder)}</small>")
        self.notes.setText("<br>".join(notes))
        shown = (state.run, running, repr(state.tables))
        if shown != self._shown:  # a table being read is not drawn anew for nothing
            self._shown = shown
            self._draw(state.tables)
        text = "\n".join(state.log)
        if text != self.output.toPlainText():
            bar = self.output.verticalScrollBar()
            at_end = bar.value() >= bar.maximum() - 2
            self.output.setPlainText(text)
            if at_end:
                bar.setValue(bar.maximum())

    def _draw(self, tables: list) -> None:
        """The tables, each sorted as the user had the one in its place."""
        if not tables:
            self._shown = None
        while (item := self.tables.takeAt(0)) is not None:
            view = item.widget()
            if (order := view.order()) is not None:
                self._orders[view.title] = order
            else:
                self._orders.pop(view.title, None)
            view.hide()
            view.deleteLater()
        for t in tables:
            can_mark = bool(t.title) and t.title == self.info.markable and self._state is not None and not self._state.running
            self.tables.addWidget(TableView(t, self._orders.get(t.title), self._mark if can_mark else None))


def run_text(r: RunInfo) -> str:
    """A run in the list of them."""
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.started))
    how = ENDED.get(r.phase, r.phase) + (f" after {format_duration(r.seconds)}" if r.seconds else "")
    return f"{when}  {r.subject} ({how})" if r.subject else f"{when} ({how})"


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
