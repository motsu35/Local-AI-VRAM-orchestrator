"""Benchmarks in a presets tab: value ranges typed into a model's settings, the Start / Stop
benchmark button, following the store's benchmark (which runs in the orchestrator) and putting
the fastest values in.

BenchmarkControls works on its tab only through these methods of it: current_model(),
previewing(), set_value(), shade(), style_model(), hide_preview(), flash(); and its doc, store
and orch. The ranges themselves are the document's (presets_doc.py).
"""

from __future__ import annotations

import html
import logging

from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QAction, QTextCursor
from PySide6.QtWidgets import QInputDialog, QMessageBox, QPushButton

from . import benchmark as B
from .completing_edit import line_key
from .presets_store import StoreError

log = logging.getLogger(__name__)

POLL_MS = 300
SAVED_COLOR = "#3aa655"
FAILED_COLOR = "#e5484d"


class BenchmarkControls(QObject):
    def __init__(self, tab):
        super().__init__(tab)
        self.tab = tab
        self.state: dict | None = None  # the store's benchmark, as last polled
        self.button = QPushButton("Start benchmark")
        self.button.setVisible(False)
        self.button.clicked.connect(self._toggle)
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.poll)

    # ----- state ---------------------------------------------------------------------------

    def running(self) -> bool:
        """A benchmark is running and has not been asked to stop."""
        return self.state is not None and not self.state["finished"] and not self.state["stopping"]

    def model(self) -> str:
        return self.state["model"] if self.state else ""

    def busy_with(self, model: str | None) -> bool:
        return self.state is not None and self.state["model"] == model

    # ----- ranges ----------------------------------------------------------------------------

    def add_menu_actions(self, menu, cursor: QTextCursor) -> None:
        """Right click in a model's settings: benchmark the value on that line (first in the menu)."""
        tab, model = self.tab, self.tab.current_model()
        line = cursor.block().text()
        key = line_key(line)
        busy = self.busy_with(model)
        act = QAction("Benchmark value range…", menu)
        act.setEnabled(bool(model and key and "=" in line and not tab.previewing() and not busy))
        act.triggered.connect(lambda: self.ask_range(key))
        first = menu.actions()[0] if menu.actions() else None
        menu.insertAction(first, act)
        ranges = tab.doc.ranges_of(model)
        if key in ranges:
            undo = QAction(f"Remove benchmark range (back to {ranges[key] or 'empty'})", menu)
            undo.setEnabled(not busy and not tab.previewing())
            undo.triggered.connect(lambda: self.remove_range(key))
            menu.insertAction(first, undo)
        menu.insertSeparator(first)

    def ask_range(self, key: str) -> None:
        tab, model = self.tab, self.tab.current_model()
        if model is None:
            return
        current = B.value_of(tab.doc.section(model), key) or ""
        text, ok = QInputDialog.getText(
            tab, "Benchmark value range",
            f"Values of {key} to try, separated by commas (for example 0.0,0.2,0.3,0.5).\n"
            "Start benchmark runs the model with each and keeps the fastest at generating tokens.",
            text=current,
        )
        values = B.parse_values(text) if ok else []
        if not values:
            return
        tab.doc.add_range(model, key)
        tab.set_value(model, key, ",".join(values))
        tab.shade()
        self.update()

    def remove_range(self, key: str) -> None:
        tab, model = self.tab, self.tab.current_model()
        original = tab.doc.remove_range(model, key) if model else None
        if original is None:
            return
        tab.set_value(model, key, original)
        tab.shade()
        self.update()

    # ----- running ----------------------------------------------------------------------------

    def stop(self) -> None:
        if self.state is not None:
            try:
                self.tab.store.bench_stop()
            except StoreError as e:
                log.warning("Could not stop the benchmark: %s", e)
            self.poll()

    def _toggle(self) -> None:
        if self.state is not None:
            self.stop()
        else:
            self._start()

    def poll(self) -> None:
        """Follow the store's benchmark: progress on the button, its outcome once it ends."""
        try:
            state = self.tab.store.bench_state()
        except (StoreError, OSError) as e:
            log.warning("Could not read the benchmark's progress: %s", e)
            return
        if state is None:
            self._timer.stop()
            self.state = None
            self.update()
            return
        self.state = state
        if not state["finished"]:
            if not self._timer.isActive():
                self._timer.start()
            self.update()
            return
        self._timer.stop()
        self.state = None
        try:
            self.tab.store.bench_forget()
        except StoreError:
            pass
        self._done(state["model"], state["results"], state["stopped"], state["error"])

    def update(self) -> None:
        """The button: progress while one runs, else Start when the model shown has ranges."""
        state, button = self.state, self.button
        if state is not None:
            done, total, frac = state["done"], state["total"], state["frac"]
            button.setVisible(True)
            if state["stopping"]:
                button.setText("Stopping benchmark…")
                button.setEnabled(False)
            else:
                pct = int(100 * (done + frac) / total) if total else 0
                button.setText(f"Stop benchmark - {pct}% ({done}/{total} tests done)")
                button.setEnabled(True)
            button.setToolTip(f"Benchmarking {state['model']}. Click to stop it; the values stay as they are.")
            return
        button.setVisible(bool(self.tab.doc.ranges_of(self.tab.current_model())))
        button.setEnabled(True)
        button.setText("Start benchmark")
        button.setToolTip(
            "Run the model with each value of the shaded ranges (every combination) and put the fastest at "
            "generating tokens in their place. Each test loads the model through the orchestrator, warms it up, "
            "then measures until the speed settles."
        )

    def _start(self) -> None:
        tab, model = self.tab, self.tab.current_model()
        if model is None:
            return
        tab.hide_preview()
        ranges = tab.doc.range_values(model)
        tab.shade()
        self.update()
        combos = B.combinations(ranges) if ranges else []
        if len(combos) < 2:
            QMessageBox.information(tab, "Benchmark", "Give a range at least two values to compare.")
            return
        if len(combos) > B.MAX_TESTS:
            QMessageBox.warning(tab, "Benchmark", f"{len(combos)} combinations is too many (at most {B.MAX_TESTS}).")
            return
        if tab.orch is None:
            QMessageBox.warning(tab, "Benchmark", "Benchmarks run through the orchestrator; it is not running.")
            return
        answer = QMessageBox.question(
            tab, "Benchmark",
            f"Run {len(combos)} tests of <b>{html.escape(model)}</b>?<br><br>Each one loads the model with one "
            "combination of values (other services may be unloaded to make room), warms it up and generates "
            "until its speed settles: about a minute or more per test. Saving is off while it runs.",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            tab.store.bench_start(model, tab.doc.defaults, tab.doc.section(model), combos)
        except StoreError as e:
            QMessageBox.warning(tab, "Benchmark", str(e))
            return
        self.poll()

    def _done(self, model: str, results: list, stopped: bool, error: str) -> None:
        tab = self.tab
        table = "<br>".join(
            html.escape(f"{B.describe(r.values)}: " + (f"{r.speed:.2f} tokens/s" if r.speed is not None else
                                                     f"failed ({r.error})"))
            for r in results
        )
        winner = B.best(results)
        if error:
            tab.flash(f"Benchmark of {model} failed: {error}", FAILED_COLOR, table)
        elif stopped:
            tab.flash(f"Benchmark of {model} stopped; the values were left as they are.", FAILED_COLOR, table)
        elif winner is None:
            first = next((r.error for r in results if r.error), "")
            tab.flash(f"Benchmark of {model}: every test failed ({first}).", FAILED_COLOR, table)
        else:
            if tab.current_model() == model:
                tab.hide_preview()
            for key, value in winner.values.items():
                tab.set_value(model, key, value)
            tab.doc.forget_ranges(model)
            tab.flash(
                f"Benchmark of {model}: fastest with {B.describe(winner.values)} at {winner.speed:.1f} tokens/s "
                "(put in its settings; not saved yet).", SAVED_COLOR, table,
            )
            tab.style_model(model)
        tab.shade()
        self.update()
