"""Settings tab: the services' logs, one at a time or all together, by level.

The list on the left has the orchestrator's own log, each service, "All logs" (every log merged by
time), and below a line "Request logs" (the requests through the VRAM gate proxies). "Raw logs"
switches from the consolidated logs to the tools' console output; for the request logs, from the
first request of each kind (client and API) since the service started to every request. The view follows the logs once a second while the tab is showing, reading only what is
new (logs.py), so it works the same for an orchestrator on another machine.
"""

from __future__ import annotations

import logging
from collections import deque

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFontDatabase, QPalette, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import logs

log = logging.getLogger(__name__)

ALL = "\0all"  # the "All logs" row
REFRESH_MS = 1000
MAX_LINES = 20000  # kept per view; older ones drop off the top
NAME_WIDTH = 18  # the service column in All logs
LEVEL_COLORS = {"warning": "#d9822b", "error": "#e5484d", "critical": "#e5484d"}
RAW_TIP = "By default, consolidated logs are shown. Check this to see the raw output from the tool."
REQUESTS_TIP = ("The requests through the VRAM gate proxies (Settings → Services). The first of each kind (client "
                "and API) since the service started; with Raw logs, every request.")
REPEAT_TIP = ("A line the same as the one above it (apart from its time) is shown once, followed by how many "
              "times it repeated.")


class LogsTab(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self._names: dict[str, str] = {}
        self._offsets: dict[str, int | None] = {}  # per source shown: where to read on from
        self._previous: dict[str, str] = {}  # per source: the level of its last line (continuations)
        self._times: dict[str, str] = {}  # per source: the time of its last stamped line
        # (time, level, text) of the lines shown, before the level filter.
        self._lines: deque[tuple[str, str, str]] = deque(maxlen=MAX_LINES)

        self.sources = QListWidget()
        self.sources.currentItemChanged.connect(lambda *_: self.reload())
        self.raw = QCheckBox("Raw logs")
        self.raw.setToolTip(RAW_TIP)
        self.raw.toggled.connect(lambda _on: self.reload())
        self.repeats = QCheckBox("Hide repeated lines")
        self.repeats.setChecked(True)
        self.repeats.setToolTip(REPEAT_TIP)
        self.repeats.toggled.connect(lambda _on: self._render())
        self._run: tuple[str, str, int] | None = None  # (line without its time, level, repeats hidden)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setMaximumBlockCount(MAX_LINES)
        self.text.setPlaceholderText("Nothing logged yet.")

        self.levels: dict[str, QCheckBox] = {}
        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Show:"))
        for level in logs.LEVELS:
            box = QCheckBox(level.capitalize())
            box.setChecked(True)
            box.toggled.connect(lambda _on: self._render())
            self.levels[level] = box
            level_row.addWidget(box)
        level_row.addStretch(1)
        self.status = QLabel()
        level_row.addWidget(self.status)
        self.clear = QPushButton("Clear log")
        self.clear.clicked.connect(self._clear)
        level_row.addWidget(self.clear)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.text, 1)
        rl.addLayout(level_row)

        split = QSplitter()
        split.addWidget(self.sources)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([220, 900])

        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(self.raw)
        top.addWidget(self.repeats)
        top.addStretch(1)
        layout.addLayout(top)
        layout.addWidget(split, 1)

        self._formats = self._make_formats()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self._fill_sources()

    # ----- sources ------------------------------------------------------------------------

    def _fill_sources(self) -> None:
        try:
            found = self.orch.log_sources()
        except Exception as e:  # noqa: BLE001 - a lost connection to a remote orchestrator
            self.status.setText(f"Could not list the logs: {e}")
            found = []
        current = self._key()
        self.sources.blockSignals(True)
        self.sources.clear()
        self._names = {}
        for src in found:
            item = QListWidgetItem(src["name"])
            item.setData(Qt.UserRole, src["id"])
            self.sources.addItem(item)
            self._names[src["id"]] = src["name"]
        all_logs = QListWidgetItem("All logs")
        all_logs.setData(Qt.UserRole, ALL)
        font = all_logs.font()
        font.setBold(True)
        all_logs.setFont(font)
        all_logs.setToolTip("Every log above, merged by time.")
        self.sources.addItem(all_logs)
        line = QListWidgetItem()  # a line between the logs of the tools and the requests
        line.setFlags(Qt.NoItemFlags)
        self.sources.addItem(line)
        rule = QFrame()
        rule.setFrameShape(QFrame.HLine)
        rule.setFrameShadow(QFrame.Sunken)
        line.setSizeHint(rule.sizeHint())
        self.sources.setItemWidget(line, rule)
        requests = QListWidgetItem("Request logs")
        requests.setData(Qt.UserRole, logs.REQUESTS)
        requests.setToolTip(REQUESTS_TIP)
        self.sources.addItem(requests)
        keys = [self.sources.item(i).data(Qt.UserRole) for i in range(self.sources.count())]
        self.sources.setCurrentRow(keys.index(current) if current in keys else 0)
        self.sources.blockSignals(False)

    def select_source(self, sid: str) -> None:
        """Show `sid`'s log (the consolidated one, as Show log in the tray opens it)."""
        self._fill_sources()
        for i in range(self.sources.count()):
            if self.sources.item(i).data(Qt.UserRole) == sid:
                self.raw.setChecked(False)
                self.sources.setCurrentRow(i)
                return

    def _update_clear(self) -> None:
        all_logs = self._key() == ALL
        self.clear.setText("Clear all logs" if all_logs else "Clear log")
        self.clear.setEnabled(self._key() is not None)
        self.clear.setToolTip(
            "Empty every service's log files (consolidated and raw) and the orchestrator's own log." if all_logs
            else "Empty the request logs, the first of each kind and every request." if self._key() == logs.REQUESTS
            else "Empty this log's files, consolidated and raw. A running tool writes its next line into "
                 "the empty file."
        )

    def _clear(self) -> None:
        shown = self._shown()
        if not shown:
            return
        if self._key() == ALL:
            answer = QMessageBox.question(
                self, "Clear all logs",
                "Clear the logs of every service (consolidated and raw), and the orchestrator's own log?\n\n"
                "The files are emptied; this cannot be undone.",
            )
            if answer != QMessageBox.Yes:
                return
        try:
            errors = self.orch.clear_logs(shown)
        except Exception as e:  # noqa: BLE001 - a lost connection to a remote orchestrator
            errors = [str(e)]
        if errors:
            QMessageBox.warning(self, "Clear log", "Could not clear:\n\n" + "\n".join(errors))
        self.reload()

    def _key(self) -> str | None:
        item = self.sources.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _shown(self) -> list[str]:
        key = self._key()
        if key is None:
            return []
        return list(self._names) if key == ALL else [key]

    # ----- reading ------------------------------------------------------------------------

    def reload(self) -> None:
        """Start the view over: another log, or raw / consolidated."""
        self._update_clear()
        self._offsets = {sid: None for sid in self._shown()}
        self._previous, self._times = {}, {}
        self._lines.clear()
        self._run = None
        self.text.clear()
        self.refresh(scroll=True)

    def refresh(self, scroll: bool = False) -> None:
        shown = self._shown()
        if not shown:
            return
        raw = self.raw.isChecked()
        try:
            answers = self.orch.read_logs([[sid, raw, self._offsets.get(sid)] for sid in shown])
        except Exception as e:  # noqa: BLE001 - a lost connection, a log that went away
            self.status.setText(f"Could not read the logs: {e}")
            return
        self.status.setText("")
        if any(a["reset"] for a, sid in zip(answers, shown) if self._offsets.get(sid) is not None):
            self.reload()  # a log was emptied or rotated, or grew too fast: read its end afresh
            return
        new: list[tuple[str, str, str]] = []
        merged = len(shown) > 1
        for sid, answer in zip(shown, answers):
            self._offsets[sid] = answer["offset"]
            if answer["text"]:
                new += self._parse(sid, answer["text"], raw, merged)
        if merged:
            new.sort(key=lambda entry: entry[0])  # by time; lines of one log keep their order
        if new:
            self._lines.extend(new)
            self._append(self._visible(new), scroll)

    def _parse(self, sid: str, text: str, raw: bool, merged: bool) -> list[tuple[str, str, str]]:
        lines = logs.split_lines(text, raw)
        if lines and lines[-1] == "":
            lines.pop()  # the text ends with a line end
        name = self._names.get(sid, sid)
        prefix = f"{name[:NAME_WIDTH]:<{NAME_WIDTH}} │ " if merged else ""
        out = []
        previous = self._previous.get(sid, "info")
        stamp = self._times.get(sid, "")
        for line in lines:
            previous = logs.level_of(line, previous)
            stamp = logs.time_of(line) or stamp
            out.append((stamp, previous, prefix + line))
        self._previous[sid], self._times[sid] = previous, stamp
        return out

    # ----- showing ------------------------------------------------------------------------

    def _make_formats(self) -> dict[str, QTextCharFormat]:
        formats = {}
        for level in logs.LEVELS:
            fmt = QTextCharFormat()
            if level in LEVEL_COLORS:
                fmt.setForeground(QColor(LEVEL_COLORS[level]))
            elif level == "debug":
                fmt.setForeground(self.palette().color(QPalette.PlaceholderText))
            formats[level] = fmt
        return formats

    def _wanted(self, level: str) -> bool:
        box = self.levels.get(level)
        return box is None or box.isChecked()

    def _render(self) -> None:
        """Show the kept lines again, for other levels (or with repeats shown or hidden)."""
        self.text.clear()
        self._run = None
        self._append(self._visible(list(self._lines)), True)

    def _visible(self, entries: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
        """The entries to show: the levels ticked, and a line that repeats the one above shown once
        (with how many times it came again, once a different line follows)."""
        out = []
        for entry in entries:
            if not self._wanted(entry[1]):
                continue
            if not self.repeats.isChecked():
                out.append(entry)
                continue
            name, sep, line = entry[2].partition(" │ ")  # All logs: the service column first
            key = name + sep + logs.without_time(line) if sep else logs.without_time(entry[2])
            if self._run is not None and self._run[0] == key:
                self._run = (key, entry[1], self._run[2] + 1)
                continue
            if self._run is not None and self._run[2]:
                n = self._run[2]
                out.append(("", "debug", f"    ↳ repeated {n} more time{'s' if n > 1 else ''}"))
            self._run = (key, entry[1], 0)
            out.append(entry)
        return out

    def _append(self, entries: list[tuple[str, str, str]], scroll: bool) -> None:
        if not entries:
            return
        bar = self.text.verticalScrollBar()
        follow = scroll or bar.value() >= bar.maximum() - 2  # at the bottom: stay there
        cursor = QTextCursor(self.text.document())
        cursor.movePosition(QTextCursor.End)
        cursor.beginEditBlock()
        empty = self.text.document().isEmpty()
        run_level, run = None, []
        for _time, level, text in entries:  # one insert per run of lines of the same level
            if level != run_level and run:
                cursor.insertText(("" if empty else "\n") + "\n".join(run), self._formats[run_level])
                empty, run = False, []
            run_level = level
            run.append(text)
        if run:
            cursor.insertText(("" if empty else "\n") + "\n".join(run), self._formats[run_level])
        cursor.endEditBlock()
        if follow:
            bar.setValue(bar.maximum())

    def showEvent(self, event) -> None:
        self._fill_sources()  # services may have been added or removed
        self.reload()
        self.timer.start(REFRESH_MS)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        super().hideEvent(event)
