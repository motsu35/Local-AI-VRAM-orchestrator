"""One config in a model management tab: what it will do on this machine and what would make it better,
and the versions it has been through."""

from __future__ import annotations

import html
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import status_dots
from .estimate import Estimate
from .model_dialogs import change_text
from .model_manager import ConfigDetails, VersionRow
from .perf import TOK, format_speed

RIGHT = Qt.AlignRight | Qt.AlignVCenter


def when(stamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp))


class EstimateView(QScrollArea):
    """The figures, then the findings with the lines that fix them."""

    fix = Signal(str)  # put these lines in the config

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.show_text("")

    def show_text(self, text: str) -> None:
        body = QWidget()
        label = QLabel(html.escape(text))
        label.setWordWrap(True)
        QVBoxLayout(body).addWidget(label, 0, Qt.AlignTop)
        self._put(body)

    def _put(self, body: QWidget) -> None:
        self.setWidget(body)
        for w in (self.viewport(), body):  # the group's own background, not a scroll area's
            w.setAutoFillBackground(False)

    def show_estimate(self, est: Estimate) -> None:
        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(4, 4, 4, 4)
        column.setSpacing(12)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        for row, f in enumerate(est.figures):
            note = f' <span style="color:{self.palette().placeholderText().color().name()}">({html.escape(f.note)})</span>' \
                if f.note else ""
            grid.addWidget(QLabel(html.escape(f.label)), row, 0, Qt.AlignTop)
            grid.addWidget(self._text(f"<b>{html.escape(f.value)}</b>{note}"), row, 1)
        column.addLayout(grid)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        for row, f in enumerate(est.findings):
            dot = QLabel()
            dot.setPixmap(status_dots.pixmap(f.level))
            grid.addWidget(dot, row, 0, Qt.AlignTop)
            text = html.escape(f.text)
            if f.fix:
                text += f"<br><code>{html.escape(f.fix).replace(chr(10), '<br>')}</code>"
            grid.addWidget(self._text(text), row, 1)
            if f.fix:
                button = QPushButton("Add to config")
                button.setToolTip("Put this in the config, in the Presets tab. Nothing is saved until you save there.")
                button.clicked.connect(lambda _=False, lines=f.fix: self.fix.emit(lines))
                grid.addWidget(button, row, 2, Qt.AlignTop)
        column.addLayout(grid)
        if not est.findings:
            column.addWidget(self._text("Nothing to improve was found."))
        column.addStretch(1)
        self._put(body)

    @staticmethod
    def _text(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return label


class HistoryView(QWidget):
    compare = Signal(int, str)  # a version's id, when it was made
    restore = Signal(int, str)
    delete = Signal(int)
    clear = Signal()

    COLUMNS = ("Changed", "What changed", "Average speed", "Requests")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(self.COLUMNS)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        header = self.tree.header()
        header.setStretchLastSection(False)
        for col in range(len(self.COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.Stretch if col == 1 else QHeaderView.ResizeToContents)
        for col in (2, 3):
            self.tree.headerItem().setTextAlignment(col, RIGHT)
        self.tree.headerItem().setToolTip(2, "Generation speed over all the requests that ran with this version and used "
                                             "enough context to count (Settings → General).")
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.currentItemChanged.connect(lambda *_: self._update())
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.restore_button = QPushButton("Restore this version")
        self.restore_button.setToolTip("Put the selected version back. It becomes the newest one; none is lost.")
        self.restore_button.clicked.connect(lambda: self._emit(self.restore, self.selected()))
        self.clear_button = QPushButton("Clear config history")
        self.clear_button.setToolTip("Forget every older version of this config, and its averages. The config stays as it is.")
        self.clear_button.clicked.connect(self.clear)
        row = QHBoxLayout()
        row.addWidget(self.restore_button)
        row.addStretch(1)
        row.addWidget(self.clear_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.note)
        layout.addLayout(row)
        self._update()

    def show_versions(self, versions: list[VersionRow], tracked: bool, per_unit: bool) -> None:
        keep = self.selected()
        self.tree.clear()
        for i, v in enumerate(versions):
            text = "first version noted" if v.first else ", ".join(change_text(c) for c in v.changes)
            item = QTreeWidgetItem([when(v.saved), text, format_speed(v.speed, TOK, per_unit) or "–", str(v.requests or "–")])
            item.setData(0, Qt.UserRole, v)
            item.setToolTip(1, text if v.first else "\n".join(change_text(c) for c in v.changes))
            for col in (2, 3):
                item.setTextAlignment(col, RIGHT)
            if i == 0:  # the config as it is
                font = item.font(0)
                font.setBold(True)
                for col in range(len(self.COLUMNS)):
                    item.setFont(col, font)
                item.setText(0, f"{when(v.saved)} (now)")
            self.tree.addTopLevelItem(item)
            if keep is not None and keep.id == v.id:
                self.tree.setCurrentItem(item)
        self.note.setText("" if tracked else "Config changes are not tracked: turn it on in Settings → General.")
        self.note.setVisible(not tracked)
        self._update()

    def selected(self) -> VersionRow | None:
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item is not None else None

    def _is_now(self, v: VersionRow) -> bool:
        return self.tree.topLevelItem(0).data(0, Qt.UserRole).id == v.id

    def _update(self) -> None:
        v = self.selected()
        self.restore_button.setEnabled(v is not None and not self._is_now(v))
        self.clear_button.setEnabled(self.tree.topLevelItemCount() > 0)

    @staticmethod
    def _emit(signal, v: VersionRow) -> None:
        signal.emit(v.id, when(v.saved))

    def menu_for(self, v: VersionRow) -> QMenu:
        menu = QMenu(self)
        now = self._is_now(v)
        menu.addAction("Compare with current config…", lambda: self._emit(self.compare, v)).setEnabled(not now)
        menu.addAction("Restore this version", lambda: self._emit(self.restore, v)).setEnabled(not now)
        menu.addSeparator()
        menu.addAction("Delete from history", lambda: self.delete.emit(v.id)).setEnabled(not now)
        return menu

    def _menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is not None:
            self.menu_for(item.data(0, Qt.UserRole)).exec(self.tree.viewport().mapToGlobal(pos))


class ConfigView(QWidget):
    edit = Signal()  # open it in the Presets tab
    copy = Signal()  # a new config from it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.title = QLabel()
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.edit_button = QPushButton("Edit config")
        self.edit_button.setToolTip("Open this config in the Presets tab.")
        self.edit_button.clicked.connect(self.edit)
        self.copy_button = QPushButton("Copy config…")
        self.copy_button.setToolTip("Make another config for the same model, starting from this one.")
        self.copy_button.clicked.connect(self.copy)
        top = QHBoxLayout()
        top.addWidget(self.title, 1)
        top.addWidget(self.copy_button)
        top.addWidget(self.edit_button)

        self.estimate = EstimateView()
        check = QGroupBox("Performance check (estimated for this machine)")
        QVBoxLayout(check).addWidget(self.estimate)
        self.history = HistoryView()
        past = QGroupBox("Config history")
        QVBoxLayout(past).addWidget(self.history)
        split = QSplitter(Qt.Vertical)
        split.addWidget(check)
        split.addWidget(past)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([600, 300])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(top)
        layout.addWidget(split, 1)

    def waiting(self, name: str) -> None:
        self.title.setText(f"<b>{html.escape(name)}</b>")
        self.title.setToolTip("")
        self.estimate.show_text("Reading the model's header…")
        self.history.show_versions([], True, False)

    def failed(self, error: str) -> None:
        self.estimate.show_text(error)

    def show_details(self, details: ConfigDetails, tracked: bool, per_unit: bool, has_model: bool) -> None:
        self.title.setToolTip(details.config.file)
        self.copy_button.setEnabled(has_model)
        self.estimate.show_estimate(details.estimate)
        self.history.show_versions(details.versions, tracked, per_unit)
