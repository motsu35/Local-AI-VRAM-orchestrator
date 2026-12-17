"""A benchmark's result table: as high as its rows, sorted by a click on a column's title, the best figures
marked (types.best_rows)."""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPalette
from PySide6.QtWidgets import QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from .benchmarks.framework.types import Table, best_rows, number
from .form_tools import rich_label
from .table_tools import inspectable

BEST_ROW = QColor(46, 160, 67, 70)  # over the table's own colour, so it suits light and dark
BEST_CELL = QColor(46, 160, 67, 70)
RIGHT = Qt.AlignRight | Qt.AlignVCenter
ROW = Qt.UserRole + 1  # a row's number in the table, however it is sorted
Mark = Callable[[int, bool], None]  # (row, it counts as correct)
Order = tuple[int, Qt.SortOrder]


class _Row(QTreeWidgetItem):
    """Sorts by the figures. A cell without one ("–") stays below those with one, whichever way it is sorted."""

    def __lt__(self, other: QTreeWidgetItem) -> bool:
        tree = self.treeWidget()
        col = tree.sortColumn()
        mine, theirs = self.text(col), other.text(col)
        if tree.headerItem().data(col, Qt.UserRole):  # words
            return mine.lower() < theirs.lower()
        a, b = number(mine), number(theirs)
        if a is None or b is None:
            down = tree.header().sortIndicatorOrder() == Qt.DescendingOrder
            return (a is not None and b is None) != down if (a is None) != (b is None) else False
        return a < b


def explained(tip: list[tuple[str, str]]) -> str:
    """A cell's explanation (Table.tips) as a tooltip. Its texts are shown as they are: they may be a model's."""
    return "".join(f'<p><b>{html.escape(title)}</b></p><p style="white-space: pre-wrap; margin-top: 0">{html.escape(text)}</p>'
                   for title, text in tip)


class TableView(QWidget):
    def __init__(self, table: Table, order: Order | None = None, mark: Mark | None = None, parent=None):
        """`mark`: the user can count its rows as correct, and this says so to the orchestrator."""
        super().__init__(parent)
        self.title = table.title
        self.tree = tree = QTreeWidget()
        tree.setRootIsDecorated(False)
        tree.setAlternatingRowColors(True)
        tree.setUniformRowHeights(True)
        tree.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tree.setHeaderLabels([c.name for c in table.columns])
        tree.header().setStretchLastSection(False)  # (decided below: a hidden column would keep its stretch)
        for col, c in enumerate(table.columns):
            about = [f"<p>{html.escape(c.help)}</p>" if c.help else "", "<p>Click to sort by it.</p>"]
            tree.headerItem().setToolTip(col, "".join(about))
            tree.headerItem().setData(col, Qt.UserRole, c.text)
            if not c.text:
                tree.headerItem().setTextAlignment(col, RIGHT)
        best = best_rows(table)
        for i in range(len(table.rows)):
            self._add(table, i, table.cells(i), best)
        for col in range(len(table.columns)):
            tree.resizeColumnToContents(col)
            tree.setColumnWidth(col, tree.columnWidth(col) + 18)
        # A column of words with nothing to say (no model had a problem) is not shown.
        silent = [col for col, c in enumerate(table.columns) if c.text and table.rows and not any(r[col] for r in table.rows)]
        for col in silent:
            tree.setColumnHidden(col, True)
        shown = [c for col, c in enumerate(table.columns) if col not in silent]
        tree.header().setStretchLastSection(len(shown) > 1 and shown[-1].text)
        self.row_actions = (lambda item: self._actions(table, item, mark)) if mark is not None else lambda item: []
        inspectable(tree, self.row_actions)
        # No column at first: the order the benchmark gave.
        tree.header().setSortIndicator(*(order or (-1, Qt.AscendingOrder)))
        tree.setSortingEnabled(True)
        rows = max(1, len(table.rows)) * (tree.sizeHintForRow(0) if table.rows else tree.fontMetrics().height())
        tree.setFixedHeight(rows + tree.header().sizeHint().height() + 2 * tree.frameWidth()
                            + tree.horizontalScrollBar().sizeHint().height())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.addWidget(rich_label(f"<b>{html.escape(table.title)}</b>"))
        layout.addWidget(tree)
        if mark is not None and table.rows:
            layout.addWidget(rich_label("<small>Right-click a row to count it as correct.</small>"))
        if table.note:
            layout.addWidget(rich_label(html.escape(table.note)))

    def _add(self, table: Table, i: int, row: list[str], best: dict[int, set[int]]) -> None:
        item = _Row(self.tree, row)
        item.setData(0, ROW, i)
        winner = any(c.main and i in best.get(col, ()) for col, c in enumerate(table.columns))
        for col, c in enumerate(table.columns):
            if not c.text:
                item.setTextAlignment(col, RIGHT)
            if len(row[col]) > 20:
                item.setToolTip(col, row[col])
            if winner:
                item.setBackground(col, QBrush(BEST_ROW))
            if i in best.get(col, ()):
                font = item.font(col)
                font.setBold(True)
                item.setFont(col, font)
                item.setBackground(col, QBrush(BEST_CELL))
                item.setToolTip(col, f"The best of this column: {row[col]}")
            if tip := (table.tips or {}).get((i, col)):
                item.setToolTip(col, explained(tip))
            if i in (table.marked or ()):
                item.setForeground(col, self.palette().brush(QPalette.Disabled, QPalette.Text))

    @staticmethod
    def _actions(table: Table, item: QTreeWidgetItem, mark: Mark) -> list:
        row = item.data(0, ROW)
        correct = row not in (table.marked or ())
        return [("Count as correct" if correct else "Count as wrong again", lambda: mark(row, correct))]

    def order(self) -> Order | None:
        """How it is sorted, for the table that takes its place; None: as it came."""
        col = self.tree.header().sortIndicatorSection()
        return (col, self.tree.header().sortIndicatorOrder()) if 0 <= col < self.tree.columnCount() else None
