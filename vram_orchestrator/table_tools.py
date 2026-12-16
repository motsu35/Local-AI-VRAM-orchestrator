"""Read-only cell viewing and copying for the app's tables (QTreeWidget).

inspectable(tree) adds to a table:
- double-click on a cell: a read-only text field over the cell, to move through text that
  does not fit and select it for copying. Escape, Enter, clicking elsewhere or scrolling closes it.
- right-click on a cell: "Copy value" and "Copy row as JSON" ({column title: text}), after the table's
  own actions for the row, if it gives any (`actions`).

Tables that refresh on a timer should skip refreshing while inspecting(tree) is true, so the
cell being read does not change or move under the viewer.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QLineEdit, QMenu, QTreeWidget, QTreeWidgetItem


# A row's own menu actions: (text, what it does).
RowActions = Callable[[QTreeWidgetItem], list[tuple[str, Callable[[], None]]]]


class CellViewer(QLineEdit):
    def __init__(self, tree: QTreeWidget, text: str):
        super().__init__(tree.viewport())
        self.tree = tree
        self.setReadOnly(True)
        self.setText(text)
        self.setCursorPosition(0)
        self.selectAll()
        self.setToolTip("Read only: select text and copy it (Ctrl+C). Escape or Enter closes it.")

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter):
            close_cell(self.tree)
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        if event.reason() != Qt.PopupFocusReason:  # its own right-click menu keeps it open
            close_cell(self.tree)


def inspectable(tree: QTreeWidget, actions: RowActions = lambda item: []) -> QTreeWidget:
    tree.setExpandsOnDoubleClick(False)  # double-click opens the cell; the arrow still expands
    tree.itemDoubleClicked.connect(lambda item, col: open_cell(tree, item, col))
    tree.setContextMenuPolicy(Qt.CustomContextMenu)
    tree.customContextMenuRequested.connect(lambda pos: _menu(tree, pos, actions))
    for bar in (tree.verticalScrollBar(), tree.horizontalScrollBar()):
        bar.valueChanged.connect(lambda _v: close_cell(tree))
    tree.header().sectionResized.connect(lambda *_a: close_cell(tree))
    tree.model().modelReset.connect(lambda: close_cell(tree))
    tree.model().rowsAboutToBeRemoved.connect(lambda *_a: close_cell(tree))
    return tree


def open_cell(tree: QTreeWidget, item: QTreeWidgetItem, column: int) -> CellViewer:
    close_cell(tree)
    row = tree.visualItemRect(item)
    header = tree.header()
    if item.isFirstColumnSpanned() and column == 0:
        x, width = 0, tree.viewport().width()
    else:
        x, width = header.sectionViewportPosition(column), header.sectionSize(column)
    viewer = CellViewer(tree, item.text(column))
    viewer.setGeometry(x, row.y(), max(40, width), max(viewer.sizeHint().height(), row.height()))
    viewer.show()
    viewer.setFocus(Qt.MouseFocusReason)
    tree._cell_viewer = viewer
    return viewer


def close_cell(tree: QTreeWidget) -> None:
    viewer = getattr(tree, "_cell_viewer", None)
    if viewer is not None:
        tree._cell_viewer = None
        viewer.hide()
        viewer.deleteLater()


def inspecting(tree: QTreeWidget) -> bool:
    return getattr(tree, "_cell_viewer", None) is not None


def row_json(tree: QTreeWidget, item: QTreeWidgetItem) -> str:
    """The row as {column title: text}; a group row spanning all columns is {title: text}."""
    titles = [tree.headerItem().text(c) or f"column {c + 1}" for c in range(tree.columnCount())]
    if item.isFirstColumnSpanned():
        row = {titles[0]: item.text(0)}
    else:
        row = {titles[c]: item.text(c) for c in range(tree.columnCount())}
    return json.dumps(row, ensure_ascii=False, indent=2)


def row_menu(tree: QTreeWidget, item: QTreeWidgetItem, column: int, actions: RowActions) -> QMenu:
    """The right-click menu of a cell. It keeps what it needs of the row: a table that refreshes may
    have replaced the row by the time an action is chosen."""
    menu = QMenu(tree)
    for text, run in (own := actions(item)):
        menu.addAction(text, run)
    if own:
        menu.addSeparator()
    value, row = item.text(column), row_json(tree, item)
    menu.addAction("Copy value", lambda: QGuiApplication.clipboard().setText(value))
    menu.addAction("Copy row as JSON", lambda: QGuiApplication.clipboard().setText(row))
    return menu


def _menu(tree: QTreeWidget, pos, actions: RowActions) -> None:
    item = tree.itemAt(pos)
    if item is None:
        return
    column = 0 if item.isFirstColumnSpanned() else max(0, tree.columnAt(pos.x()))
    row_menu(tree, item, column, actions).exec(tree.viewport().mapToGlobal(pos))
