"""A drop-down box that opens a tree instead of a flat list: groups that fold, to find one of many quickly. What a
click on a row does is the owner's (bench_fields.py: choose one, or check several)."""

from __future__ import annotations

import time

from PySide6.QtCore import QPoint, QSize
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QMenu,
    QTreeWidget,
    QTreeWidgetItem,
    QWidgetAction,
)

ROWS = 24  # shown at most; the rest scrolls
REOPEN = 0.2  # s


class _Tree(QTreeWidget):
    least_width = 240

    def sizeHint(self) -> QSize:
        """As large as all its rows, folded or not: it stays as it is while groups are folded."""
        rows, stack = 0, [self.invisibleRootItem()]
        while stack:
            item = stack.pop()
            rows += item.childCount()
            stack += [item.child(i) for i in range(item.childCount())]
        height = min(rows, ROWS) * max(self.sizeHintForRow(0), 18) + 2 * self.frameWidth() + 4
        bar = self.verticalScrollBar().sizeHint().width()
        return QSize(max(self.least_width, min(760, self.sizeHintForColumn(0) + bar + 24)), height)


class TreeCombo(QComboBox):
    """`tree` holds the rows; show_text() says what the closed box shows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.addItem("")
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(12)
        self.tree = _Tree()
        self.tree.setHeaderHidden(True)
        self.tree.setFrameShape(QFrame.NoFrame)
        self.tree.setUniformRowHeights(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.menu = QMenu(self)
        action = QWidgetAction(self.menu)
        action.setDefaultWidget(self.tree)
        self.menu.addAction(action)
        self.menu.aboutToHide.connect(self._closed)
        self._closed_at = 0.0

    def show_text(self, text: str) -> None:
        self.setItemText(0, text)

    def showPopup(self) -> None:
        if time.monotonic() - self._closed_at < REOPEN:
            return  # the click on the box that closed it
        self.tree.least_width = max(240, self.width())
        self.tree.setMinimumSize(self.tree.sizeHint())
        self.menu.popup(self.mapToGlobal(QPoint(0, self.height())))
        self.tree.setFocus()
        if (item := self.tree.currentItem()) is not None:
            self.tree.scrollToItem(item)

    def hidePopup(self) -> None:
        self.menu.close()

    def _closed(self) -> None:
        self._closed_at = time.monotonic()
