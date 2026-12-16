"""The fields of a benchmark's settings form: one class per bench_types.Kind, and one for a number the model's
file can say (ModelNumber). field_for() makes the right one; each has value(), set() and changed."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QMenu,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
    QWidgetAction,
)

from .bench_types import Kind, Setting


class Field(QWidget):
    """The widget for one Setting."""

    changed = Signal()

    def __init__(self, s: Setting, editor: QWidget):
        super().__init__()
        self.setting = s
        self.editor = editor
        editor.setToolTip(s.help)
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(0, 0, 0, 0)
        self.row.addWidget(editor, 1)

    def value(self):
        raise NotImplementedError

    def set(self, value) -> None:
        """Show a value. One the field cannot have (of an older version, a model that is gone) changes nothing."""
        raise NotImplementedError


class Switch(Field):
    def __init__(self, s: Setting):
        super().__init__(s, QCheckBox(s.label))

    def value(self) -> bool:
        return self.editor.isChecked()

    def set(self, value) -> None:
        self.editor.setChecked(bool(value))


class Choice(Field):
    def __init__(self, s: Setting):
        super().__init__(s, QComboBox())
        self.editor.addItems(s.choices)
        self.editor.setMinimumContentsLength(12)
        self.editor.currentIndexChanged.connect(lambda _i: self.changed.emit())

    def value(self) -> str:
        return self.editor.currentText()

    def set(self, value) -> None:
        if (i := self.editor.findText(str(value))) >= 0:
            self.editor.setCurrentIndex(i)


class Text(Field):
    def __init__(self, s: Setting):
        super().__init__(s, QLineEdit())
        self.editor.setPlaceholderText(s.help)

    def value(self) -> str:
        return self.editor.text()

    def set(self, value) -> None:
        self.editor.setText(str(value))


class Number(Field):
    def __init__(self, s: Setting):
        if s.kind == Kind.FLOAT:
            editor = QDoubleSpinBox()
            editor.setRange(s.low, s.high)
            editor.setSingleStep(0.05)
        else:
            editor = QSpinBox()
            editor.setRange(int(s.low), int(s.high))
            editor.setGroupSeparatorShown(s.high >= 100_000)
        super().__init__(s, editor)

    def value(self) -> int | float:
        return self.editor.value()

    def set(self, value) -> None:
        if isinstance(value, (int, float)):
            self.editor.setValue(value)


class ModelNumber(Number):
    """A number from the model's file, or typed. The value None: the model's."""

    def __init__(self, s: Setting):
        super().__init__(s)
        self.said: int | None = None  # what the model says; None: nothing (yet)
        self.manual = s.manual  # what was typed last
        self.editor.setValue(self.manual)
        self._again = False  # it was the model's, until one was chosen that does not say it
        self.auto = QCheckBox("From the model")
        self.auto.setToolTip("Use what the model's file says. Uncheck it to enter a value.")
        self.auto.toggled.connect(self._toggled)
        self.row.addWidget(self.auto)

    def _toggled(self, on: bool) -> None:
        if on:
            self.manual = self.editor.value()
        self.editor.setEnabled(not on)
        self.editor.setValue(self.said if on and self.said is not None else self.manual)

    def model_says(self, value: int | None) -> None:
        self.said = value
        self.auto.setEnabled(value is not None)
        self.auto.setToolTip("The model's file does not say it: enter a value." if value is None else
                             f"Use what the model's file says ({value:,}). Uncheck it to enter a value.")
        if value is None:
            self._again = self._again or self.auto.isChecked()
            self.auto.setChecked(False)
        elif self._again or self.auto.isChecked():
            self._again = False
            self.auto.setChecked(True)
            self.editor.setValue(value)

    def value(self) -> int | None:
        return None if self.auto.isChecked() else self.editor.value()

    def set(self, value) -> None:
        if value is None:
            self.auto.setChecked(True)
        else:
            self.auto.setChecked(False)
            super().set(value)


class _Popup(QTreeWidget):
    def sizeHint(self) -> QSize:
        """As large as its rows, up to a screenful."""
        rows, stack = 0, [self.invisibleRootItem()]
        while stack:
            item = stack.pop()
            rows += item.childCount()
            stack += [item.child(i) for i in range(item.childCount())]
        height = min(rows, 24) * max(self.sizeHintForRow(0), 18) + 2 * self.frameWidth() + 4
        bar = self.verticalScrollBar().sizeHint().width()
        return QSize(max(240, min(640, self.sizeHintForColumn(0) + bar + 24)), height)


class Pick(Field):
    """Several of many: a button that opens a list of check boxes, in groups with a box of their own. Its value
    is what is left out (Kind.PICK)."""

    def __init__(self, s: Setting):
        super().__init__(s, QToolButton())
        self.tree = tree = _Popup()
        tree.setHeaderHidden(True)
        tree.setFrameShape(QFrame.NoFrame)
        tree.setUniformRowHeights(True)
        tree.setSelectionMode(QTreeWidget.NoSelection)
        self.items: dict[str, QTreeWidgetItem] = {}
        self.all = self._group(tree.invisibleRootItem(), "All")
        for title, choices in (s.groups or {"": s.choices}).items():
            parent = self._group(self.all, title) if title else self.all
            for c in choices:
                item = QTreeWidgetItem(parent, [c])
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked)
                self.items[c] = item
        tree.expandAll()
        tree.itemChanged.connect(lambda *_: self._changed())
        tree.itemClicked.connect(self._clicked)
        self._pressed_state: Qt.CheckState | None = None
        tree.itemPressed.connect(lambda item, _c: setattr(self, "_pressed_state", item.checkState(0)))
        self.menu = QMenu(self.editor)
        action = QWidgetAction(self.menu)
        action.setDefaultWidget(tree)
        self.menu.addAction(action)
        self.editor.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.editor.setArrowType(Qt.DownArrow)
        self.editor.clicked.connect(self._open)
        self.row.setStretch(0, 0)
        self.row.addStretch(1)
        self._changed()

    @staticmethod
    def _group(parent: QTreeWidgetItem, title: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [title])
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
        return item

    def _open(self) -> None:
        self.menu.popup(self.editor.mapToGlobal(QPoint(0, self.editor.height())))

    def _clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        """A click on the words checks like one on the box (which has changed the state by now)."""
        if item.checkState(0) == self._pressed_state:
            item.setCheckState(0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked)

    def _changed(self) -> None:
        chosen = [c for c, item in self.items.items() if item.checkState(0) == Qt.Checked]
        n = len(chosen)
        if n == len(self.items):
            text = f"All {n}"
        else:
            names = ", ".join(chosen[:4]) + (", …" if n > 4 else "")
            text = f"{n} of {len(self.items)}" + (f": {names}" if n else "")
        self.editor.setText(text if len(text) <= 90 else text[:89] + "…")
        self.changed.emit()

    def value(self) -> list[str]:
        return [c for c, item in self.items.items() if item.checkState(0) != Qt.Checked]

    def set(self, value) -> None:
        if isinstance(value, list):
            for c, item in self.items.items():
                item.setCheckState(0, Qt.Unchecked if c in value else Qt.Checked)


_FIELDS = {Kind.BOOL: Switch, Kind.CHOICE: Choice, Kind.TEXT: Text, Kind.INT: Number, Kind.FLOAT: Number, Kind.PICK: Pick}


def field_for(s: Setting) -> Field:
    field = ModelNumber(s) if s.from_model else _FIELDS[Kind(s.kind)](s)
    field.set(s.default)
    return field
