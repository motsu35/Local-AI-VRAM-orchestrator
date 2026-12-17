"""The fields of a benchmark's settings form: one class per types.Kind, a tree for a choice in groups,
and those for a number the model's file can say (ModelNumber). field_for() makes the right one; each has value(), set() and changed."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLineEdit,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from .benchmarks.framework.types import Kind, Setting, picked, short_name
from .tree_combo import TreeCombo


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
    """A number from the model's file. The value None: the model's."""

    def __init__(self, s: Setting):
        super().__init__(s)
        self.said: int | None = None  # what the model says; None: nothing (yet)
        self.manual = s.manual  # what was typed last
        self.editor.setValue(self.manual)

    def model_says(self, value: int | None) -> None:
        """A model was chosen: what its file says, None where it does not (or none was chosen)."""
        raise NotImplementedError


class FollowingNumber(ModelNumber):
    """The model's where it says it, and then not to be changed here; else typed (Setting.follows)."""

    def __init__(self, s: Setting):
        super().__init__(s)
        self._asked = False  # what the model says is known by now

    def model_says(self, value: int | None) -> None:
        if self.said is None and self.editor.isEnabled():
            self.manual = self.editor.value()
        self._asked, self.said = True, value
        self.editor.setEnabled(value is None)
        self.editor.setValue(self.manual if value is None else value)

    def value(self) -> int | None:
        if self.said is not None or (not self._asked and self.setting.default is None):
            return None
        return self.editor.value()

    def set(self, value) -> None:
        self.manual = self.setting.manual if value is None else value
        if self.said is None:
            self.editor.setValue(self.manual)


class ModelOrTyped(ModelNumber):
    """The model's, or typed: a check box says which."""

    def __init__(self, s: Setting):
        super().__init__(s)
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


class TreeChoice(Field):
    """One of many, in groups that fold."""

    def __init__(self, s: Setting):
        super().__init__(s, TreeCombo())
        self.tree = self.editor.tree
        self.items: dict[str, QTreeWidgetItem] = {}
        for title, choices in s.groups.items():
            parent = QTreeWidgetItem(self.tree, [title]) if title else self.tree.invisibleRootItem()
            if title:
                parent.setFlags(Qt.ItemIsEnabled)  # folds, and cannot be chosen
            for c in choices:
                self.items[c] = item = QTreeWidgetItem(parent, [short_name(c, title)])
                item.setData(0, Qt.UserRole, c)
        self.tree.expandAll()
        self._chosen = ""
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemActivated.connect(lambda item, _col: self._choose(item))  # Enter

    def _clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        if item.childCount():
            item.setExpanded(not item.isExpanded())
        else:
            self._choose(item)

    def _choose(self, item: QTreeWidgetItem) -> None:
        if item.data(0, Qt.UserRole):
            self.set(item.data(0, Qt.UserRole))
            self.editor.hidePopup()

    def value(self) -> str:
        return self._chosen

    def set(self, value) -> None:
        if value in self.items and value != self._chosen:
            self._chosen = value
            self.tree.setCurrentItem(self.items[value])
            self.editor.show_text(value)
            self.changed.emit()


class Pick(Field):
    """Several of many: check boxes in groups that fold and have a box of their own. Its value is what is left
    out (Kind.PICK)."""

    def __init__(self, s: Setting):
        super().__init__(s, TreeCombo())
        self.tree = tree = self.editor.tree
        tree.setSelectionMode(QTreeWidget.NoSelection)
        self.items: dict[str, QTreeWidgetItem] = {}
        self.all = self._group(tree.invisibleRootItem(), "All")
        for title, choices in (s.groups or {"": s.choices}).items():
            parent = self._group(self.all, title) if title else self.all
            for c in choices:
                item = QTreeWidgetItem(parent, [short_name(c, title)])
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked)
                self.items[c] = item
        tree.expandAll()
        tree.itemChanged.connect(lambda *_: self._changed())
        tree.itemClicked.connect(self._clicked)
        self._pressed_state: Qt.CheckState | None = None
        tree.itemPressed.connect(lambda item, _c: setattr(self, "_pressed_state", item.checkState(0)))
        self._changed()

    @staticmethod
    def _group(parent: QTreeWidgetItem, title: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [title])
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
        return item

    def _clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        """A click on the words checks like one on the box (which has changed the state by now)."""
        if item.checkState(0) == self._pressed_state:
            item.setCheckState(0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked)

    def _changed(self) -> None:
        self.editor.show_text(picked(self.setting, self.value()))
        self.changed.emit()

    def value(self) -> list[str]:
        return [c for c, item in self.items.items() if item.checkState(0) != Qt.Checked]

    def set(self, value) -> None:
        if isinstance(value, list):
            for c, item in self.items.items():
                item.setCheckState(0, Qt.Unchecked if c in value else Qt.Checked)


_FIELDS = {Kind.BOOL: Switch, Kind.CHOICE: Choice, Kind.TEXT: Text, Kind.INT: Number, Kind.FLOAT: Number, Kind.PICK: Pick}


def field_for(s: Setting) -> Field:
    if s.from_model:
        field = FollowingNumber(s) if s.follows else ModelOrTyped(s)
    elif s.kind == Kind.CHOICE and s.groups:
        field = TreeChoice(s)
    else:
        field = _FIELDS[Kind(s.kind)](s)
    field.set(s.default)
    return field
