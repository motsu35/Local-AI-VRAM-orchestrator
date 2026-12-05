"""A plain-text preset editor that completes setting names (and allowed values).

Tab opens a list of what fits at the cursor: setting names at the start of a line (after an
optional "!"), the setting's allowed values after "=". Typing filters it (any part of the
name), the arrow keys move through it, and Tab or Enter completes the rest. A name that takes
a value gets " = " appended, and its allowed values open right after.
"""

from __future__ import annotations

from PySide6.QtCore import QStringListModel, Qt, QTimer
from PySide6.QtGui import QFontDatabase, QKeyEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QCompleter, QPlainTextEdit

from .completion import Entry

COMPLETION_ROLE = Qt.UserRole + 10
MAX_POPUP_WIDTH = 640


def _short(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class CompletingEdit(QPlainTextEdit):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._entries: dict[str, Entry] = {}
        self._names = QStandardItemModel(self)
        self._values = QStringListModel(self)
        self._completer = QCompleter(self)
        self._completer.setWidget(self)
        self._completer.setCompletionMode(QCompleter.PopupCompletion)
        self._completer.setCaseSensitivity(Qt.CaseInsensitive)
        self._completer.setFilterMode(Qt.MatchContains)
        self._completer.setMaxVisibleItems(12)
        self._completer.activated[str].connect(self._insert)
        self._context: tuple[str, str, str] | None = None  # (kind, key, prefix) the popup was opened for

    # ----- entries ----------------------------------------------------------------------

    def set_entries(self, entries: list[Entry]) -> None:
        self._entries = {}
        for e in entries:
            self._entries.setdefault(e.name, e)
        self._names.clear()
        for e in sorted(self._entries.values(), key=lambda e: e.name.lstrip("-").lower()):
            item = QStandardItem(f"{e.name}    {_short(e.description)}" if e.description else e.name)
            item.setData(e.name, COMPLETION_ROLE)
            item.setToolTip(e.description)
            item.setEditable(False)
            self._names.appendRow(item)
        self._completer.popup().hide()

    def entries(self) -> list[Entry]:
        return list(self._entries.values())

    # ----- where the cursor is ----------------------------------------------------------

    def _cursor_context(self) -> tuple[str, str, str] | None:
        """("name", "", typed part) at a setting name, ("value", key, typed part) after "="."""
        cursor = self.textCursor()
        before = cursor.block().text()[: cursor.positionInBlock()]
        stripped = before.lstrip()
        if stripped.startswith((";", "#")):
            return None
        if "=" in before:
            key, value = before.split("=", 1)
            return "value", key.strip().lstrip("!").strip(), value.split(",")[-1].lstrip()
        if stripped.startswith("!"):
            stripped = stripped[1:].lstrip()
        if any(c.isspace() for c in stripped):
            return None
        return "name", "", stripped

    # ----- popup ------------------------------------------------------------------------

    def _open(self, context: tuple[str, str, str] | None) -> bool:
        """Show (or refilter) the list for `context`; False when nothing fits."""
        popup = self._completer.popup()
        if context is None or self.isReadOnly():
            popup.hide()
            return False
        kind, key, prefix = context
        if kind == "name":
            model, role = self._names, COMPLETION_ROLE
        else:
            entry = self._entries.get(key)
            if entry is None or not entry.values:
                popup.hide()
                return False
            self._values.setStringList(list(entry.values))
            model, role = self._values, Qt.DisplayRole
        if self._completer.model() is not model:
            self._completer.setModel(model)
        self._completer.setCompletionRole(role)
        self._completer.setCompletionPrefix(prefix)
        if self._completer.completionCount() == 0:
            popup.hide()
            return False
        self._context = context
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        rect = self.cursorRect()
        rect.setWidth(
            min(MAX_POPUP_WIDTH, popup.sizeHintForColumn(0) + popup.verticalScrollBar().sizeHint().width() + 8)
        )
        self._completer.complete(rect)
        return True

    def _insert(self, completion: str) -> None:
        if self._context is None:
            return
        kind, key, prefix = self._context
        cursor = self.textCursor()
        cursor.movePosition(cursor.MoveOperation.Left, cursor.MoveMode.KeepAnchor, len(prefix))
        text = completion
        rest_of_line = cursor.block().text()[cursor.positionInBlock() + len(prefix) :]
        entry = self._entries.get(completion) if kind == "name" else None
        removal = cursor.block().text().lstrip().startswith("!")  # "!key" takes no value
        if entry is not None and removal:
            entry = None
        if entry is not None and "=" not in rest_of_line:
            text += entry.suffix
        cursor.insertText(text)
        self.setTextCursor(cursor)
        self._context = None
        if entry is not None and entry.values and entry.suffix:
            # Straight on to the value: open its allowed values (after this event finishes).
            QTimer.singleShot(0, self, lambda: self._open(self._cursor_context()))

    # ----- keys -------------------------------------------------------------------------

    def keyPressEvent(self, event: QKeyEvent) -> None:
        popup = self._completer.popup()
        key = event.key()
        if popup.isVisible() and key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Tab, Qt.Key_Backtab, Qt.Key_Escape):
            event.ignore()  # the completer takes these: Tab / Enter complete, Escape closes
            return
        if self.isReadOnly():  # e.g. the presets preview: select and copy only, no completion
            super().keyPressEvent(event)
            return
        if key == Qt.Key_Tab and not (event.modifiers() & ~Qt.KeypadModifier):
            # Tab opens the list; a preset file has no use for tab characters.
            self._open(self._cursor_context())
            return
        super().keyPressEvent(event)
        if popup.isVisible():
            context = self._cursor_context()
            if context is None or self._context is None or context[:2] != self._context[:2]:
                popup.hide()
            else:
                self._open(context)
