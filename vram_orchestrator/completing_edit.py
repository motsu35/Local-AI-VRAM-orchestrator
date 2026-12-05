"""A plain-text preset editor that completes setting names (and allowed values).

Tab opens a list of what fits at the cursor: setting names at the start of a line (after an
optional "!"), the setting's allowed values after "=". Typing filters it (any part of the
name), the arrow keys move through it, and Tab or Enter completes the rest. A name that takes
a value gets " = " appended, and its allowed values open right after.

Hovering over a setting name shows what it does. A name the program does not accept is drawn
red with a red squiggle (its tooltip says so, with the name it was probably meant to be). Values
being benchmarked are shaded.
"""

from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import NamedTuple

from PySide6.QtCore import QEvent, QStringListModel, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QKeyEvent,
    QStandardItem,
    QStandardItemModel,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import QCompleter, QMenu, QPlainTextEdit, QToolTip

from .completion import Entry

COMPLETION_ROLE = Qt.UserRole + 10
MAX_POPUP_WIDTH = 640
UNKNOWN_COLOR = "#e5484d"
RANGE_COLOR = QColor(90, 140, 230, 60)  # background of values being benchmarked


class KeyInfo(NamedTuple):
    entry: Entry | None  # what the key does, when known
    problem: str | None  # why the key is wrong (unknown, misspelt), or None


def key_span(line: str) -> tuple[int, int] | None:
    """Where the setting name is in a preset line: after the indent and an optional "!", up to
    "=" (or the end of a bare --flag). None for blank lines and comments."""
    start = len(line) - len(line.lstrip())
    if start == len(line) or line[start] in ";#":
        return None
    if line[start] == "!":
        start += 1
        while start < len(line) and line[start].isspace():
            start += 1
    end = line.find("=", start)
    end = len(line) if end < 0 else end
    while end > start and line[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def value_span(line: str) -> tuple[int, int] | None:
    """Where the value is in a "key = value" line (without the spaces around it)."""
    if key_span(line) is None or "=" not in line:
        return None
    start = line.index("=") + 1
    end = len(line.rstrip())
    while start < end and line[start].isspace():
        start += 1
    return (start, end) if end > start else None


def line_key(line: str) -> str | None:
    span = key_span(line)
    return line[span[0] : span[1]] if span else None


class _Highlighter(QSyntaxHighlighter):
    def __init__(self, edit: CompletingEdit):
        super().__init__(edit.document())
        self.edit = edit
        self.unknown = QTextCharFormat()
        self.unknown.setForeground(QColor(UNKNOWN_COLOR))
        self.unknown.setUnderlineStyle(QTextCharFormat.SpellCheckUnderline)
        self.unknown.setUnderlineColor(QColor(UNKNOWN_COLOR))
        self.shaded = QTextCharFormat()
        self.shaded.setBackground(RANGE_COLOR)

    def highlightBlock(self, text: str) -> None:
        span = key_span(text)
        if span is None:
            return
        key = text[span[0] : span[1]]
        if self.edit.key_info(key).problem:
            self.setFormat(span[0], span[1] - span[0], self.unknown)
        if key in self.edit.shaded and (vs := value_span(text)):
            self.setFormat(vs[0], vs[1] - vs[0], self.shaded)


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
        self._describe: Callable[[str], KeyInfo] | None = None
        self.shaded: dict[str, str] = {}  # key -> tooltip: its value is shaded (being benchmarked)
        # Called with the right-click menu and the cursor under the pointer, to add actions to it.
        self.menu_hook: Callable[[QMenu, QTextCursor], None] | None = None
        self._highlighter = _Highlighter(self)

    # ----- what keys mean ---------------------------------------------------------------

    def set_describer(self, describe: Callable[[str], KeyInfo] | None) -> None:
        """How to tell what a key does and whether it is wrong (None: every key is fine)."""
        self._describe = describe
        self._highlighter.rehighlight()

    def key_info(self, key: str) -> KeyInfo:
        if self._describe is None:
            return KeyInfo(self._entries.get(key), None)
        return self._describe(key)

    def set_shaded(self, shaded: dict[str, str]) -> None:
        self.shaded = dict(shaded)
        self._highlighter.rehighlight()

    def tooltip_at(self, pos) -> str:
        """The hover text for the setting name (or shaded value) under `pos`, or ""."""
        cursor = self.cursorForPosition(pos)
        block = cursor.block()
        text = block.text()
        span = key_span(text)
        if span is None:
            return ""

        def over(a: int, b: int) -> bool:
            c = QTextCursor(block)
            c.setPosition(block.position() + a)
            left = self.cursorRect(c)
            c.setPosition(block.position() + b)
            right = self.cursorRect(c)
            return left.left() <= pos.x() <= right.left() and left.top() <= pos.y() <= left.bottom()

        key = text[span[0] : span[1]]
        if key in self.shaded and (vs := value_span(text)) and over(*vs):
            return self.shaded[key]
        if not over(*span):
            return ""
        info = self.key_info(key)
        parts = [f"<b>{escape(key)}</b>"]
        if info.problem:
            parts.append(f"<span style='color:{UNKNOWN_COLOR}'>{escape(info.problem)}</span>")
        if info.entry is not None:
            if info.entry.name != key:
                # another name of the same option (c for ctx-size), or what the typo was meant to be
                parts.append(f"<i>{'about' if info.problem else 'same as'} {escape(info.entry.name)}:</i>")
            if info.entry.description:
                parts.append(escape(info.entry.description))
            if info.entry.values:
                parts.append("Values: " + escape(", ".join(info.entry.values)))
        elif not info.problem:
            return ""
        return "<p style='white-space:normal'>" + "<br>".join(parts) + "</p>"

    def event(self, event) -> bool:
        if event.type() == QEvent.ToolTip:
            text = self.tooltip_at(self.viewport().mapFromGlobal(event.globalPos()))
            if text:
                QToolTip.showText(event.globalPos(), text, self)
            else:
                QToolTip.hideText()
                event.ignore()
            return True
        return super().event(event)

    def contextMenuEvent(self, event) -> None:
        menu = self.createStandardContextMenu(event.pos())
        if self.menu_hook is not None:
            self.menu_hook(menu, self.cursorForPosition(event.pos()))
        menu.exec(event.globalPos())
        menu.deleteLater()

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
        self._highlighter.rehighlight()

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
