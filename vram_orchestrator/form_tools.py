"""Small pieces the Settings tabs share."""

from __future__ import annotations

import html
import re

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)

DESKTOP_ONLY = "This feature is intended for desktop use only."
SAVED_COLOR = "#3aa655"  # "saved" confirmations (the tray's success green)
ERROR_COLOR = "#e5484d"  # failures and errors
CHANGED_COLOR = "#d9822b"  # worth a look


def desktop_only(widget: QWidget, why: str = "") -> None:
    """Gray out a setting that means nothing for an orchestrator on another machine."""
    widget.setEnabled(False)
    widget.setToolTip(DESKTOP_ONLY + (f"\n{why}" if why else ""))


def rich_label(text: str = "", wrap: bool = True) -> QLabel:
    """A label for HTML, text that went through html.escape included. Left to itself Qt guesses from the
    text, and shows one with an escaped character but no tag as it stands ("layer&#x27;s")."""
    label = QLabel()
    label.setTextFormat(Qt.RichText)
    label.setWordWrap(wrap)
    label.setText(text)
    return label


def name_and_path(name: str, path: str) -> str:
    """HTML: a name in bold, and under it, small, where it is."""
    where = f"<br><small>{html.escape(path)}</small>" if path else ""
    return f"<b>{html.escape(name)}</b>{where}"


def spin(lo: int, hi: int, value: int, suffix: str) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


class TokenSpin(QSpinBox):
    """A number of tokens. Above 8192 it reads in thousands ("10K", "12.5K"), and either way of writing
    it can be typed ("16000", "16k"). No digit is dropped: 12,345 reads "12.345K"."""

    PLAIN_UP_TO = 8192

    def __init__(self, lo: int, hi: int, value: int):
        super().__init__()
        self.setRange(lo, hi)
        self.setSingleStep(1000)
        self.setValue(value)

    def textFromValue(self, value: int) -> str:
        if value <= self.PLAIN_UP_TO:
            return str(value)
        return f"{value / 1000:.3f}".rstrip("0").rstrip(".") + "K"

    def valueFromText(self, text: str) -> int:
        number = text.strip().lower()
        try:
            return round(float(number.removesuffix("k")) * (1000 if number.endswith("k") else 1))
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        if re.fullmatch(r"\s*\d+(\.\d*)?\s*[kK]?\s*", text):
            fits = self.minimum() <= self.valueFromText(text) <= self.maximum()
            return (QValidator.Acceptable if fits else QValidator.Intermediate), text, pos
        return (QValidator.Intermediate if not text.strip() else QValidator.Invalid), text, pos


class _WheelFilter(QObject):
    def eventFilter(self, widget, event) -> bool:
        if event.type() == QEvent.Wheel and not widget.hasFocus():
            event.ignore()  # on to the scroll area
            return True
        return False


def keep_wheel_for_scrolling(page: QWidget) -> None:
    """In a page that scrolls, the wheel changes a number or a choice only once it was clicked: scrolling
    past one must not change it."""
    wheel = _WheelFilter(page)
    for w in (*page.findChildren(QAbstractSpinBox), *page.findChildren(QComboBox)):
        w.setFocusPolicy(Qt.StrongFocus)
        w.installEventFilter(wheel)


def on_any_edit(root: QWidget, callback) -> None:
    """Call `callback` (no arguments) whenever an input field under `root` changes, typed or set."""
    for w in root.findChildren(QLineEdit):
        w.textChanged.connect(lambda *_: callback())
    for w in root.findChildren(QPlainTextEdit):
        w.textChanged.connect(lambda *_: callback())
    for w in root.findChildren(QAbstractButton):
        if w.isCheckable():
            w.toggled.connect(lambda *_: callback())
    for w in root.findChildren(QComboBox):
        w.currentIndexChanged.connect(lambda *_: callback())
    for w in root.findChildren(QSpinBox):
        w.valueChanged.connect(lambda *_: callback())
