"""Small pieces the Settings tabs share."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)

DESKTOP_ONLY = "This feature is intended for desktop use only."
SAVED_COLOR = "#3aa655"  # "saved" confirmations (the tray's success green)
ERROR_COLOR = "#e5484d"  # failures and errors


def desktop_only(widget: QWidget, why: str = "") -> None:
    """Gray out a setting that means nothing for an orchestrator on another machine."""
    widget.setEnabled(False)
    widget.setToolTip(DESKTOP_ONLY + (f"\n{why}" if why else ""))


def spin(lo: int, hi: int, value: int, suffix: str) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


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
