"""The status dots of the model lists: colour and shape both say it, so they read without colour too."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

from .form_tools import CHANGED_COLOR, ERROR_COLOR, SAVED_COLOR

SIZE = 16
_SCALE = 3  # drawn larger, for high-resolution screens
TIP_COLOR = "#3b82c4"

# what is said -> (colour, mark). model_manager.Status and estimate.Level, by their values.
_LOOKS = {
    "ok": (SAVED_COLOR, "check"), "good": (SAVED_COLOR, "check"), "tip": (TIP_COLOR, "dot"),
    "warn": (CHANGED_COLOR, "bang"), "bad": (ERROR_COLOR, "cross"), "none": ("#8a8f98", "ring"),
}


def color(status: str) -> str:
    return _LOOKS[str(status)][0]


@lru_cache(maxsize=16)
def pixmap(status: str) -> QPixmap:
    shade, mark = _LOOKS[str(status)]
    pm = QPixmap(SIZE * _SCALE, SIZE * _SCALE)
    pm.setDevicePixelRatio(_SCALE)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    box = QRectF(2, 2, SIZE - 4, SIZE - 4)
    if mark == "ring":
        p.setPen(QPen(QColor(shade), 1.6))
        p.drawEllipse(box.adjusted(1, 1, -1, -1))
    else:
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(shade))
        p.drawEllipse(box)
        p.setPen(QPen(QColor("white"), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        if mark == "check":
            p.drawPolyline([QPointF(5.2, 8.2), QPointF(7.3, 10.3), QPointF(10.9, 5.9)])
        elif mark == "bang":
            p.drawLine(QPointF(8, 4.9), QPointF(8, 8.4))
            p.drawPoint(QPointF(8, 11))
        elif mark == "cross":
            p.drawLine(QPointF(5.8, 5.8), QPointF(10.2, 10.2))
            p.drawLine(QPointF(10.2, 5.8), QPointF(5.8, 10.2))
        else:
            p.drawPoint(QPointF(8, 8))
    p.end()
    return pm


def icon(status: str) -> QIcon:
    return QIcon(pixmap(status))
