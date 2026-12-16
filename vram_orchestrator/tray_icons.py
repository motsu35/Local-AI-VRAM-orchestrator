"""The pictures of the tray: its icon in each style, filled as the card's VRAM is, and those of its notifications."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import QSystemTrayIcon

from .events import EventLevel
from .form_tools import SAVED_COLOR

# Tray icon styles (Settings → General → Tray icon): each one fills as the card's VRAM does. A
# different one per machine tells a local and a remote orchestrator's icons apart.
ICON_STYLES = {
    "chip": "Chip (default)",
    "cloud": "Cloud",
    "server": "Server",
    "monitor": "Monitor",
    "ring": "Ring",
}
BODY = QColor("#2b2f36")
TRACK = QColor("#4a5160")


def _accent(waiting: bool, loaded: bool) -> QColor:
    """Amber while a request waits for memory, green with a model loaded, grey otherwise."""
    return QColor("#e0a030") if waiting else QColor("#8fd16a") if loaded else QColor("#9aa3b2")


def _fill(p: QPainter, shape: QPainterPath, used: float, accent: QColor) -> None:
    """`shape` in the track colour, filled with the accent from the bottom up to `used`."""
    p.setBrush(TRACK)
    p.drawPath(shape)
    box = shape.boundingRect()
    level = QRectF(box.left(), box.bottom() - box.height() * used, box.width(), box.height() * used)
    p.save()
    p.setClipPath(shape)
    p.fillRect(level, accent)
    p.restore()


def _chip(p: QPainter, used: float, accent: QColor) -> None:
    p.setBrush(BODY)
    p.drawRoundedRect(QRectF(6, 6, 52, 52), 8, 8)
    p.setBrush(accent)
    for i in (16, 28, 40):  # pins
        p.drawRect(QRectF(i, 0, 6, 6))
        p.drawRect(QRectF(i, 58, 6, 6))
    gauge = QPainterPath()
    gauge.addRoundedRect(QRectF(14, 14, 36, 36), 4, 4)
    _fill(p, gauge, used, accent)


def _cloud_path(scale: float = 1.0) -> QPainterPath:
    path = QPainterPath()
    path.setFillRule(Qt.WindingFill)
    for x, y, r in ((22, 34, 13), (36, 25, 16), (48, 36, 11)):
        path.addEllipse(QPointF(x, y), r, r)
    path.addRoundedRect(QRectF(9, 34, 50, 17), 8.5, 8.5)
    path = path.simplified()
    if scale != 1.0:
        c = path.boundingRect().center()
        path = QTransform().translate(c.x(), c.y()).scale(scale, scale).translate(-c.x(), -c.y()).map(path)
    return path


def _cloud(p: QPainter, used: float, accent: QColor) -> None:
    p.setBrush(BODY)
    p.drawPath(_cloud_path(1.12))
    _fill(p, _cloud_path(0.86), used, accent)


def _server(p: QPainter, used: float, accent: QColor) -> None:
    p.setBrush(BODY)
    p.drawRoundedRect(QRectF(8, 4, 48, 56), 6, 6)
    bays = QPainterPath()
    for i in range(3):  # three drive bays fill from the bottom one up
        bays.addRoundedRect(QRectF(14, 10 + i * 16, 36, 12), 3, 3)
    _fill(p, bays, used, accent)
    p.setBrush(BODY)
    for i in range(3):  # status lights
        p.drawEllipse(QPointF(44, 16 + i * 16), 2.5, 2.5)


def _monitor(p: QPainter, used: float, accent: QColor) -> None:
    p.setBrush(BODY)
    p.drawRoundedRect(QRectF(2, 6, 60, 42), 6, 6)
    p.drawRect(QRectF(27, 48, 10, 8))  # neck
    p.drawRoundedRect(QRectF(16, 54, 32, 6), 3, 3)  # stand
    screen = QPainterPath()
    screen.addRoundedRect(QRectF(8, 12, 48, 30), 3, 3)
    _fill(p, screen, used, accent)


def _ring(p: QPainter, used: float, accent: QColor) -> None:
    p.setBrush(BODY)
    p.drawEllipse(QRectF(2, 2, 60, 60))
    box = QRectF(11, 11, 42, 42)
    pen = QPen(TRACK, 9, Qt.SolidLine, Qt.FlatCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(box)
    if used > 0:
        pen.setColor(accent)
        pen.setCapStyle(Qt.RoundCap if used < 1 else Qt.FlatCap)
        p.setPen(pen)
        p.drawArc(box, 90 * 16, -int(360 * 16 * used))  # clockwise from the top
    p.setPen(Qt.NoPen)
    p.setBrush(accent)
    p.drawEllipse(QPointF(32, 32), 5, 5)


_DRAW = {"chip": _chip, "cloud": _cloud, "server": _server, "monitor": _monitor, "ring": _ring}


SUCCESS_GREEN = SAVED_COLOR
_CHECK: list[QIcon] = []  # drawn once, when first needed (a QApplication must exist)


def check_icon() -> QIcon:
    """A green circle with a white check: a notification that something went well."""
    if not _CHECK:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(SUCCESS_GREEN))
        p.drawEllipse(QRectF(4, 4, 56, 56))
        pen = QPen(QColor("white"), 7)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPolyline([QPointF(19, 33), QPointF(28, 42), QPointF(45, 23)])
        p.end()
        _CHECK.append(QIcon(pm))
    return _CHECK[0]


def toast_icon(level: EventLevel) -> QIcon | QSystemTrayIcon.MessageIcon:
    """The icon a notification of `level` shows with."""
    if level == EventLevel.SUCCESS:
        return check_icon()
    return {EventLevel.ERROR: QSystemTrayIcon.Critical, EventLevel.WARNING: QSystemTrayIcon.Warning}.get(
        level, QSystemTrayIcon.Information)


UPDATE_BLUE = "#2f7fd8"
_UPDATE: list[QIcon] = []  # drawn once, as _CHECK


def update_icon() -> QIcon:
    """What the tray shows for a moment while an update is waiting: the desktop's information icon, as with the
    notification about it, or a blue one like it where the theme has none."""
    if not _UPDATE:
        pm = QPixmap(64, 64)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(UPDATE_BLUE))
        p.drawEllipse(QRectF(4, 4, 56, 56))
        p.setBrush(QColor("white"))
        p.drawEllipse(QPointF(32, 19), 4.5, 4.5)
        p.drawRoundedRect(QRectF(28, 28, 8, 22), 3, 3)
        p.end()
        _UPDATE.append(QIcon.fromTheme("dialog-information", QIcon(pm)))
    return _UPDATE[0]


def draw_icon(used_fraction: float, waiting: bool, loaded: bool, style: str = "chip") -> QIcon:
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    _DRAW.get(style, _chip)(p, max(0.0, min(1.0, used_fraction)), _accent(waiting, loaded))
    p.end()
    return QIcon(pix)
