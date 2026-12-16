"""Settings → Logs → Network view: a live flowchart of the configured services. From left to right:
whoever sends requests, the orchestrator's listeners in front of a service (its VRAM gate proxy, its
on-demand address), the service. What listens is asked of the orchestrator while the view shows
(network_map.py reads the machine's sockets); this only draws it.

Each service has a lane per way to it, the direct one last; its block spans them.
"""

from __future__ import annotations

import html
import time
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QToolTip, QVBoxLayout, QWidget

from .form_tools import CHANGED_COLOR, ERROR_COLOR, SAVED_COLOR, rich_label
from .gui_calls import Calls
from .network_map import Listen, NetNode, NetService

REFRESH_MS = 1000
IDLE_COLOR = "#8a8f98"
COLORS = {Listen.YES: SAVED_COLOR, Listen.SOON: CHANGED_COLOR, Listen.NO: IDLE_COLOR, Listen.PROBLEM: ERROR_COLOR}
# An arrow a request can take now: to an address only this machine reaches, or to one on a network interface.
LOCAL_COLOR, NETWORK_COLOR = SAVED_COLOR, "#9b59d0"
ARROWS = ((LOCAL_COLOR, "this machine only"), (NETWORK_COLOR, "open to your network"))
LEGEND = ((Listen.YES, "listening"), (Listen.SOON, "starting, or asleep until it is needed"),
          (Listen.NO, "not listening"), (Listen.PROBLEM, "needs a look"))

MARGIN = 16.0
GAP = 14.0  # between services
PAD = 9.0  # inside a block
LEAST_WIDTH = 760


@dataclass
class _Block:
    rect: QRectF
    title: str
    node: NetNode
    service: NetService
    what: str  # for the tooltip


@dataclass
class _Arrow:
    start: QPointF
    end: QPointF
    live: bool  # a request can go this way now
    color: str
    label: str = ""
    busy: bool = False  # connections are open


def node_lines(node: NetNode) -> list[str]:
    """What a block says under its title."""
    lines = [", ".join(node.addresses) or "no address"]
    if node.state == Listen.YES:
        lines.append("listening, open to your network" if node.open else "listening, this machine only")
    if node.note:
        lines.append(node.note)
    elif node.state == Listen.NO:
        lines.append("not listening")
    if node.connections:
        lines.append(f"{node.connections} connection{'s' if node.connections != 1 else ''} open")
    return lines


class NetworkDiagram(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.services: list[NetService] = []
        self.blocks: list[_Block] = []
        self.arrows: list[_Arrow] = []
        self._clients = QRectF()
        self.setMouseTracking(True)
        self.setMinimumWidth(LEAST_WIDTH)

    def show_services(self, services: list[NetService]) -> None:
        if services != self.services:
            self.services = services
            self._arrange()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.PaletteChange):
            self._arrange()

    # ----- where everything goes -----------------------------------------------------------------

    def _height_of(self, node: NetNode) -> float:
        return 2 * PAD + QFontMetricsF(self.font()).lineSpacing() * (1 + len(node_lines(node)))

    def _arrange(self) -> None:
        line = QFontMetricsF(self.font()).lineSpacing()
        width = max(self.width(), LEAST_WIDTH) - 2 * MARGIN
        clients_w = QFontMetricsF(self.font()).horizontalAdvance("Your tools") + 4 * PAD
        block_w = (width - clients_w) * 0.35
        gaps = (width - clients_w - 2 * block_w) / 2
        proxy_x, service_x = MARGIN + clients_w + gaps, MARGIN + width - block_w
        self.blocks, self.arrows = [], []
        y = MARGIN
        for s in self.services:
            lanes = [(title, node, what) for title, node, what in (
                ("VRAM gate proxy", s.gate, "Requests wait here for room in VRAM, then go on to the service."),
                ("Start on demand", s.on_demand, "The first connection here starts the service."),
            ) if node is not None]
            heights = [self._height_of(node) for _t, node, _w in lanes] + [2.2 * line]  # the direct way last
            own = self._height_of(s.service) + (line if s.service.also else 0)
            total = sum(heights) + GAP / 2 * (len(heights) - 1)
            if total < own:
                heights = [h + (own - total) / len(heights) for h in heights]
                total = own
            self.blocks.append(_Block(QRectF(service_x, y, block_w, total), s.name, s.service, s, "The service itself."))
            lane_y = y
            service_up = s.service.state == Listen.YES
            for (title, node, what), h in zip(lanes, heights):
                rect = QRectF(proxy_x, lane_y, block_w, h)
                self.blocks.append(_Block(rect, title, node, s, what))
                mid, up = rect.center().y(), node.state == Listen.YES
                busy = node.connections > 0
                self._arrow(MARGIN + clients_w, proxy_x, mid, up, node, node.open, busy=busy)
                # The proxy's own way on, whatever else the service listens on.
                self._arrow(proxy_x + block_w, service_x, mid, up and service_up, s.service, s.hop_open, busy=busy)
                lane_y += h + GAP / 2
            label = ("directly, past the gate" if s.gate is not None else "directly") if lanes else ""
            self._arrow(MARGIN + clients_w, service_x, lane_y + heights[-1] / 2, service_up, s.service, s.service.open, label)
            y += total + GAP
        bottom = max(y - GAP, MARGIN + 4 * line)
        self._clients = QRectF(MARGIN, MARGIN, clients_w, bottom - MARGIN)
        self.setMinimumHeight(int(bottom + MARGIN))
        self.update()

    def _arrow(self, x1: float, x2: float, y: float, live: bool, to: NetNode, network: bool, label: str = "",
               busy: bool = False) -> None:
        """`network`: the way goes over a network address (else: within this machine)."""
        if live:
            color = NETWORK_COLOR if network else LOCAL_COLOR
        else:
            color = ERROR_COLOR if to.state == Listen.PROBLEM else IDLE_COLOR
        self.arrows.append(_Arrow(QPointF(x1, y), QPointF(x2, y), live, color, label, busy))

    # ----- drawing ----------------------------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        text = self.palette().color(QPalette.WindowText)
        fill = self.palette().color(QPalette.Base)
        if self.services:
            p.setPen(QPen(text, 1))
            p.setBrush(fill)
            p.drawRoundedRect(self._clients, 6, 6)
            p.drawText(self._clients, Qt.AlignCenter, "Your\ntools")
        for a in self.arrows:
            self._paint_arrow(p, a, text)
        for b in self.blocks:
            self._paint_block(p, b, text, fill)
        p.end()

    def _paint_arrow(self, p: QPainter, a: _Arrow, text: QColor) -> None:
        pen = QPen(QColor(a.color), 2.6 if a.busy else 1.4)
        if not a.live:
            pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        tip = a.end - QPointF(1, 0)
        p.drawLine(a.start, tip - QPointF(7, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(a.color))
        p.drawPolygon(QPolygonF([tip, tip + QPointF(-9, -4.5), tip + QPointF(-9, 4.5)]))
        if a.label:
            faint = QColor(text)
            faint.setAlphaF(0.65)
            p.setPen(faint)
            fm = QFontMetricsF(self.font())
            p.drawText(QRectF(a.start.x() + 10, a.start.y() - fm.lineSpacing() - 1, a.end.x() - a.start.x() - 24,
                              fm.lineSpacing()), Qt.AlignCenter, a.label)

    def _paint_block(self, p: QPainter, b: _Block, text: QColor, fill: QColor) -> None:
        state = Listen(b.node.state)
        color = QColor(COLORS[state])
        shape = QPainterPath()
        shape.addRoundedRect(b.rect, 6, 6)
        p.setPen(QPen(color, 1.6, Qt.DashLine if state in (Listen.NO, Listen.SOON) else Qt.SolidLine))
        p.setBrush(fill)
        p.drawPath(shape)
        p.save()
        p.setClipPath(shape)
        p.fillRect(QRectF(b.rect.left(), b.rect.top(), 5, b.rect.height()), color)  # the state, as a bar
        p.restore()
        fm = QFontMetricsF(self.font())
        bold = p.font()
        bold.setBold(True)
        lines = node_lines(b.node) + ([f"also: {', '.join(b.node.also)}"] if b.node.also else [])
        x, w = b.rect.left() + PAD + 5, b.rect.width() - 2 * PAD - 5
        y = b.rect.center().y() - fm.lineSpacing() * (1 + len(lines)) / 2
        for i, line in enumerate([b.title, *lines]):
            p.save()
            if i == 0:
                p.setFont(bold)
            shade = QColor(text)
            if i > 1 or state == Listen.NO:
                shade.setAlphaF(0.65)
            p.setPen(color if state == Listen.PROBLEM and line == b.node.note else shade)
            shown = QFontMetricsF(p.font()).elidedText(line, Qt.ElideRight, w)
            p.drawText(QRectF(x, y + i * fm.lineSpacing(), w, fm.lineSpacing()), Qt.AlignLeft | Qt.AlignVCenter, shown)
            p.restore()

    # ----- the pointer --------------------------------------------------------------------------------

    def tip_at(self, pos: QPointF) -> str:
        """The whole of a block's text, and the process behind it."""
        b = next((b for b in self.blocks if b.rect.contains(pos)), None)
        if b is None:
            return ""
        rows = [f"<b>{html.escape(b.title)}</b>" + ("" if b.node is b.service.service else f" of {html.escape(b.service.name)}"),
                b.what, *(html.escape(line) for line in node_lines(b.node))]
        if b.node.process:
            rows.append(f"Process: {html.escape(b.node.process)}")
        if b.node.also:
            rows.append(f"Its processes also listen on {html.escape(', '.join(b.node.also))}")
        return "<br>".join(rows)

    def mouseMoveEvent(self, event) -> None:
        tip = self.tip_at(event.position())
        if tip:
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()


class NetworkView(QWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.calls = Calls(self)
        self.diagram = NetworkDiagram()
        scroll = QScrollArea()
        scroll.setWidget(self.diagram)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        legend = QHBoxLayout()
        for state, words in LEGEND:
            legend.addWidget(rich_label(f'<span style="color:{COLORS[state]}">■</span> {words}', wrap=False))
            legend.addSpacing(12)
        legend.addSpacing(12)
        for color, words in ARROWS:
            legend.addWidget(rich_label(f'<span style="color:{color}"><b>→</b></span> {words}', wrap=False))
            legend.addSpacing(12)
        legend.addStretch(1)
        self.status = QLabel()
        legend.addWidget(self.status)
        layout = QVBoxLayout(self)
        layout.addLayout(legend)
        layout.addWidget(scroll, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event) -> None:
        self.refresh()
        self.timer.start(REFRESH_MS)
        super().showEvent(event)

    def hideEvent(self, event) -> None:
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        if not self.calls.busy():
            self.calls.start("network", self.orch.network, done=self._show, failed=self._failed)

    def _show(self, services: list[NetService]) -> None:
        self.diagram.show_services(services)
        self.status.setText(f"as of {time.strftime('%H:%M:%S')}" if services else "No services are configured.")

    def _failed(self, error: str) -> None:
        """What is drawn may be out of date: say so rather than let it pass for live."""
        self.status.setText(f"Not up to date: {error}")
