"""System tray icon and right-click menu."""

from __future__ import annotations

import json
import threading

from PySide6.QtCore import QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from .config import Config
from .orchestrator import Orchestrator
from .settings_dialog import SettingsDialog

GB = 1024**3

STATE_LABELS = {
    "running": "running",
    "external": "running (started elsewhere)",
    "starting": "starting…",
    "stopping": "stopping…",
    "stopped": "stopped",
    "unknown": "…",
}


def _gb(n: int) -> str:
    return f"{n / GB:.1f} GB"


def _in_background(fn, *args) -> None:
    threading.Thread(target=fn, args=args, daemon=True).start()


def draw_icon(used_fraction: float, waiting: bool, loaded: bool) -> QIcon:
    size = 64
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    accent = QColor("#e0a030") if waiting else QColor("#8fd16a") if loaded else QColor("#9aa3b2")
    # chip body
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#2b2f36"))
    p.drawRoundedRect(QRectF(6, 6, 52, 52), 8, 8)
    # pins
    p.setBrush(accent)
    for i in (16, 28, 40):
        p.drawRect(QRectF(i, 0, 6, 6))
        p.drawRect(QRectF(i, 58, 6, 6))
    # VRAM fill gauge
    p.setBrush(QColor("#4a5160"))
    p.drawRoundedRect(QRectF(14, 14, 36, 36), 4, 4)
    fill = max(0.0, min(1.0, used_fraction)) * 36
    p.setBrush(accent)
    p.drawRoundedRect(QRectF(14, 50 - fill, 36, fill), 4, 4)
    p.end()
    return QIcon(pix)


class Tray:
    def __init__(self, app: QApplication, orch: Orchestrator, config: Config, on_config_saved):
        self.app = app
        self.orch = orch
        self.config = config
        self.on_config_saved = on_config_saved
        self.menu = QMenu()
        self.menu.aboutToShow.connect(self.rebuild_menu)
        self.icon = QSystemTrayIcon()
        self.icon.setContextMenu(self.menu)
        self.icon.activated.connect(self._activated)
        self._signature = None
        self._settings: SettingsDialog | None = None
        self.refresh()
        self.icon.show()

        self.timer = QTimer()
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1500)

    # ----- periodic refresh ----------------------------------------------------------

    def refresh(self) -> None:
        status = self.orch.status()
        gpu = status["gpu"]
        used = gpu["total"] - gpu["free"] if gpu["available"] else 0
        waiting = bool(status["queue"])
        loaded = any(s.get("loaded") for s in status["services"])
        self.icon.setIcon(draw_icon(used / gpu["total"] if gpu["total"] else 0, waiting, loaded))
        self.icon.setToolTip(self._tooltip(status))

        for event in self.orch.drain_events():
            icon = QSystemTrayIcon.Critical if event.level == "error" else QSystemTrayIcon.Warning
            self.icon.showMessage("VRAM Orchestrator", event.message, icon, 8000)

        # Rebuild the menu when something visible changed (the exported DBus menu updates live).
        signature = json.dumps(
            [
                [s["id"], s["state"], s.get("loaded"), s.get("unload"), s.get("busy"), s.get("stuck"),
                 round(s.get("held", 0) / GB, 1)]
                for s in status["services"]
            ]
            + [[q["service"], q["forced"]] for q in status["queue"]]
            + [round(used / GB, 1)]
        )
        if signature != self._signature:
            self._signature = signature
            self.rebuild_menu(status)

    def _tooltip(self, status: dict) -> str:
        gpu = status["gpu"]
        lines = []
        if gpu["available"]:
            lines.append(f"VRAM {_gb(gpu['total'] - gpu['free'])} / {_gb(gpu['total'])} used")
        else:
            lines.append("GPU monitoring unavailable")
        for s in status["services"]:
            if s.get("loaded"):
                lines.append(f"{s['name']}: {_gb(s['held'])} loaded")
        for q in status["queue"]:
            lines.append(f"waiting: {q['service']} ({_gb(q['bytes'])}, {q['waiting']:.0f}s)")
        return "\n".join(lines)

    def _activated(self, reason) -> None:
        if reason == QSystemTrayIcon.Trigger:
            self.menu.popup(self.icon.geometry().center())

    # ----- menu -------------------------------------------------------------------------

    def rebuild_menu(self, status: dict | None = None) -> None:
        status = status or self.orch.status()
        m = self.menu
        m.clear()
        gpu = status["gpu"]
        if gpu["available"]:
            header = f"{gpu['name']}: {_gb(gpu['total'] - gpu['free'])} / {_gb(gpu['total'])} used"
        else:
            header = "GPU monitoring unavailable"
        m.addAction(header).setEnabled(False)
        for q in status["queue"]:
            label = f"⏳ {q['service']} waiting for {_gb(q['bytes'])} ({q['waiting']:.0f}s)"
            m.addAction(label + (" — forced" if q["forced"] else "")).setEnabled(False)
        m.addSeparator()

        for s in status["services"]:
            m.addMenu(self._service_menu(s))

        m.addSeparator()
        m.addAction("Settings…", self.open_settings)
        m.addAction("Quit", self.app.quit)

    def _service_menu(self, s: dict) -> QMenu:
        up = s["state"] not in ("stopped", "unknown")
        dot = "●" if up else "○"
        state = STATE_LABELS.get(s["state"], s["state"])
        if s.get("on_demand") and s["state"] == "stopped":
            state = f"asleep, starts on demand ({s['on_demand']})"
        title = f"{dot} {s['name']} — {state}"
        if s.get("loaded"):
            title += f" · {_gb(s['held'])}"
        if s.get("unload"):
            title += " · unloading"
        sub = QMenu(title, self.menu)
        sid = s["id"]

        if s["url"]:
            sub.addAction("Open in browser", lambda u=s["url"]: QDesktopServices.openUrl(QUrl(u))).setEnabled(up)
        sub.addAction("Start", lambda: self._run(self.orch.start_service, sid)).setEnabled(not up)
        sub.addAction("Restart", lambda: _in_background(self.orch.restart_service, sid)).setEnabled(
            up and s["state"] != "stopping"
        )
        sub.addAction("Stop", lambda: _in_background(self.orch.stop_service, sid)).setEnabled(
            up and s["state"] != "stopping"
        )
        if s["state"] == "stopping" or s.get("stuck"):
            sub.addAction("Force stop (kill)", lambda: _in_background(self.orch.kill_service, sid))

        if "loaded" in s:  # memory-managed service
            sub.addSeparator()
            loaded = s.get("loaded")
            sub.addAction(
                "Unload model (after current job)", lambda: _in_background(self.orch.unload, sid, False)
            ).setEnabled(up and loaded and s.get("unload") is None)
            sub.addAction("Force unload now", lambda: _in_background(self.orch.unload, sid, True)).setEnabled(
                up and loaded
            )
            if s["kind"] == "llamacpp":
                models_menu = sub.addMenu("Force load model")
                models = self.orch.models(sid) if up else []
                current = set(s.get("detail", {}).get("loaded", []))
                for model in models:
                    act = models_menu.addAction(
                        model, lambda mdl=model: _in_background(self.orch.force_load, sid, mdl)
                    )
                    act.setCheckable(True)
                    act.setChecked(model in current)
                models_menu.setEnabled(bool(models))
            else:
                act = sub.addAction(
                    "Force load next request (jump the queue)",
                    lambda: _in_background(self.orch.force_load, sid, None),
                )
                act.setEnabled(up)
                act.setCheckable(True)
                act.setChecked(bool(s.get("priority_next")))

        sub.addSeparator()
        sub.addAction("Show log", lambda p=s["log"]: QDesktopServices.openUrl(QUrl.fromLocalFile(p)))
        return sub

    def _run(self, fn, *args) -> None:
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001 - show any launch failure to the user
            self.icon.showMessage("VRAM Orchestrator", str(e), QSystemTrayIcon.Critical, 8000)
        self._signature = None

    # ----- settings ---------------------------------------------------------------------

    def open_settings(self) -> None:
        if self._settings is not None:
            self._settings.raise_()
            self._settings.activateWindow()
            return
        self._settings = SettingsDialog(self.config, self.orch)
        if self._settings.exec():
            self.config = self._settings.config
            self.on_config_saved(self.config)
            self._signature = None
        self._settings = None
