"""System tray icon and right-click menu."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import shiboken6
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import apps
from .client import OrchestratorClient
from .config import ROUTER_KINDS
from .perf import format_live
from .processes import ProcState
from .settings_dialog import SettingsDialog
from .tray_icons import draw_icon, toast_icon, update_icon

log = logging.getLogger(__name__)

GB = 1024**3
TOAST_MS = 8000  # how long a notification shows
SHOW_VRAM_FROM = 50 * 1024**2  # below this a service shows no VRAM figure
# The speed line under a working service: indented, an arrow instead of the state dot, and
# disabled (drawn grey, not clickable), so it reads as a detail of the service above it rather
# than as another service. Fonts do not reach the exported (DBus) tray menu, so text does it.
SPEED_PREFIX = "\u2003\u2003↳ "

STATE_LABELS = {
    ProcState.RUNNING: "Running",
    ProcState.EXTERNAL: "Running, started elsewhere",
    ProcState.STARTING: "Starting…",
    ProcState.STOPPING: "Stopping…",
    ProcState.STOPPED: "Stopped",
    ProcState.UNKNOWN: "…",
}


def _gb(n: int) -> str:
    return f"{n / GB:.1f} GB"


def _vram_text(s: dict) -> str:
    """What a service holds on the GPU: everything its processes use, also with no model loaded
    (a CUDA context alone is ~0.4 GB, which only stopping the process frees)."""
    usage = s.get("usage") or 0
    if usage < SHOW_VRAM_FROM:
        return ""
    return _gb(usage) if s.get("loaded") else f"{_gb(usage)}, no model"


class UpdateBlink:
    """Shows `shown(True)` for SHOW_MS every SHOW_MS + REST_MS while an update is waiting (set(True)). It rests
    first: the notification about the update shows the same icon for TOAST_MS."""

    SHOW_MS = 1000
    REST_MS = 9000

    def __init__(self, shown: Callable[[bool], None]):
        self.on = False  # the update icon is showing now
        self._shown = shown
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._turn)

    def set(self, waiting: bool) -> None:
        if waiting and not self._timer.isActive():
            self._timer.start(self.REST_MS)
        elif not waiting and self._timer.isActive():
            self._timer.stop()
            if self.on:
                self.on = False
                self._shown(False)

    def _turn(self) -> None:
        self.on = not self.on
        self._timer.start(self.SHOW_MS if self.on else self.REST_MS)
        self._shown(self.on)


class Tray:
    def __init__(self, app: QApplication, orch: OrchestratorClient):
        self.app = app
        self.orch = orch
        self.config = orch.config
        self.menu = QMenu()
        self.menu.aboutToShow.connect(self.rebuild_menu)
        # Submenus of the current menu. clear() removes only their actions, so each rebuild
        # deletes the previous ones; otherwise they pile up as children of self.menu.
        self._submenus: list[QMenu] = []
        # Service id -> its speed line, updated in place (a rebuild would close open submenus).
        self._speed_actions: dict[str, QAction] = {}
        self.icon = QSystemTrayIcon()
        self.icon.setContextMenu(self.menu)
        self.icon.activated.connect(self._activated)
        self._signature = None
        self._settings: SettingsDialog | None = None
        self._usage_icon = QIcon()  # the one that shows the VRAM in use
        self._blink = UpdateBlink(lambda _on: self._show_icon())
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
        if self._settings is None:  # follow the config (it may change on disk, or remotely)
            self.config = self.orch.config
        style = self.config.general.tray_icon
        self._usage_icon = draw_icon(used / gpu["total"] if gpu["total"] else 0, waiting, loaded, style)
        self._blink.set(self.orch.update.available)
        self._show_icon()
        self.icon.setToolTip(self._tooltip(status))

        for event in self.orch.drain_events():
            self.icon.showMessage("VRAM Orchestrator", event.message, toast_icon(event.level), TOAST_MS)

        # Rebuild the menu when something visible changed (the exported DBus menu updates live).
        signature = json.dumps(
            [
                [s["id"], s["state"], s.get("address"), s.get("loaded"), s.get("unload"), s.get("unload_held"), s.get("busy"), s.get("stuck"),
                 round(s.get("held", 0) / GB, 1), round(s.get("usage", 0) / GB, 1)]
                for s in status["services"]
            ]
            + [[q["service"], q["forced"]] for q in status["queue"]]
            + [round(used / GB, 1)]
            + [status.get("compositor")]
            + [[s["id"] for s in status["services"] if self._speed_text(s)]]
        )
        if signature != self._signature:
            self._signature = signature
            self.rebuild_menu(status)
        else:
            for s in status["services"]:
                act = self._speed_actions.get(s["id"])
                text = self._speed_text(s)
                if act is not None and text and shiboken6.isValid(act) and act.text() != SPEED_PREFIX + text:
                    act.setText(SPEED_PREFIX + text)

    def _show_icon(self) -> None:
        self.icon.setIcon(update_icon() if self._blink.on else self._usage_icon)

    def _speed_text(self, s: dict) -> str:
        live = s.get("live")
        if not live or not s.get("busy", True):
            return ""
        return format_live(live, self.config.general.speed_as_seconds)

    def _tooltip(self, status: dict) -> str:
        gpu = status["gpu"]
        lines = []
        if remote := status.get("remote"):
            lines.append(f"VRAM Orchestrator on {remote['host']}")
            if not remote["connected"]:
                lines.append(f"Not connected: {remote['error']}")
        if gpu["available"]:
            lines.append(f"VRAM {_gb(gpu['total'] - gpu['free'])} / {_gb(gpu['total'])} used")
        else:
            lines.append("GPU monitoring unavailable")
        for s in status["services"]:
            if vram := _vram_text(s):
                line = f"{s['name']}: {vram}"
                if speed := self._speed_text(s):
                    line += f", {speed}"
                lines.append(line)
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
        for old in self._submenus:
            old.deleteLater()  # later: one of them may be open while the refresh rebuilds
        self._submenus = []
        gpu = status["gpu"]
        remote = status.get("remote")
        if remote:
            m.addAction(f"On {remote['host']}" + ("" if remote["connected"] else " — not connected, retrying…")
                        ).setEnabled(False)
        if gpu["available"]:
            header = f"{gpu['name']}: {_gb(gpu['total'] - gpu['free'])} / {_gb(gpu['total'])} used"
        else:
            header = "GPU monitoring unavailable"
        m.addAction(header).setEnabled(False)
        for q in status["queue"]:
            label = f"⏳ {q['service']} waiting for {_gb(q['bytes'])} ({q['waiting']:.0f}s)"
            m.addAction(label + (" — forced" if q["forced"] else "")).setEnabled(False)
        m.addSeparator()

        self._speed_actions = {}
        for s in status["services"]:
            self._submenus.append(self._service_menu(s))
            m.addMenu(self._submenus[-1])
            if speed := self._speed_text(s):
                act = m.addAction(SPEED_PREFIX + speed)
                act.setEnabled(False)
                self._speed_actions[s["id"]] = act

        if status.get("compositor") is not None:
            m.addSeparator()
            self._submenus.append(self._compositor_menu(status["compositor"]))
            m.addMenu(self._submenus[-1])

        m.addSeparator()
        m.addAction("Settings…", self.open_settings)
        m.addAction(f"Quit ({remote['host']} keeps running)" if remote else "Quit", self.app.quit)

    def _service_menu(self, s: dict) -> QMenu:
        up = s["state"] not in (ProcState.STOPPED, ProcState.UNKNOWN)
        dot = "●" if up else "○"
        state = STATE_LABELS.get(s["state"], s["state"])
        if s.get("on_demand") and s["state"] == ProcState.STOPPED:
            state = "Asleep, starts on demand"
        if s.get("address"):
            state += f" ({s['address']})"
        title = f"{dot} {s['name']} — {state}"
        if vram := _vram_text(s):
            title += f" · {vram}"
        if s.get("unload_held"):
            title += " · unloads after its follow-up requests"
        elif s.get("unload"):
            title += " · unloading"
        sub = QMenu(title, self.menu)
        sid = s["id"]

        if s["url"]:
            url = self._browser_url(s["url"])
            sub.addAction("Open in browser", lambda u=url: QDesktopServices.openUrl(QUrl(u))).setEnabled(up)
        sub.addAction("Start", lambda: self.orch.in_background("start_service", sid)).setEnabled(not up)
        sub.addAction("Restart", lambda: self.orch.in_background("restart_service", sid)).setEnabled(
            up and s["state"] != ProcState.STOPPING
        )
        sub.addAction("Stop", lambda: self.orch.in_background("stop_service", sid)).setEnabled(
            up and s["state"] != ProcState.STOPPING
        )
        if s["state"] == ProcState.STOPPING or s.get("stuck"):
            sub.addAction("Force stop (kill)", lambda: self.orch.in_background("kill_service", sid))

        if "loaded" in s:  # memory-managed service
            sub.addSeparator()
            loaded = s.get("loaded")
            sub.addAction(
                "Unload model (after current job)", lambda: self.orch.in_background("unload", sid, False)
            ).setEnabled(up and loaded and s.get("unload") is None)
            sub.addAction("Force unload now", lambda: self.orch.in_background("unload", sid, True)).setEnabled(
                up and loaded
            )
            if s["kind"] in ROUTER_KINDS:
                models_menu = sub.addMenu("Force load model")
                models = self.orch.models(sid) if up else []
                current = set(s.get("detail", {}).get("loaded", []))
                for model in models:
                    act = models_menu.addAction(
                        model, lambda mdl=model: self.orch.in_background("force_load", sid, mdl)
                    )
                    act.setCheckable(True)
                    act.setChecked(model in current)
                models_menu.setEnabled(bool(models))
            else:
                act = sub.addAction(
                    "Force load next request (jump the queue)",
                    lambda: self.orch.in_background("force_load", sid, None),
                )
                act.setEnabled(up)
                act.setCheckable(True)
                act.setChecked(bool(s.get("priority_next")))

        sub.addSeparator()
        sub.addAction("Show log", lambda: self._show_log(sid))
        return sub

    def _browser_url(self, url: str) -> str:
        """A service on another machine: its loopback address means that machine, not this one."""
        host = self.orch.browser_host
        if not host:
            return url
        u = QUrl(url)
        if u.host() in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
            u.setHost(host)
        return u.toString()

    def _show_log(self, sid: str) -> None:
        """Settings → Logs on this service, or the log viewer chosen in Settings → General."""
        g = self.config.general
        if not g.log_viewer:
            self.open_settings(logs=sid)
            return
        try:
            path = self.orch.log_file(sid)  # a copy, when the log is on another machine
            if g.log_viewer == "custom":
                apps.open_with(path, command=g.log_viewer_command)
            else:
                apps.open_with(path, app_id=g.log_viewer)
        except Exception as e:  # noqa: BLE001 - a lost connection, a missing file, a missing program
            self.icon.showMessage("VRAM Orchestrator", f"Could not open the log: {e}", QSystemTrayIcon.Warning, 8000)

    def _compositor_menu(self, c: dict) -> QMenu:
        if c["switching"]:
            title = f"Compositing: switching to {c['switching']} GPU…"
        elif c["label"]:
            title = f"Compositing on: {c['label']}"
        else:
            title = "Compositing GPU: unknown"
        sub = QMenu(title, self.menu)
        if c["error"]:
            sub.addAction(c["error"]).setEnabled(False)
        for g in c["gpus"]:
            # The plugin's own words for the two kinds; a PCI address only if it cannot tell them apart.
            target = ("integrated" if g["integrated"] else "discrete") if len(c["gpus"]) == 2 else g["pci"]
            act = sub.addAction(g["label"], lambda t=target: self.orch.in_background("switch_compositor", t))
            act.setCheckable(True)
            act.setChecked(g["pci"] == c["current"])
            act.setEnabled(not c["switching"] and g["pci"] != c["current"])
        if not c["gpus"] and not c["error"]:
            sub.addAction("Reading kwin-gpu status…").setEnabled(False)
        return sub

    def close(self) -> None:
        """Delete the tray's Qt objects now, children before parents, while QApplication still
        exists. Left to the interpreter's exit, PySide deletes them in no particular order and
        can delete a submenu its parent menu already deleted (a crash in ~QObject)."""
        self.timer.stop()
        if self._settings is not None:
            self._settings.leave()
        self.icon.hide()
        self.icon.setContextMenu(None)
        # findChildren lists a parent before its children; reversed, each goes before its parent.
        for obj in [*reversed(self.menu.findChildren(QMenu)), self.menu, self.icon, self.timer]:
            if shiboken6.isValid(obj):
                shiboken6.delete(obj)
        self._submenus = []

    # ----- settings ---------------------------------------------------------------------

    def open_settings(self, logs: str | None = None) -> None:
        """Settings; with `logs`, on the Logs tab showing that service's log."""
        if self._settings is not None:
            if logs is not None:
                self._settings.show_logs(logs)
            self._settings.raise_()
            self._settings.activateWindow()
            return
        try:
            dialog = self._settings = SettingsDialog(self.config, self.orch)
        except Exception as e:  # noqa: BLE001 - say so, instead of a click that does nothing
            log.exception("Settings could not open")
            self.icon.showMessage("VRAM Orchestrator", f"Settings could not open: {e} (details in the log)",
                                  QSystemTrayIcon.Critical, 8000)
            return
        if logs is not None:
            dialog.show_logs(logs)
        try:
            dialog.exec()  # Save applies the settings itself (and says if it could not)
        finally:
            self._settings = None
            self.config = self.orch.config
            self._signature = None
            # Delete it now. Its signal handlers refer back to it, so dropping the reference
            # does not free it; left to the interpreter's exit, PySide deletes the dialog and
            # its child widgets in no fixed order and crashes (SIGBUS in ~QObject).
            shiboken6.delete(dialog)
