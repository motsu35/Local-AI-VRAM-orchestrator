"""Settings dialog: general options, services, llama.cpp / Strata presets, GPU processes and performance."""

from __future__ import annotations

import copy
import re
import shlex

from PySide6.QtCore import QSize
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import apps, compositor, desktop
from .client import OrchestratorClient
from .config import KINDS, Config, Expansion, ServiceConfig, ServiceKind, expand_text
from .control import Feature
from .expanded_edit import ExpandedView
from .gpu_tab import GpuProcessesTab
from .logs_tab import LogsTab
from .perf_tab import PerformanceTab
from .presets_tab import LlamaPresetsTab
from .strata_tab import StrataPresetsTab

KIND_LABELS = {
    ServiceKind.LLAMACPP: "llama.cpp (router mode)",
    ServiceKind.POLYSTRATA: "PolyStrata (--switch-on-request --lazy)",
    ServiceKind.COMFYUI: "ComfyUI",
    ServiceKind.INVOKEAI: "InvokeAI",
    ServiceKind.FORGE: "Forge / Forge Neo",
    ServiceKind.GENERIC: "Generic (start/stop only)",
}


class SettingsDialog(QDialog):
    def __init__(self, config: Config, orch: OrchestratorClient | None = None, parent=None):
        """`orch`: the orchestrator these settings are for; None (tests) edits the files alone."""
        super().__init__(parent)
        self.orch = orch
        # The orchestrator runs on this machine (start at login is this machine's), and has a
        # desktop (a headless one has none: no compositor, it always stops its services).
        self.local = orch is None or orch.local
        self.desktop = orch is None or not orch.headless
        title = "VRAM Orchestrator settings"
        self.setWindowTitle(title if self.local else f"{title} — {orch.host}")
        # Large enough for the Performance timeline to be readable; never larger than the screen.
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else None
        self.resize(min(1400, avail.width()) if avail else 1400, min(900, avail.height()) if avail else 900)
        self.config = copy.deepcopy(config)
        self._current: int | None = None

        tabs = QTabWidget()
        tabs.addTab(self._general_tab(), "General")
        tabs.addTab(self._services_tab(), "Services")
        self.presets_tab = LlamaPresetsTab(self.config, orch)
        tabs.addTab(self.presets_tab, "llama.cpp presets")
        self.strata_tab = None
        self.logs_tab = None
        if any(s.kind == ServiceKind.POLYSTRATA for s in self.config.services):
            self.strata_tab = StrataPresetsTab(self.config, orch)
            tabs.addTab(self.strata_tab, "Strata presets")
        if orch is not None:
            tabs.addTab(GpuProcessesTab(orch), "GPU processes")
            tabs.addTab(PerformanceTab(orch, self.speed_seconds.isChecked), "Performance")
            self.logs_tab = LogsTab(orch)
            tabs.addTab(self.logs_tab, "Logs")
        self.tabs = tabs

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        bottom = QHBoxLayout()
        self.worker_restart = self.worker_stop = None
        if self._offers(Feature.WORKER):  # a headless worker on another machine
            self.worker_restart = QPushButton("Reload worker process")
            self.worker_restart.setToolTip(
                f"Restart the orchestrator on {orch.host}: its services stop and start again as set "
                "(those set to start with it). Settings closes; the tray reconnects by itself."
            )
            self.worker_restart.clicked.connect(self._restart_worker)
            self.worker_stop = QPushButton("Stop worker process")
            self.worker_stop.setToolTip(f"Stop the orchestrator on {orch.host}, and its services.")
            self.worker_stop.clicked.connect(self._stop_worker)
            bottom.addWidget(self.worker_restart)
            bottom.addWidget(self.worker_stop)
        bottom.addStretch(1)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)

    def _expand(self, how: Expansion, text: str) -> str:
        """`text` as the orchestrator expands it (its variables, on its machine)."""
        if "$" not in text and "~" not in text:
            return text
        if self.orch is None:
            return expand_text(text, how)
        return self.orch.expand_texts([[how, text]])[0]

    def _offers(self, feature: Feature) -> bool:
        if self.orch is not None:
            return self.orch.supports(feature)
        return feature is Feature.COMPOSITOR and compositor.available()

    def _restart_worker(self) -> None:
        try:
            self.orch.restart_worker()
        except Exception as e:  # noqa: BLE001 - a lost connection, a refusal
            QMessageBox.warning(self, "Reload worker process", f"Could not reload the worker on {self.orch.host}:\n{e}")
            return
        self.reject()

    def _stop_worker(self) -> None:
        answer = QMessageBox.question(
            self, "Stop worker process",
            f"Stop the VRAM Orchestrator on {self.orch.host}, and the services it runs?\n\n"
            "This window can no longer reach it afterwards. To connect again, reboot the remote machine, "
            "or log in to it with ssh and run:\n\n"
            "    systemctl --user start vram-orchestrator.service",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.orch.stop_worker()
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Stop worker process", f"Could not stop the worker on {self.orch.host}:\n{e}")
            return
        self.reject()

    def show_logs(self, sid: str | None = None) -> None:
        """Open on the Logs tab, showing `sid`'s log."""
        if self.logs_tab is None:
            return
        self.tabs.setCurrentWidget(self.logs_tab)
        if sid:
            self.logs_tab.select_source(sid)

    def _benchmarking(self) -> list:
        return [t for t in (self.presets_tab, self.strata_tab) if t is not None and t.benchmark_running()]

    def done(self, result: int) -> None:
        """Closing Settings ends a running benchmark (it puts its result in a tab that goes away)."""
        if running := self._benchmarking():
            answer = QMessageBox.question(
                self, "Benchmark running",
                f"A benchmark of {running[0].benchmark_model()} is running. Stop it and close Settings?",
            )
            if answer != QMessageBox.Yes:
                return
            for tab in running:
                tab.stop_benchmark()
        super().done(result)

    # ----- general --------------------------------------------------------------------

    def _general_tab(self) -> QWidget:
        g = self.config.general
        w = QWidget()
        form = QFormLayout(w)

        self.login = QCheckBox("Start VRAM Orchestrator when I log in")
        self.login.setChecked(desktop.autostart_enabled() and self.local)
        form.addRow(self.login)

        self.stop_on_quit = QCheckBox("Stop all services when quitting the orchestrator")
        self.stop_on_quit.setToolTip(
            "Only the services this orchestrator started. One that was already running when it started\n"
            "(by hand, or by another program) is left running.")
        self.stop_on_quit.setChecked(g.stop_services_on_quit)
        form.addRow(self.stop_on_quit)
        if not self.local:
            desktop_only(self.login, "A headless orchestrator starts with its systemd user service instead "
                                     "(helpers/install_headless_service.sh).")
        if not self._offers(Feature.STOP_ON_QUIT):
            desktop_only(self.stop_on_quit, "A headless orchestrator always stops its services when it stops: "
                                            "they run under its systemd service.")

        self.auto_compositor = QCheckBox("Auto switch compositing GPU")
        self.auto_compositor.setChecked(g.auto_switch_compositor)
        self.auto_compositor.setToolTip(
            "Composite on the integrated GPU while a service marked \"Auto switch to integrated GPU when started\"\n"
            "runs, and on the discrete GPU again once all of them have stopped. Unchecked: never switch\n"
            "automatically, whatever the services say. Uses kwin-gpu (kwin-gpuswitch)."
        )
        form.addRow(self.auto_compositor)

        self.compositor_exit = QCheckBox("Auto switch to dedicated GPU on VRAM Orchestrator exit")
        self.compositor_exit.setChecked(g.compositor_discrete_on_exit)
        self.compositor_exit.setToolTip(
            "When quitting stops services set to switch to the integrated GPU, move compositing back to the\n"
            "dedicated GPU. Unchecked: quitting leaves the compositing GPU as it is, so relaunching is quicker."
        )
        indented = QHBoxLayout()
        indented.setContentsMargins(24, 0, 0, 0)
        indented.addWidget(self.compositor_exit)
        form.addRow(indented)
        self.auto_compositor.toggled.connect(self.compositor_exit.setEnabled)
        self.compositor_exit.setEnabled(g.auto_switch_compositor)
        if not self.desktop:
            for box in (self.auto_compositor, self.compositor_exit):
                desktop_only(box, "A headless orchestrator has no desktop to composite.")
        elif not self._offers(Feature.COMPOSITOR):
            for box in (self.auto_compositor, self.compositor_exit):
                box.setEnabled(False)
                box.setToolTip("kwin-gpu (kwin-gpuswitch) is not installed.")

        self.speed_seconds = QCheckBox("Show generation speed as seconds per step / token (3 sec/step)")
        self.speed_seconds.setChecked(g.speed_as_seconds)
        self.speed_seconds.setToolTip(
            "Unchecked: steps (or tokens) per second, e.g. \"0.15 steps/s\".\n"
            "Checked: seconds per step (or token), e.g. \"6.67 sec/step\"; easier to read for slow generation.\n"
            "Used in the tray menu and the Performance tab."
        )
        form.addRow(self.speed_seconds)

        self.full_logs = QCheckBox("Write the full console output of services to their logs")
        self.full_logs.setChecked(g.full_tool_logs)
        self.full_logs.setToolTip(
            "Unchecked: state/logs/<service>.log keeps only start / stop, errors and whether model loads\n"
            "are gated. Checked: every line the service prints (for debugging; the logs grow quickly)."
        )
        form.addRow(self.full_logs)

        self.margin = _spin(0, 8192, g.safety_margin_mb, " MB")
        form.addRow("VRAM safety margin:", self.margin)

        self.starvation = _spin(0, 3600, g.starvation_seconds, " s")
        self.starvation.setToolTip(
            "Once the first request in the queue has waited this long, smaller requests may no longer skip ahead of it."
        )
        form.addRow("Stop line-skipping after:", self.starvation)

        self.stop_timeout = _spin(5, 600, g.stop_timeout, " s")
        form.addRow("Warn if a service has not stopped after:", self.stop_timeout)

        self.api_port = _spin(1024, 65535, g.api_port, "")
        form.addRow("Plugin API port (restart to apply):", self.api_port)

        self.gpu_index = _spin(0, 16, g.gpu_index, "")
        form.addRow("NVIDIA GPU index (restart to apply):", self.gpu_index)

        # What the tray's Show log opens.
        self.log_viewer = QComboBox()
        self.log_viewer.addItem("VRAM Orchestrator log viewer", "")
        for app in apps.text_editors():
            self.log_viewer.addItem(app.name, app.id)
        if g.log_viewer and g.log_viewer != CUSTOM and self.log_viewer.findData(g.log_viewer) < 0:
            self.log_viewer.addItem(f"{g.log_viewer} (not found)", g.log_viewer)  # keep what was chosen
        self.log_viewer.addItem("Custom", CUSTOM)
        self.log_viewer.setCurrentIndex(max(0, self.log_viewer.findData(g.log_viewer)))
        self.log_viewer.setToolTip(
            "What Show log in the tray menu opens: the Logs tab here, or an application on this desktop "
            "(a copy of the log, when the orchestrator runs on another machine)."
        )
        form.addRow("Log viewer:", self.log_viewer)
        self.log_command = QLineEdit(g.log_viewer_command)
        self.log_command.setPlaceholderText("/usr/bin/kate   (the log file is added at the end)")
        self.log_command.setToolTip("The application that opens the log: its path, or a command with arguments.")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_viewer)
        self.log_command_row = QWidget()
        row = QHBoxLayout(self.log_command_row)
        row.setContentsMargins(24, 0, 0, 0)  # indented under the dropdown
        row.addWidget(QLabel("Application:"))
        row.addWidget(self.log_command, 1)
        row.addWidget(browse)
        form.addRow(self.log_command_row)
        self.log_viewer.currentIndexChanged.connect(self._viewer_changed)
        self._viewer_changed()

        # Below a line: how this machine's orchestrator looks in the tray.
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        form.addRow(line)
        from .tray import ICON_STYLES, draw_icon

        self.tray_icon = QComboBox()
        self.tray_icon.setIconSize(QSize(24, 24))
        for style, label in ICON_STYLES.items():
            self.tray_icon.addItem(draw_icon(0.6, False, True, style), label, style)
        self.tray_icon.setCurrentIndex(max(0, self.tray_icon.findData(g.tray_icon)))
        self.tray_icon.setToolTip(
            "The tray icon's look; each one fills up as the GPU's memory does. With a local and a remote "
            "orchestrator, give each its own to tell their icons apart."
        )
        form.addRow("Tray icon:", self.tray_icon)
        return w

    def _viewer_changed(self) -> None:
        self.log_command_row.setVisible(self.log_viewer.currentData() == CUSTOM)

    def _browse_viewer(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Log viewer application", "/usr/bin")
        if path:
            self.log_command.setText(shlex.quote(path) if " " in path else path)

    # ----- services -------------------------------------------------------------------

    def _services_tab(self) -> QWidget:
        w = QWidget()
        outer = QHBoxLayout(w)

        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.currentRowChanged.connect(self._select)
        left.addWidget(self.list)
        row = QHBoxLayout()
        add = QPushButton("Add")
        add.clicked.connect(self._add)
        remove = QPushButton("Remove")
        remove.clicked.connect(self._remove)
        self.up = QPushButton("↑")
        self.up.setToolTip("Move up (services appear in the tray menu in this order)")
        self.up.clicked.connect(lambda: self._move(-1))
        self.down = QPushButton("↓")
        self.down.setToolTip("Move down (services appear in the tray menu in this order)")
        self.down.clicked.connect(lambda: self._move(1))
        for b in (self.up, self.down):
            b.setFixedWidth(36)
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch()
        row.addWidget(self.up)
        row.addWidget(self.down)
        left.addLayout(row)
        outer.addLayout(left, 1)

        form_w = QWidget()
        form = QFormLayout(form_w)
        self.f_enabled = QCheckBox("Enabled")
        self.f_name = QLineEdit()
        self.f_id = QLineEdit()
        self.f_id.setToolTip("Identifier plugins use to talk to the orchestrator (VRAM_ORCH_SERVICE).")
        self.f_kind = QComboBox()
        for kind in KINDS:
            self.f_kind.addItem(KIND_LABELS[kind], kind)
        self.f_command = QPlainTextEdit()
        self.f_command.setFixedHeight(70)
        self.f_cwd = QLineEdit()
        self.f_env = QPlainTextEdit()
        self.f_env.setPlaceholderText("KEY=value, one per line. $VARS and ~ are expanded.")
        self.f_env.setFixedHeight(80)
        self.f_url = QLineEdit()
        self.f_listen = QLineEdit()
        self.f_listen.setPlaceholderText(
            "e.g. 127.0.0.1:3000 (0.0.0.0:3000 opens it to your network) — leave empty to start/stop manually"
        )
        self.f_listen.setToolTip(
            "The orchestrator listens on this address and starts the service when something connects,\n"
            "forwarding to the port in URL (the service's internal port). Stopped again after the idle timeout."
        )
        self.f_idle = _spin(0, 86400, 0, " s")
        self.f_idle.setToolTip(
            "Memory-managed services unload their models after this long without work.\n"
            "On-demand services are stopped after this long without traffic."
        )
        self.f_idle.setSpecialValueText("never")
        self.f_autostart = QCheckBox("Start together with the orchestrator")
        self.f_compositor = QCheckBox("Auto switch to integrated GPU when started")
        self.f_compositor.setToolTip(
            "While this service runs (model loaded or not), KWin composites on the integrated GPU.\n"
            "Once every service with this setting has stopped, it goes back to the discrete GPU.\n"
            "Needs \"Auto switch compositing GPU\" on the General tab."
        )
        self.f_compositor.setEnabled(self._offers(Feature.COMPOSITOR))
        if not self.desktop:
            desktop_only(self.f_compositor, "A headless orchestrator has no desktop to composite.")

        # Shown expanded while not being edited, as this orchestrator expands them.
        self.x_command = ExpandedView(self.f_command, lambda t: self._expand(Expansion.COMMAND, t))
        self.x_cwd = ExpandedView(self.f_cwd, lambda t: self._expand(Expansion.PATH, t))
        self.x_env = ExpandedView(self.f_env, lambda t: self._expand(Expansion.ENV, t))

        form.addRow(self.f_enabled)
        form.addRow("Name:", self.f_name)
        form.addRow("ID:", self.f_id)
        form.addRow("Type:", self.f_kind)
        form.addRow("Command:", self.f_command)
        form.addRow("Working directory:", self.f_cwd)
        form.addRow("Environment:", self.f_env)
        form.addRow("URL:", self.f_url)
        form.addRow("Start on demand at:", self.f_listen)
        form.addRow("Idle timeout:", self.f_idle)
        form.addRow(self.f_autostart)
        form.addRow(self.f_compositor)
        hint = QLabel("Stopping a service sends SIGTERM to its process group; nothing is force-killed unless you choose Force stop.")
        hint.setWordWrap(True)
        form.addRow(hint)
        outer.addWidget(form_w, 2)

        for svc in self.config.services:
            self.list.addItem(svc.name)
        if self.config.services:
            self.list.setCurrentRow(0)
        self._update_move_buttons()
        return w

    def _update_move_buttons(self) -> None:
        row = self.list.currentRow()
        self.up.setEnabled(row > 0)
        self.down.setEnabled(0 <= row < self.list.count() - 1)

    def _move(self, delta: int) -> None:
        """Swap the selected service with its neighbour; the tray menu follows this order."""
        row = self.list.currentRow()
        new = row + delta
        if row < 0 or not 0 <= new < len(self.config.services):
            return
        if not self._store_current():
            return
        services = self.config.services
        services[row], services[new] = services[new], services[row]
        self.list.blockSignals(True)
        self.list.insertItem(new, self.list.takeItem(row))
        self.list.setCurrentRow(new)
        self.list.blockSignals(False)
        self._current = new  # the form still shows the same service, now at its new row
        self._update_move_buttons()

    def _store_current(self) -> bool:
        if self._current is None or self._current >= len(self.config.services):
            return True
        svc = self.config.services[self._current]
        sid = self.f_id.text().strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", sid):
            QMessageBox.warning(self, "Invalid ID", "Service IDs use lowercase letters, digits, '-' and '_'.")
            return False
        listen = self.f_listen.text().strip()
        if listen:
            from .proxy import parse_listen

            try:
                _host, listen_port = parse_listen(listen)
            except ValueError:
                QMessageBox.warning(self, "Invalid address", "On-demand address must look like host:port.")
                return False
            if listen_port == ServiceConfig(id="x", name="x", url=self.f_url.text().strip()).port():
                QMessageBox.warning(
                    self, "Port clash", "The on-demand port must differ from the service's own port in URL."
                )
                return False
        svc.enabled = self.f_enabled.isChecked()
        svc.name = self.f_name.text().strip() or sid
        svc.id = sid
        svc.kind = self.f_kind.currentData()
        svc.command = " ".join(line.strip() for line in self.x_command.raw().splitlines() if line.strip())
        svc.cwd = self.x_cwd.raw().strip()
        svc.env = _parse_env(self.x_env.raw())
        svc.url = self.f_url.text().strip()
        svc.listen = listen
        svc.idle_timeout = self.f_idle.value()
        svc.autostart = self.f_autostart.isChecked()
        svc.switch_compositor = self.f_compositor.isChecked()
        self.list.item(self._current).setText(svc.name)
        return True

    def _select(self, row: int) -> None:
        self._update_move_buttons()
        if row == self._current:
            return
        if not self._store_current():
            self.list.blockSignals(True)
            self.list.setCurrentRow(self._current)
            self.list.blockSignals(False)
            return
        self._current = row
        if row < 0:
            return
        svc = self.config.services[row]
        self.f_enabled.setChecked(svc.enabled)
        self.f_name.setText(svc.name)
        self.f_id.setText(svc.id)
        self.f_kind.setCurrentIndex(max(0, self.f_kind.findData(svc.kind)))
        self.x_command.set_raw(svc.command)
        self.x_cwd.set_raw(svc.cwd)
        self.x_env.set_raw("\n".join(f"{k}={v}" for k, v in svc.env.items()))
        self.f_url.setText(svc.url)
        self.f_listen.setText(svc.listen)
        self.f_idle.setValue(svc.idle_timeout)
        self.f_autostart.setChecked(svc.autostart)
        self.f_compositor.setChecked(svc.switch_compositor)

    def _add(self) -> None:
        if not self._store_current():
            return
        n = len(self.config.services) + 1
        self.config.services.append(ServiceConfig(id=f"service{n}", name=f"New service {n}"))
        self.list.addItem(f"New service {n}")
        self.list.setCurrentRow(len(self.config.services) - 1)

    def _remove(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        self._current = None
        del self.config.services[row]
        self.list.takeItem(row)
        self._update_move_buttons()

    def _accept(self) -> None:
        if not self._store_current():
            return
        ids = [s.id for s in self.config.services]
        if len(ids) != len(set(ids)):
            QMessageBox.warning(self, "Duplicate IDs", "Every service needs a unique ID.")
            return
        g = self.config.general
        g.safety_margin_mb = self.margin.value()
        g.starvation_seconds = self.starvation.value()
        g.stop_timeout = self.stop_timeout.value()
        g.api_port = self.api_port.value()
        g.gpu_index = self.gpu_index.value()
        g.stop_services_on_quit = self.stop_on_quit.isChecked()
        g.auto_switch_compositor = self.auto_compositor.isChecked()
        g.compositor_discrete_on_exit = self.compositor_exit.isChecked()
        g.speed_as_seconds = self.speed_seconds.isChecked()
        g.full_tool_logs = self.full_logs.isChecked()
        g.tray_icon = self.tray_icon.currentData() or "chip"
        g.log_viewer = self.log_viewer.currentData() or ""
        g.log_viewer_command = self.log_command.text().strip()
        if g.log_viewer == CUSTOM and not g.log_viewer_command:
            QMessageBox.warning(self, "Log viewer", "Give the application for the custom log viewer.")
            return
        if self.presets_tab.has_changes() and not self.presets_tab.save():
            return
        if self.strata_tab is not None and self.strata_tab.has_changes() and not self.strata_tab.save():
            return
        if self.local:
            desktop.set_autostart(self.login.isChecked())
        self.accept()


DESKTOP_ONLY = "This feature is intended for desktop use only."
CUSTOM = "custom"  # GlobalConfig.log_viewer: the command in log_viewer_command


def desktop_only(widget: QWidget, why: str = "") -> None:
    """Gray out a setting that means nothing for an orchestrator on another machine."""
    widget.setEnabled(False)
    widget.setToolTip(DESKTOP_ONLY + (f"\n{why}" if why else ""))


def _spin(lo: int, hi: int, value: int, suffix: str) -> QSpinBox:
    s = QSpinBox()
    s.setRange(lo, hi)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


def _parse_env(text: str) -> dict[str, str]:
    env = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip()
    return env
