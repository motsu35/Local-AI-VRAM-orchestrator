"""Settings dialog: general options, services, llama.cpp / Strata presets, GPU processes and performance."""

from __future__ import annotations

import copy
import html
import shlex

from PySide6.QtCore import QSize, QTimer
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
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import apps, compositor, desktop
from .client import OrchestratorClient
from .config import Config, Expansion, ServiceKind, expand_text
from .control import Feature, RpcError
from .form_tools import ERROR_COLOR, SAVED_COLOR, desktop_only, on_any_edit, spin
from .gpu_tab import GpuProcessesTab
from .logs_tab import LogsTab
from .perf_tab import PerformanceTab
from .presets_tab import LlamaPresetsTab
from .services_tab import ServicesTab
from .strata_tab import StrataPresetsTab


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

        tabs = QTabWidget()
        self.general = self._general_tab()
        tabs.addTab(self.general, "General")
        self.services = ServicesTab(self.config, self._expand, self._offers, self.desktop, orch)
        tabs.addTab(self.services, "Services")
        self.presets_tab = LlamaPresetsTab(self.config, orch)
        tabs.addTab(self.presets_tab, PRESETS_LABELS["presets_tab"])
        self.strata_tab = None
        self.logs_tab = None
        if self._has_strata():
            self.strata_tab = StrataPresetsTab(self.config, orch)
            tabs.addTab(self.strata_tab, PRESETS_LABELS["strata_tab"])
        # The presets tabs show the files of these services. Once saved services differ, a tab is
        # filled again the next time it is shown (named here until then).
        self._presets_for = copy.deepcopy(self.config.services)
        self._stale_presets: set[str] = set()
        tabs.currentChanged.connect(self._tab_shown)
        if orch is not None:
            tabs.addTab(GpuProcessesTab(orch), "GPU processes")
            tabs.addTab(PerformanceTab(orch, self.speed_seconds.isChecked), "Performance")
            self.logs_tab = LogsTab(orch)
            tabs.addTab(self.logs_tab, "Logs")
        self.tabs = tabs

        # Save keeps the dialog open (and says so); the other button reads Close, or Cancel while
        # there are changes that leaving would lose.
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        self.close_button = buttons.button(QDialogButtonBox.Cancel)
        self.saved_note = QLabel()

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
        bottom.addWidget(self.saved_note)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)

        self._remember_saved()
        self._change_check = QTimer(self)
        self._change_check.setSingleShot(True)
        self._change_check.setInterval(CHANGE_CHECK_MS)
        self._change_check.timeout.connect(self._update_changed)
        for tab in (self.general, self.services, self.presets_tab, self.strata_tab):
            if tab is not None:
                on_any_edit(tab, self._change_check.start)
        self.services.structure_changed.connect(self._change_check.start)
        self._update_changed()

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

    # ----- presets tabs, after the services changed ----------------------------------------

    def _has_strata(self) -> bool:
        return any(s.kind == ServiceKind.POLYSTRATA for s in self.config.services)

    def _services_saved(self) -> None:
        """After a save: if the services changed since the presets tabs were filled, flag them to be
        filled again when shown (the one on screen now), and add or drop the Strata presets tab."""
        if self.config.services == self._presets_for:
            return
        self._presets_for = copy.deepcopy(self.config.services)
        self._stale_presets = {name for name in PRESETS_LABELS if getattr(self, name) is not None}
        if self._has_strata() and self.strata_tab is None:
            self.strata_tab = StrataPresetsTab(self.config, self.orch)
            self.tabs.insertTab(self.tabs.indexOf(self.presets_tab) + 1, self.strata_tab, PRESETS_LABELS["strata_tab"])
            on_any_edit(self.strata_tab, self._change_check.start)
            self._stale_presets.discard("strata_tab")
        elif not self._has_strata() and self.strata_tab is not None and not self.strata_tab.benchmark_running():
            self.tabs.removeTab(self.tabs.indexOf(self.strata_tab))
            self.strata_tab.deleteLater()
            self.strata_tab = None
            self._stale_presets.discard("strata_tab")
        self._tab_shown(self.tabs.currentIndex())

    def _tab_shown(self, index: int) -> None:
        shown = self.tabs.widget(index)
        for name in list(self._stale_presets):
            old = getattr(self, name)
            if old is shown and not old.benchmark_running():  # a running benchmark keeps its tab
                self._refill(name, old)

    def _refill(self, name: str, old) -> None:
        """Put a new presets tab in place of `old`, reading the files of the services as saved."""
        new = type(old)(self.config, self.orch)
        index = self.tabs.indexOf(old)
        self.tabs.blockSignals(True)  # no _tab_shown while the tabs are swapped
        self.tabs.removeTab(index)
        self.tabs.insertTab(index, new, PRESETS_LABELS[name])
        self.tabs.setCurrentIndex(index)
        self.tabs.blockSignals(False)
        setattr(self, name, new)
        on_any_edit(new, self._change_check.start)
        self._stale_presets.discard(name)
        old.deleteLater()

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

        # Before a model switch: wait for the follow-up requests of the service that would unload.
        self.follow_up = QCheckBox("Wait this long for follow-up requests before a model switch:")
        self.follow_up.setChecked(g.follow_up)
        self.follow_up.setToolTip(
            "When a request needs another service's models out of VRAM, wait until that service has gone\n"
            "this long without a request before unloading it. A request in the meantime (an agent's next\n"
            "tool call) keeps its model loaded, so the models are not switched back and forth between\n"
            "every step. The waiting request is told why it waits; Force load skips the wait.\n"
            "Unchecked: unload as soon as the current job is done."
        )
        self.follow_up_seconds = spin(1, 3600, g.follow_up_seconds, " s")
        self.follow_up_cap = QCheckBox("Switch anyway after:")
        self.follow_up_cap.setChecked(g.follow_up_cap)
        self.follow_up_cap.setToolTip(
            "The longest a request waits for another service's follow-up requests, from when it asked.\n"
            "Then the switch happens once that service's current job is done, follow-ups or not.\n"
            "Unchecked: an agent that keeps sending requests keeps its model loaded for as long as it does."
        )
        self.follow_up_cap_seconds = spin(1, 86400, g.follow_up_cap_seconds, " s")
        form.addRow(_row(0, self.follow_up, self.follow_up_seconds))
        form.addRow(_row(24, self.follow_up_cap, self.follow_up_cap_seconds))  # indented under it
        self.follow_up.toggled.connect(self._follow_up_toggled)
        self.follow_up_cap.toggled.connect(self._follow_up_toggled)
        self._follow_up_toggled()

        self.margin = spin(0, 8192, g.safety_margin_mb, " MB")
        form.addRow("VRAM safety margin:", self.margin)

        self.starvation = spin(0, 3600, g.starvation_seconds, " s")
        self.starvation.setToolTip(
            "Once the first request in the queue has waited this long, smaller requests may no longer skip ahead of it."
        )
        form.addRow("Stop line-skipping after:", self.starvation)

        self.stop_timeout = spin(5, 600, g.stop_timeout, " s")
        form.addRow("Warn if a service has not stopped after:", self.stop_timeout)

        self.api_port = spin(1024, 65535, g.api_port, "")
        form.addRow("Plugin API port (restart to apply):", self.api_port)

        self.gpu_index = spin(0, 16, g.gpu_index, "")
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

    def _follow_up_toggled(self) -> None:
        on = self.follow_up.isChecked()
        self.follow_up_seconds.setEnabled(on)
        self.follow_up_cap.setEnabled(on)
        self.follow_up_cap_seconds.setEnabled(on and self.follow_up_cap.isChecked())

    def _viewer_changed(self) -> None:
        self.log_command_row.setVisible(self.log_viewer.currentData() == CUSTOM)

    def _browse_viewer(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Log viewer application", "/usr/bin")
        if path:
            self.log_command.setText(shlex.quote(path) if " " in path else path)

    # ----- saving -----------------------------------------------------------------------

    def _general_into(self, g) -> None:
        g.safety_margin_mb = self.margin.value()
        g.starvation_seconds = self.starvation.value()
        g.follow_up = self.follow_up.isChecked()
        g.follow_up_seconds = self.follow_up_seconds.value()
        g.follow_up_cap = self.follow_up_cap.isChecked()
        g.follow_up_cap_seconds = self.follow_up_cap_seconds.value()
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

    def _shown(self) -> Config:
        """The settings as the dialog shows them now (unchecked), to compare with what was saved."""
        shown = copy.deepcopy(self.config)
        self.services.form_into(shown)
        self._general_into(shown.general)
        return shown

    def _remember_saved(self) -> None:
        self._saved = self._shown()
        self._saved_login = self.login.isChecked()

    def has_changes(self) -> bool:
        return (self._shown() != self._saved or self.login.isChecked() != self._saved_login
                or any(t.has_changes() for t in (self.presets_tab, self.strata_tab) if t is not None))

    def _update_changed(self) -> None:
        """The button that leaves says Cancel while there is something to lose, else Close."""
        changed = self.has_changes()
        self.close_button.setText("Cancel" if changed else "Close")
        if changed:
            self.saved_note.clear()

    def _note(self, text: str, color: str) -> None:
        self.saved_note.setText(f'<span style="color:{color}"><b>{html.escape(text)}</b></span>')

    def _save(self) -> bool:
        """Save every tab and apply the settings; the dialog stays open. False when something is
        wrong (said) or the orchestrator could not take them."""
        if not self.services.store_current():
            return False
        ids = [s.id for s in self.config.services]
        if len(ids) != len(set(ids)):
            QMessageBox.warning(self, "Duplicate IDs", "Every service needs a unique ID.")
            return False
        self._general_into(self.config.general)
        if self.config.general.log_viewer == CUSTOM and not self.config.general.log_viewer_command:
            QMessageBox.warning(self, "Log viewer", "Give the application for the custom log viewer.")
            return False
        if self.presets_tab.has_changes() and not self.presets_tab.save():
            return False
        if self.strata_tab is not None and self.strata_tab.has_changes() and not self.strata_tab.save():
            return False
        if self.local:
            desktop.set_autostart(self.login.isChecked())
        if self.orch is not None:
            try:
                self.orch.apply_config(copy.deepcopy(self.config))  # this dialog goes on editing its own
            except (RpcError, ConnectionError, OSError) as e:
                self._note(f"The settings were not saved: {e}", ERROR_COLOR)
                return False
        self._remember_saved()
        self._services_saved()
        self._update_changed()
        self._note("Settings saved successfully", SAVED_COLOR)
        QTimer.singleShot(STATUS_AFTER_SAVE_MS, self.services.refresh_help)  # once the orchestrator listens
        return True


def _row(indent: int, *widgets) -> QHBoxLayout:
    """Widgets side by side on one form row (a checkbox and its value), `indent` px in."""
    row = QHBoxLayout()
    row.setContentsMargins(indent, 0, 0, 0)
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return row


CUSTOM = "custom"  # GlobalConfig.log_viewer: the command in log_viewer_command
PRESETS_LABELS = {"presets_tab": "llama.cpp presets", "strata_tab": "Strata presets"}  # attribute -> tab
STATUS_AFTER_SAVE_MS = 1500
CHANGE_CHECK_MS = 150
