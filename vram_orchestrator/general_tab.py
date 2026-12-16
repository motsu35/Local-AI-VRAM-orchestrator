"""Settings → General: the orchestrator's own options. The tab edits a GlobalConfig: it fills its fields
from one, and into() puts what they show into another (the dialog compares and saves it)."""

from __future__ import annotations

import shlex
from collections.abc import Callable

from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import apps
from . import desktop as desktop_files
from .config import GlobalConfig
from .control import Feature, RpcError
from .form_tools import TokenSpin, desktop_only, keep_wheel_for_scrolling, spin
from .update_section import UpdateSection

CUSTOM = "custom"  # GlobalConfig.log_viewer: the command in log_viewer_command


class GeneralTab(QWidget):
    def __init__(self, general: GlobalConfig, local: bool, desktop: bool, offers: Callable[[Feature], bool],
                 orch=None, unsaved: Callable[[], bool] = lambda: False, parent=None):
        """`local` / `desktop`: the orchestrator runs on this machine / has a desktop; `offers(feature)`:
        whether it can do that (control.Feature); `orch`: the orchestrator (None: there is none to
        ask); `unsaved`: whether Settings has changes not saved yet."""
        super().__init__(parent)
        self.local, self.desktop, self._offers = local, desktop, offers
        self.orch = orch
        g = general
        # The options scroll when the window is too low for them; updates stay below, at its bottom edge.
        page = QWidget()
        form = self.form = QFormLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(page)
        for w in (scroll.viewport(), page):  # the tab's own background
            w.setAutoFillBackground(False)
        self.updates = UpdateSection(general, orch, unsaved)
        bottom = QVBoxLayout()
        margins = form.contentsMargins()
        bottom.setContentsMargins(margins.left(), 0, margins.right(), margins.bottom())
        bottom.addWidget(_line())
        bottom.addWidget(self.updates)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll, 1)
        outer.addLayout(bottom)

        self.login = QCheckBox("Start VRAM Orchestrator when I log in")
        self.login.setChecked(desktop_files.autostart_enabled() and self.local)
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

        # Below a line: the history of the model configs (config_history.py).
        form.addRow(_line())
        self._tracking_rows(form, g)

        # Below a line: how this machine's orchestrator looks in the tray.
        form.addRow(_line())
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
        keep_wheel_for_scrolling(page)

    def _tracking_rows(self, form: QFormLayout, g: GlobalConfig) -> None:
        self.track = QCheckBox("Track config changes")
        self.track.setChecked(g.track_configs)
        self.track.setToolTip(
            "Keep each version a model config goes through, whether it is changed here or in its file, to compare\n"
            "with and to go back to (llama.cpp / Strata presets → model management)."
        )
        form.addRow(self.track)
        self.track_max = spin(1, 1000, g.track_configs_max, "")
        self.track_max.setToolTip("How many versions of each config are kept; the oldest go first.")
        self.clear_history = QPushButton("Clear all config history")
        self.clear_history.setToolTip("Forget the older versions and the averages of every config. The configs stay as they are.")
        self.clear_history.clicked.connect(self._ask_clear_history)
        form.addRow(_row(24, QLabel("Max config changes to track:"), self.track_max, self.clear_history))
        self.track_speed = QCheckBox("Record performance averages for config versions")
        self.track_speed.setChecked(g.track_performance)
        self.track_speed.setToolTip(
            "With each version, the average generation speed of the requests that ran with it (those in\n"
            "Performance → Requests), to see whether a change made the model faster."
        )
        form.addRow(_row(24, self.track_speed))
        self.track_context = TokenSpin(0, 1_000_000, g.track_performance_min_context)
        self.track_context.setToolTip(
            "Requests that used fewer tokens of context than this do not count: a short one is fast with any config.\n"
            "Applies to requests from now on. Type 16000 or 16k."
        )
        self.track_context_label = QLabel("Ignore performance averaging on requests with less than this much used context:")
        form.addRow(_row(48, self.track_context_label, self.track_context))
        for box in (self.track, self.track_speed):
            box.toggled.connect(self._tracking_toggled)
        self._tracking_toggled()

    def _tracking_toggled(self) -> None:
        on, speed = self.track.isChecked(), self.track_speed.isChecked()
        self.track_max.setEnabled(on)
        self.clear_history.setEnabled(on and self.orch is not None)
        self.track_speed.setEnabled(on)
        self.track_context.setEnabled(on and speed)
        self.track_context_label.setEnabled(on and speed)

    def _ask_clear_history(self) -> None:
        answer = QMessageBox.question(
            self, "Clear all config history",
            "Forget the older versions and the performance averages of <b>every</b> llama.cpp and Strata config?<br><br>"
            "To clear a single config's history instead, go to its tool's presets → model management, select the config, "
            "and press Clear config history there.<br><br>The configs themselves stay as they are.",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            n = self.orch.clear_config_history()
        except (RpcError, ConnectionError, OSError) as e:
            QMessageBox.warning(self, "Clear all config history", f"The history could not be cleared: {e}")
            return
        QMessageBox.information(self, "Clear all config history", f"The history of {n} config{'s' if n != 1 else ''} was cleared.")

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

    def into(self, g: GlobalConfig) -> None:
        """Put what the tab shows into `g`."""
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
        g.track_configs = self.track.isChecked()
        g.track_configs_max = self.track_max.value()
        g.track_performance = self.track_speed.isChecked()
        g.track_performance_min_context = self.track_context.value()
        self.updates.into(g)
        g.tray_icon = self.tray_icon.currentData() or "chip"
        g.log_viewer = self.log_viewer.currentData() or ""
        g.log_viewer_command = self.log_command.text().strip()


def _line() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


def _row(indent: int, *widgets) -> QHBoxLayout:
    """Widgets side by side on one form row (a checkbox and its value), `indent` px in."""
    row = QHBoxLayout()
    row.setContentsMargins(indent, 0, 0, 0)
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return row
