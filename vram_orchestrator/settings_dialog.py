"""Settings dialog: general options, services, llama.cpp presets and GPU processes."""

from __future__ import annotations

import copy
import re

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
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

from . import desktop
from .config import KINDS, Config, ServiceConfig
from .gpu_tab import GpuProcessesTab
from .presets_tab import LlamaPresetsTab

KIND_LABELS = {
    "llamacpp": "llama.cpp (router mode)",
    "comfyui": "ComfyUI",
    "invokeai": "InvokeAI",
    "forge": "Forge / Forge Neo",
    "generic": "Generic (start/stop only)",
}


class SettingsDialog(QDialog):
    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("VRAM Orchestrator settings")
        self.resize(940, 640)
        self.config = copy.deepcopy(config)
        self._current: int | None = None

        tabs = QTabWidget()
        tabs.addTab(self._general_tab(), "General")
        tabs.addTab(self._services_tab(), "Services")
        self.presets_tab = LlamaPresetsTab(self.config, orch)
        tabs.addTab(self.presets_tab, "llama.cpp presets")
        if orch is not None:
            tabs.addTab(GpuProcessesTab(orch), "GPU processes")

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(buttons)

    # ----- general --------------------------------------------------------------------

    def _general_tab(self) -> QWidget:
        g = self.config.general
        w = QWidget()
        form = QFormLayout(w)

        self.login = QCheckBox("Start VRAM Orchestrator when I log in")
        self.login.setChecked(desktop.autostart_enabled())
        form.addRow(self.login)

        self.stop_on_quit = QCheckBox("Stop all services when quitting the orchestrator")
        self.stop_on_quit.setChecked(g.stop_services_on_quit)
        form.addRow(self.stop_on_quit)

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
        return w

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
        row.addWidget(add)
        row.addWidget(remove)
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
        self.f_listen.setPlaceholderText("e.g. 0.0.0.0:3000 — leave empty to start/stop manually")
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
        hint = QLabel("Stopping a service sends SIGTERM to its process group; nothing is force-killed unless you choose Force stop.")
        hint.setWordWrap(True)
        form.addRow(hint)
        outer.addWidget(form_w, 2)

        for svc in self.config.services:
            self.list.addItem(svc.name)
        if self.config.services:
            self.list.setCurrentRow(0)
        return w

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
        svc.command = " ".join(line.strip() for line in self.f_command.toPlainText().splitlines() if line.strip())
        svc.cwd = self.f_cwd.text().strip()
        svc.env = _parse_env(self.f_env.toPlainText())
        svc.url = self.f_url.text().strip()
        svc.listen = listen
        svc.idle_timeout = self.f_idle.value()
        svc.autostart = self.f_autostart.isChecked()
        self.list.item(self._current).setText(svc.name)
        return True

    def _select(self, row: int) -> None:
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
        self.f_command.setPlainText(svc.command)
        self.f_cwd.setText(svc.cwd)
        self.f_env.setPlainText("\n".join(f"{k}={v}" for k, v in svc.env.items()))
        self.f_url.setText(svc.url)
        self.f_listen.setText(svc.listen)
        self.f_idle.setValue(svc.idle_timeout)
        self.f_autostart.setChecked(svc.autostart)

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
        if self.presets_tab.has_changes() and not self.presets_tab.save():
            return
        desktop.set_autostart(self.login.isChecked())
        self.accept()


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
