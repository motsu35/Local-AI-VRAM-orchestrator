"""Settings dialog: general options, services, llama.cpp / Strata presets, GPU processes and performance."""

from __future__ import annotations

import copy
import html
from dataclasses import replace

from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
)

from . import compositor, desktop
from .client import OrchestratorClient
from .config import Config, Expansion, ServiceConfig, ServiceKind, expand_text
from .control import Feature, RpcError
from .form_tools import ERROR_COLOR, SAVED_COLOR, on_any_edit
from .general_tab import CUSTOM, GeneralTab
from .gpu_tab import GpuProcessesTab
from .logs_tab import LogsTab
from .perf_tab import PerformanceTab
from .presets_page import LlamaPage, StrataPage
from .services_tab import ServicesTab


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
        self.general = GeneralTab(self.config.general, self.local, self.desktop, self._offers,
                                  orch, lambda: self.has_changes())
        tabs.addTab(self.general, "General")
        self.services = ServicesTab(self.config, self._expand, self._offers, self.desktop, orch)
        tabs.addTab(self.services, "Services")
        self.llama_page = LlamaPage(self.config, orch)
        tabs.addTab(self.llama_page, PRESETS_LABELS["llama_page"])
        self.strata_page = None
        self.logs_tab = None
        if self._has_strata():
            self.strata_page = StrataPage(self.config, orch)
            tabs.addTab(self.strata_page, PRESETS_LABELS["strata_page"])
        # The presets tabs show the files of these services. Once saved services differ, a tab is
        # filled again the next time it is shown (named here until then).
        self._presets_for = self._sources()
        self._stale_presets: set[str] = set()
        tabs.currentChanged.connect(self._tab_shown)
        if orch is not None:
            tabs.addTab(GpuProcessesTab(orch), "GPU processes")
            performance = PerformanceTab(orch, self.general.speed_seconds.isChecked)
            performance.show_config.connect(self.show_config)
            tabs.addTab(performance, "Performance")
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
        for tab in (self.general, self.services, self.llama_page, self.strata_page):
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

    def show_config(self, sid: str, model: str) -> None:
        """Open model management on the config of `model`, which the service `sid` ran."""
        name = next((n for n in PRESETS_LABELS if (p := getattr(self, n)) is not None and p.serves(sid)), None)
        if name is not None:
            self.tabs.setCurrentWidget(getattr(self, name))
            getattr(self, name).show_config(model)  # a page that was out of date has been filled again

    def _benchmarking(self) -> list:
        return [t for t in (self.llama_page, self.strata_page) if t is not None and t.benchmark_running()]

    def leave(self) -> None:
        """Close without a question: the app is quitting."""
        for tab in self._benchmarking():
            tab.stop_benchmark()
        super().done(QDialog.Rejected)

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

    def _sources(self) -> list[ServiceConfig]:
        """The services as the presets pages read them. Their models folder is the pages' own setting."""
        return [replace(s, models_folder="") for s in copy.deepcopy(self.config.services)]

    def _services_saved(self) -> None:
        """After a save: if the services changed since the presets tabs were filled, flag them to be
        filled again when shown (the one on screen now), and add or drop the Strata presets tab."""
        if self._sources() == self._presets_for:
            return
        self._presets_for = self._sources()
        self._stale_presets = {name for name in PRESETS_LABELS if getattr(self, name) is not None}
        if self._has_strata() and self.strata_page is None:
            self.strata_page = StrataPage(self.config, self.orch)
            self.tabs.insertTab(self.tabs.indexOf(self.llama_page) + 1, self.strata_page, PRESETS_LABELS["strata_page"])
            on_any_edit(self.strata_page, self._change_check.start)
            self._stale_presets.discard("strata_page")
        elif not self._has_strata() and self.strata_page is not None and not self.strata_page.benchmark_running():
            self.tabs.removeTab(self.tabs.indexOf(self.strata_page))
            self.strata_page.deleteLater()
            self.strata_page = None
            self._stale_presets.discard("strata_page")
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

    # ----- saving -----------------------------------------------------------------------

    def _shown(self) -> Config:
        """The settings as the dialog shows them now (unchecked), to compare with what was saved."""
        shown = copy.deepcopy(self.config)
        self.services.form_into(shown)
        self._folders_into(shown)
        self.general.into(shown.general)
        return shown

    def _folders_into(self, config: Config) -> None:
        for page in (self.llama_page, self.strata_page):
            if page is not None:
                page.settings_into(config)

    def _remember_saved(self) -> None:
        self._saved = self._shown()
        self._saved_login = self.general.login.isChecked()

    def has_changes(self) -> bool:
        return (self._shown() != self._saved or self.general.login.isChecked() != self._saved_login
                or any(t.has_changes() for t in (self.llama_page, self.strata_page) if t is not None))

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
        self.general.into(self.config.general)
        self._folders_into(self.config)
        if self.config.general.log_viewer == CUSTOM and not self.config.general.log_viewer_command:
            QMessageBox.warning(self, "Log viewer", "Give the application for the custom log viewer.")
            return False
        if self.llama_page.has_changes() and not self.llama_page.save():
            return False
        if self.strata_page is not None and self.strata_page.has_changes() and not self.strata_page.save():
            return False
        if self.local:
            desktop.set_autostart(self.general.login.isChecked())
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


PRESETS_LABELS = {"llama_page": "llama.cpp presets", "strata_page": "Strata presets"}  # attribute -> tab
STATUS_AFTER_SAVE_MS = 1500
CHANGE_CHECK_MS = 150
