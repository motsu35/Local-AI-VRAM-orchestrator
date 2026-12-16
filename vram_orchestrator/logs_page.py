"""Settings → Logs: the logs (logs_tab.py), and what listens where (network_view.py)."""

from __future__ import annotations

from PySide6.QtWidgets import QTabWidget

from .logs_tab import LogsTab
from .network_view import NetworkView


class LogsPage(QTabWidget):
    def __init__(self, orch, parent=None):
        super().__init__(parent)
        self.logs = LogsTab(orch)
        self.network = NetworkView(orch)
        self.addTab(self.logs, "Logs")
        self.addTab(self.network, "Network view")

    def show_log(self, sid: str | None) -> None:
        """The Logs sub-tab, on `sid`'s log (None: the one it is on)."""
        self.setCurrentWidget(self.logs)
        if sid:
            self.logs.select_source(sid)
