"""Settings → General, at the bottom: checking for updates of the orchestrator, and applying one
(updater.py). The settings are saved with the others; the state, and the button, are the orchestrator's."""

from __future__ import annotations

import html
import time
from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .config import DEFAULT_UPDATE_URL, GlobalConfig
from .form_tools import ERROR_COLOR, rich_label
from .gui_calls import Calls
from .updater import Phase, UpdateStatus, When, short

REFRESH_MS = 500
# Dark text on yellow, whatever the desktop's colours are.
BANNER = "QFrame#updateBanner { background: #f7d774; border: 1px solid #d9b233; border-radius: 4px; }" \
         "QFrame#updateBanner QLabel { color: #2b2100; }"


class UpdateSection(QWidget):
    def __init__(self, general: GlobalConfig, orch=None, unsaved: Callable[[], bool] = lambda: False, parent=None):
        """`unsaved`: Settings has changes that a restart would lose."""
        super().__init__(parent)
        self.orch = orch
        self.unsaved = unsaved
        self.calls = Calls(self)

        self.check = QCheckBox("Automatically check for new updates")
        self.check.setChecked(general.check_updates)
        self.check.setToolTip("Compare this copy with the main branch of the repository below when the orchestrator starts, "
                              "and every hour. Off: it never looks.")
        self.url = QLineEdit(general.update_url)
        self.url.setPlaceholderText(DEFAULT_UPDATE_URL)
        self.url.setToolTip("The git repository updates come from (https or ssh). Applying an update runs what is in it, so "
                            "only use one you trust.")
        self.state = rich_label()

        self.banner = QFrame()
        self.banner.setObjectName("updateBanner")
        self.banner.setStyleSheet(BANNER)
        self.banner_text = rich_label()
        self.button = QPushButton("Apply update")
        self.button.clicked.connect(self._clicked)
        row = QHBoxLayout(self.banner)
        row.setContentsMargins(10, 6, 6, 6)
        row.addWidget(self.banner_text, 1)
        row.addWidget(self.button)

        address = QHBoxLayout()
        address.setContentsMargins(24, 0, 0, 0)
        self.url_label = QLabel("Repository:")
        address.addWidget(self.url_label)
        address.addWidget(self.url, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.banner)
        layout.addWidget(self.check)
        layout.addLayout(address)
        layout.addWidget(self.state)

        self.check.toggled.connect(self._toggled)
        self._toggled(self.check.isChecked())
        self.refresh()
        if orch is not None:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self.refresh)
            self._timer.start(REFRESH_MS)

    def into(self, g: GlobalConfig) -> None:
        g.check_updates = self.check.isChecked()
        g.update_url = self.url.text().strip() or DEFAULT_UPDATE_URL

    def _toggled(self, on: bool) -> None:
        self.url.setEnabled(on)
        self.url_label.setEnabled(on)

    # ----- the state ------------------------------------------------------------------------------

    def refresh(self) -> None:
        s = self.orch.update if self.orch is not None else UpdateStatus()
        self.banner.setVisible(s.available)
        if s.available:
            where = "" if self.orch.local else f" for the orchestrator on {html.escape(self.orch.host)}"
            text = f"<b>A new update is available</b>{where} ({short(s.current)} → {short(s.latest)})"
            if s.phase == Phase.WAITING:
                text += "<br>It is applied, and the orchestrator restarts, once no request is running and no model is loaded."
            elif s.phase == Phase.APPLYING:
                text += "<br>Applying it…"
            self.banner_text.setText(text)
        self.button.setText("Cancel update" if s.phase == Phase.WAITING else "Apply update")
        self.button.setEnabled(s.phase != Phase.APPLYING and not self.calls.busy())
        self._say(s)

    def _say(self, s: UpdateStatus) -> None:
        if s.error:
            text = f'<span style="color:{ERROR_COLOR}">{html.escape(s.error)}</span>'.replace("\n", "<br>")
        elif s.checked and not s.available:
            text = f"Up to date ({short(s.current)}), checked at {time.strftime('%H:%M', time.localtime(s.checked))}."
        else:
            text = ""
        self.state.setText(text)
        self.state.setVisible(bool(text))

    # ----- applying one ------------------------------------------------------------------------------

    def _clicked(self) -> None:
        if self.orch.update.phase == Phase.WAITING:
            self._call(self.orch.update_cancel)
        else:
            self._call(self.orch.update_in_use, done=self._ask)

    def _call(self, call: Callable, *args, done: Callable[[object], None] = lambda _: None) -> None:
        self.calls.start("update", call, *args, done=done, failed=self._failed)
        self.button.setEnabled(False)  # until the outcome shows

    def _failed(self, error: str) -> None:
        QMessageBox.warning(self, "Apply update", error)

    def _ask(self, in_use: list[str]) -> None:
        """Nothing in the way: go on. Else the user decides."""
        unsaved = self.unsaved()
        if not in_use and not unsaved:
            self._call(self.orch.update_apply, When.FREE)
            return
        if (when := self._question(in_use, unsaved)) is not None:
            self._call(self.orch.update_apply, when)

    def _question(self, in_use: list[str], unsaved: bool) -> When | None:
        box = QMessageBox(QMessageBox.Warning, "Apply update",
                          "Applying the update restarts the orchestrator. The tools it manages are shut down too.",
                          parent=self)
        notes = []
        if in_use:
            notes.append("In use now:\n" + "\n".join(f"• {what}" for what in in_use))
        if unsaved:
            notes.append("Settings has changes that are not saved; the restart loses them.")
        notes.append("Tools set to start with the orchestrator start again with it.")
        box.setInformativeText("\n\n".join(notes))
        cancel = box.addButton("Cancel update", QMessageBox.RejectRole)
        later = box.addButton("Automatically restart when free", QMessageBox.AcceptRole)
        now = box.addButton("Update now (yolo!)", QMessageBox.DestructiveRole)
        box.setDefaultButton(later)
        box.setEscapeButton(cancel)
        box.exec()
        return {later: When.FREE, now: When.NOW}.get(box.clickedButton())
