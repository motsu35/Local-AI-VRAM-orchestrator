"""Strata model management: the tab of models_tab.py, with packs (strata_packs.py)."""

from __future__ import annotations

import html

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QLabel, QPushButton, QWidget

from .form_tools import ERROR_COLOR
from .model_manager import Check, ModelRow
from .models_tab import ModelManagementTab

PACK_CHECK_MS = 500


class StrataModelsTab(ModelManagementTab):
    TITLE = "Strata model management"
    LAYOUT_TEXT = ("model/quantisation/ inside this folder, with what the quantisations share (vision projector, drafts, the "
                   "Strata packs) in model/")
    FOLDER_TIP = "The folder your Strata models are in. Empty: where your profiles' models are."
    COLUMNS = ("Model", "Config", "Pack", "Size")

    def __init__(self, config, orch, presets, parent=None):
        super().__init__(config, orch, presets, parent)
        self._pack: dict | None = None  # the build in hand (PackJob.state)
        self._pack_timer = QTimer(self)
        self._pack_timer.setInterval(PACK_CHECK_MS)
        self._pack_timer.timeout.connect(self._check_pack)
        self._pack_timer.start()  # a build an earlier Settings started may be running

    def _model_page(self) -> QWidget:
        page = super()._model_page()
        self.pack_button = QPushButton("Generate pack")
        self.pack_button.setToolTip("Build what Strata needs beside the model's GGUF, with PolyStrata's own tools. The old "
                                    "pack is replaced only once the new one is complete; its learned expert profile is kept.")
        self.pack_button.clicked.connect(self._pack_clicked)
        self.model_buttons.insertWidget(0, self.pack_button)
        self.pack_note = QLabel()
        self.pack_note.setWordWrap(True)
        page.layout().insertWidget(2, self.pack_note)
        return page

    def _fill_model(self, item, m: ModelRow) -> None:
        super()._fill_model(item, m)
        self._cell(item, "Pack", m.pack, "ok" if m.pack.status == "ok" else "missing")

    def _checks(self, m: ModelRow) -> list[tuple[str, Check]]:
        return [*super()._checks(m), ("Pack", m.pack)]

    def _show_model(self, m: ModelRow) -> None:
        super()._show_model(m)
        self._update_pack()

    # ----- building a pack -------------------------------------------------------------------------

    def _building(self) -> bool:
        return self._pack is not None and not self._pack["finished"]

    def _update_pack(self) -> None:
        m = self.current_model()
        if m is None:
            return
        mine = self._building() and self._pack["key"] == m.key
        self.pack_button.setText("Stop" if mine else "Regenerate pack" if m.pack.status == "ok" else "Generate pack")
        self.pack_button.setEnabled(mine or not self._building())
        if self._building():
            text = f"Building the pack of {self._pack['name']}… {self._pack['line']}"
            self.pack_note.setText(html.escape(text))
        else:
            self.pack_note.clear()

    def _pack_clicked(self) -> None:
        if self._building():
            self.calls.start("pack", self.manager.pack_stop)
            return
        self.calls.start("pack", self.manager.pack_start, self.folder.text(), self.current_model().key,
                         done=lambda _: self._check_pack(), failed=self._refused)

    def _check_pack(self) -> None:
        if not self.calls.busy("pack") and not self.calls.busy("pack state") and (self.isVisible() or self._building()):
            self.calls.start("pack state", self.manager.pack_state, done=self._pack_is)

    def _pack_is(self, state: dict | None) -> None:
        self._pack = state
        if state is not None and state["finished"]:
            self._pack = None
            self.calls.start("pack", self.manager.pack_forget)
            if state["stopped"]:
                self.say(f"The pack of {state['name']} was not built: stopped.")
            elif state["error"]:
                self.say(f"The pack of {state['name']} could not be built: {state['error']}", ERROR_COLOR)
            else:
                self.say(f"The pack of {state['name']} is ready." + (f" Note: {state['note']}." if state["note"] else ""))
            self.refresh()
        self._update_pack()
