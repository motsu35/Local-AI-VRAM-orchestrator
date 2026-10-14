"""Settings tab for llama-server model presets: shared defaults plus per-model overrides."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QFontDatabase, QPalette, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import presets as P
from .config import Config

log = logging.getLogger(__name__)


def _editor() -> QPlainTextEdit:
    e = QPlainTextEdit()
    e.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
    e.setLineWrapMode(QPlainTextEdit.NoWrap)
    return e


class LlamaPresetsTab(QWidget):
    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.svc = next((s for s in config.services if s.kind == "llamacpp"), None)
        self.path = P.preset_path(self.svc)
        self.presets = P.Presets.load(self.path)
        self.presets.sections.setdefault(P.DEFAULTS, "")
        self._saved = self.presets.dumps()
        self._model: str | None = None  # model whose overrides are in the editor
        self._previewing = False

        # Defaults
        self.defaults = _editor()
        self.defaults.setPlainText(self.presets.sections[P.DEFAULTS])
        defaults_box = QGroupBox("Defaults (every model)")
        QVBoxLayout(defaults_box).addWidget(self.defaults)

        # Models + overrides
        self.models = QListWidget()
        self.models.currentItemChanged.connect(self._select)
        self.override_label = QLabel("Select a model to override its settings.")
        self.override = _editor()
        self.override.setEnabled(False)
        self.override.setPlaceholderText(
            "No overrides: this model uses the defaults.\nAdd key = value lines to change them, e.g.\n\nctx-size = 65536"
        )
        self.override.installEventFilter(self)
        self.override.textChanged.connect(self._mark_overrides)
        self.preview = QPushButton("Preview override")
        self.preview.setToolTip("Show the defaults this model inherits, in gray, below its own settings.")
        self.preview.setCheckable(True)
        self.preview.setEnabled(False)
        self.preview.toggled.connect(self._toggle_preview)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.override_label)
        rl.addWidget(self.override, 1)
        prow = QHBoxLayout()
        prow.addStretch(1)
        prow.addWidget(self.preview)
        rl.addLayout(prow)

        split = QSplitter()
        split.addWidget(self.models)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        models_box = QGroupBox("Installed models")
        QVBoxLayout(models_box).addWidget(split)

        save = QPushButton("Save presets")
        save.clicked.connect(self.save)
        hint = QLabel(
            "Keys are llama-server flags without the dashes. Saved presets apply on the next model load; "
            "a loaded model whose settings changed is unloaded."
        )
        hint.setWordWrap(True)
        bottom = QHBoxLayout()
        bottom.addWidget(hint, 1)
        bottom.addWidget(save)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(defaults_box)
        vsplit.addWidget(models_box)
        vsplit.setStretchFactor(0, 2)
        vsplit.setStretchFactor(1, 3)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"File: {self.path}"))
        layout.addWidget(vsplit, 1)
        layout.addLayout(bottom)

        self._fill_models()

    # ----- model list -------------------------------------------------------------------

    def _fill_models(self) -> None:
        installed = set(P.model_names(P.models_dir(self.svc)))
        if self.orch is not None and self.svc is not None:
            try:
                installed |= set(self.orch.models(self.svc.id))  # router names, incl. cached downloads
            except Exception:  # noqa: BLE001 - the list from disk is enough
                pass
        configured = {n for n in self.presets.sections if n != P.DEFAULTS}
        for name in sorted(installed | configured, key=str.lower):
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            if name not in installed:
                item.setText(f"{name} (not installed)")
                item.setForeground(self.palette().color(QPalette.PlaceholderText))
            self.models.addItem(item)
            self._style_item(item)

    def _style_item(self, item: QListWidgetItem) -> None:
        """Bold = the model has overrides."""
        body = self.presets.sections.get(item.data(Qt.UserRole), "")
        font = item.font()
        font.setBold(bool(P.options(body)))
        item.setFont(font)

    def _mark_overrides(self) -> None:
        if self._model is None or self._previewing:
            return
        self.presets.sections[self._model] = self.override.toPlainText()
        if item := self.models.currentItem():
            self._style_item(item)

    def _select(self, current: QListWidgetItem | None, _previous) -> None:
        self._hide_preview()
        self._model = None  # don't let setPlainText below write into the old model
        if current is None:
            self.override.clear()
            self.override.setEnabled(False)
            self.preview.setEnabled(False)
            self.override_label.setText("Select a model to override its settings.")
            return
        name = current.data(Qt.UserRole)
        self.override_label.setText(f"Overrides for <b>{name}</b>")
        self.override.setEnabled(True)
        self.preview.setEnabled(True)
        self.override.setPlainText(self.presets.sections.get(name, ""))
        self._model = name

    # ----- preview ----------------------------------------------------------------------

    def _toggle_preview(self, on: bool) -> None:
        if on:
            self._show_preview()
        else:
            self._hide_preview()

    def _show_preview(self) -> None:
        if self._model is None or self._previewing:
            return
        own = self.presets.sections.get(self._model, "")
        inherited = P.inherited(self.defaults.toPlainText(), own)
        self._previewing = True
        self.override.setReadOnly(True)
        doc = self.override.document()
        doc.clear()
        cursor = QTextCursor(doc)
        normal = QTextCharFormat()
        gray = QTextCharFormat()
        gray.setForeground(self.palette().color(QPalette.PlaceholderText))
        italic = QTextCharFormat(gray)
        italic.setFontItalic(True)
        if own.strip():
            cursor.insertText(own.rstrip("\n") + "\n", normal)
        cursor.insertText("; inherited from defaults:\n" if inherited else "; (no defaults inherited)\n", italic)
        cursor.insertText("\n".join(f"{k} = {v}" for k, v in inherited.items()), gray)
        self.preview.blockSignals(True)
        self.preview.setChecked(True)
        self.preview.setText("Hide preview")
        self.preview.blockSignals(False)

    def _hide_preview(self) -> None:
        if not self._previewing:
            return
        self._previewing = False
        self.override.setReadOnly(False)
        self.override.setPlainText(self.presets.sections.get(self._model, "") if self._model else "")
        self.override.moveCursor(QTextCursor.End)
        self.preview.blockSignals(True)
        self.preview.setChecked(False)
        self.preview.setText("Preview override")
        self.preview.blockSignals(False)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        # Typing into the preview drops back to the plain overrides, then the key applies.
        if obj is self.override and self._previewing and event.type() == QEvent.KeyPress and event.text():
            self._hide_preview()
        return super().eventFilter(obj, event)

    # ----- saving -----------------------------------------------------------------------

    def _collect(self) -> None:
        self._hide_preview()
        self.presets.sections[P.DEFAULTS] = self.defaults.toPlainText()

    def has_changes(self) -> bool:
        self._collect()
        return self.presets.dumps() != self._saved

    def save(self) -> bool:
        self._collect()
        try:
            self.presets.save(self.path)
        except OSError as e:
            QMessageBox.warning(self, "Save presets", f"Could not write {self.path}:\n{e}")
            return False
        self._saved = self.presets.dumps()
        self._reload_llama()
        return True

    def _reload_llama(self) -> None:
        """Have a running router re-read the preset file (GET /models?reload=1)."""
        if self.svc is None or not self.svc.url:
            return
        from .adapters import AdapterError, http_json
        from .processes import port_open

        url = self.svc.url.rstrip("/") + "/models?reload=1"

        def run() -> None:
            if not port_open(self.svc.port()):
                return
            try:
                http_json("GET", url, timeout=30)
            except AdapterError as e:
                log.warning("llama.cpp did not reload presets: %s", e)

        threading.Thread(target=run, daemon=True).start()
