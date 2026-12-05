"""Settings tabs for model presets: shared defaults plus per-model overrides.

PresetsTab holds the layout and editing; LlamaPresetsTab (llama-server --models-preset) and
strata_tab.StrataPresetsTab (PolyStrata profiles) say where the file is, which models are
installed, and what happens after a save."""

from __future__ import annotations

import html
import logging
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPalette, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import completion
from . import presets as P
from .completing_edit import CompletingEdit
from .config import Config
from .model_info import ModelInfoView

log = logging.getLogger(__name__)

INSTALLED = Qt.UserRole + 1
SAVED_COLOR = "#3aa655"
SAVED_MS = 3000  # how long the confirmation replaces the hint under the editors


def _editor() -> CompletingEdit:
    return CompletingEdit()


class PresetsTab(QWidget):
    PLACEHOLDER = "No overrides: this model uses the defaults."
    HINT = ""
    DEFAULTS_TITLE = "Defaults (every model)"
    DEFAULTS_PLACEHOLDER = ""
    OVERRIDE_LABEL = "Overrides for <b>{name}</b>"
    REMOVE_TOOLTIP = "Delete this model's section from the presets file (the model is not installed)."
    SAVE_TOOLTIP = (
        "Writes the defaults and the overrides of every model to the presets file, not only the model "
        "selected: edits made to other models since the last save are saved too."
    )
    SAVED_TEXT = "Defaults and all model configs saved successfully!"

    def _setup(self, config: Config) -> None:
        """Set self.svc, self.path and self.presets."""
        raise NotImplementedError

    def _installed(self) -> set[str]:
        return set()

    def _options(self, body: str) -> dict[str, str]:
        return P.options(body)

    def _render(self, key: str, value: str) -> str:
        return f"{key} = {value}"

    def _preview_extra(self, name: str, shown: set[str]) -> list[str]:
        """More gray lines for the preview, after the inherited defaults."""
        return []

    def _problems(self) -> list[str]:
        return []

    def _completions(self, name: str | None) -> list[completion.Entry]:
        """What Tab offers in the editor for `name` (None: the defaults)."""
        return []

    def _footer_widgets(self) -> list[QWidget]:
        """Widgets at the left of the row under the model editor."""
        return []

    def _model_files(self, name: str) -> list[Path]:
        """The .gguf files behind `name` that are on disk: the model first, then companions."""
        return []

    def _after_write(self, presets: P.Presets) -> None:
        """The file on disk now holds `presets`."""

    def _write(self) -> None:
        """Store self.presets (OSError on failure)."""
        self.presets.save(self.path)

    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.orch = orch
        self._setup(config)
        self.presets.sections.setdefault(P.DEFAULTS, "")
        self._saved = self.presets.dumps()
        self._model: str | None = None  # model whose overrides are in the editor
        self._previewing = False

        # Defaults
        self.defaults = _editor()
        self.defaults.setPlainText(self.presets.sections[P.DEFAULTS])
        self.defaults.setPlaceholderText(self.DEFAULTS_PLACEHOLDER)
        defaults_box = QGroupBox(self.DEFAULTS_TITLE)
        QVBoxLayout(defaults_box).addWidget(self.defaults)

        # Models + overrides
        self.models = QListWidget()
        self.models.currentItemChanged.connect(self._select)
        self.override_label = QLabel("Select a model to override its settings.")
        self.override = _editor()
        self.override.setEnabled(False)
        self.override.setPlaceholderText(self.PLACEHOLDER)
        self.override.textChanged.connect(self._mark_overrides)
        self.preview = QPushButton("Preview override")
        self.preview.setToolTip(
            "Show the defaults this model inherits, in gray, below its own settings (read-only; select and "
            "copy as usual). Click again to edit; picking another model or tab also turns it off."
        )
        self.preview.setCheckable(True)
        self.preview.setEnabled(False)
        self.preview.toggled.connect(self._toggle_preview)
        self.remove = QPushButton("Remove model config")
        self.remove.setToolTip(self.REMOVE_TOOLTIP)
        self.remove.setVisible(False)
        self.remove.clicked.connect(self._remove_config)

        config_page = QWidget()
        rl = QVBoxLayout(config_page)
        rl.addWidget(self.override_label)
        rl.addWidget(self.override, 1)
        prow = QHBoxLayout()
        for w in self._footer_widgets():
            prow.addWidget(w)
        prow.addStretch(1)
        prow.addWidget(self.remove)
        prow.addWidget(self.preview)
        rl.addLayout(prow)

        self.info = ModelInfoView()
        right = QTabWidget()
        right.addTab(config_page, "Config")
        right.addTab(self.info, "Model info")
        right.currentChanged.connect(lambda _i: self._hide_preview())
        right.currentChanged.connect(self._refresh_info)
        self.right_tabs = right

        split = QSplitter()
        split.addWidget(self.models)
        split.addWidget(right)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 2)
        models_box = QGroupBox("Installed models")
        QVBoxLayout(models_box).addWidget(split)

        save = QPushButton("Save presets")
        save.setToolTip(self.SAVE_TOOLTIP)
        save.clicked.connect(self.save)
        self.hint = QLabel()
        self.hint.setTextFormat(Qt.RichText)
        self.hint.setWordWrap(True)
        self._restore_hint()
        self._hint_timer = QTimer(self)
        self._hint_timer.setSingleShot(True)
        self._hint_timer.timeout.connect(self._restore_hint)
        bottom = QHBoxLayout()
        bottom.addWidget(self.hint, 1)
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
        self.defaults.set_entries(self._completions(None))

    # ----- model list -------------------------------------------------------------------

    def _fill_models(self) -> None:
        installed = self._installed()
        configured = {n for n in self.presets.sections if n != P.DEFAULTS}
        for name in sorted(installed | configured, key=str.lower):
            item = QListWidgetItem(name)
            item.setData(Qt.UserRole, name)
            item.setData(INSTALLED, name in installed)
            if name not in installed:
                item.setText(f"{name} (not installed)")
                item.setForeground(self.palette().color(QPalette.PlaceholderText))
            self.models.addItem(item)
            self._style_item(item)

    def _style_item(self, item: QListWidgetItem) -> None:
        """Bold = the model has overrides."""
        body = self.presets.sections.get(item.data(Qt.UserRole), "")
        font = item.font()
        font.setBold(bool(self._options(body)))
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
            self.remove.setVisible(False)
            self.override_label.setText("Select a model to override its settings.")
            self._refresh_info()
            return
        name = current.data(Qt.UserRole)
        self.remove.setVisible(not current.data(INSTALLED))
        self.override_label.setText(self.OVERRIDE_LABEL.format(name=name))
        self.override.setEnabled(True)
        self.preview.setEnabled(True)
        self.override.setPlainText(self.presets.sections.get(name, ""))
        self.override.set_entries(self._completions(name))
        self._model = name
        self._refresh_info()

    def _refresh_info(self) -> None:
        """Fill the Model info tab for the selected model (only while that tab is showing)."""
        if self.right_tabs.currentWidget() is not self.info:
            return
        item = self.models.currentItem()
        if item is None:
            self.info.clear("Select a model to see what its GGUF header says.")
            return
        name = item.data(Qt.UserRole)
        try:
            files = self._model_files(name)
        except OSError as e:
            self.info.clear(f"Could not look for the files of {name}: {e}")
            return
        self.info.show_files(files, f"No .gguf file found for {name}.")

    def _remove_question(self, name: str) -> str:
        return f"Remove the settings for <b>{name}</b> from\n{self.path}?"

    def _remove_from_disk(self, name: str) -> str | None:
        """Delete a not-installed model's config from disk. Returns what is now saved (the
        text has_changes() compares with), or None when nothing was removed (already warned)."""
        on_disk = P.Presets.load(self.path)
        if on_disk.sections.pop(name, None) is not None:
            try:
                on_disk.save(self.path)
            except OSError as e:
                QMessageBox.warning(self, "Remove model config", f"Could not write {self.path}:\n{e}")
                return None
            self._after_write(on_disk)
        on_disk.sections.setdefault(P.DEFAULTS, "")
        return on_disk.dumps()

    def _remove_config(self) -> None:
        """Delete a not-installed model's config from disk right away.

        Only that model's config is removed; other unsaved edits in this tab stay unsaved."""
        item = self.models.currentItem()
        if item is None or item.data(INSTALLED):
            return
        name = item.data(Qt.UserRole)
        answer = QMessageBox.question(self, "Remove model config", self._remove_question(name))
        if answer != QMessageBox.Yes:
            return
        saved = self._remove_from_disk(name)
        if saved is None:
            return
        self._hide_preview()
        self._model = None
        self.presets.sections.pop(name, None)
        # What is on disk now, with this tab's other unsaved edits still counted as changes.
        self._saved = saved
        self.models.takeItem(self.models.row(item))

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
        own_opts = self._options(own)
        inherited = {k: v for k, v in self._options(self.defaults.toPlainText()).items() if k not in own_opts}
        extra = self._preview_extra(self._model, set(own_opts) | set(inherited))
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
        cursor.insertText("\n".join(self._render(k, v) for k, v in inherited.items()), gray)
        for i, line in enumerate(extra):
            fmt = italic if line.startswith(";") else gray
            cursor.insertText(("\n" if inherited or i else "") + line, fmt)
        self.preview.blockSignals(True)
        self.preview.setChecked(True)
        self.preview.setText("Hide preview")
        self.preview.blockSignals(False)

    def _hide_preview(self) -> None:
        if not self._previewing:
            return
        # Drop the preview's gray so the overrides read in the normal colour (still _previewing:
        # the text changing here must not be taken for an edit of the overrides).
        self.override.document().clear()
        self.override.setCurrentCharFormat(QTextCharFormat())
        self._previewing = False
        self.override.setReadOnly(False)
        self.override.setPlainText(self.presets.sections.get(self._model, "") if self._model else "")
        self.override.moveCursor(QTextCursor.End)
        self.preview.blockSignals(True)
        self.preview.setChecked(False)
        self.preview.setText("Preview override")
        self.preview.blockSignals(False)

    def hideEvent(self, event) -> None:
        # Another settings tab: come back to the editable overrides.
        self._hide_preview()
        super().hideEvent(event)

    # ----- saving -----------------------------------------------------------------------

    def _collect(self) -> None:
        self._hide_preview()
        self.presets.sections[P.DEFAULTS] = self.defaults.toPlainText()

    def has_changes(self) -> bool:
        self._collect()
        return self.presets.dumps() != self._saved

    def save(self) -> bool:
        self._collect()
        if problems := self._problems():
            QMessageBox.warning(self, "Save presets", "Not saved:\n\n" + "\n".join(problems))
            return False
        try:
            self._write()
        except OSError as e:
            QMessageBox.warning(self, "Save presets", f"Could not write {self.path}:\n{e}")
            return False
        self._saved = self.presets.dumps()
        self._after_write(self.presets)
        self._show_saved()
        return True

    def _show_saved(self) -> None:
        """The hint under the editors says the save worked, for a few seconds."""
        self.hint.setText(f'<span style="color:{SAVED_COLOR}"><b>{html.escape(self.SAVED_TEXT)}</b></span>')
        self._hint_timer.start(SAVED_MS)

    def _restore_hint(self) -> None:
        self.hint.setText(html.escape(self.HINT))


class LlamaPresetsTab(PresetsTab):
    PLACEHOLDER = (
        "No overrides: this model uses the defaults.\nAdd key = value lines to change them, e.g.\n\nctx-size = 65536"
    )
    HINT = (
        "Keys are llama-server flags without the dashes. Saved presets apply on the next model load; "
        "a loaded model whose settings changed is unloaded."
    )

    def _setup(self, config: Config) -> None:
        self.svc = next((s for s in config.services if s.kind == "llamacpp"), None)
        self.path = P.preset_path(self.svc)
        self.presets = P.Presets.load(self.path)

    def _installed(self) -> set[str]:
        """Models in --models-dir, plus what the running router can load from disk (models a
        preset section points at with model = ..., and cached downloads). Not every name the
        router lists: it lists each preset section, even one whose model file was deleted."""
        installed = set(P.model_names(P.models_dir(self.svc)))
        if self.orch is not None and self.svc is not None:
            adapter = getattr(self.orch, "adapters", {}).get(self.svc.id)
            try:
                if adapter is not None and hasattr(adapter, "models_on_disk"):
                    installed |= set(adapter.models_on_disk())
            except Exception:  # noqa: BLE001 - the list from disk is enough
                log.debug("llama.cpp model list unavailable", exc_info=True)
        return installed

    def _model_files(self, name: str) -> list[Path]:
        """The model as its preset names it (model / m), else as --models-dir holds it, else as the
        router reports it; then the projector and draft the preset names."""
        if self.svc is None:
            return []
        opts = P.options(self.presets.sections.get(name, ""))

        def named(*keys: str) -> list[Path]:
            return [P._resolve(self.svc, opts[k]) for k in keys if opts.get(k)]

        files = named("model", "m") or P.model_files(P.models_dir(self.svc), name)
        if not files and self.orch is not None:
            adapter = getattr(self.orch, "adapters", {}).get(self.svc.id)
            if adapter is not None and hasattr(adapter, "model_file") and (path := adapter.model_file(name)):
                files = [Path(path)]
        files += named("mmproj", "mm", "model-draft", "md")
        return [p for i, p in enumerate(files) if p.is_file() and p not in files[:i]]

    def _after_write(self, presets: P.Presets) -> None:
        self._reload_llama()

    def _completions(self, name: str | None) -> list[completion.Entry]:
        if not hasattr(self, "_llama_entries"):
            argv = self.svc.argv() if self.svc else []
            self._llama_entries = completion.llama_entries(argv[0]) if argv else []
        return self._llama_entries

    def _reload_llama(self) -> None:
        """Have a running router re-read the preset file (GET /models?reload=1)."""
        if self.svc is None or not self.svc.url:
            return
        from .adapters import AdapterError, http_json
        from .processes import port_open

        url = self.svc.url.rstrip("/") + "/models?reload=1"
        port = self.svc.port()

        # Only plain values in here, never self: if the thread held the last reference to this
        # widget, Qt would destroy it off the GUI thread and crash.
        def run() -> None:
            if not port_open(port):
                return
            try:
                http_json("GET", url, timeout=30)
            except AdapterError as e:
                log.warning("llama.cpp did not reload presets: %s", e)

        threading.Thread(target=run, daemon=True).start()
