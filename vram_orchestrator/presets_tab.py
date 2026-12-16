"""Settings tabs for model presets: shared defaults plus per-model overrides.

PresetsTab holds the layout, the model list, the editors and their preview, following changes on
disk, and saving. LlamaPresetsTab (llama-server --models-preset) and strata_tab.StrataPresetsTab
(PolyStrata profiles) differ in wording and in how a line is read. The text being edited is a
PresetsDocument's (presets_doc.py), benchmarks are BenchmarkControls' (presets_bench.py), and the
files, the tools' --help and running benchmarks are a store's (presets_store.py), in the
orchestrator.

The override editor writes its text into the document only for the model it is editing
(self._editing): None while a model is being switched to or previewed, so neither the preview's
gray text nor a model's text being loaded is ever taken for an edit."""

from __future__ import annotations

import html
import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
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
from .completing_edit import CompletingEdit, KeyInfo, line_key, value_span
from .config import Config
from .estimate_llama import long_name
from .form_tools import CHANGED_COLOR
from .model_info import ModelInfoView
from .presets_bench import SAVED_COLOR, BenchmarkControls
from .presets_doc import PresetsDocument
from .presets_store import PresetsKind, StoreError, judge_llama, store_for
from .watch import Changed

log = logging.getLogger(__name__)

INSTALLED = Qt.UserRole + 1
PREVIEW = "Preview full config"
SAVED_MS = 3000  # how long the confirmation replaces the hint under the editors
BENCH_DONE_MS = 15000  # how long a benchmark's outcome (or a note on saving) stays in the hint
DISK_CHECK_MS = 1000


def _editor() -> CompletingEdit:
    return CompletingEdit()


class PresetsTab(QWidget):
    TOOL: str  # whose presets these are, as its users call it
    shown = Signal()  # show_model(): bring this tab to the front
    manage = Signal(str)  # show this model's config in the management view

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
    KIND: PresetsKind  # its store (presets_store.STORES)
    WATCH: Changed  # the changes on disk it follows (Orchestrator.file_versions)

    @staticmethod
    def _judge(data: dict, key: str):
        """(entry, problem) for `key`, from the store's key_data()."""
        return None, None

    def _installed(self) -> set[str]:
        try:
            return set(self.store.installed())
        except (StoreError, OSError) as e:
            log.warning("Could not list the installed models: %s", e)
            return set()

    def _options(self, body: str) -> dict[str, str]:
        return P.options(body)

    def _render(self, key: str, value: str) -> str:
        return f"{key} = {value}"

    def _interpret(self, own: str) -> P.Interpreted:
        """What a model with the settings `own` gets from the defaults."""
        opts = self._options(own)
        return P.Interpreted({k: v for k, v in self._options(self.doc.defaults).items() if k not in opts}, [])

    def _preview_extra(self, name: str, shown: set[str]) -> list[str]:
        """More gray lines for the preview, after the inherited defaults."""
        return self.store.preview_extra(name, sorted(shown))

    def _problems(self, written: P.Presets) -> list[str]:
        """Why `written` cannot be saved (nothing: it can)."""
        return []

    def _completions(self, name: str | None) -> list[completion.Entry]:
        """What Tab offers in the editor for `name` (None: the defaults)."""
        if name not in self._completion_cache:
            self._completion_cache[name] = self.store.completions(name)
        return self._completion_cache[name]

    def _key_info(self, name: str | None, key: str) -> KeyInfo:
        """What `key` does in the editor for `name` (None: the defaults), and whether it is wrong.
        KeyInfo(None, None) says nothing either way."""
        if name not in self._key_cache:
            self._key_cache[name] = self.store.key_data(name)
        return KeyInfo(*self._judge(self._key_cache[name], key))

    def _override_info(self, key: str) -> KeyInfo:
        return self._key_info(self._model, key)

    def _footer_widgets(self) -> list[QWidget]:
        """Widgets at the left of the row under the model editor."""
        return []

    def _model_files(self, name: str) -> list[Path]:
        """The .gguf files behind `name` that are on disk: the model first, then companions."""
        return [Path(p) for p in self.store.model_files(name, self.doc.section(name))]

    def _after_save(self) -> None:
        """A save went through."""

    def _write(self, written: P.Presets) -> str | None:
        """Store `written` (StoreError on failure). Returns a note about what else happens."""
        return self.store.write(written.header, written.sections)

    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.store = store_for(self.KIND, config, orch)
        self._completion_cache: dict[str | None, list] = {}
        self._key_cache: dict[str | None, dict] = {}
        data = self.store.load()
        self.path = data["path"]
        self.doc = PresetsDocument(data["header"], data["sections"])
        self._model: str | None = None  # the model selected
        self._editing: str | None = None  # the model whose text the override editor holds, to edit
        self._previewing = False  # the override editor shows the preview (read-only)
        self.benchmark = BenchmarkControls(self)

        # Defaults
        self.defaults = _editor()
        self.defaults.setPlainText(self.doc.defaults)
        self.defaults.textChanged.connect(self._defaults_edited)
        self.defaults.setPlaceholderText(self.DEFAULTS_PLACEHOLDER)
        self.defaults.set_describer(lambda key: self._key_info(None, key))
        defaults_box = QGroupBox(self.DEFAULTS_TITLE)
        QVBoxLayout(defaults_box).addWidget(self.defaults)

        # Models + overrides
        self.models = QListWidget()
        self.models.currentItemChanged.connect(self._select)
        self.override_label = QLabel("Select a model to override its settings.")
        self.override = _editor()
        self.override.setEnabled(False)
        self.override.setPlaceholderText(self.PLACEHOLDER)
        self.override.textChanged.connect(self._override_edited)
        self.override.menu_hook = self._editor_menu
        self.bench = self.benchmark.button
        self.find = QPushButton("Find in management view")
        self.find.setToolTip("Show this config in model management: its model, performance check and history.")
        self.find.setEnabled(False)
        self.find.clicked.connect(lambda: self.manage.emit(self._model))
        self.preview = QPushButton(PREVIEW)
        self.preview.setToolTip(
            f"Preview the full config interpreted by {self.TOOL} with the defaults + any overwritten values. Useful if "
            "the engine has multiple keywords for the same setting, and you are unsure why a config is not behaving as "
            "expected."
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
        prow.addWidget(self.bench)
        prow.addWidget(self.find)
        prow.addWidget(self.preview)
        rl.addLayout(prow)

        self.info = ModelInfoView()
        if orch is not None:
            self.info.reader = orch.gguf_header  # the file is where the orchestrator runs
        right = QTabWidget()
        right.addTab(config_page, "Config")
        right.addTab(self.info, "Model info")
        right.currentChanged.connect(lambda _i: self.hide_preview())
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
        self.benchmark.poll()  # a benchmark still running in the store (started by an earlier Settings)
        # Files changed outside the orchestrator (watch.py): follow the orchestrator's count of them.
        self._disk_version = self._file_version()
        self._disk_timer = QTimer(self)
        self._disk_timer.setInterval(DISK_CHECK_MS)
        self._disk_timer.timeout.connect(self._check_disk)
        self._disk_timer.start()

    # ----- model list -------------------------------------------------------------------

    def _fill_models(self, installed: set[str] | None = None) -> None:
        installed = self._installed() if installed is None else installed
        self._listed = (installed, self.doc.models())
        configured = self._listed[1]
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
        font = item.font()
        font.setBold(bool(self._options(self.doc.section(item.data(Qt.UserRole)))))
        item.setFont(font)

    def style_model(self, model: str) -> None:
        for i in range(self.models.count()):
            if self.models.item(i).data(Qt.UserRole) == model:
                self._style_item(self.models.item(i))

    def _defaults_edited(self) -> None:
        self.doc.defaults = self.defaults.toPlainText()

    def _override_edited(self) -> None:
        if self._editing is None:  # loading a model's text, or the preview: not an edit
            return
        self.doc.set_section(self._editing, self.override.toPlainText())
        if item := self.models.currentItem():
            self._style_item(item)

    def _edit(self, model: str | None) -> None:
        """Put `model`'s text in the override editor, to edit (None: empty, nothing to edit)."""
        self._editing = None
        self.override.setPlainText(self.doc.section(model) if model else "")
        self._editing = model

    def current_model(self) -> str | None:
        return self._model

    def previewing(self) -> bool:
        return self._previewing

    def _select(self, current: QListWidgetItem | None, _previous) -> None:
        self.hide_preview()
        self._model = current.data(Qt.UserRole) if current is not None else None
        if current is None:
            self._edit(None)
            self.override.setEnabled(False)
            self.preview.setEnabled(False)
            self.find.setEnabled(False)
            self.remove.setVisible(False)
            self.override_label.setText("Select a model to override its settings.")
            self.benchmark.update()
            self._refresh_info()
            return
        name = self._model
        self.remove.setVisible(not current.data(INSTALLED))
        self.override_label.setText(self.OVERRIDE_LABEL.format(name=name))
        self.override.setEnabled(True)
        self.preview.setEnabled(True)
        self.find.setEnabled(True)
        self._edit(name)
        self.override.set_entries(self._completions(name))
        self.override.set_describer(self._override_info)  # judge its keys as this model's
        self.shade()
        self.benchmark.update()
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
        except (StoreError, OSError) as e:
            self.info.clear(f"Could not look for the files of {name}: {e}")
            return
        self.info.show_files(files, f"No .gguf file found for {name}.")

    def _remove_question(self, name: str) -> str:
        return self.store.remove_question(name)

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
        try:
            saved = self.store.remove(name)  # what is saved now (None: the same, without this model)
        except StoreError as e:
            QMessageBox.warning(self, "Remove model config", str(e))
            return
        self.hide_preview()
        self._model = self._editing = None
        # What is on disk now, with this tab's other unsaved edits still counted as changes.
        self.doc.remove_model(name, saved)
        self.models.takeItem(self.models.row(item))

    # ----- preview ----------------------------------------------------------------------

    def _toggle_preview(self, on: bool) -> None:
        if on:
            self._show_preview()
        else:
            self.hide_preview()

    def _show_preview(self) -> None:
        if self._model is None or self._editing is None:
            return
        own = self.doc.section(self._model)
        own_opts = self._options(own)
        interpreted = self._interpret(own)
        inherited = interpreted.inherited
        extra = self._preview_extra(self._model, set(own_opts) | set(inherited))
        self._editing = None  # the gray text below is not an edit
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
        if interpreted.notes:
            extra = ["; set, but not used:", *(f"; {note}" for note in interpreted.notes), *extra]
        for i, line in enumerate(extra):
            fmt = italic if line.startswith(";") else gray
            cursor.insertText(("\n" if inherited or i else "") + line, fmt)
        self.preview.blockSignals(True)
        self.preview.setChecked(True)
        self.preview.setText("Hide preview")
        self.preview.blockSignals(False)

    def hide_preview(self) -> None:
        if not self.previewing():
            return
        # Drop the preview's gray so the overrides read in the normal colour.
        self.override.document().clear()
        self.override.setCurrentCharFormat(QTextCharFormat())
        self.override.setReadOnly(False)
        self._previewing = False
        self._edit(self._model)
        self.override.moveCursor(QTextCursor.End)
        self.preview.blockSignals(True)
        self.preview.setChecked(False)
        self.preview.setText(PREVIEW)
        self.preview.blockSignals(False)

    def hideEvent(self, event) -> None:
        # Another settings tab: come back to the editable overrides.
        self.hide_preview()
        super().hideEvent(event)

    # ----- changed on disk ---------------------------------------------------------------

    def _file_version(self) -> int:
        versions = self.orch.file_versions if self.orch is not None else {}
        return versions.get(self.WATCH, 0)

    def _check_disk(self) -> None:
        version = self._file_version()
        if version == self._disk_version or self.benchmark.state is not None:  # it writes its own files
            return
        self._disk_version = version
        self.follow_disk()

    def follow_disk(self) -> None:
        """The presets file, the profiles or the models changed outside this tab: show them, keeping
        any edits not saved yet (and saying that saving overwrites what changed)."""
        try:
            data = self.store.load()
            installed = self._installed()
        except (StoreError, OSError) as e:
            log.warning("Could not read the changed presets: %s", e)
            return
        disk = PresetsDocument(data["header"], data["sections"])
        if self.doc.differs_from_saved(disk):
            if self.has_changes() or self.doc.ranges:
                self.hint.setText(
                    f'<span style="color:{CHANGED_COLOR}"><b>{html.escape(Path(self.path).name)} changed on disk. '
                    "Saving overwrites that change with what is here; to see it instead, close Settings without "
                    "saving and open it again.</b></span>"
                )
                self._hint_timer.stop()
            else:
                self.doc.take(disk)
                self.defaults.setPlainText(self.doc.defaults)
                self._refill_models(installed)
                self.flash(f"{Path(self.path).name} changed on disk: reloaded.", SAVED_COLOR)
                return
        if (installed, self.doc.models()) != self._listed:  # models came or went
            self._refill_models(installed)

    def _refill_models(self, installed: set[str]) -> None:
        current = self._model
        self.hide_preview()
        self.models.blockSignals(True)
        self.models.clear()
        self._fill_models(installed)
        self.models.blockSignals(False)
        for i in range(self.models.count()):
            if self.models.item(i).data(Qt.UserRole) == current:
                self.models.setCurrentRow(i)
                return
        self._select(None, None)

    # ----- benchmark ranges (presets_bench.BenchmarkControls) ----------------------------------

    def _editor_menu(self, menu, cursor: QTextCursor) -> None:
        self.benchmark.add_menu_actions(menu, cursor)

    def set_value(self, model: str, key: str, value: str) -> None:
        """Set `key`'s value in `model`'s settings; in the editor (undoable) when it is showing."""
        if model == self._editing:
            doc = self.override.document()
            block = None
            for i in range(doc.blockCount()):
                if line_key(doc.findBlockByNumber(i).text()) == key:
                    block = doc.findBlockByNumber(i)  # the last line of the key is the one read
            if block is not None:
                text = block.text()
                cursor = QTextCursor(block)
                span = value_span(text)
                if span is None:
                    cursor.movePosition(QTextCursor.EndOfBlock, QTextCursor.KeepAnchor)
                    indent = text[: len(text) - len(text.lstrip())]
                    cursor.insertText(f"{indent}{key} = {value}")
                else:
                    cursor.setPosition(block.position() + span[0])
                    cursor.setPosition(block.position() + span[1], QTextCursor.KeepAnchor)
                    cursor.insertText(value)
                return  # the edit reaches the document through _override_edited
        self.doc.set_value(model, key, value)
        if model == self._editing:
            self._edit(model)

    def show_model(self, model: str) -> None:
        """Open `model`'s settings in the editor (from the model management tab)."""
        self.shown.emit()
        for i in range(self.models.count()):
            if self.models.item(i).data(Qt.UserRole) == model:
                self.models.setCurrentRow(i)
                self.right_tabs.setCurrentIndex(0)
                return

    def _key_in(self, model: str, key: str) -> str:
        """`key` as `model`'s settings spell it, if they set it."""
        return key

    def add_settings(self, model: str, lines: str) -> None:
        """Put setting lines into `model`'s settings, over those of the same keys; not saved yet."""
        for line in lines.splitlines():
            key, span = line_key(line), value_span(line)
            if key is None:
                continue
            if span is not None:
                self.set_value(model, self._key_in(model, key), line[span[0] : span[1]])
                continue
            # A switch (--flag), or a removal (!--flag): a line of its own, in place of the key's others.
            kept = [ln for ln in self.doc.section(model).splitlines() if line_key(ln) != key]
            self.doc.set_section(model, "\n".join([*kept, line.strip()]))
            if model == self._editing:
                self._edit(model)
        self.style_model(model)

    def shade(self) -> None:
        self.override.set_shaded({
            key: f"<b>Benchmark range of {html.escape(key)}</b><br>Start benchmark tries each value and keeps the "
                 f"fastest. Until then, saving writes the value it had: {html.escape(original or '(empty)')}."
            for key, original in self.doc.ranges_of(self._model).items()
        })

    def benchmark_running(self) -> bool:
        return self.benchmark.running()

    def benchmark_model(self) -> str:
        return self.benchmark.model()

    def stop_benchmark(self) -> None:
        self.benchmark.stop()

    def flash(self, text: str, color: str, tooltip: str = "") -> None:
        self.hint.setText(f'<span style="color:{color}"><b>{html.escape(text)}</b></span>')
        self.hint.setToolTip(f"<p style='white-space:nowrap'>{tooltip}</p>" if tooltip else "")
        self._hint_timer.start(BENCH_DONE_MS)

    # ----- saving -----------------------------------------------------------------------

    def has_changes(self) -> bool:
        return self.doc.has_changes()

    def save(self) -> bool:
        if self.benchmark_running():
            QMessageBox.warning(
                self, "Save presets",
                f"A benchmark of {self.benchmark_model()} is running. Stop it, or save once it has finished.",
            )
            return False
        self.hide_preview()
        written = self.doc.to_save()  # each benchmark range as the value it had
        if problems := self._problems(written):
            QMessageBox.warning(self, "Save presets", "Not saved:\n\n" + "\n".join(problems))
            return False
        try:
            note = self._write(written)
        except (StoreError, OSError) as e:
            QMessageBox.warning(self, "Save presets", str(e))
            return False
        self.doc.mark_saved(written)
        self._after_save()
        self._show_saved(note)
        return True

    def _show_saved(self, note: str | None = None) -> None:
        """The hint under the editors says the save worked (and what else happens), for a few seconds."""
        text = self.SAVED_TEXT + (f" {note}" if note else "")
        self.hint.setText(f'<span style="color:{SAVED_COLOR}"><b>{html.escape(text)}</b></span>')
        self._hint_timer.start(BENCH_DONE_MS if note else SAVED_MS)

    def _restore_hint(self) -> None:
        self.hint.setText(html.escape(self.HINT))
        self.hint.setToolTip("")


class LlamaPresetsTab(PresetsTab):
    PLACEHOLDER = (
        "No overrides: this model uses the defaults.\nAdd key = value lines to change them, e.g.\n\nctx-size = 65536"
    )
    HINT = (
        "Keys are llama-server flags without the dashes. Saved presets apply on the next model load; "
        "a loaded model whose settings changed is unloaded."
    )

    TOOL = "llama.cpp"
    KIND = PresetsKind.LLAMA
    WATCH = Changed.LLAMA
    _judge = staticmethod(judge_llama)

    def _interpret(self, own: str) -> P.Interpreted:
        """As llama-server reads them: its --help says which names stand for one option (without it,
        the names known here)."""
        names = self.store.key_data(None).get("keys") or {}
        return P.interpret(self.doc.defaults, own, lambda key: names[key].name if key in names else long_name(key))

    def _key_in(self, model: str, key: str) -> str:
        """llama-server has several names for most settings (ctx-size, c)."""
        same = long_name(key)
        return next((k for k in self._options(self.doc.section(model)) if long_name(k) == same), key)
