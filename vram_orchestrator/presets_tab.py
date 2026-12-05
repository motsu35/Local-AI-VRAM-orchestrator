"""Settings tabs for model presets: shared defaults plus per-model overrides.

PresetsTab holds the layout and editing; LlamaPresetsTab (llama-server --models-preset) and
strata_tab.StrataPresetsTab (PolyStrata profiles) differ in wording and in how a line is read.
Files, the tools' --help and benchmarks are a store's (presets_store.py), which runs where the
files are: here, or in a headless orchestrator on another machine."""

from __future__ import annotations

import html
import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPalette, QTextCharFormat, QTextCursor
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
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

from . import benchmark as B
from . import completion
from . import presets as P
from .completing_edit import CompletingEdit, KeyInfo, line_key, value_span
from .config import Config
from .model_info import ModelInfoView
from .presets_store import StoreError, judge_llama, store_for

log = logging.getLogger(__name__)

INSTALLED = Qt.UserRole + 1
SAVED_COLOR = "#3aa655"
SAVED_MS = 3000  # how long the confirmation replaces the hint under the editors
FAILED_COLOR = "#e5484d"
BENCH_DONE_MS = 15000  # how long a benchmark's outcome stays in the hint
BENCH_POLL_MS = 300
DISK_CHECK_MS = 1000
CHANGED_COLOR = "#d9822b"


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
    KIND = ""  # its store (presets_store.STORES)
    WATCH = ""  # its kind of file change (watch.py; Orchestrator.file_versions)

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

    def _preview_extra(self, name: str, shown: set[str]) -> list[str]:
        """More gray lines for the preview, after the inherited defaults."""
        return self.store.preview_extra(name, sorted(shown))

    def _problems(self) -> list[str]:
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
        return [Path(p) for p in self.store.model_files(name, self.presets.sections.get(name, ""))]

    def _after_save(self) -> None:
        """A save went through."""

    def _write(self) -> str | None:
        """Store self.presets (StoreError on failure). Returns a note about what else happens."""
        return self.store.write(self.presets.header, self.presets.sections)

    def __init__(self, config: Config, orch=None, parent=None):
        super().__init__(parent)
        self.orch = orch
        self.store = store_for(self.KIND, config, orch)
        self._completion_cache: dict[str | None, list] = {}
        self._key_cache: dict[str | None, dict] = {}
        data = self.store.load()
        self.path = data["path"]
        self.presets = P.Presets(data["header"], dict(data["sections"]))
        self.presets.sections.setdefault(P.DEFAULTS, "")
        self._saved = self.presets.dumps()
        self._model: str | None = None  # model whose overrides are in the editor
        self._previewing = False
        # Benchmark ranges typed into a model's settings: model -> {key: the value it had}. The
        # range is in the text (and shaded); saving writes the value it had instead.
        self._ranges: dict[str, dict[str, str]] = {}
        self._bench: dict | None = None  # the store's benchmark, as last polled
        self._bench_timer = QTimer(self)
        self._bench_timer.setInterval(BENCH_POLL_MS)
        self._bench_timer.timeout.connect(self._poll_bench)

        # Defaults
        self.defaults = _editor()
        self.defaults.setPlainText(self.presets.sections[P.DEFAULTS])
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
        self.override.textChanged.connect(self._mark_overrides)
        self.override.menu_hook = self._editor_menu
        self.bench = QPushButton("Start benchmark")
        self.bench.setVisible(False)
        self.bench.clicked.connect(self._toggle_bench)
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
        prow.addWidget(self.bench)
        prow.addWidget(self.preview)
        rl.addLayout(prow)

        self.info = ModelInfoView()
        if orch is not None and hasattr(orch, "gguf_header"):
            self.info.reader = orch.gguf_header  # the file is where the orchestrator runs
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
        self._poll_bench()  # a benchmark still running in the store (a headless orchestrator's)
        # Files changed outside the orchestrator (watch.py): follow the orchestrator's count of them.
        self._disk_version = self._file_version()
        self._disk_timer = QTimer(self)
        self._disk_timer.setInterval(DISK_CHECK_MS)
        self._disk_timer.timeout.connect(self._check_disk)
        self._disk_timer.start()

    # ----- model list -------------------------------------------------------------------

    def _fill_models(self, installed: set[str] | None = None) -> None:
        installed = self._installed() if installed is None else installed
        self._listed = (installed, {n for n in self.presets.sections if n != P.DEFAULTS})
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
            self._update_bench()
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
        self.override.set_describer(self._override_info)  # judge its keys as this model's
        self._shade()
        self._update_bench()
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
        return self.store.remove_question(name)

    def _remove_from_disk(self, name: str) -> str | None:
        """Delete a not-installed model's config from disk. Returns what is now saved (the
        text has_changes() compares with), or None when nothing was removed (already warned)."""
        try:
            saved = self.store.remove(name)
        except StoreError as e:
            QMessageBox.warning(self, "Remove model config", str(e))
            return None
        if saved is None:  # the store wrote nothing else: what was saved, without this model
            before = P.Presets.parse(self._saved)
            before.sections.pop(name, None)
            saved = before.dumps()
        return saved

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
        self._ranges.pop(name, None)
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

    # ----- changed on disk ---------------------------------------------------------------

    def _file_version(self) -> int:
        versions = self.orch.file_versions if self.orch is not None else {}
        return versions.get(self.WATCH, 0) if self.WATCH else 0

    def _check_disk(self) -> None:
        version = self._file_version()
        if version == self._disk_version or self._bench is not None:  # a benchmark writes its own files
            return
        self._disk_version = version
        self._disk_changed()

    def _disk_changed(self) -> None:
        """The presets file, the profiles or the models changed outside this tab: show them, keeping
        any edits not saved yet (and saying that saving overwrites what changed)."""
        try:
            data = self.store.load()
            installed = self._installed()
        except (StoreError, OSError) as e:
            log.warning("Could not read the changed presets: %s", e)
            return
        disk = P.Presets(data["header"], dict(data["sections"]))
        disk.sections.setdefault(P.DEFAULTS, "")
        if disk.dumps() != self._saved:
            if self.has_changes() or self._ranges:
                self.hint.setText(
                    f'<span style="color:{CHANGED_COLOR}"><b>{html.escape(Path(self.path).name)} changed on disk. '
                    "Saving overwrites that change with what is here; to see it instead, close Settings without "
                    "saving and open it again.</b></span>"
                )
                self._hint_timer.stop()
            else:
                self.presets = disk
                self._saved = disk.dumps()
                self.defaults.setPlainText(disk.sections[P.DEFAULTS])
                self._refill_models(installed)
                self._flash(f"{Path(self.path).name} changed on disk: reloaded.", SAVED_COLOR)
                return
        configured = {n for n in self.presets.sections if n != P.DEFAULTS}
        if (installed, configured) != getattr(self, "_listed", None):  # models came or went
            self._refill_models(installed)

    def _refill_models(self, installed: set[str]) -> None:
        current = self._model
        self._hide_preview()
        self.models.blockSignals(True)
        self.models.clear()
        self._fill_models(installed)
        self.models.blockSignals(False)
        for i in range(self.models.count()):
            if self.models.item(i).data(Qt.UserRole) == current:
                self.models.setCurrentRow(i)
                return
        self._select(None, None)

    # ----- benchmark ranges ---------------------------------------------------------------

    def _editor_menu(self, menu, cursor: QTextCursor) -> None:
        """Right click in a model's settings: benchmark the value on that line (first in the menu)."""
        line = cursor.block().text()
        key = line_key(line)
        ranges = self._ranges.get(self._model or "", {})
        busy = self._bench is not None and self._bench["model"] == self._model
        act = QAction("Benchmark value range…", menu)
        act.setEnabled(bool(self._model and key and "=" in line and not self._previewing and not busy))
        act.triggered.connect(lambda: self._ask_range(key))
        first = menu.actions()[0] if menu.actions() else None
        menu.insertAction(first, act)
        if key in ranges:
            undo = QAction(f"Remove benchmark range (back to {ranges[key] or 'empty'})", menu)
            undo.setEnabled(not busy and not self._previewing)
            undo.triggered.connect(lambda: self._remove_range(key))
            menu.insertAction(first, undo)
        menu.insertSeparator(first)

    def _ask_range(self, key: str) -> None:
        model = self._model
        if model is None:
            return
        current = B.value_of(self.presets.sections.get(model, ""), key) or ""
        text, ok = QInputDialog.getText(
            self, "Benchmark value range",
            f"Values of {key} to try, separated by commas (for example 0.0,0.2,0.3,0.5).\n"
            "Start benchmark runs the model with each and keeps the fastest at generating tokens.",
            text=current,
        )
        values = B.parse_values(text) if ok else []
        if not values:
            return
        ranges = self._ranges.setdefault(model, {})
        ranges.setdefault(key, current)  # the value it had before the first range
        self._set_value(model, key, ",".join(values))
        self._shade()
        self._update_bench()

    def _remove_range(self, key: str) -> None:
        model = self._model
        original = self._ranges.get(model or "", {}).pop(key, None)
        if model is None or original is None:
            return
        if not self._ranges[model]:
            del self._ranges[model]
        self._set_value(model, key, original)
        self._shade()
        self._update_bench()

    def _set_value(self, model: str, key: str, value: str) -> None:
        """Set `key`'s value in `model`'s settings; in the editor (undoable) when it is showing."""
        if model == self._model and not self._previewing:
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
                return
        self.presets.sections[model] = B.with_values(self.presets.sections.get(model, ""), {key: value})
        if model == self._model and not self._previewing:
            self.override.setPlainText(self.presets.sections[model])

    def _shade(self) -> None:
        ranges = self._ranges.get(self._model or "", {})
        self.override.set_shaded({
            key: f"<b>Benchmark range of {html.escape(key)}</b><br>Start benchmark tries each value and keeps the "
                 f"fastest. Until then, saving writes the value it had: {html.escape(original or '(empty)')}."
            for key, original in ranges.items()
        })

    def _without_ranges(self, sections: dict[str, str]) -> dict[str, str]:
        """The sections as they are to be saved: each range back to the value it had."""
        out = dict(sections)
        for model, ranges in self._ranges.items():
            if model in out:
                present = {k: v for k, v in ranges.items() if B.value_of(out[model], k) is not None}
                out[model] = B.with_values(out[model], present)
        return out

    # ----- running a benchmark --------------------------------------------------------------

    def benchmark_running(self) -> bool:
        """A benchmark is running and has not been asked to stop."""
        return self._bench is not None and not self._bench["finished"] and not self._bench["stopping"]

    def benchmark_model(self) -> str:
        return self._bench["model"] if self._bench else ""

    def stop_benchmark(self) -> None:
        if self._bench is not None:
            try:
                self.store.bench_stop()
            except StoreError as e:
                log.warning("Could not stop the benchmark: %s", e)
            self._poll_bench()

    def _toggle_bench(self) -> None:
        if self._bench is not None:
            self.stop_benchmark()
        else:
            self._start_bench()

    def _poll_bench(self) -> None:
        """Follow the store's benchmark: progress on the button, its outcome once it ends."""
        try:
            state = self.store.bench_state()
        except (StoreError, OSError) as e:
            log.warning("Could not read the benchmark's progress: %s", e)
            return
        if state is None:
            self._bench_timer.stop()
            self._bench = None
            self._update_bench()
            return
        self._bench = state
        if not state["finished"]:
            if not self._bench_timer.isActive():
                self._bench_timer.start()
            self._update_bench()
            return
        self._bench_timer.stop()
        self._bench = None
        try:
            self.store.bench_forget()
        except StoreError:
            pass
        self._bench_done(state["model"], state["results"], state["stopped"], state["error"])

    def _update_bench(self) -> None:
        bench = self._bench
        if bench is not None:
            done, total, frac = bench["done"], bench["total"], bench["frac"]
            self.bench.setVisible(True)
            if bench["stopping"]:
                self.bench.setText("Stopping benchmark…")
                self.bench.setEnabled(False)
            else:
                pct = int(100 * (done + frac) / total) if total else 0
                self.bench.setText(f"Stop benchmark - {pct}% ({done}/{total} tests done)")
                self.bench.setEnabled(True)
            self.bench.setToolTip(f"Benchmarking {bench['model']}. Click to stop it; the values stay as they are.")
            return
        ranges = self._ranges.get(self._model or "", {})
        self.bench.setVisible(bool(ranges))
        self.bench.setEnabled(True)
        self.bench.setText("Start benchmark")
        self.bench.setToolTip(
            "Run the model with each value of the shaded ranges (every combination) and put the fastest at "
            "generating tokens in their place. Each test loads the model through the orchestrator, warms it up, "
            "then measures until the speed settles."
        )

    def _start_bench(self) -> None:
        model = self._model
        if model is None:
            return
        self._collect()
        own = self.presets.sections.get(model, "")
        ranges = {}
        for key in list(self._ranges.get(model, {})):
            text = B.value_of(own, key)
            if text is None:  # its line was deleted
                self._ranges[model].pop(key)
                continue
            ranges[key] = B.parse_values(text)
        self._shade()
        self._update_bench()
        combos = B.combinations(ranges) if ranges else []
        if len(combos) < 2:
            QMessageBox.information(self, "Benchmark", "Give a range at least two values to compare.")
            return
        if len(combos) > B.MAX_TESTS:
            QMessageBox.warning(self, "Benchmark", f"{len(combos)} combinations is too many (at most {B.MAX_TESTS}).")
            return
        if self.orch is None:
            QMessageBox.warning(self, "Benchmark", "Benchmarks run through the orchestrator; it is not running.")
            return
        answer = QMessageBox.question(
            self, "Benchmark",
            f"Run {len(combos)} tests of <b>{html.escape(model)}</b>?<br><br>Each one loads the model with one "
            "combination of values (other services may be unloaded to make room), warms it up and generates "
            "until its speed settles: about a minute or more per test. Saving is off while it runs.",
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.store.bench_start(model, self.defaults.toPlainText(), own, combos)
        except StoreError as e:
            QMessageBox.warning(self, "Benchmark", str(e))
            return
        self._poll_bench()

    def _bench_done(self, model: str, results: list, stopped: bool, error: str) -> None:
        table = "<br>".join(
            html.escape(f"{B.describe(r.values)}: " + (f"{r.speed:.2f} tokens/s" if r.speed is not None else
                                                     f"failed ({r.error})"))
            for r in results
        )
        winner = B.best(results)
        if error:
            self._flash(f"Benchmark of {model} failed: {error}", FAILED_COLOR, table)
        elif stopped:
            self._flash(f"Benchmark of {model} stopped; the values were left as they are.", FAILED_COLOR, table)
        elif winner is None:
            first = next((r.error for r in results if r.error), "")
            self._flash(f"Benchmark of {model}: every test failed ({first}).", FAILED_COLOR, table)
        else:
            if self._model == model:
                self._hide_preview()
            for key, value in winner.values.items():
                self._set_value(model, key, value)
            self._ranges.pop(model, None)
            self._flash(
                f"Benchmark of {model}: fastest with {B.describe(winner.values)} at {winner.speed:.1f} tokens/s "
                "(put in its settings; not saved yet).", SAVED_COLOR, table,
            )
            for i in range(self.models.count()):
                if self.models.item(i).data(Qt.UserRole) == model:
                    self._style_item(self.models.item(i))
        self._shade()
        self._update_bench()

    def _flash(self, text: str, color: str, tooltip: str = "") -> None:
        self.hint.setText(f'<span style="color:{color}"><b>{html.escape(text)}</b></span>')
        self.hint.setToolTip(f"<p style='white-space:nowrap'>{tooltip}</p>" if tooltip else "")
        self._hint_timer.start(BENCH_DONE_MS)

    # ----- saving -----------------------------------------------------------------------

    def _collect(self) -> None:
        self._hide_preview()
        self.presets.sections[P.DEFAULTS] = self.defaults.toPlainText()

    def has_changes(self) -> bool:
        self._collect()
        return P.Presets(self.presets.header, self._without_ranges(self.presets.sections)).dumps() != self._saved

    def save(self) -> bool:
        if self.benchmark_running():
            QMessageBox.warning(
                self, "Save presets",
                f"A benchmark of {self.benchmark_model()} is running. Stop it, or save once it has finished.",
            )
            return False
        self._collect()
        shown = self.presets.sections
        self.presets.sections = self._without_ranges(shown)  # what is written: ranges as they were
        if problems := self._problems():
            self.presets.sections = shown
            QMessageBox.warning(self, "Save presets", "Not saved:\n\n" + "\n".join(problems))
            return False
        try:
            note = self._write()
        except (StoreError, OSError) as e:
            self.presets.sections = shown
            QMessageBox.warning(self, "Save presets", str(e))
            return False
        self._saved = self.presets.dumps()
        self.presets.sections = {**self.presets.sections, **{m: shown[m] for m in self._ranges if m in shown}}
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

    KIND = "llama"
    WATCH = "llama"
    _judge = staticmethod(judge_llama)
