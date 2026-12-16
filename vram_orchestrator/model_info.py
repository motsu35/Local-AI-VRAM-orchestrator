"""Read-only view of what a model's GGUF header says: overview, chat template, tensor types
per layer and every metadata key. Shown in the preset tabs' "Model info" tab.

Only headers are read (gguf.header); tensor data is never touched."""

from __future__ import annotations

import html
import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import gguf
from .form_tools import rich_label

log = logging.getLogger(__name__)

FULL_TEXT = Qt.UserRole + 1  # the whole value, shown below the tree when the row is selected
GiB, MiB, KiB = 1024**3, 1024**2, 1024
VALUE_LIMIT = 200  # characters of a value shown in the tree itself


def size(n: float) -> str:
    if n >= GiB:
        return f"{n / GiB:.2f} GiB"
    if n >= MiB:
        return f"{n / MiB:.1f} MiB"
    return f"{n / KiB:.1f} KiB"


def count(n: float) -> str:
    for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return str(int(n))


def value_text(value) -> str:
    """One metadata value as text (whole: the tree shortens it)."""
    if isinstance(value, gguf.ArrayInfo):
        head = ", ".join(repr(v) if isinstance(v, str) else str(v) for v in value.head)
        more = ", …" if value.count > len(value.head) else ""
        return f"{value.type}[{value.count}]: [{head}{more}]"
    if isinstance(value, list):
        return "[" + ", ".join(repr(v) if isinstance(v, str) else str(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _types_text(types: dict[str, int]) -> str:
    return ", ".join(f"{t} ×{n}" if n > 1 else t for t, n in sorted(types.items(), key=lambda kv: -kv[1]))


def overview(h: gguf.Header) -> list[tuple[str, str, str | None]]:
    """(label, value, full text or None) rows for the Overview group; keys that are absent are left out."""
    meta = h.metadata
    arch = str(meta.get("general.architecture", ""))
    rows: list[tuple[str, str, str | None]] = []

    def add(label: str, value, full: str | None = None) -> None:
        if value is not None and value != "":
            rows.append((label, str(value), full))

    def key(name: str):
        return meta.get(f"{arch}.{name}")

    add("Files", f"{len(h.paths)} shards" if len(h.paths) > 1 else os.path.basename(h.paths[0]), "\n".join(h.paths))
    add("File size", size(h.file_size))
    add("GGUF version", h.version)
    add("Architecture", arch)
    for label, k in (
        ("Name", "general.name"),
        ("Base name", "general.basename"),
        ("Fine-tune", "general.finetune"),
        ("Size label", "general.size_label"),
        ("Organization", "general.organization"),
        ("Quantized by", "general.quantized_by"),
        ("License", "general.license"),
        ("Repository", "general.repo_url"),
    ):
        add(label, meta.get(k))
    ftype = meta.get("general.file_type")
    if ftype is not None:
        add("File type", gguf.FILE_TYPES.get(int(ftype), f"{ftype}"))
    params = sum(t.n_elements for t in h.tensors)
    if params:
        weights = sum(t.nbytes for t in h.tensors)
        add("Parameters", f"{count(params)} ({params:,})")
        add("Bits per weight", f"{weights * 8 / params:.2f}")

    ctx = key("context_length")
    add("Context length (trained)", f"{int(ctx):,}" if ctx else None)
    for label, k in (
        ("Layers", "block_count"),
        ("Embedding length", "embedding_length"),
        ("Feed-forward length", "feed_forward_length"),
        ("Attention heads", "attention.head_count"),
        ("KV heads", "attention.head_count_kv"),
        ("Key length", "attention.key_length"),
        ("Value length", "attention.value_length"),
        ("Sliding window", "attention.sliding_window"),
        ("Experts", "expert_count"),
        ("Experts used", "expert_used_count"),
        ("Expert feed-forward length", "expert_feed_forward_length"),
        ("Full attention every", "full_attention_interval"),
        ("RoPE freq base", "rope.freq_base"),
        ("RoPE scaling", "rope.scaling.type"),
        ("RoPE scaling factor", "rope.scaling.factor"),
        ("RoPE original context", "rope.scaling.original_context_length"),
    ):
        v = key(k)
        if v is not None:
            text = value_text(v)
            add(label, text if len(text) <= VALUE_LIMIT else text[:VALUE_LIMIT] + "…", text)
    try:
        per_token = gguf.kv_cache_bytes(meta, 1)
    except (TypeError, ValueError, ZeroDivisionError):
        per_token = 0
    if per_token:
        at = f" · {size(per_token * int(ctx))} at {int(ctx):,}" if ctx else ""
        add("KV cache (f16)", f"{size(per_token)} per token{at}")

    add("Tokenizer", meta.get("tokenizer.ggml.model"))
    add("Tokenizer pre", meta.get("tokenizer.ggml.pre"))
    tokens = meta.get("tokenizer.ggml.tokens")
    if tokens is not None:
        add("Vocabulary", f"{tokens.count if isinstance(tokens, gguf.ArrayInfo) else len(tokens):,} tokens")
    for label, k in (
        ("BOS token id", "tokenizer.ggml.bos_token_id"),
        ("EOS token id", "tokenizer.ggml.eos_token_id"),
        ("Padding token id", "tokenizer.ggml.padding_token_id"),
        ("Add BOS", "tokenizer.ggml.add_bos_token"),
    ):
        add(label, meta.get(k))
    for k, v in meta.items():
        if k.startswith("general.sampling."):
            add(f"Sampling: {k.removeprefix('general.sampling.')}", value_text(v))
    return rows


def templates(meta: dict) -> dict[str, str]:
    """Chat templates by name ("default" for tokenizer.chat_template)."""
    out = {}
    for k, v in meta.items():
        if k == "tokenizer.chat_template" and isinstance(v, str):
            out["default"] = v
        elif k.startswith("tokenizer.chat_template.") and isinstance(v, str):
            out[k.removeprefix("tokenizer.chat_template.")] = v
    return out


def layers(tensors: list[gguf.TensorInfo]) -> dict[str, list[gguf.TensorInfo]]:
    """'blk.N' -> its tensors, in layer order; everything else under 'other'."""
    out: dict[str, list[gguf.TensorInfo]] = {}
    other = []
    for t in tensors:
        parts = t.name.split(".")
        if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit():
            out.setdefault(f"blk.{parts[1]}", []).append(t)
        else:
            other.append(t)
    ordered = dict(sorted(out.items(), key=lambda kv: int(kv[0].split(".")[1])))
    if other:
        ordered["other"] = other
    return ordered


class ModelInfoView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._files: list[Path] = []
        # Reads a file's header; the orchestrator's (over the control API) when the files are on
        # another machine.
        self.reader = lambda path: gguf.header(str(path))

        self.message = rich_label()
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.file = QComboBox()
        self.file.currentIndexChanged.connect(self._show_file)
        self.file_row = QWidget()
        fr = QHBoxLayout(self.file_row)
        fr.setContentsMargins(0, 0, 0, 0)
        fr.addWidget(QLabel("File:"))
        fr.addWidget(self.file, 1)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Name", "Value"])
        self.tree.setColumnWidth(0, 260)
        self.tree.setUniformRowHeights(True)
        self.tree.currentItemChanged.connect(self._show_detail)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)

        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.detail.setPlaceholderText("Select a row to see its whole value here.")

        split = QSplitter(Qt.Vertical)
        split.addWidget(self.tree)
        split.addWidget(self.detail)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.message)
        layout.addWidget(self.file_row)
        layout.addWidget(split, 1)
        self.clear("Select a model to see what its GGUF header says.")

    # ----- public -----------------------------------------------------------------------

    def clear(self, message: str) -> None:
        self._files = []
        self.file.blockSignals(True)
        self.file.clear()
        self.file.blockSignals(False)
        self.file_row.setVisible(False)
        self.tree.clear()
        self.detail.clear()
        self.message.setText(html.escape(message))
        self.message.setVisible(True)

    def show_files(self, files: list[Path], missing: str) -> None:
        """Show the header of files[0]; the others (mmproj, drafts) can be picked above the tree.
        `missing` is shown when there are no files."""
        if not files:
            self.clear(missing)
            return
        if files == self._files:
            return
        self._files = list(files)
        self.file.blockSignals(True)
        self.file.clear()
        for p in files:
            self.file.addItem(p.name, str(p))
            self.file.setItemData(self.file.count() - 1, str(p), Qt.ToolTipRole)
        self.file.blockSignals(False)
        self.file_row.setVisible(len(files) > 1)
        self._show_file(0)

    # ----- filling ----------------------------------------------------------------------

    def _show_file(self, index: int) -> None:
        if not 0 <= index < len(self._files):
            return
        path = self._files[index]
        self.tree.clear()
        self.detail.clear()
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            h = self.reader(path)
        except (OSError, gguf.GGUFError, ValueError, UnicodeDecodeError) as e:
            self.message.setText(html.escape(f"Could not read {path}:\n{e}"))
            self.message.setVisible(True)
            return
        except Exception as e:  # noqa: BLE001 - a malformed header must not break the dialog
            self.message.setText(html.escape(f"Could not read {path}: {type(e).__name__}: {e}"))
            self.message.setVisible(True)
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.message.setVisible(len(self._files) == 1)
        self.message.setText(f"<b>{html.escape(path.name)}</b>")
        self.message.setToolTip(str(path))
        try:
            self._fill(h)
        except Exception as e:  # noqa: BLE001 - say what went wrong instead of an empty tab
            log.exception("Showing the header of %s", path)
            self.tree.clear()
            self.message.setText(html.escape(f"Could not show {path.name}: {type(e).__name__}: {e}"))
            self.message.setVisible(True)

    def _group(self, title: str, value: str = "", expanded: bool = False) -> QTreeWidgetItem:
        item = QTreeWidgetItem(self.tree, [title, value])
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        item.setFirstColumnSpanned(not value)
        item.setExpanded(expanded)
        return item

    @staticmethod
    def _row(parent: QTreeWidgetItem, name: str, value: str, full: str | None = None) -> QTreeWidgetItem:
        shown = " ".join(value.split()) if "\n" in value else value
        if len(shown) > VALUE_LIMIT:
            shown = shown[: VALUE_LIMIT - 1] + "…"
        item = QTreeWidgetItem(parent, [name, shown])
        item.setData(0, FULL_TEXT, full if full is not None else value)
        item.setToolTip(0, name)
        return item

    def _fill(self, h: gguf.Header) -> None:
        self.tree.setUpdatesEnabled(False)
        try:
            ov = self._group("Overview", expanded=True)
            for label, value, full in overview(h):
                self._row(ov, label, value, full)

            chat = templates(h.metadata)
            first_template = None
            if chat:
                group = self._group("Chat template", expanded=True)
                for name, text in chat.items():
                    item = self._row(group, name, f"{len(text):,} characters (select to view)", text)
                    first_template = first_template or item

            total = sum(t.nbytes for t in h.tensors) or 1
            types = gguf.tensor_types(h.tensors)
            group = self._group("Tensor types", f"{len(h.tensors):,} tensors", expanded=True)
            for t, (n, elements, nbytes) in types.items():
                self._row(group, t, f"{n:,} tensor{'s' if n != 1 else ''} · {count(elements)} params · {size(nbytes)} ({nbytes * 100 / total:.1f}%)")

            group = self._group("Tensors by kind", "type of each kind of tensor, across layers")
            for role, role_types in gguf.tensor_roles(h.tensors).items():
                self._row(group, role, _types_text(role_types))

            group = self._group("Tensors by layer", f"{sum(1 for k in layers(h.tensors) if k != 'other')} layers")
            for layer, ts in layers(h.tensors).items():
                kinds: dict[str, int] = {}
                for t in ts:
                    kinds[t.type] = kinds.get(t.type, 0) + 1
                parent = self._row(group, layer, f"{_types_text(kinds)} · {size(sum(t.nbytes for t in ts))}")
                for t in ts:
                    name = t.name.removeprefix(layer + ".") if layer != "other" else t.name
                    shape = "×".join(str(d) for d in t.shape)
                    full = (
                        f"{t.name}\ntype:     {t.type}\nshape:    [{shape}]\n"
                        f"elements: {t.n_elements:,}\nsize:     {size(t.nbytes)} ({t.nbytes:,} bytes)"
                    )
                    self._row(parent, name, f"{t.type}  [{shape}]  {size(t.nbytes)}", full)

            group = self._group("Metadata", f"{len(h.metadata)} keys")
            for k, v in h.metadata.items():
                text = value_text(v)
                full = text
                if isinstance(v, gguf.ArrayInfo):
                    full += f"\n\n(first {len(v.head)} of {v.count:,} values; the rest is not read)"
                self._row(group, k, text, full)
        finally:
            self.tree.setUpdatesEnabled(True)
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, min(self.tree.columnWidth(0) + 16, 360))
        if first_template is not None:
            self.tree.setCurrentItem(first_template)

    # ----- interaction ------------------------------------------------------------------

    def _show_detail(self, current: QTreeWidgetItem | None, _previous) -> None:
        text = current.data(0, FULL_TEXT) if current is not None else None
        self.detail.setPlainText(text or "")

    def _menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        menu = QMenu(self)
        menu.addAction("Copy name", lambda: QGuiApplication.clipboard().setText(item.text(0)))
        full = item.data(0, FULL_TEXT) or item.text(1)
        menu.addAction("Copy value", lambda: QGuiApplication.clipboard().setText(full))
        menu.exec(self.tree.viewport().mapToGlobal(pos))
