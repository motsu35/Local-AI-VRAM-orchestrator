"""Settings tab for Strata / PolyStrata profiles: shared defaults plus each profile's own
settings (see strata_presets)."""

from __future__ import annotations

import html
import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QLabel, QStyle, QToolTip, QWidget

from . import benchmark as B
from . import strata_presets as S
from .presets import DEFAULTS
from .presets_store import judge_strata
from .presets_tab import PresetsTab

log = logging.getLogger(__name__)

# Explicit lines: the note is as wide as its longest line, and the key table below is fitted to it.
UNDOCUMENTED_NOTE = [
    "PolyStrata reads more profile keys than it documents.",
    "Only its documented keys and keys already in your profiles autocomplete;",
    "the keys below do not. This list is a best-effort guess, made by scanning",
    "PolyStrata's source code; some belong to nested blocks (vision.*, images.*).",
]
GAP = "    "  # between table columns


def columns(items: list[str], width: int, metrics: QFontMetrics) -> list[list[str]]:
    """Split `items` into as many columns (filled top to bottom, like `ls`) as fit in `width`
    pixels: the table never comes out wider than the note above it."""
    if not items:
        return []
    gap = metrics.horizontalAdvance(GAP)
    best = [items]
    for n in range(2, len(items) + 1):
        rows = -(-len(items) // n)
        cols = [items[i * rows : (i + 1) * rows] for i in range(n)]
        cols = [c for c in cols if c]
        total = sum(max(metrics.horizontalAdvance(x) for x in c) for c in cols) + gap * (len(cols) - 1)
        if total > width:
            break
        best = cols
    return best


def undocumented_tooltip(keys: list[str], metrics: QFontMetrics) -> str:
    note = "<br>".join(html.escape(line) for line in UNDOCUMENTED_NOTE)
    width = max(metrics.horizontalAdvance(line) for line in UNDOCUMENTED_NOTE)
    cols = columns(keys, width, metrics)
    gap = metrics.horizontalAdvance(GAP)
    rows = max((len(c) for c in cols), default=0)
    table = ""
    for r in range(rows):
        cells = []
        for i, c in enumerate(cols):
            if i:
                cells.append(f'<td width="{gap}"></td>')
            cells.append(f'<td style="white-space:pre">{html.escape(c[r]) if r < len(c) else ""}</td>')
        table += f"<tr>{''.join(cells)}</tr>"
    if not keys:
        table = "<tr><td><i>(none found)</i></td></tr>"
    return (
        f'<p style="white-space:pre">{note}</p>'
        f'<table cellspacing="0" cellpadding="0">{table}</table>'
    )


class StrataPresetsTab(PresetsTab):
    DEFAULTS_TITLE = "Defaults (every profile that does not set the key itself)"
    DEFAULTS_PLACEHOLDER = (
        "No defaults yet. Settings added here go into every strata-*.json that does not set them, e.g.\n\n"
        "reasoning_effort = medium\n"
        "sampling.temperature = 0.6\n"
        "--conversation-cache-mib = auto"
    )
    OVERRIDE_LABEL = "Settings of <b>{name}</b> (its strata-*.json; paths are left out)"
    REMOVE_TOOLTIP = (
        "Delete this model's strata-*.json (and its .bak / .setup-orig copies): its model files are not on disk."
    )
    PLACEHOLDER = (
        "This profile sets nothing beyond its paths.\n"
        "Add lines to change its strata-<model>.json, e.g.\n\n"
        "--max-context = 262144\n"
        "reasoning_effort = medium\n"
        "sampling.temperature = 0.6\n"
        "!--no-draft"
    )
    SAVE_TOOLTIP = (
        "Writes the defaults to strata-presets.ini and the settings of every profile to its strata-*.json, "
        "not only the profile selected: edits made to other profiles since the last save are saved too."
    )
    SAVED_TEXT = "Defaults and all profiles saved successfully!"
    HINT = (
        "A model's own settings win over the defaults; delete a line to use the default (or drop the setting). "
        "--flag = value is an engine flag, key = value a profile key (dotted for nested), !key removes it. "
        "Saving writes every strata-*.json; PolyStrata uses a change the next time it switches to that model, "
        "and is restarted (once idle) when the model it has now changed."
    )

    KIND = "strata"
    WATCH = "strata"
    _judge = staticmethod(judge_strata)

    def _footer_widgets(self) -> list[QWidget]:
        icon = QLabel()
        size = self.style().pixelMetric(QStyle.PM_SmallIconSize)
        icon.setPixmap(self.style().standardIcon(QStyle.SP_MessageBoxInformation).pixmap(size, size))
        icon.setCursor(Qt.WhatsThisCursor)
        icon.setToolTip(undocumented_tooltip(self.store.undocumented(), QFontMetrics(QToolTip.font())))
        self.info_icon = icon
        return [icon]

    def _options(self, body: str) -> dict[str, str]:
        return S.options(body)

    def _render(self, key: str, value: str) -> str:
        return S.render(key, value)

    def _problems(self) -> list[str]:
        return S.problems(self.presets)

    def _after_save(self) -> None:
        ranges = {m: self.presets.sections[m] for m in self._ranges if m in self.presets.sections}
        self._reload_sections()
        for model, body in ranges.items():  # the ranges stay in the text until benchmarked
            for key in self._ranges[model]:
                if (text := B.value_of(body, key)) is not None:
                    self._set_value(model, key, text)

    def _reload_sections(self) -> None:
        """Show the profiles as written (normalised lines, defaults no longer listed as own)."""
        data = self.store.load()
        for name, body in data["sections"].items():
            if name != DEFAULTS:
                self.presets.sections[name] = body
        self._saved = self.presets.dumps()
        item = self.models.currentItem()
        if item is not None:
            self._select(item, None)
        for i in range(self.models.count()):
            self._style_item(self.models.item(i))
