"""Settings tab for Strata / PolyStrata profiles: shared defaults plus each profile's own
settings (see strata_presets)."""

from __future__ import annotations

import html
import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QLabel, QMessageBox, QStyle, QToolTip, QWidget

from . import completion
from . import strata_presets as S
from .config import Config
from .presets import DEFAULTS, Presets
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
        "Saving writes every strata-*.json; PolyStrata uses a change the next time it switches to that model "
        "or restarts."
    )

    def _setup(self, config: Config) -> None:
        self.svc = next((s for s in config.services if s.kind == "polystrata"), None)
        self.path = S.STRATA_PRESETS_PATH
        self.directory = S.profiles_dir(self.svc)
        self._profiles = S.profiles(self.directory)
        self.presets = S.load(self.path)
        for name, paths in self._profiles.items():
            own = S.own_settings(paths[0])
            self.presets.sections[name] = "\n".join(S.render(k, v) for k, v in own.items())

    def _installed(self) -> set[str]:
        """Profiles whose model files are all on disk; the rest show as not installed."""
        return {name for name, paths in self._profiles.items() if all(S.installed(p) for p in paths)}

    def _model_files(self, name: str) -> list[Path]:
        files: list[Path] = []
        for path in self._profiles.get(name, []):
            files += [p for p in S.gguf_files(path) if p not in files]
        return files

    def _remove_question(self, name: str) -> str:
        files = [p for path in self._profiles.get(name, []) for p in S.profile_files(path)]
        listed = "<br>".join(html.escape(str(p)) for p in files)
        return (
            f"The model files of <b>{html.escape(name)}</b> are not on disk.<br>"
            f"Delete its PolyStrata profile?<br><br>{listed}"
        )

    def _remove_from_disk(self, name: str) -> str | None:
        paths = self._profiles.get(name, [])
        start = S.config_profile(self.svc)
        if start is not None and any(p.resolve() == start.resolve() for p in paths):
            QMessageBox.warning(
                self,
                "Remove model config",
                f"{start.name} is the profile PolyStrata starts with (--config in the PolyStrata service).\n"
                "Point the service at another profile first.",
            )
            return None
        try:
            for path in paths:
                S.remove_profile(path)
        except OSError as e:
            QMessageBox.warning(self, "Remove model config", f"Could not delete the profile:\n{e}")
            return None
        self._profiles.pop(name, None)
        saved = Presets.parse(self._saved)
        saved.sections.pop(name, None)
        return saved.dumps()

    # ----- completion -------------------------------------------------------------------

    def _engine(self, path: Path) -> str | None:
        cfg = S.read(path) or {}
        exe = cfg.get("exe")
        if not exe:
            return None
        return exe if os.path.isabs(exe) else os.path.join(cfg.get("cwd") or str(path.parent), exe)

    def _profile_keys(self) -> list[completion.Entry]:
        if not hasattr(self, "_keys"):
            root = completion.polystrata_root(self.directory)
            documented = completion.documented_keys(root)
            in_use = completion.keys_in_use([S.own_settings(p) for ps in self._profiles.values() for p in ps])
            self._keys = documented + [e for e in in_use if e.name not in {d.name for d in documented}]
            covered = {e.name for e in self._keys}
            self._undocumented = completion.undocumented_keys(root, covered, S.HIDDEN_TOP)
        return self._keys

    def _completions(self, name: str | None) -> list[completion.Entry]:
        paths = self._profiles.get(name, []) if name else [p for ps in self._profiles.values() for p in ps]
        engines = dict.fromkeys(e for e in map(self._engine, paths) if e)  # each engine once, in order
        flags = [entry for exe in engines for entry in completion.engine_entries(exe)]
        return flags + self._profile_keys()

    def _footer_widgets(self) -> list[QWidget]:
        self._profile_keys()
        icon = QLabel()
        size = self.style().pixelMetric(QStyle.PM_SmallIconSize)
        icon.setPixmap(self.style().standardIcon(QStyle.SP_MessageBoxInformation).pixmap(size, size))
        icon.setCursor(Qt.WhatsThisCursor)
        icon.setToolTip(undocumented_tooltip(self._undocumented, QFontMetrics(QToolTip.font())))
        self.info_icon = icon
        return [icon]

    def _options(self, body: str) -> dict[str, str]:
        return S.options(body)

    def _render(self, key: str, value: str) -> str:
        return S.render(key, value)

    def _preview_extra(self, name: str, shown: set[str]) -> list[str]:
        lines = []
        for path in self._profiles.get(name, []):
            setup = {k: v for k, v in S.hidden_settings(path).items() if k not in shown}
            if setup:
                lines.append(f"; paths and setup's keys ({path.name}), not changed here:")
                lines += [S.render(k, v) for k, v in setup.items()]
        return lines

    def _problems(self) -> list[str]:
        return S.problems(self.presets)

    def _write(self) -> None:
        S.save_defaults(self.presets.sections.get(DEFAULTS, ""), self.path)
        models = {n: b for n, b in self.presets.sections.items() if n != DEFAULTS}
        changed = S.apply(self.presets.sections.get(DEFAULTS, ""), self.directory, models)
        if changed:
            log.info("Strata settings: updated %s", ", ".join(changed))

    def _after_write(self, presets: Presets) -> None:
        # _write() already updated the profiles. Only a removed (not installed) section lands here.
        pass

    def save(self) -> bool:
        ok = super().save()
        if ok:
            self._reload_sections()
        return ok

    def _reload_sections(self) -> None:
        """Show the profiles as written (normalised lines, defaults no longer listed as own)."""
        for name, paths in self._profiles.items():
            own = S.own_settings(paths[0])
            self.presets.sections[name] = "\n".join(S.render(k, v) for k, v in own.items())
        self._saved = self.presets.dumps()
        item = self.models.currentItem()
        if item is not None:
            self._select(item, None)
        for i in range(self.models.count()):
            self._style_item(self.models.item(i))

