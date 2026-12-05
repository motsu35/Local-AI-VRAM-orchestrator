"""What a presets tab edits, apart from the widgets: the one source of truth for its text.

A PresetsDocument holds the defaults and each model's settings as they are being edited, the
text last saved (to tell whether anything changed), and the benchmark ranges typed into a model's
settings. A range sits in the text (`min-p = 0.0,0.1,0.2`), but what is saved is the value the key
had before it, until a benchmark puts the fastest value in its place.

The editors show the document and write their edits into it; nothing else keeps a copy.
"""

from __future__ import annotations

from . import benchmark as B
from . import presets as P


class PresetsDocument:
    def __init__(self, header: str, sections: dict[str, str]):
        self.header = header
        self.sections = dict(sections)
        self.sections.setdefault(P.DEFAULTS, "")
        self.ranges: dict[str, dict[str, str]] = {}  # model -> {key: the value it had}
        self.saved = self.to_save().dumps()

    # ----- text --------------------------------------------------------------------------

    @property
    def defaults(self) -> str:
        return self.sections[P.DEFAULTS]

    @defaults.setter
    def defaults(self, text: str) -> None:
        self.sections[P.DEFAULTS] = text

    def section(self, model: str) -> str:
        return self.sections.get(model, "")

    def set_section(self, model: str, text: str) -> None:
        self.sections[model] = text

    def models(self) -> set[str]:
        """Models with a section (settings of their own, or an empty one)."""
        return {n for n in self.sections if n != P.DEFAULTS}

    def set_value(self, model: str, key: str, value: str) -> None:
        self.sections[model] = B.with_values(self.section(model), {key: value})

    # ----- benchmark ranges ----------------------------------------------------------------

    def ranges_of(self, model: str | None) -> dict[str, str]:
        return self.ranges.get(model or "", {})

    def add_range(self, model: str, key: str) -> str:
        """Note that `key` of `model` now holds a range; returns the value it had (kept to save)."""
        return self.ranges.setdefault(model, {}).setdefault(key, B.value_of(self.section(model), key) or "")

    def remove_range(self, model: str, key: str) -> str | None:
        """`key` of `model` is no longer a range; returns the value it had (None: it was not one)."""
        original = self.ranges.get(model, {}).pop(key, None)
        if model in self.ranges and not self.ranges[model]:
            del self.ranges[model]
        return original

    def forget_ranges(self, model: str) -> None:
        self.ranges.pop(model, None)

    def range_values(self, model: str) -> dict[str, list[str]]:
        """The values to try for each range of `model`; a range whose line was deleted is dropped."""
        out = {}
        for key in list(self.ranges_of(model)):
            text = B.value_of(self.section(model), key)
            if text is None:
                self.remove_range(model, key)
            else:
                out[key] = B.parse_values(text)
        return out

    # ----- saving ---------------------------------------------------------------------------

    def to_save(self) -> P.Presets:
        """The presets as they are to be written: each range back to the value it had."""
        sections = dict(self.sections)
        for model, ranges in self.ranges.items():
            if model in sections:
                present = {k: v for k, v in ranges.items() if B.value_of(sections[model], k) is not None}
                sections[model] = B.with_values(sections[model], present)
        return P.Presets(self.header, sections)

    def has_changes(self) -> bool:
        return self.to_save().dumps() != self.saved

    def mark_saved(self, written: P.Presets) -> None:
        self.saved = written.dumps()

    def take_written(self, sections: dict[str, str]) -> None:
        """The models' sections as the store wrote them (normalised), keeping each range in the text."""
        shown = {model: {key: B.value_of(self.section(model), key) for key in ranges}
                 for model, ranges in self.ranges.items()}
        for name, body in sections.items():
            if name != P.DEFAULTS:
                self.sections[name] = body
        self.saved = self.to_save().dumps()
        for model, values in shown.items():
            for key, text in values.items():
                if text is not None and model in self.sections:
                    self.set_value(model, key, text)

    def remove_model(self, model: str, saved: str | None) -> None:
        """`model`'s section was deleted on disk. `saved`: what is saved now, if the store says;
        otherwise what was saved, without that model."""
        self.sections.pop(model, None)
        self.ranges.pop(model, None)
        if saved is None:
            before = P.Presets.parse(self.saved)
            before.sections.pop(model, None)
            saved = before.dumps()
        self.saved = saved

    # ----- the files changed on disk ----------------------------------------------------------

    def differs_from_saved(self, disk: PresetsDocument) -> bool:
        return disk.saved != self.saved

    def take(self, disk: PresetsDocument) -> None:
        """Show what is on disk instead (nothing here is unsaved)."""
        self.header, self.sections, self.ranges, self.saved = disk.header, disk.sections, {}, disk.saved
