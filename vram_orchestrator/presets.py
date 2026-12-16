"""llama-server model presets (--models-preset INI) and the models it can serve (--models-dir).

The file is kept as text: each section's body is edited as-is, so comments survive.

A config the user disabled is a block of comments, which llama-server passes over:

    ; ----- BEGIN DISABLED CONFIG BLOCK ----- (<name>, disabled 2026-12-16)
    ; ctx-size = 65536
    ; ; a comment of its own
    ; ----- END DISABLED CONFIG BLOCK -----

Presets keeps these apart from the sections (Presets.disabled) and writes them at the end of the file.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .config import LLAMA_PRESETS_PATH, ServiceConfig

DEFAULTS = "*"
_SECTION = re.compile(r"^\s*\[(.+)\]\s*$")
# Same rules as llama.cpp common/preset.cpp
_DRAFT_PREFIXES = ("mtp-", "dspark-", "dflash-")


_BEGIN = re.compile(r"^\s*;\s*-+ BEGIN DISABLED CONFIG BLOCK -+ \((.+), disabled ([\d-]+)\)\s*$")
_END = re.compile(r"^\s*;\s*-+ END DISABLED CONFIG BLOCK -+\s*$")


@dataclass
class Disabled:
    """A section taken out of use."""

    body: str
    since: str  # yyyy-mm-dd


def _take_disabled(lines: list[str]) -> tuple[list[str], dict[str, Disabled]]:
    """The lines without the disabled blocks, and the blocks. One that is not whole (no end, or a line
    in it that is not a comment) is left where it is: those lines are somebody's, not ours."""
    rest: list[str] = []
    blocks: dict[str, Disabled] = {}
    i = 0
    while i < len(lines):
        if m := _BEGIN.match(lines[i]):
            end = next((j for j in range(i + 1, len(lines)) if not lines[j].lstrip().startswith(";")
                        or _END.match(lines[j]) or _BEGIN.match(lines[j])), None)
            if end is not None and _END.match(lines[end]) and m[1] not in blocks:
                body = [ln.lstrip()[1:].removeprefix(" ") for ln in lines[i + 1 : end]]
                blocks[m[1]] = Disabled("\n".join(body), m[2])
                i = end + 1
                continue
        rest.append(lines[i])
        i += 1
    return rest, blocks


def _disabled_text(name: str, d: Disabled) -> str:
    body = [f"; {line}".rstrip() for line in d.body.splitlines()]
    return "\n".join([f"; ----- BEGIN DISABLED CONFIG BLOCK ----- ({name}, disabled {d.since})", *body,
                      "; ----- END DISABLED CONFIG BLOCK -----"])


@dataclass
class Presets:
    header: str = "version = 1\n"
    # Section name -> body text (the lines after "[name]", comments included).
    sections: dict[str, str] = field(default_factory=dict)
    disabled: dict[str, Disabled] = field(default_factory=dict)  # by the name of the section each was

    @classmethod
    def parse(cls, text: str) -> Presets:
        header: list[str] = []
        sections: dict[str, list[str]] = {}
        current = header
        lines, disabled = _take_disabled(text.splitlines())
        for line in lines:
            if m := _SECTION.match(line):
                current = sections.setdefault(m.group(1).strip(), [])
            else:
                current.append(line)
        return cls(
            header="\n".join(header).strip("\n") + "\n",
            sections={name: "\n".join(lines).strip("\n") for name, lines in sections.items()},
            disabled=disabled,
        )

    @classmethod
    def load(cls, path: Path) -> Presets:
        try:
            return cls.parse(path.read_text())
        except FileNotFoundError:
            return cls(sections={DEFAULTS: ""})

    def dumps(self) -> str:
        parts = [self.header.strip("\n")]
        for name, body in self.sections.items():
            # An override with nothing left in it is dropped; the defaults section always stays.
            if name != DEFAULTS and not body.strip():
                continue
            parts.append(f"[{name}]\n{body.strip(chr(10))}".rstrip())
        parts += [_disabled_text(name, d) for name, d in self.disabled.items()]
        return "\n\n".join(p for p in parts if p) + "\n"

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.dumps())
        tmp.replace(path)


def options(body: str) -> dict[str, str]:
    """key -> value for the non-comment lines of a section body."""
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if line and line[0] not in ";#" and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def inherited(defaults: str, override: str) -> dict[str, str]:
    """Default options a model gets because its override does not set them."""
    own = options(override)
    return {k: v for k, v in options(defaults).items() if k not in own}


@dataclass
class Interpreted:
    """What a model runs with beyond its own section, as llama-server reads the file."""

    inherited: dict[str, str]  # the defaults that apply
    notes: list[str]  # the settings that do nothing, and why


def interpret(defaults: str, override: str, canonical: Callable[[str], str]) -> Interpreted:
    """Several names can stand for one option (c, ctx-size); `canonical(key)` is the same for all of them.
    A model's own value replaces the default under any name. Within one section llama-server takes the
    name that sorts last, whatever the order of the lines (common/preset.cpp reads them into a map)."""
    notes = []

    def read(body: str, whose: str) -> dict[str, tuple[str, str]]:
        """option -> (the name it is taken from, its value)"""
        out: dict[str, tuple[str, str]] = {}
        for key, value in sorted(options(body).items()):
            if (other := out.get(canonical(key))) is not None:
                notes.append(f"{other[0]} = {other[1]}  ({whose}: {key} = {value} sets the same option, and wins)")
            out[canonical(key)] = (key, value)
        return out

    own, shared = read(override, "this model"), read(defaults, "defaults")
    inherited = {}
    for option, (key, value) in shared.items():
        if option not in own:
            inherited[key] = value
        elif own[option][0] != key:
            notes.append(f"{key} = {value}  (defaults: this model's {own[option][0]} sets the same option)")
    order = list(options(defaults))
    return Interpreted(dict(sorted(inherited.items(), key=lambda kv: order.index(kv[0]))), notes)


def preset_path(svc: ServiceConfig | None) -> Path:
    return (svc.path_arg("--models-preset") if svc else None) or LLAMA_PRESETS_PATH


def models_dir(svc: ServiceConfig | None) -> Path | None:
    return svc.path_arg("--models-dir") if svc else None


def _is_companion(fname: str) -> bool:
    return "mmproj" in fname or fname.startswith(_DRAFT_PREFIXES)


def model_names(directory: Path | None) -> list[str]:
    """Model names llama-server derives from --models-dir (file names only, nothing is opened).

    A .gguf directly in the folder is named after its file without ".gguf"; a subfolder
    holding a model .gguf is one model named after the subfolder.
    """
    if directory is None:
        return []
    names = []
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return []
    for entry in entries:
        if entry.is_dir():
            try:
                files = [e.name for e in os.scandir(entry.path) if e.is_file()]
            except OSError:
                continue
            if any(f.endswith(".gguf") and not _is_companion(f) for f in files):
                names.append(entry.name)
        elif entry.is_file() and entry.name.endswith(".gguf") and not _is_companion(entry.name):
            names.append(entry.name.replace(".gguf", ""))
    return sorted(names, key=str.lower)


def _first_shard(fname: str) -> bool:
    """Not a later shard of a split GGUF (name-00002-of-00003.gguf)."""
    return "-of-" not in fname or "-00001-of-" in fname


def model_files(directory: Path | None, name: str) -> list[Path]:
    """The .gguf files behind model `name` in --models-dir, the way model_names() finds it: the
    model's own file first (the first shard of a split one), then companions (mmproj, drafts)."""
    if directory is None:
        return []
    single = directory / f"{name}.gguf"
    if single.is_file():
        return [single]
    try:
        files = sorted(e.name for e in os.scandir(directory / name) if e.is_file() and e.name.endswith(".gguf"))
    except OSError:
        return []
    files = [f for f in files if _first_shard(f)]
    own = [f for f in files if not _is_companion(f)]
    return [directory / name / f for f in own + [f for f in files if _is_companion(f)]]


def map_values(body: str, new: Callable[[str], str | None]) -> tuple[str, list[tuple[str, str]]]:
    """A section body with `new(value)` in place of each setting's value it is not None for, and what
    changed: (before, after), each once. Everything else in the text stays."""
    lines, changed = body.splitlines(), {}
    for i, line in enumerate(lines):
        if (span := value_span(line)) is None:
            continue
        value = line[span[0] : span[1]]
        if (after := new(value)) is not None:
            changed[value] = after
            lines[i] = line[: span[0]] + after + line[span[1] :]
    return "\n".join(lines), list(changed.items())


# ----- one line of a section ------------------------------------------------------------


def key_span(line: str) -> tuple[int, int] | None:
    """Where the setting name is in a preset line: after the indent and an optional "!", up to
    "=" (or the end of a bare --flag). None for blank lines and comments."""
    start = len(line) - len(line.lstrip())
    if start == len(line) or line[start] in ";#":
        return None
    if line[start] == "!":
        start += 1
        while start < len(line) and line[start].isspace():
            start += 1
    end = line.find("=", start)
    end = len(line) if end < 0 else end
    while end > start and line[end - 1].isspace():
        end -= 1
    return (start, end) if end > start else None


def value_span(line: str) -> tuple[int, int] | None:
    """Where the value is in a "key = value" line (without the spaces around it)."""
    if key_span(line) is None or "=" not in line:
        return None
    start = line.index("=") + 1
    end = len(line.rstrip())
    while start < end and line[start].isspace():
        start += 1
    return (start, end) if end > start else None


def line_key(line: str) -> str | None:
    span = key_span(line)
    return line[span[0] : span[1]] if span else None
