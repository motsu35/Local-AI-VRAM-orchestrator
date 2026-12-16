"""What a folder of models holds: each model's weights, its quantisation, and the files that go with it
(vision projector, draft model). Only names, sizes and the first bytes of GGUF headers are read.

The layouts it understands, with <base> the folder:

    <base>/model.gguf                          a file on its own
    <base>/<model>/model.gguf                  one folder per model
    <base>/<model>/<QUANT>/model.gguf          one folder per model, one inside per quantisation

A model's folder (FoundModel.home) is the one its quantisations share; vision projectors and drafts in
it, or beside the weights, are the model's. Hidden folders and Strata's extras (<model>/strata/) are
not searched for models.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from . import gguf

log = logging.getLogger(__name__)

MAX_DEPTH = 4  # folders below the base that are searched
STRATA_EXTRAS = "strata"  # <model>/strata/: packs/<QUANT>/ and the draft head (rt/)
WEIGHTS = (".gguf", ".strata")

# UD-IQ4_XS, Q4_K_M, IQ3_S, BF16, SQ-64, ... as a whole part of a name.
_QUANT = r"(?:UD-)?(?:I?Q\d+(?:_(?:K|S|M|L|P|\d|XS|XXS|XL|XXL|NL))*|TQ\d_\d|BF16|F16|F32|MXFP4|NVFP4|SQ-\d+)"
_QUANT_IN = re.compile(rf"(?:^|[-._ ])({_QUANT})(?=$|[-._ ])", re.IGNORECASE)
_QUANT_ONLY = re.compile(_QUANT, re.IGNORECASE)
_SHARD = re.compile(r"^(?P<stem>.+)-(?P<n>\d{5})-of-(?P<count>\d{5})$")
_DRAFT_PREFIXES = ("mtp-", "dspark-", "dflash-")  # llama.cpp's (presets._DRAFT_PREFIXES), in any case


class Role(StrEnum):
    MODEL = "model"
    VISION = "vision"  # a vision projector (mmproj)
    DRAFT = "draft"  # a draft model
    PART = "part"  # another part of a model in Strata's own format (its engram table, its vision part)


def quant_in(name: str) -> str:
    """The quantisation a file or folder name says ("UD-IQ4_XS"), "" when it says none. The last one:
    it stands at the end, after the model's own name."""
    found = _QUANT_IN.findall(name)
    return found[-1].upper() if found else ""


def is_quant(name: str) -> bool:
    """The whole name is a quantisation, as a quantisation's folder is named."""
    return _QUANT_ONLY.fullmatch(name) is not None


def without_quant(stem: str) -> str:
    """A model's name from its file's: "Some-Model-12B-v1.0-Q4_K_M" -> "Some-Model-12B-v1.0"."""
    found = list(_QUANT_IN.finditer(stem))
    if not found:
        return stem
    last = found[-1]
    name = (stem[: last.start()] + stem[last.end() :]).strip("-._ ")
    return re.sub(r"[-._ ]i1$", "", name) or stem  # "i1": an imatrix quantisation's mark


def drop_quant(name: str, quant: str) -> str:
    """A folder's name without the quantisation `quant` in it: "Qwen4-35B-UD-Q4_K_M" and "UD-Q4_K_M" ->
    "Qwen4-35B". The name as it is when it does not have it, or is nothing else."""
    for q in (quant, quant[3:] if quant.upper().startswith("UD-") else ""):
        rest = re.sub(rf"(?:^|[-._ ]){re.escape(q)}(?=$|[-. ])", "", name, count=1, flags=re.IGNORECASE) if q else name
        if rest != name:
            return rest.strip("-._ ") or name
    return name


def stem_of(path: Path) -> str:
    """The file's name without its extension and shard number."""
    m = _SHARD.match(path.stem)
    return m["stem"] if m else path.stem


@dataclass
class FoundModel:
    """A model's weights in one quantisation, and where they are."""

    path: Path  # the file to load: the first shard of a split one
    shards: list[Path]
    size: int
    quant: str  # "" when neither its name nor its header says
    arch: str  # general.architecture; "" for Strata's own format or an unreadable header
    home: Path | None  # the model's folder; None for a file directly in the base folder
    vision: list[Path] = field(default_factory=list)
    drafts: list[Path] = field(default_factory=list)
    problem: str = ""  # why it cannot load as it is (a shard missing, not a GGUF file)
    linked: bool = False  # reached through a symbolic link: it is somewhere else, and stays there

    @property
    def native(self) -> bool:
        """In Strata's own format, not GGUF."""
        return self.path.suffix == ".strata"

    @property
    def name(self) -> str:
        """The model's name: its folder's, else its file's without the quantisation."""
        return self.home.name if self.home is not None else without_quant(stem_of(self.path))


@dataclass
class Found:
    base: Path
    models: list[FoundModel] = field(default_factory=list)
    # Vision projectors and drafts directly in the base folder: nothing there says whose they are.
    loose: dict[Path, Role] = field(default_factory=dict)


def _role(path: Path) -> Role:
    name = path.name.lower()
    if path.suffix == ".strata":
        return Role.PART if re.search(r"[-_.](vision|engram)", name) else Role.MODEL
    if "mmproj" in name:
        return Role.VISION
    return Role.DRAFT if name.startswith(_DRAFT_PREFIXES) else Role.MODEL


def _walk(base: Path):
    """(folder, its files) for the base folder and those in it, links to folders followed."""
    stack = [(base, 0)]
    while stack:
        folder, depth = stack.pop()
        files = []
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name.lower())
        except OSError as e:
            log.warning("Cannot look for models in %s: %s", folder, e)
            continue
        for entry in entries:
            try:
                if entry.is_dir():
                    if depth < MAX_DEPTH and not entry.name.startswith(".") and entry.name != STRATA_EXTRAS:
                        stack.append((Path(entry.path), depth + 1))
                elif entry.is_file() and entry.name.endswith(WEIGHTS):
                    files.append(Path(entry.path))
            except OSError:
                continue
        yield folder, files


def _home(base: Path, path: Path, shares: set[Path]) -> Path | None:
    """The folder of the model whose weights are at `path` (see the module's layouts). `shares`:
    folders that hold what a model's quantisations share."""
    parts = path.parent.relative_to(base).parts
    if len(parts) < 2:
        return base / parts[0] if parts else None
    above, own = path.parent.parent, path.parent
    if is_quant(own.name) or own.name.lower() in path.stem.lower() or above in shares:
        return above
    return own


def _linked(base: Path, path: Path) -> bool:
    while path != base:
        if path.is_symlink():
            return True
        path = path.parent
    return False


def _model(base: Path, path: Path, names: set[str], shares: set[Path]) -> FoundModel:
    problem, shards = "", [path]
    if m := _SHARD.match(path.stem):
        wanted = [f"{m['stem']}-{i:05d}-of-{m['count']}{path.suffix}" for i in range(1, int(m["count"]) + 1)]
        shards = [path.with_name(n) for n in wanted if n in names]
        if missing := len(wanted) - len(shards):
            problem = f"{missing} of its {len(wanted)} files missing"
    arch, quant = "", quant_in(stem_of(path))
    if path.suffix == ".gguf":
        try:
            arch, file_type = gguf.identity(path)
            quant = quant or gguf.FILE_TYPES.get(file_type, "")
        except (OSError, gguf.GGUFError, ValueError) as e:
            problem = problem or f"its header cannot be read ({e})"
    size = sum(p.stat().st_size for p in shards)
    home = _home(base, path, shares)
    if not quant and home is not None and home != path.parent:
        quant = path.parent.name  # kept in a folder of its own: that folder says what it is
    return FoundModel(path, shards, size, quant, arch, home, problem=problem,
                      linked=any(_linked(base, p) for p in shards))


def scan(base: Path) -> Found:
    """The models in `base`, by folder and file name."""
    found = Found(base)
    files = dict(_walk(base))
    roles = {p: _role(p) for paths in files.values() for p in paths}
    shares = {folder for folder, paths in files.items() if any(roles[p] is not Role.MODEL for p in paths)}
    shares |= {folder for folder in files if (folder / STRATA_EXTRAS).is_dir()}
    for folder, paths in files.items():
        names = {p.name for p in paths}
        for p in paths:
            m = _SHARD.match(p.stem)
            if roles[p] is not Role.MODEL or (m and int(m["n"]) != 1):
                continue
            try:
                found.models.append(_model(base, p, names, shares))
            except OSError as e:
                log.warning("Cannot look at %s: %s", p, e)
    for model in found.models:
        for folder in dict.fromkeys(f for f in (model.path.parent, model.home) if f is not None and f != base):
            for p in files.get(folder, []):
                if roles[p] is Role.VISION:
                    model.vision.append(p)
                elif roles[p] is Role.DRAFT:
                    model.drafts.append(p)
    found.loose = {p: roles[p] for p in files.get(base, []) if roles[p] in (Role.VISION, Role.DRAFT)}
    found.models.sort(key=lambda m: (m.name.lower(), m.path.name.lower()))
    return found
