"""Putting a folder of models in order: what would move where, and doing it.

plan() only looks: for each model that is not where its Layout wants it, the files to move, the
configs that name them (with the paths before and after), and why a model has to stay. carry_out() does
the moves of a plan the user confirmed. What it may touch is kept narrow on purpose:

- only files the plan lists are moved, each by a rename on the drive it is on: no copy, no deletion,
  and never onto something that exists;
- a model is moved whole or not at all: one problem with any of its files keeps all of it in place;
- when anything fails part way, every move made so far is undone and every config put back;
- folders are only removed when the moves left them empty.

Where a model goes (Layout):

    StrataLayout    <base>/<model>/<QUANT>/<weights>, with what its quantisations share in <model>/: the
                    vision projector, drafts, and Strata's packs (strata/packs/<QUANT>/)
    LlamaLayout     <base>/<model>/<weights, vision projector, draft>: llama-server's --models-dir looks
                    one folder deep, and takes each folder as one model named after it
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .model_folder import STRATA_EXTRAS, Found, FoundModel, stem_of

log = logging.getLogger(__name__)


class OrganizeError(Exception):
    """Nothing was changed (or everything was put back); the message says why."""


@dataclass
class Move:
    src: Path
    dst: Path
    what: str  # "weights", "vision projector", "draft model", "Strata pack"


@dataclass
class ModelPlan:
    key: str  # the model's file now (FoundModel.path)
    name: str
    quant: str
    moves: list[Move] = field(default_factory=list)
    # config -> [(a path it has now, the path it gets)]
    configs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    renames: dict[str, str] = field(default_factory=dict)  # the model's name in its tool: before -> after
    problem: str = ""  # why it stays where it is


@dataclass
class OrganizePlan:
    folder: Path
    models: list[ModelPlan] = field(default_factory=list)  # only those with something to move
    in_place: int = 0  # models that are where they belong
    notes: list[str] = field(default_factory=list)
    token: str = ""  # what the user confirmed: carrying it out is refused once the folder differs


# ----- paths in configs -------------------------------------------------------------------------------


class PathMap:
    """The paths that change: files, and folders with everything in them."""

    def __init__(self, moves: Iterable[Move]):
        self.moves = [(str(m.src), str(m.dst)) for m in moves]
        self._real = [(os.path.realpath(s), d) for s, d in self.moves]

    def new(self, value: str, base: Path | None = None) -> str | None:
        """The path `value` (relative: to `base`) gets, or None when it does not change."""
        if not isinstance(value, str) or "/" not in value:
            return None
        path = os.path.expanduser(value)
        if not os.path.isabs(path):
            path = os.path.join(base or "/", path)
        for text, moves in ((os.path.normpath(path), self.moves), (os.path.realpath(path), self._real)):
            for src, dst in moves:
                if text == src:
                    return dst
                if text.startswith(src + os.sep):
                    return dst + text[len(src):]
        return None


class Configs(Protocol):
    """The configs that may name a model's files (model_manager: Strata's profiles, llama.cpp's presets)."""

    def edits(self, paths: PathMap) -> dict[str, list[tuple[str, str]]]:
        """config -> [(path now, path then)] for what rewrite() would change."""

    def rewrite(self, paths: PathMap, renames: dict[str, str]) -> None:
        """Write the new paths (and the new names) into every config that has the old ones."""

    def files(self) -> list[Path]:
        """Every file rewrite() may write."""


# ----- where a model belongs --------------------------------------------------------------------------


@dataclass
class Place:
    weights: Path  # the folder for its weights
    shared: Path  # ... for its vision projector and drafts
    pack: Path | None = None  # ... that is its Strata pack


def _same_folder(parent: Path, name: str) -> Path:
    """parent/name, or the folder there whose name differs only in upper and lower case."""
    try:
        for entry in os.scandir(parent):
            if entry.name.lower() == name.lower() and entry.is_dir():
                return parent / entry.name
    except OSError:
        pass
    return parent / name


class Layout:
    def place(self, found: Found, model: FoundModel) -> Place | str:
        """Where `model` belongs, or why that cannot be said."""
        raise NotImplementedError

    def renames(self, found: Found, model: FoundModel, place: Place) -> dict[str, str]:
        """The names its tool knows the model by that change with the move: before -> after."""
        return {}


class StrataLayout(Layout):
    def place(self, found: Found, model: FoundModel) -> Place | str:
        if model.native:
            return "in Strata's own format: its setup expects all the parts side by side"
        home = model.home or _same_folder(found.base, model.name)
        if home.parent != found.base:  # <base>/<owner>/<model>/file, as some downloaders arrange it
            home = _same_folder(found.base, home.name)
        if model.home == home and model.path.parent != home:
            weights = model.path.parent  # already in a folder of its own inside the model's
        elif model.quant:
            weights = _same_folder(home, model.quant)
        else:
            return "neither its name nor its header says which quantisation it is"
        return Place(weights, home, _same_folder(home / STRATA_EXTRAS / "packs", weights.name))


class LlamaLayout(Layout):
    @staticmethod
    def _served(found: Found, folder: Path) -> FoundModel | None:
        """The model llama-server takes a folder for (it reads one per folder)."""
        return next((m for m in found.models if m.path.parent == folder), None)

    def place(self, found: Found, model: FoundModel) -> Place | str:
        folder, home = model.path.parent, model.home
        if folder.parent == found.base and self._served(found, folder) is model:
            return Place(folder, folder)
        alone = home is not None and not any(m.home == home for m in found.models if m is not model)
        name = home.name if alone else stem_of(model.path)
        target = _same_folder(found.base, name)
        return Place(target, target)

    def renames(self, found: Found, model: FoundModel, place: Place) -> dict[str, str]:
        if model.path.parent != found.base:
            return {}  # named after its folder, or too deep for the router to have seen
        before = model.path.name.replace(".gguf", "")  # as llama-server names a file (presets.model_names)
        return {before: place.weights.name} if before != place.weights.name else {}


# ----- planning ------------------------------------------------------------------------------------------


def _beside(path: Path) -> list[Path]:
    """A weights file and the marks a downloader keeps by its name (model.gguf.done)."""
    try:
        marks = sorted(p for p in path.parent.glob(_literal(path.name) + ".*") if p.is_file() and not p.is_symlink())
    except OSError:
        marks = []
    return [path, *marks]


def _literal(name: str) -> str:
    """`name` for a glob pattern, its own [ ] * ? as they are."""
    return "".join(f"[{c}]" if c in "*?[" else c for c in name)


def _device(path: Path) -> int | None:
    """The drive `path` is on, or would be on."""
    while not path.exists():
        if path == path.parent:
            return None
        path = path.parent
    return path.stat().st_dev


def _move_problem(move: Move, targets: dict[Path, str]) -> str:
    if move.src.is_symlink():
        return f"{move.src.name} is a link to another place"
    if os.path.lexists(move.dst):
        return f"{move.dst} exists already"
    if move.dst in targets:
        return f"{targets[move.dst]} goes to {move.dst} too"
    if _device(move.src) != _device(move.dst.parent):
        return f"{move.src.name} is on another drive (files are renamed, never copied)"
    blocked = next((p for p in (move.dst.parent, *move.dst.parent.parents) if p.exists()), None)
    if blocked is not None and not blocked.is_dir():
        return f"{blocked} is a file"
    return ""


def plan(found: Found, layout: Layout, configs: Configs, busy: dict[str, str],
         pack_of: Callable[[FoundModel], Path | None] = lambda model: None) -> OrganizePlan:
    """What would move, without moving anything. `busy`: models that may not move now (file -> why).
    `pack_of(model)`: the Strata pack its configs use."""
    out = OrganizePlan(found.base)
    targets: dict[Path, str] = {}  # where something goes already -> what
    claimed: set[Path] = set()  # sources another model's plan moves
    packs: dict[Path, int] = {}
    for m in found.models:
        if (pack := pack_of(m)) is not None:
            packs[pack] = packs.get(pack, 0) + 1
    # What lies loose in the base folder belongs to a model when the same config names both.
    named = {p: configs.edits(PathMap([Move(p, p, "")])).keys() for p in found.loose}
    for m in found.models:
        place = layout.place(found, m)
        if isinstance(place, str):
            out.notes.append(f"{m.name}: left where it is, {place}.")
            continue
        entry = ModelPlan(str(m.path), m.name, m.quant)
        wanted = [(f, place.weights, "weights") for shard in m.shards for f in _beside(shard)]
        shared = [(f, "vision projector") for f in m.vision] + [(f, "draft model") for f in m.drafts]
        if any(named.values()):
            mine = configs.edits(PathMap([Move(m.path, m.path, "")])).keys()
            shared += [(f, "vision projector" if role == "vision" else "draft model")
                       for f, role in found.loose.items() if named[f] & mine]
        wanted += [(f, place.shared, what) for f, what in shared]
        moves = [Move(src, folder / src.name, what) for src, folder, what in wanted
                 if src.parent != folder and src not in claimed]
        pack = pack_of(m)
        if place.pack is not None and pack is not None and pack != place.pack \
                and not pack.is_relative_to(place.shared / STRATA_EXTRAS):
            if packs[pack] > 1:
                out.notes.append(f"{m.name}: its pack {pack} stays, other models use it too.")
            else:
                moves.append(Move(pack, place.pack, "Strata pack"))
        if not moves:
            out.in_place += 1
            continue
        entry.moves = moves
        entry.configs = configs.edits(PathMap(moves))
        entry.renames = layout.renames(found, m, place)
        entry.problem = (m.problem or ("reached through a link" if m.linked else "") or busy.get(str(m.path), "")
                         or next((p for p in (_move_problem(mv, targets) for mv in moves) if p), ""))
        if not entry.problem:
            targets.update({mv.dst: mv.src.name for mv in moves})
            claimed.update(mv.src for mv in moves)
        out.models.append(entry)
    for p in found.loose:
        if p not in claimed:
            out.notes.append(f"{p.name}: left where it is, no config says which model it goes with.")
    listed = [(m.key, m.problem, m.configs, m.renames, [(str(v.src), str(v.dst)) for v in m.moves]) for m in out.models]
    out.token = hashlib.sha256(json.dumps([str(out.folder), listed]).encode()).hexdigest()
    return out


# ----- doing it -------------------------------------------------------------------------------------------


class _Undo:
    """What was done so far, to take back in reverse."""

    def __init__(self):
        self.renamed: list[tuple[Path, Path]] = []
        self.folders: list[Path] = []  # made for the moves, outermost first
        self.contents: dict[Path, bytes] = {}

    def make_folder(self, folder: Path) -> None:
        missing = [p for p in (folder, *folder.parents) if not p.exists()]
        for p in reversed(missing):
            p.mkdir()
            self.folders.append(p)

    def rename(self, src: Path, dst: Path) -> None:
        if os.path.lexists(dst):  # rename() would replace a file without a word
            raise FileExistsError(f"{dst} exists already")
        os.rename(src, dst)
        self.renamed.append((src, dst))
        log.info("Organize: %s -> %s", src, dst)

    def back(self) -> list[str]:
        """Undo everything; returns what could not be."""
        left = []
        for path, data in self.contents.items():
            try:
                if path.read_bytes() != data:
                    path.write_bytes(data)
            except OSError as e:
                left.append(f"{path} has its new paths still ({e})")
        for src, dst in reversed(self.renamed):
            try:
                if os.path.lexists(src):
                    raise FileExistsError("something else is there now")
                os.rename(dst, src)
                log.info("Organize: undone, %s -> %s", dst, src)
            except OSError as e:
                left.append(f"{dst} could not go back to {src} ({e})")
        for folder in reversed(self.folders):
            try:
                folder.rmdir()
            except OSError:
                pass  # something is in it
        return left


def carry_out(chosen: list[ModelPlan], base: Path, configs: Configs) -> None:
    """Do the moves of `chosen` (plans without a problem) and write the new paths into the configs.
    OrganizeError when it cannot be done: then everything is as it was before."""
    moves = [mv for m in chosen for mv in m.moves]
    if blocked := next((m for m in chosen if m.problem), None):
        raise OrganizeError(f"{blocked.name} cannot move: {blocked.problem}")
    paths = PathMap(moves)  # before anything moves: it reads links on the way
    renames = {old: new for m in chosen for old, new in m.renames.items()}
    undo = _Undo()
    try:
        undo.contents = {p: p.read_bytes() for p in configs.files() if p.is_file()}
        for mv in moves:
            undo.make_folder(mv.dst.parent)
            undo.rename(mv.src, mv.dst)
        configs.rewrite(paths, renames)
    except Exception as e:
        log.exception("Organizing %s failed; putting everything back", base)
        left = undo.back()
        detail = "\n\nNot everything could be put back:\n" + "\n".join(left) if left else "\n\nEverything was put back."
        raise OrganizeError(f"{e}{detail}") from e
    for folder in sorted({mv.src.parent for mv in moves}, key=lambda p: -len(p.parts)):
        _remove_empty(folder, base)


def _remove_empty(folder: Path, base: Path) -> None:
    """Remove a folder in `base` the moves left empty, and those above it that are empty then."""
    while folder != base and folder.is_relative_to(base):
        try:
            folder.rmdir()  # refuses a folder with anything in it
        except OSError:
            return
        log.info("Organize: removed the empty folder %s", folder)
        folder = folder.parent
