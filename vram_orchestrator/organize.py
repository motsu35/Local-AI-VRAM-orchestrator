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
                    vision projector, drafts, and Strata's packs (strata/packs/<QUANT>/). A model's folder
                    that has the quantisation in its name loses it (_home_moves), so the quantisations
                    of a model come together.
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

from .model_folder import STRATA_EXTRAS, Found, FoundModel, drop_quant, stem_of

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

    def renamed_homes(self, found: Found) -> dict[Path, Path]:
        """The models' folders that get another name, with everything in them: now -> then."""
        return {}


class StrataLayout(Layout):
    def renamed_homes(self, found: Found) -> dict[Path, Path]:
        out = {}
        for home in dict.fromkeys(m.home for m in found.models if m.home is not None and m.home.parent == found.base):
            models = [m for m in found.models if m.home == home]
            quants = [m.quant if m.path.parent == home else m.path.parent.name for m in models]
            if home.is_symlink() or not all(quants) or any(m.native for m in models):
                continue
            name = home.name
            for quant in quants:
                name = drop_quant(name, quant)
            if name != home.name:
                out[home] = _same_folder(found.base, name)
        return out

    def place(self, found: Found, model: FoundModel) -> Place | str:
        if model.native:
            return "in Strata's own format: its setup expects all the parts side by side"
        home = model.home or _same_folder(found.base, model.name)
        if home.parent != found.base:  # <base>/<owner>/<model>/file, as some downloaders arrange it
            home = _same_folder(found.base, home.name)
        new = self.renamed_homes(found).get(home, home)
        if model.home == home and model.path.parent != home:  # already in a folder of its own inside the model's
            weights = model.path.parent if new == home else _same_folder(new, model.path.parent.name)
            home = new
        elif model.quant:
            home = new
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
    if taken := _taken(move.dst, targets):
        return taken
    if _device(move.src) != _device(move.dst.parent):
        return f"{move.src.name} is on another drive (files are renamed, never copied)"
    blocked = next((p for p in (move.dst.parent, *move.dst.parent.parents) if p.exists()), None)
    if blocked is not None and not blocked.is_dir():
        return f"{blocked} is a file"
    return ""


def _taken(dst: Path, targets: dict[Path, str]) -> str:
    """What is at `dst`, or goes there ("": nothing)."""
    if os.path.lexists(dst):
        return f"{dst} exists already"
    return f"{targets[dst]} goes to {dst} too" if dst in targets else ""


def _shared_move(src: Path, place: Place, what: str, targets: dict[Path, str]) -> Move | None:
    """A vision projector or draft goes to the model's folder; when another quantisation's of the same name
    is there, it stays with, or goes to, its own weights (None: nothing to move)."""
    if src.parent == place.shared:
        return None
    if place.weights != place.shared and _taken(place.shared / src.name, targets):
        return None if src.parent == place.weights else Move(src, place.weights / src.name, what)
    return Move(src, place.shared / src.name, what)


def _entries(folder: Path) -> list[Path]:
    return sorted(folder.iterdir()) if folder.is_dir() and not folder.is_symlink() else []


def _home_moves(old: Path, models: list[tuple[FoundModel, Place]], targets: dict[Path, str]
                ) -> tuple[list[Move], list[Move]]:
    """The moves that take a model's whole folder `old` to its new name, which may be a folder that exists
    (another quantisation's). Not one rename of the folder: what is in it may have to go to a place of its
    own. Returns those that have to work, and those of other files, which can stay when their place is
    taken. A file that leaves a folder comes before that folder (PathMap takes the first that fits)."""
    new = models[0][1].shared
    moves: list[Move] = []
    seen: set[Path] = set()
    for m, place in models:
        folder, beside = m.path.parent, []  # (after the folder they go to is there)
        for f, what in [(f, "vision projector") for f in m.vision] + [(f, "draft model") for f in m.drafts]:
            if f in seen:
                continue
            seen.add(f)
            if _taken(new / f.name, targets | {mv.dst: mv.src.name for mv in moves}):
                if f.parent == old:
                    beside.append(Move(f, place.weights / f.name, what))
                # (beside its weights, it goes along with them)
            else:
                moves.append(Move(f, new / f.name, what))
        if folder != old and not os.path.lexists(place.weights):
            moves.append(Move(folder, place.weights, "weights"))
            seen.add(folder)
        else:
            files = [f for shard in m.shards for f in _beside(shard)]
            moves += [Move(f, place.weights / f.name, "weights") for f in files]
            seen |= {*files, folder}
        moves += beside
    extras = old / STRATA_EXTRAS
    packs = {place.weights.name.lower(): place.pack for _m, place in models}
    moves += [Move(p, packs.get(p.name.lower()) or new / STRATA_EXTRAS / "packs" / p.name, "Strata pack")
              for p in _entries(extras / "packs")]
    others = [Move(p, new / STRATA_EXTRAS / p.name, "draft head" if p.name == "rt" else "other files")
              for p in _entries(extras) if p.name != "packs"]
    others += [Move(p, new / p.name, "other files") for p in _entries(old) if p not in seen and p != extras]
    return moves, others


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
    homes = layout.renamed_homes(found)

    def pack_move(m: FoundModel, place: Place) -> list[Move]:
        """The pack its configs use comes into the model's folder, from wherever it is."""
        pack = pack_of(m)
        if place.pack is None or pack is None or pack.is_relative_to(place.shared / STRATA_EXTRAS):
            return []
        if m.home in homes and pack.is_relative_to(m.home / STRATA_EXTRAS):
            return []  # it comes with the folder
        if packs[pack] > 1:
            out.notes.append(f"{m.name}: its pack {pack} stays, other models use it too.")
            return []
        return [Move(pack, place.pack, "Strata pack")]

    def add(entry: ModelPlan, models: list[FoundModel]) -> None:
        entry.configs = configs.edits(PathMap(entry.moves))
        entry.problem = next((p for m in models for p in (
            m.problem, "reached through a link" if m.linked else "", busy.get(str(m.path), "")) if p), "") \
            or next((p for p in (_move_problem(mv, targets) for mv in entry.moves) if p), "")
        if not entry.problem:
            targets.update({mv.dst: mv.src.name for mv in entry.moves})
            claimed.update(mv.src for mv in entry.moves)
        out.models.append(entry)

    for old in homes:  # one entry for all of the folder: its models go together
        models = [m for m in found.models if m.home == old]
        placed = [(m, layout.place(found, m)) for m in models]
        moves, others = _home_moves(old, placed, targets)
        for m, place in placed:
            moves += pack_move(m, place)
        for mv in others:
            if why := _move_problem(mv, targets):
                out.notes.append(f"{mv.src.relative_to(found.base)} stays where it is: {why}.")
            else:
                moves.append(mv)
        add(ModelPlan(str(models[0].path), old.name, models[0].quant if len(models) == 1 else "", moves), models)
    for m in found.models:
        if m.home in homes:
            continue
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
        moves = [Move(src, folder / src.name, what) for src, folder, what in wanted
                 if src.parent != folder and src not in claimed]
        moves += [mv for f, what in shared if f not in claimed and (mv := _shared_move(f, place, what, targets))]
        moves += pack_move(m, place)
        if not moves:
            out.in_place += 1
            continue
        entry.moves = moves
        entry.renames = layout.renames(found, m, place)
        add(entry, [m])
    out.models.sort(key=lambda e: e.name.lower())
    for p in found.loose:
        if p not in claimed:
            out.notes.append(f"{p.name}: left where it is, no config says which model it goes with.")
    listed = [(m.key, m.problem, m.configs, m.renames, [(str(v.src), str(v.dst)) for v in m.moves]) for m in out.models]
    out.token = hashlib.sha256(json.dumps([str(out.folder), listed]).encode()).hexdigest()
    return out


# ----- doing it -------------------------------------------------------------------------------------------


class Undo:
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
        log.info("Moved %s -> %s", src, dst)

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
                log.info("Moved back %s -> %s", dst, src)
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
    undo = Undo()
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
