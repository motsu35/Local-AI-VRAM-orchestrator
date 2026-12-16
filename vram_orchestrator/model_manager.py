"""Managing the models of a tool that serves several of them, and their configs: what
Settings → … → model management shows and does.

A ModelManager runs in the orchestrator, beside the tool's presets store (presets_store.Store), and the
GUI calls it over the control API (models.<kind>.<call>), so every call takes and returns plain data and
the dataclasses below. What every tool shares is here: the list of models with their configs, putting the
folder in order, estimates, a config's history. What differs is in the subclasses:

- strata_manager.StrataManager: strata-*.json profiles, packs;
- llama_manager.LlamaManager: sections of llama-server's presets file.

A config goes by the name its tool gives it: a profile's model_name, a preset section's name.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import psutil

from . import model_folder, organize
from .benchmark import BENCH_TAG
from .benchmarks.framework.suite import in_hand
from .config import GlobalConfig, ServiceConfig, expand
from .config_history import Change, ConfigHistory, Snapshot, Version, changes
from .control import CALL_TIMEOUT
from .estimate import Estimate, Machine
from .model_folder import Found, FoundModel
from .organize import Layout, ModelPlan, OrganizeError, OrganizePlan, PathMap
from .presets_store import Store, StoreError

log = logging.getLogger(__name__)


class Status(StrEnum):
    OK = "ok"
    WARN = "warn"  # works, or may; worth a look
    BAD = "bad"  # missing, or cannot work
    NONE = "none"  # nothing to say


@dataclass
class Check:
    status: Status
    text: str


@dataclass
class ConfigRow:
    name: str
    check: Check
    file: str = ""  # its own file, or the one it is a section of
    disabled: str = ""  # since when it has been out of use (yyyy-mm-dd); "": it is in use


@dataclass
class ModelRow:
    key: str  # its weights file, which every call names it by
    name: str
    quant: str
    arch: str
    size: int
    folder: str  # in the models folder ("" : directly in it)
    config: Check  # at least one config points at it
    configs: list[ConfigRow] = field(default_factory=list)
    pack: Check | None = None  # Strata's pack (None: the tool has none)
    problem: str = ""  # why its files cannot load as they are
    loaded: bool = False
    tool_name: str = ""  # what its tool calls it when no config does (llama-server: its file's or folder's name)


@dataclass
class Overview:
    folder: str  # the folder looked in ("" : none is known)
    models: list[ModelRow] = field(default_factory=list)
    others: list[ConfigRow] = field(default_factory=list)  # configs whose model is not in the folder
    problem: str = ""  # why there is nothing to show


@dataclass
class VersionRow:
    """A version of a config, as the history lists it."""

    id: int
    saved: float
    changes: list[Change]  # from the version before it (the first one: none)
    first: bool
    current: bool  # the config is like this now
    speed: float | None  # tokens/s, averaged over its requests
    requests: int


@dataclass
class ConfigDetails:
    config: ConfigRow
    estimate: Estimate
    versions: list[VersionRow]


@dataclass
class Template:
    id: str
    title: str
    text: str
    name: str  # a free name for a config made from it


@dataclass
class NewConfigOptions:
    templates: list[Template]
    configs: list[str]  # those that can be copied, the model's own first
    copy_name: str  # a free name for a copy
    problem: str = ""  # why no template fits this model


def version_rows(versions: list[Version], now: dict[str, str]) -> list[VersionRow]:
    """`versions` newest first, each with what it changed. `now`: the config's settings, which are the
    newest version's unless it changed while changes were not tracked."""
    out = []
    for i, v in enumerate(versions):
        before = versions[i + 1] if i + 1 < len(versions) else None
        out.append(VersionRow(v.id, v.saved, changes(before.settings, v.settings) if before else [], before is None,
                              i == 0 and v.settings == now, v.speed, v.requests))
    return out


class ModelManager:
    KIND: str
    LAYOUT: Layout
    # The calls a GUI may make, and how long it waits for each.
    REMOTE = {
        "overview": 60.0, "details": 30.0, "organize_plan": 60.0, "organize": 120.0, "new_config_options": 30.0,
        "new_config": 30.0, "compare": CALL_TIMEOUT, "restore": 30.0, "delete_version": CALL_TIMEOUT,
        "clear_history": CALL_TIMEOUT, "rename_config": 30.0, "delete_question": CALL_TIMEOUT, "delete_config": 30.0,
        "disable_config": 30.0, "enable_config": 30.0,
    }
    CHANGES = frozenset({"organize", "new_config", "restore", "rename_config", "delete_config", "disable_config",
                         "enable_config"})  # ... and those that change configs (control.py)

    def __init__(self, store: Store, history: ConfigHistory):
        self.store = store
        self.orch = store.orch
        self.history = history

    @property
    def svc(self) -> ServiceConfig | None:
        return self.store.svc

    # ----- what each tool answers ---------------------------------------------------------------

    def default_folder(self) -> Path | None:
        """Where its models are when no folder is set."""
        raise NotImplementedError

    def weights_of(self) -> dict[str, list[Path]]:
        """Each config in use -> the weights files it loads."""
        raise NotImplementedError

    def disabled(self) -> dict[str, tuple[str, list[Path]]]:
        """Each config out of use -> (since when, the weights files it would load)."""
        raise NotImplementedError

    def file_of(self, name: str) -> str:
        """The file a config is, or is a section of."""
        raise NotImplementedError

    def tool_name(self, model: FoundModel) -> str:
        """ModelRow.tool_name"""
        return ""

    def config_row(self, name: str) -> ConfigRow:
        """The config, and whether it can work."""
        raise NotImplementedError

    def no_config(self, model: FoundModel) -> Check:
        """What it means that `model` has no config."""
        raise NotImplementedError

    def pack_check(self, model: FoundModel, configs: list[str]) -> Check | None:
        return None

    def pack_of(self, model: FoundModel) -> Path | None:
        """The Strata pack the model's configs use."""
        return None

    def estimate(self, name: str, machine: Machine) -> Estimate:
        raise NotImplementedError

    def templates(self, model: FoundModel) -> tuple[list[Template], str]:
        """The templates for `model`, and why there are none."""
        raise NotImplementedError

    def make_config(self, model: FoundModel, name: str, template: str, source: str) -> None:
        """Write a new config from a template, or else from the config `source`."""
        raise NotImplementedError

    # Each of these changes the tool's files, has the running tool follow, and returns what else there is
    # to say. The config exists, and is not loaded.

    def rename(self, name: str, new: str) -> str:
        raise NotImplementedError

    def renamed(self, text: str, name: str, new: str) -> str:
        """A version's text under the config's new name."""
        return text

    def delete(self, name: str) -> str:
        """Delete a config, in use or disabled."""
        raise NotImplementedError

    def what_goes(self, name: str) -> str:
        """What deleting a config deletes."""
        raise NotImplementedError

    def disable(self, name: str) -> str:
        raise NotImplementedError

    def enable(self, name: str) -> str:
        raise NotImplementedError

    def put_back(self, name: str, version: Version) -> str:
        """Write an older version of a config. Returns what else there is to say."""
        raise NotImplementedError

    # (and organize.Configs: edits, rewrite, files)

    # ----- models and their configs ----------------------------------------------------------------

    def _folder(self, folder: str) -> Path | None:
        """The folder the GUI names (its field, saved or not), or the tool's own when it is empty."""
        text = folder.strip()
        path = Path(os.path.normpath(expand(text))) if text else self.default_folder()
        return path if path is not None and path.is_absolute() else None

    def _scan(self, folder: str) -> Found:
        base = self._folder(folder)
        if base is None:
            raise StoreError("Choose the folder your models are in.")
        if not base.is_dir():
            raise StoreError(f"{base} is not a folder.")
        return model_folder.scan(base)

    def _model(self, folder: str, key: str) -> FoundModel:
        """The model in `folder` whose weights are at `key`."""
        model = next((m for m in self._scan(folder).models if str(m.path) == key), None)
        if model is None:
            raise StoreError(f"{key} is gone. Refresh the list.")
        return model

    def _configs_of(self, model: FoundModel, weights: dict[str, list[Path]]) -> list[str]:
        own = {os.path.realpath(p) for p in model.shards}
        return sorted((name for name, paths in weights.items() if own & {os.path.realpath(p) for p in paths}),
                      key=str.lower)

    def _loaded(self) -> set[str]:
        """The configs whose model is in memory now."""
        from .adapters import RouterAdapter

        adapter = self.orch.adapters.get(self.svc.id) if self.orch is not None and self.svc is not None else None
        return set(adapter.loaded_models()) if isinstance(adapter, RouterAdapter) else set()

    def overview(self, folder: str) -> Overview:
        self.store.load()  # configs come and go
        try:
            found = self._scan(folder)
        except StoreError as e:
            return Overview(str(self._folder(folder) or ""), problem=str(e))
        weights, loaded = self.weights_of(), self._loaded()
        unused = self.disabled()
        off = {name: files for name, (_since, files) in unused.items()}
        out, used = Overview(str(found.base)), set()
        for m in found.models:
            names, resting = self._configs_of(m, weights), self._configs_of(m, off)
            used |= {*names, *resting}
            rows = [self.config_row(n) for n in names]
            if not rows and resting:
                check = Check(Status.WARN, "its configs are all disabled")
            elif not rows:
                check = self.no_config(m)
            elif bad := [r for r in rows if r.check.status in (Status.WARN, Status.BAD)]:
                check = Check(Status.WARN, f"{len(bad)} of {len(rows)} configs need a look: {bad[0].check.text}"
                              if len(rows) > 1 else bad[0].check.text)
            else:
                check = Check(Status.OK, "1 config" if len(rows) == 1 else f"{len(rows)} configs")
            relative = m.path.parent.relative_to(found.base)
            out.models.append(ModelRow(str(m.path), m.name, m.quant, m.arch, m.size,
                                       "" if relative == Path(".") else str(relative), check,
                                       rows + [self._disabled_row(n, unused[n][0]) for n in resting],
                                       self.pack_check(m, names + resting), m.problem, bool(loaded & set(names)),
                                       self.tool_name(m)))
        out.others = [self.config_row(n) for n in weights if n not in used]
        out.others += [self._disabled_row(n, since) for n, (since, _files) in unused.items() if n not in used]
        return out

    def _disabled_row(self, name: str, since: str) -> ConfigRow:
        return ConfigRow(name, Check(Status.NONE, f"disabled since {since}: its tool does not see it"),
                         self.file_of(name), since)

    # ----- putting the folder in order -----------------------------------------------------------------

    def organize_plan(self, folder: str) -> OrganizePlan:
        """What "Organize model folder" would do. Nothing is changed."""
        self.store.load()
        found = self._scan(folder)
        weights, loaded = self.weights_of(), self._loaded()
        busy = {str(m.path): "it is loaded now; unload it first" for m in found.models
                if loaded & set(self._configs_of(m, weights))}
        return organize.plan(found, self.LAYOUT, self, busy, self.pack_of)

    def occupied(self) -> str:
        """What works with the models' files or configs now, so that they must stay ("": nothing)."""
        return "A benchmark is running" if in_hand() else ""

    def organize(self, folder: str, token: str, keys: list[str]) -> str:
        """Carry out the plan the user confirmed (`token`) for the models `keys`. Returns what was done."""
        if why := self.occupied():
            raise StoreError(f"{why}; organize the folder once it has finished.")
        plan = self.organize_plan(folder)
        if plan.token != token:
            raise StoreError("The folder or the configs changed since the plan was made. Nothing was moved; look at the "
                             "new plan.")
        chosen = [m for m in plan.models if m.key in set(keys) and not m.problem]
        if not chosen:
            raise StoreError("There is nothing to move.")
        # One step for the history: the paths change in its older versions as well, so they can still be
        # put back, and the configs are not taken for changed ones in between.
        with self.history.hold():
            try:
                organize.carry_out(chosen, plan.folder, self)
            except OrganizeError as e:
                raise StoreError(f"The folder could not be organized: {e}") from None
            self._history_follows(chosen)
        edited = sorted({name for m in chosen for name in m.configs})
        note = self.apply_to_running(edited)
        done = f"{len(chosen)} model{'s' if len(chosen) != 1 else ''} moved" + (
            f", {len(edited)} config{'s' if len(edited) != 1 else ''} updated." if edited else ".")
        return f"{done} {note}" if note else done

    def _history_follows(self, chosen: list[ModelPlan]) -> None:
        paths = PathMap(mv for m in chosen for mv in m.moves)
        renames = {old: new for m in chosen for old, new in m.renames.items()}
        try:
            for old, new in renames.items():
                self.history.rename(self.KIND, old, new)
            for name in (*self.weights_of(), *self.disabled()):
                self.history.rewrite(self.KIND, name, lambda text: self.rewritten(text, paths),
                                     lambda value: paths.new(value) or value)
        except OSError as e:
            log.warning("The config history still names the old paths: %s", e)

    def rewritten(self, text: str, paths: PathMap) -> str:
        """A version's text with the new paths."""
        raise NotImplementedError

    def apply_to_running(self, configs: list[str]) -> str | None:
        """Have the running tool use the changed configs; what to tell the user about it."""
        raise NotImplementedError

    # ----- one config ---------------------------------------------------------------------------------

    def _known(self, name: str) -> None:
        if name not in self.weights_of():
            raise StoreError(f"There is no config {name} any more. Refresh the list.")

    def details(self, name: str) -> ConfigDetails:
        self.store.load()
        self._known(name)
        return ConfigDetails(self.config_row(name), self.estimate(name, self.machine()),
                             version_rows(self.history.versions(self.KIND, name), self._now(name).settings))

    def machine(self) -> Machine:
        """This machine. What the orchestrator's services use counts as free: it has them unload when
        this model needs the room."""
        vm = psutil.virtual_memory()
        vram = others = ram_services = 0
        if self.orch is not None:
            snap = self.orch.gpu.snapshot()
            pids = {pid for sid, st in self.orch.proc_status.items()
                    if (svc := self.orch.config.service(sid)) is not None and svc.manages_memory for pid in st.pids}
            vram = snap.total if snap.available else 0
            others = max(0, snap.used - sum(snap.per_pid.get(pid, 0) for pid in pids))
            ram_services = self.orch.rss(pids) if pids else 0
        used = vm.total - vm.available
        return Machine(vram, others, vm.total, max(0, used - ram_services), psutil.cpu_count(logical=False) or 0,
                       psutil.cpu_count() or 0)

    # ----- new configs --------------------------------------------------------------------------------

    def _taken(self) -> set[str]:
        """The names configs have, in lower case. A disabled one keeps its name, to be enabled again."""
        return {n.lower() for n in (*self.weights_of(), *self.disabled())}

    def check_name(self, name: str, model: Path | None) -> None:
        """Refuse a name a config for the weights at `model` cannot have."""
        if not name or any(c in name for c in "[]/\\\n\r") or name == "*" or BENCH_TAG in name:
            raise StoreError("Give the config a name, without [ ] / or \\.")

    def free_name(self, wanted: str) -> str:
        """`wanted`, or with a number when a config has that name."""
        taken = self._taken()
        name, n = wanted, 2
        while name.lower() in taken:
            name, n = f"{wanted}-{n}", n + 1
        return name

    def base_name(self, model: FoundModel) -> str:
        """The model and its quantisation, as a config's name starts."""
        quant = model.quant
        return model.name if not quant or quant.lower() in model.name.lower() else f"{model.name}-{quant}"

    def new_config_options(self, folder: str, key: str) -> NewConfigOptions:
        self.store.load()
        model, weights = self._model(folder, key), self.weights_of()
        templates, why = self.templates(model)
        own = self._configs_of(model, weights)
        return NewConfigOptions(templates, own + sorted((n for n in weights if n not in own), key=str.lower),
                                self.free_name(self.base_name(model)), why)

    def new_config(self, folder: str, key: str, name: str, template: str, source: str) -> str:
        """Make a config called `name` for the model at `key`, from the template `template` or else from
        the config `source`. Returns what to tell the user."""
        self.store.load()
        name, model = name.strip(), self._model(folder, key)
        self.check_name(name, model.path)
        if name.lower() in self._taken():
            raise StoreError(f"There is a config called {name} already.")
        self.make_config(model, name, template, source)
        return f"{name} was created."

    # ----- renaming, deleting, disabling -----------------------------------------------------------------

    def _change(self, name: str, change: Callable[[], str], done: str) -> str:
        """Make one of these changes to a config, unless something is using it. Returns what to tell."""
        self.store.load()
        if name not in self.weights_of() and name not in self.disabled():
            raise StoreError(f"There is no config {name} any more. Refresh the list.")
        if name in self._loaded():
            raise StoreError(f"{name} is loaded now. Unload it first (tray menu).")
        if why := self.occupied():
            raise StoreError(f"{why}; try again once it has finished.")
        with self.history.hold():  # nothing is noted between the change and what it means for the history
            try:
                extra = change()
            except OSError as e:
                raise StoreError(f"The config could not be changed:\n{e}") from None
        return " ".join(x for x in (done, extra) if x)

    def rename_config(self, name: str, new: str) -> str:
        new = new.strip()

        def change() -> str:
            self._known(name)
            self.check_name(new, next(iter(self.weights_of()[name]), None))
            if new.lower() in self._taken() - {name.lower()} or new == name:
                raise StoreError(f"There is a config called {new} already.")
            extra = self.rename(name, new)
            self.history.forget(self.KIND, new)  # of a config of that name that is gone
            self.history.rename(self.KIND, name, new)
            self.history.rewrite(self.KIND, new, lambda text: self.renamed(text, name, new),
                                 lambda value: new if value == name else value)
            return extra

        return self._change(name, change, f"{name} is called {new} now. Requests have to name it so.")

    def delete_question(self, name: str) -> str:
        self.store.load()
        return self.what_goes(name)

    def delete_config(self, name: str) -> str:
        def change() -> str:
            extra = self.delete(name)
            self.history.forget(self.KIND, name)
            return extra

        return self._change(name, change, f"{name} was deleted.")

    def disable_config(self, name: str) -> str:
        def change() -> str:
            self._known(name)
            if name in self.disabled():
                raise StoreError(f"There is a disabled config called {name} already. Enable or delete that one first.")
            return self.disable(name)

        return self._change(name, change, f"{name} is disabled.")

    def enable_config(self, name: str) -> str:
        def change() -> str:
            if name.lower() in {n.lower() for n in self.weights_of()}:
                raise StoreError(f"There is a config called {name} in use already. Rename that one first.")
            return self.enable(name)

        return self._change(name, change, f"{name} is in use again.")

    # ----- a config's history ---------------------------------------------------------------------------

    def _now(self, name: str) -> Snapshot:
        snapshot = self.store.snapshots().get(name)
        if snapshot is None:
            raise StoreError(f"The config {name} cannot be read.")
        return snapshot

    def _version(self, name: str, vid: int) -> Version:
        version = self.history.version(self.KIND, name, vid)
        if version is None:
            raise StoreError("That version is gone. Refresh the list.")
        return version

    def compare(self, name: str, vid: int) -> list[Change]:
        """What is different in the config now, from the version `vid`."""
        self.store.load()
        self._known(name)
        return changes(self._version(name, vid).settings, self._now(name).settings)

    def restore(self, name: str, vid: int) -> str:
        """Put an older version back: it becomes the config's newest one, the others stay."""
        self.store.load()
        self._known(name)
        version, now = self._version(name, vid), self._now(name)
        # What it replaces is kept, also while changes are not tracked.
        self.history.sync(self.KIND, lambda: {name: now}, self._kept())
        try:
            extra = self.put_back(name, version)
        except OSError as e:
            raise StoreError(f"The config could not be written:\n{e}") from None
        note = self.apply_to_running([name])
        return " ".join(x for x in ("The version was put back.", extra, note) if x)

    def _kept(self) -> int:
        """How many versions of a config are kept."""
        general = self.orch.config.general if self.orch is not None else GlobalConfig()
        return general.track_configs_max

    def delete_version(self, name: str, vid: int) -> None:
        self.history.delete(self.KIND, name, vid)

    def clear_history(self, name: str) -> None:
        self.history.clear(self.KIND, name)


def manager_for(kind: str, config, orch):
    """The manager a tab uses: the orchestrator's, over the control API (client.remote_manager); with no
    orchestrator (tests of the tab alone), one on the files directly."""
    from .presets_store import STORES

    return orch.manager(kind) if orch is not None else make_managers(
        {k: cls(config) for k, cls in STORES.items()}, ConfigHistory())[kind]


def make_managers(stores: dict[str, Store], history: ConfigHistory) -> dict[str, ModelManager]:
    return {m.KIND: m(stores[m.KIND], history) for m in manager_classes()}


def manager_classes() -> tuple[type[ModelManager], ...]:
    from .llama_manager import LlamaManager
    from .strata_manager import StrataManager

    return LlamaManager, StrataManager
