"""Model management for Strata / PolyStrata: its profiles (strata-*.json) are the configs, and each model
needs a pack (strata_packs.py)."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path

from . import completion, strata_packs, strata_templates
from . import strata_presets as S
from .config import arg_value
from .config_history import Version
from .control import CALL_TIMEOUT
from .estimate import Estimate, Finding, GiB, Level, Machine, Weights, gb, whole
from .estimate_strata import RAM_KEPT_FREE, estimate, is_poly, last_load
from .memory_report import read_files, strata_log
from .model_folder import STRATA_EXTRAS, Found, FoundModel, is_quant
from .model_manager import Check, ConfigRow, ModelManager, Status, Template
from .organize import PathMap, StrataLayout, Undo
from .presets import DEFAULTS, map_values
from .presets_store import PresetsKind, StoreError
from .strata_packs import PackError, PackJob
from .strata_templates import SHAPES, Target, TemplateError

log = logging.getLogger(__name__)

# Flags whose file the engine writes itself when it is not there.
_WRITTEN_BY_ENGINE = {"--expert-profile-save"}


def _put_back(undo: Undo) -> None:
    for problem in undo.back():
        log.error("Not put back: %s", problem)


class StrataManager(ModelManager):
    KIND = PresetsKind.STRATA
    LAYOUT = StrataLayout()
    REMOTE = {**ModelManager.REMOTE, "pack_start": 30.0, "pack_state": CALL_TIMEOUT, "pack_stop": CALL_TIMEOUT,
              "pack_forget": CALL_TIMEOUT}

    # ----- the profiles -------------------------------------------------------------------------

    def _path(self, name: str) -> Path:
        """The profile's file, in use or disabled."""
        if paths := self.store.profiles.get(name):
            return paths[0]
        if (path := self.store.disabled().get(name)) is None:
            raise StoreError(f"There is no profile {name} any more. Refresh the list.")
        return path

    def _read(self, name: str) -> dict:
        cfg = S.read(self._path(name))
        if cfg is None:
            raise StoreError(f"{self._path(name)} cannot be read.")
        return cfg

    def weights_of(self) -> dict[str, list[Path]]:
        return {name: [f for p in paths for f in self._weights(p)] for name, paths in self.store.profiles.items()}

    @staticmethod
    def _weights(path: Path) -> list[Path]:
        return [f for f in S.model_files(path) if f.suffix in (".gguf", ".strata")]

    def disabled(self) -> dict[str, tuple[str, list[Path]]]:
        # Taking a profile out of use renames its file, which is the last change to its inode.
        return {name: (time.strftime("%Y-%m-%d", time.localtime(path.stat().st_ctime)), self._weights(path))
                for name, path in self.store.disabled().items()}

    def default_folder(self) -> Path | None:
        """The folder most of the profiles' models are in. It is searched, so it is only taken to be above a
        model's own folder where that is plain: never a folder that merely holds one with models."""
        bases, alone = Counter(), set()
        for path in (f for files in self.weights_of().values() for f in files):
            folder = path.parent
            if is_quant(folder.name) or (folder.parent / STRATA_EXTRAS).is_dir():
                folder = folder.parent
            elif not (folder / STRATA_EXTRAS).is_dir():
                alone.add(folder)  # one model's folder, or the folder of them all
                bases[folder] += 1
                continue
            bases[folder.parent] += 1
        # Several folders side by side, with a model each: they are the models' own.
        for parent, count in Counter(folder.parent for folder in alone).items():
            if count > 1 or parent in bases:
                bases[parent] += count
        return bases.most_common(1)[0][0] if bases else None

    def file_of(self, name: str) -> str:
        return str(self._path(name))

    def config_row(self, name: str) -> ConfigRow:
        paths = self.store.profiles.get(name, [])
        path = self._path(name)
        row = ConfigRow(name, Check(Status.OK, "every file it names is there"), self.file_of(name))
        missing = self._missing(path)
        if missing:
            row.check = Check(Status.BAD, f"it names files that are not there: {', '.join(missing)}")
        elif len(paths) > 1:
            row.check = Check(Status.WARN, f"{len(paths)} profiles have this name ({', '.join(p.name for p in paths)}); "
                                           "PolyStrata tells them apart by it")
        return row

    def _missing(self, path: Path) -> list[str]:
        """The files and folders a profile names that do not exist. An expert profile may: strata-poly
        writes its own the first time it runs."""
        cfg = S.read(path) or {}
        args = [str(a) for a in cfg.get("args", [])]
        base = Path(os.path.expanduser(str(cfg.get("cwd") or path.parent)))
        named = [str(cfg.get("exe") or ""), str(cfg.get("tokenizer") or "")]
        for flag, value in zip(args, args[1:]):
            own_counts = flag == "--expert-profile" and is_poly(cfg)
            if flag.startswith("--") and "/" in value and not own_counts and flag not in _WRITTEN_BY_ENGINE:
                named.append(value)
        vision = cfg.get("vision")
        if isinstance(vision, dict):
            named += [str(vision[k]) for k in ("exe", "mmproj", "model") if vision.get(k)]
        missing = [v for v in dict.fromkeys(named) if v and not (base / os.path.expanduser(v)).exists()]
        return [Path(v).name for v in missing]

    def no_config(self, model: FoundModel) -> Check:
        return Check(Status.BAD, "no profile points at it, so PolyStrata does not offer it")

    def apply_to_running(self, configs: list[str]) -> str | None:
        return self.store.apply_to_running([p.name for n in configs for p in self.store.profiles.get(n, [])])

    # ----- organize.Configs ----------------------------------------------------------------------

    def _profiles(self):
        """Every profile, the disabled ones too: they are to work once they are enabled again."""
        disabled = {f"{name} (disabled)": [path] for name, path in self.store.disabled().items()}
        for name, paths in (*self.store.profiles.items(), *disabled.items()):
            for path in paths:
                if (cfg := S.read(path)) is not None:
                    yield name, path, cfg, Path(os.path.expanduser(str(cfg.get("cwd") or path.parent)))

    def edits(self, paths: PathMap) -> dict[str, list[tuple[str, str]]]:
        out: dict[str, list[tuple[str, str]]] = {}
        for name, _path, cfg, base in self._profiles():
            _new, changed = S.map_strings(cfg, lambda v, base=base: paths.new(v, base))
            if changed:
                out[name] = out.get(name, []) + changed
        _body, changed = map_values(S.load(self.store.path).sections[DEFAULTS], paths.new)
        if changed:
            out["defaults (strata-presets.ini)"] = changed
        return out

    def rewrite(self, paths: PathMap, renames: dict[str, str]) -> None:
        for _name, path, cfg, base in self._profiles():
            new, changed = S.map_strings(cfg, lambda v, base=base: paths.new(v, base))
            if changed:
                S.write(path, new)
        body, changed = map_values(S.load(self.store.path).sections[DEFAULTS], paths.new)
        if changed:
            S.save_defaults(body, self.store.path)

    def files(self) -> list[Path]:
        return [self.store.path, *(path for _n, path, _c, _b in self._profiles())]

    def rewritten(self, text: str, paths: PathMap) -> str:
        cfg = json.loads(text)
        new, changed = S.map_strings(cfg, lambda v: paths.new(v, Path(str(cfg.get("cwd") or "/"))))
        return S.dumps(new) if changed else text

    # ----- packs ----------------------------------------------------------------------------------

    @staticmethod
    def _native(model: FoundModel) -> bool:
        """The model runs on the strata engine, which needs a whole pack."""
        h = strata_packs.header(model.path)
        return h is not None and strata_packs.needs_native(model.arch, h.metadata)

    def _pack_folder(self, model: FoundModel, configs: list[str]) -> Path:
        """Where the model's pack is, or goes: where its configs say, else in the model's folder."""
        for name in configs:
            if (pack := self._configured_pack(name)) is not None:
                return pack
        place = self.LAYOUT.place(self._alone(model), model)
        if isinstance(place, str) or place.pack is None:
            return (model.home or model.path.parent) / STRATA_EXTRAS / "packs" / (model.quant or model.path.stem)
        return place.pack

    @staticmethod
    def _alone(model: FoundModel) -> Found:
        base = model.home.parent if model.home is not None else model.path.parent
        return Found(base, [model])

    def _configured_pack(self, name: str) -> Path | None:
        cfg = self._read(name)
        pack = strata_templates.pack_of(cfg)
        if pack is None:
            return None
        return Path(os.path.normpath(Path(str(cfg.get("cwd") or self._path(name).parent)) / os.path.expanduser(pack)))

    def _all_configs_of(self, model: FoundModel) -> list[str]:
        """The model's configs, those in use first."""
        return self._configs_of(model, self.weights_of()) + self._configs_of(
            model, {name: files for name, (_since, files) in self.disabled().items()})

    def pack_of(self, model: FoundModel) -> Path | None:
        configs = self._all_configs_of(model)
        pack = next((p for n in configs if (p := self._configured_pack(n)) is not None), None)
        return pack if pack is not None and pack.is_dir() else None

    def pack_check(self, model: FoundModel, configs: list[str]) -> Check:
        pack = self._pack_folder(model, configs)
        why = strata_packs.problem(pack, self._native(model))
        if not why:
            return Check(Status.OK, f"complete: {pack}")
        return Check(Status.BAD, f"{why} ({pack})")

    def _python(self, root: Path) -> str:
        """PolyStrata's own Python (its tools need its packages): the one its service runs with."""
        argv = self.svc.argv() if self.svc is not None else []
        if argv and re.fullmatch(r"python[\d.]*", Path(argv[0]).name):
            return argv[0]
        own = root / ".venv" / "bin" / "python"
        if not own.is_file():
            raise StoreError(f"PolyStrata's Python was not found ({own}).")
        return str(own)

    def _root(self) -> Path:
        root = completion.polystrata_root(self.store.directory)
        if root is None or not (root / "tools" / "strata_tokenizer.py").is_file():
            raise StoreError("PolyStrata's own tools were not found beside its profiles, and they build the packs. Check "
                             "the --config path in the PolyStrata service's command.")
        return root

    def occupied(self) -> str:
        if PackJob.current is not None and not PackJob.current.finished:
            return f"The pack of {PackJob.current.name} is being built"
        return super().occupied()

    def pack_start(self, folder: str, key: str) -> None:
        self.store.load()
        model = self._model(folder, key)
        if model.native:
            raise StoreError("A model in Strata's own format gets its tokenizer from PolyStrata's setup.")
        if model.problem:
            raise StoreError(f"{model.name}: {model.problem}.")
        configs = self._all_configs_of(model)
        if self._loaded() & set(configs):
            raise StoreError(f"{model.name} is loaded, so its pack is in use. Unload it first (tray menu).")
        pack = self._pack_folder(model, configs)
        root = self._root()
        others = [m for m in self._scan(folder).models if m.path != model.path and self.pack_of(m) == pack]
        if others:
            raise StoreError(f"{pack} is the pack of {others[0].name} too; give one of them a pack of its own first.")
        job = PackJob(key, model.name, model.path, pack, self._native(model), self._python(root), root)
        try:
            PackJob.start(job)
        except PackError as e:
            raise StoreError(f"{e}. One at a time.") from None

    def pack_state(self) -> dict | None:
        return PackJob.current.state() if PackJob.current is not None else None

    def pack_stop(self) -> None:
        if PackJob.current is not None:
            PackJob.current.stop()

    def pack_forget(self) -> None:
        """The tab has shown how a finished build went."""
        if PackJob.current is not None and PackJob.current.finished:
            PackJob.current = None

    # ----- estimates ---------------------------------------------------------------------------------

    def estimate(self, name: str, machine: Machine) -> Estimate:
        path, cfg = self._path(name), self._read(name)
        files = S.gguf_files(path)
        out = Estimate()
        if files and (h := strata_packs.header(files[0])) is not None:
            flags = set(completion.engine_flags(self.store.engine(path)))
            log_file = Path(str(cfg.get("log") or strata_log(path)))
            out = estimate(cfg, read_files(files), h.metadata, machine, flags,
                           last_load(log_file, [str(a) for a in cfg["args"]]), self._draft_head(cfg))
        else:
            self._estimate_own_format(out, cfg, machine)
        if missing := self._missing(path):
            out.findings.insert(0, Finding(Level.BAD, f"It names files that are not there: {', '.join(missing)}. It cannot "
                                                      "load, or loads without them."))
        return out

    @staticmethod
    def _draft_head(cfg: dict) -> int:
        """Bytes of the strata engine's draft layer, which --mtp names the folder of."""
        folder = arg_value([str(a) for a in cfg["args"]], "--mtp")
        try:
            return sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file()) if folder else 0
        except OSError:
            return 0

    @staticmethod
    def _estimate_own_format(out: Estimate, cfg: dict, machine: Machine) -> None:
        """A model in Strata's own format: its config says how much goes where, and its file is not read."""
        args = [str(a) for a in cfg["args"]]
        for flag, what, free in (("--vram-experts-gb", "VRAM", machine.vram_free),
                                 ("--ram-experts-gb", "RAM", max(0, machine.ram_free - RAM_KEPT_FREE))):
            try:
                size = float(args[args.index(flag) + 1]) * GiB
            except (ValueError, IndexError):
                continue
            out.figure(f"Experts in {what}", gb(size), f"set by {flag}; {gb(free)} of {what} is free")
            if size > free:
                out.add(Level.WARN, f"{flag} asks for {gb(size)}, and {gb(free)} of {what} is free now.")
        if not out.figures:
            out.add(Level.TIP, "The model is in Strata's own format, which says nothing an estimate could start from.")

    # ----- new profiles ---------------------------------------------------------------------------------

    def base_name(self, model: FoundModel) -> str:
        return re.sub(r"[^a-z0-9._+-]+", "-", super().base_name(model).lower()).strip("-")

    def _target(self, model: FoundModel) -> Target:
        head = (model.home or model.path.parent) / STRATA_EXTRAS / "rt"
        configs = self._all_configs_of(model)
        return Target(model.path, model.arch, self._native(model), self._pack_folder(model, configs),
                      model.vision[0] if model.vision else None, model.drafts[0] if model.drafts else None,
                      head if (head / "dense.bin").is_file() else None)

    def _like(self, native: bool) -> dict | None:
        """A profile for the same engine, for what depends on the installation."""
        for _name, _path, cfg, _base in self._profiles():
            exe = Path(str(cfg.get("exe") or ""))
            if exe.name == Path(strata_templates.ENGINES[native]).name and exe.is_file():
                return cfg
        return None

    def templates(self, model: FoundModel) -> tuple[list[Template], str]:
        if model.native:
            return [], ("No template fits a model in Strata's own format: copy a config it has, or run PolyStrata's setup "
                        "for it.")
        h = strata_packs.header(model.path)
        if h is None:
            return [], "The model's header cannot be read."
        if not Weights.of(read_files([model.path])).experts:
            return [], "The model has no routed experts, and Strata is for models that do. llama.cpp runs it."
        base = self.base_name(model)
        trained = whole(h.metadata.get(f"{model.arch}.context_length"), 0)
        shapes = [s for s in SHAPES if s.id == "balanced" or not trained or s.context <= trained]
        return [Template(s.id, s.title, s.text, self.free_name(base if s.id == "balanced" else f"{base}-{s.id}"))
                for s in shapes], ""

    def make_config(self, model: FoundModel, name: str, template: str, source: str) -> None:
        folder = self.store.directory
        if folder is None:
            raise StoreError("The PolyStrata service does not say where its profiles are (--config in its command).")
        path = folder / f"strata-{name}.json"
        if path.exists():
            raise StoreError(f"{path} exists already.")
        target = self._target(model)
        try:
            if template:
                shape = next((s for s in SHAPES if s.id == template), None)
                if shape is None:
                    raise StoreError(f"There is no template {template}.")
                h = strata_packs.header(model.path)
                if h is None:
                    raise StoreError("The model's header cannot be read.")
                like, root = self._like(target.native), self._root()
                exe = str(like["exe"]) if like else str(root / strata_templates.ENGINES[target.native])
                cfg = strata_templates.from_template(
                    shape, target, name, folder, root, like, self.machine(), Weights.of(read_files([model.path])),
                    h.metadata, set(completion.engine_flags(exe)))
            else:
                cfg = strata_templates.from_profile(self._read(source), target, name, folder)
        except TemplateError as e:
            raise StoreError(str(e)) from None
        try:
            S.write(path, cfg)
            self._apply_defaults()
        except OSError as e:
            raise StoreError(f"The profile could not be written:\n{e}") from None

    def _apply_defaults(self) -> None:
        """The defaults go into the profiles that do not set them, as when PolyStrata starts."""
        S.apply(S.load(self.store.path).sections[DEFAULTS], self.store.directory)

    # ----- renaming, deleting, disabling ---------------------------------------------------------------

    def check_name(self, name: str, model: Path | None) -> None:
        super().check_name(name, model)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name):
            raise StoreError("A profile's name is also its file's: use letters, digits, '.', '_', '+' and '-'.")

    def rename(self, name: str, new: str) -> str:
        """The profile's name, and its file's with the copies beside it. The one the service starts with
        keeps its file: the service's command names it."""
        path, cfg = self._path(name), self._read(name)
        starts = self.store.starts_with(path)
        target = path if starts else path.with_name(f"strata-{new}.json")
        if str(cfg.get("display_name") or "").lower() == name.lower():
            cfg["display_name"] = new
        cfg["model_name"] = new
        undo = Undo()
        try:
            if target != path:
                for p in S.profile_files(path):
                    undo.rename(p, p.with_name(p.name.replace(path.name, target.name, 1)))
                log_file = path.with_suffix(".log")
                if cfg.get("log") == str(log_file):
                    cfg["log"] = str(target.with_suffix(".log"))
                    if log_file.is_file():
                        undo.rename(log_file, target.with_suffix(".log"))
            S.write(target, cfg)
        except OSError:
            _put_back(undo)
            raise
        if target != path:
            S.move_applied(path, target)
        note = self.store.apply_to_running([path.name, target.name])
        kept = f"Its file is still {path.name}, which the PolyStrata service starts with." if starts else ""
        return " ".join(x for x in (kept, note) if x)

    def renamed(self, text: str, name: str, new: str) -> str:
        cfg = json.loads(text)
        for key in ("model_name", "display_name"):
            if str(cfg.get(key) or "").lower() == name.lower():
                cfg[key] = new
        return S.dumps(cfg)

    def what_goes(self, name: str) -> str:
        paths = self.store.profiles.get(name) or [self._path(name)]
        return "\n".join(str(p) for path in paths for p in S.profile_files(path))

    def delete(self, name: str) -> str:
        if name not in self.store.profiles:
            S.remove_profile(self._path(name))
            return ""
        files = [p.name for p in self.store.profiles[name]]
        self.store.remove(name)
        return self.store.apply_to_running(files) or ""

    def disable(self, name: str) -> str:
        paths = self.store.profiles[name]
        self.store.not_the_start(paths)
        undo = Undo()
        try:
            for p in paths:
                undo.rename(p, p.with_name(p.name + S.DISABLED))
        except OSError:
            _put_back(undo)
            raise
        return self.store.apply_to_running([p.name for p in paths]) or ""

    def enable(self, name: str) -> str:
        path = self._path(name)
        Undo().rename(path, S.enabled_path(path))
        self._apply_defaults()
        return ""

    def put_back(self, name: str, version: Version) -> str:
        try:
            cfg = json.loads(version.text)
        except ValueError:
            raise StoreError("That version cannot be read.") from None
        S.write(self._path(name), cfg)
        missing = self._missing(self._path(name))
        return f"It names files that are not there any more: {', '.join(missing)}." if missing else ""
