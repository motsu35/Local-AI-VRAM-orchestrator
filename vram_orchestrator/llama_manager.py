"""Model management for llama.cpp: the sections of llama-server's presets file (--models-preset) are the
configs. A model in --models-dir runs without one, on the defaults ([*]); a section named after it holds
its own settings, and a section of any other name is another config for the model its `model = ` names."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

from . import gguf
from . import presets as P
from .benchmark import PRESETS_LOCK
from .config_history import Version
from .estimate import Estimate, Finding, Level, Machine, Weights, trained_context, whole
from .estimate_llama import estimate, long_name, normal
from .gguf import MiB
from .memory_report import read_files
from .model_folder import FoundModel
from .model_manager import Check, ConfigRow, ModelManager, Status, Template
from .organize import LlamaLayout, PathMap
from .presets_store import PresetsKind, StoreError

log = logging.getLogger(__name__)

FILE_KEYS = ("model", "mmproj", "model-draft")  # the options that name a model's files (by their long names)
TEMPLATES = (
    ("gpu", "Everything on the GPU", "All of the model in VRAM, with as much context as fits beside it (at most 64K)."),
    ("cpu-experts", "Experts shared with the CPU",
     "For a mixture-of-experts model larger than the card: 64K of context, and as many layers' experts on the GPU as fit."),
    ("long-context", "Long context",
     "As much context as the model was trained for, up to 128K; a mixture-of-experts model keeps more of its experts on the "
     "CPU for it."),
)


def _file_lines(files: list[Path]) -> list[str]:
    """The lines that name a model's files: its weights first, then a vision projector and a draft."""
    out = {"model": files[0]}
    for p in files[1:]:
        out.setdefault("mmproj" if "mmproj" in p.name else "model-draft", p)
    return [f"{k} = {p}" for k, p in out.items()]


class LlamaManager(ModelManager):
    KIND = PresetsKind.LLAMA
    LAYOUT = LlamaLayout()

    def _presets(self) -> P.Presets:
        return P.Presets.load(self.store.path)

    def _sections(self) -> dict[str, str]:
        return {n: b for n, b in self._presets().sections.items() if n != P.DEFAULTS}

    def disabled(self) -> dict[str, tuple[str, list[Path]]]:
        return {name: (d.since, self._weights(name, d.body)) for name, d in self._presets().disabled.items()}

    def tool_name(self, model: FoundModel) -> str:
        return self._router_name(model)

    def _named(self, value: str) -> Path:
        return self.svc.resolve_path(value) if self.svc is not None else Path(os.path.expanduser(value))

    def _router_file(self, name: str) -> Path | None:
        """The weights of the model llama-server calls `name` from its --models-dir."""
        return next(iter(P.model_files(P.models_dir(self.svc), name)), None)

    def _weights(self, name: str, body: str) -> list[Path]:
        """The file a section loads: the one it names, else the one the router finds by its name."""
        found = self.store.file_in(body) or self._router_file(name)
        return [found] if found is not None else []

    def weights_of(self) -> dict[str, list[Path]]:
        return {name: self._weights(name, body) for name, body in self._sections().items()}

    def default_folder(self) -> Path | None:
        return P.models_dir(self.svc)

    def file_of(self, name: str) -> str:
        return str(self.store.path)

    def config_row(self, name: str) -> ConfigRow:
        body = self._sections().get(name, "")
        opts = normal(P.options(body))
        missing = [Path(opts[k]).name for k in FILE_KEYS if opts.get(k) and not self._named(opts[k]).exists()]
        if missing:
            check = Check(Status.BAD, f"it names files that are not there: {', '.join(missing)}")
        elif not self._weights(name, body):
            check = Check(Status.WARN, "no model in --models-dir has this name")
        else:
            check = Check(Status.OK, "its model is there")
        return ConfigRow(name, check, self.file_of(name))

    def no_config(self, model: FoundModel) -> Check:
        if not self._router_name(model):
            return Check(Status.BAD, "llama-server does not find it: it looks in --models-dir and one folder deep. Organize "
                                     "the folder, or make a config that names its file")
        return Check(Status.WARN, "no config of its own: it runs on the defaults ([*])")

    def apply_to_running(self, configs: list[str]) -> str | None:
        self.store.reload()
        return None

    # ----- organize.Configs -------------------------------------------------------------------------

    def _new_path(self, paths: PathMap):
        base = Path(self.svc.workdir()) if self.svc is not None and self.svc.cwd else None
        return lambda value: paths.new(value, base)

    def edits(self, paths: PathMap) -> dict[str, list[tuple[str, str]]]:
        out = {}
        for name, body in self._presets().sections.items():
            _new, changed = P.map_values(body, self._new_path(paths))
            if changed:
                out["defaults ([*])" if name == P.DEFAULTS else name] = changed
        for name, d in self._presets().disabled.items():
            _new, changed = P.map_values(d.body, self._new_path(paths))
            if changed:
                out[f"{name} (disabled)"] = changed
        return out

    def rewrite(self, paths: PathMap, renames: dict[str, str]) -> None:
        with PRESETS_LOCK:
            presets = self._presets()
            sections, disabled = {}, {}
            for name, body in presets.sections.items():
                target = renames.get(name, name)
                sections[target if target not in presets.sections else name] = P.map_values(body, self._new_path(paths))[0]
            for name, d in presets.disabled.items():
                target = renames.get(name, name)
                disabled[target if target not in presets.disabled else name] = P.Disabled(
                    P.map_values(d.body, self._new_path(paths))[0], d.since)
            if (sections, disabled) != (presets.sections, presets.disabled):
                P.Presets(presets.header, sections, disabled).save(self.store.path)

    def files(self) -> list[Path]:
        return [self.store.path]

    def rewritten(self, text: str, paths: PathMap) -> str:
        return P.map_values(text, self._new_path(paths))[0]

    # ----- estimates ------------------------------------------------------------------------------------

    def _effective(self, name: str) -> dict[str, str]:
        """Its options by their long names, the defaults it inherits included."""
        sections = self._presets().sections
        return {**normal(P.options(sections.get(P.DEFAULTS, ""))), **normal(P.options(sections.get(name, "")))}

    def _margin(self) -> int:
        return self.orch.config.general.safety_margin_mb * MiB if self.orch is not None else 0

    def _estimate(self, options: dict[str, str], files: list[Path], machine: Machine) -> Estimate:
        meta = gguf.header(files[0]).metadata
        return estimate(options, read_files(files), meta, machine, self._margin())

    def estimate(self, name: str, machine: Machine) -> Estimate:
        out = Estimate()
        files = [Path(p) for p in self.store.model_files(name, self._sections().get(name, ""))]
        if files:
            try:
                out = self._estimate(self._effective(name), files, machine)
            except (OSError, gguf.GGUFError, ValueError) as e:
                out.add(Level.WARN, f"The model's header cannot be read: {e}")
        row = self.config_row(name)
        if row.check.status is not Status.OK:
            out.findings.insert(0, Finding(Level.BAD, f"{row.check.text[0].upper()}{row.check.text[1:]}."))
        return out

    # ----- new configs ------------------------------------------------------------------------------------

    def base_name(self, model: FoundModel) -> str:
        """The router's name for the model, so that its first config is the one the router finds."""
        return self._router_name(model) or super().base_name(model)

    def _router_name(self, model: FoundModel) -> str:
        folder = P.models_dir(self.svc)
        if folder is None:
            return ""
        for name in (model.path.name.replace(".gguf", ""), model.path.parent.name):
            if self._router_file(name) == model.path:
                return name
        return ""

    def templates(self, model: FoundModel) -> tuple[list[Template], str]:
        if model.native:
            return [], "llama.cpp does not read Strata's own format."
        try:
            experts = Weights.of(read_files([model.path])).experts
        except (OSError, gguf.GGUFError, ValueError):
            experts = 0
        base = self.base_name(model)
        fitting = [t for t in TEMPLATES if t[0] != "cpu-experts" or experts]
        return [Template(i, title, text, self.free_name(base if n == 0 else f"{base}-{i}"))
                for n, (i, title, text) in enumerate(fitting)], ""

    def make_config(self, model: FoundModel, name: str, template: str, source: str) -> None:
        if template:
            options = self._from_template(model, template)
            lines = [f"{k} = {v}" for k, v in options.items()]
        else:
            if source not in self._sections():
                raise StoreError(f"There is no config {source} any more. Refresh the list.")
            lines = [ln for ln in self._sections()[source].splitlines()
                     if P.line_key(ln) is None or next(iter(normal({P.line_key(ln): ""}))) not in FILE_KEYS]
        if self._router_name(model) != name:  # the router finds no model by this name: say which it is
            lines = _file_lines([model.path, *model.vision[:1], *model.drafts[:1]]) + lines
        self._write(name, "\n".join(lines))

    def _write(self, name: str, body: str) -> None:
        with self._changing() as presets:
            presets.sections[name] = body

    @contextmanager
    def _changing(self):
        """The presets as they are on disk, to change: they are saved at the end, and llama-server reads them."""
        try:
            with PRESETS_LOCK:
                presets = self._presets()
                yield presets
                presets.save(self.store.path)
        except OSError as e:
            raise StoreError(f"Could not write {self.store.path}:\n{e}") from None
        self.store.reload()

    # ----- renaming, deleting, disabling -----------------------------------------------------------------

    def check_name(self, name: str, model: Path | None) -> None:
        """A section named as a model in --models-dir is that model's: not a name for another's config."""
        super().check_name(name, model)
        own = self._router_file(name)
        if own is not None and own != model:
            raise StoreError(f"{name} is what llama-server calls {own.name}; a config for another model cannot have that "
                             "name.")

    def rename(self, name: str, new: str) -> str:
        with self._changing() as presets:
            body = presets.sections[name]
            if self.store.file_in(body) is None and (files := P.model_files(P.models_dir(self.svc), name)):
                # The router found the model by the section's name, which it is losing: say which it is.
                body = "\n".join([*_file_lines(files), body])
            presets.sections = {new if n == name else n: body if n == name else b for n, b in presets.sections.items()}
        return self._still_listed(name)

    def _still_listed(self, name: str) -> str:
        """llama-server lists every model in its folder, with or without a config."""
        if self._router_file(name) is None:
            return ""
        return f"llama-server still offers the model as {name}, on the defaults: it lists everything in its models folder."

    def what_goes(self, name: str) -> str:
        return f"[{name}] in {self.store.path}"

    def delete(self, name: str) -> str:
        with self._changing() as presets:
            if presets.sections.pop(name, None) is None:
                presets.disabled.pop(name, None)
                return ""
        return self._still_listed(name)

    def disable(self, name: str) -> str:
        with self._changing() as presets:
            presets.disabled[name] = P.Disabled(presets.sections.pop(name), time.strftime("%Y-%m-%d"))
        return self._still_listed(name)

    def enable(self, name: str) -> str:
        with self._changing() as presets:
            presets.sections[name] = presets.disabled.pop(name).body
        return ""

    def _from_template(self, model: FoundModel, template: str) -> dict[str, str]:
        if template not in {t[0] for t in TEMPLATES}:
            raise StoreError(f"There is no template {template}.")
        files, machine = [model.path, *model.vision[:1], *model.drafts[:1]], self.machine()
        try:
            h = gguf.header(model.path)
        except (OSError, gguf.GGUFError, ValueError) as e:
            raise StoreError(f"The model's header cannot be read: {e}") from None
        trained = trained_context(h.metadata) or 32768
        longest = min(trained, {"gpu": 65536, "cpu-experts": 65536, "long-context": 131072}[template])
        options = {"n-gpu-layers": "all", "ctx-size": str(longest), "flash-attn": "on", "cache-type-k": "q8_0",
                   "cache-type-v": "q8_0"}
        if machine.cores:
            options["threads"] = str(machine.cores)
        # What the estimate says has to change for it to fit, as long as it says so.
        for _ in range(3):
            found = self._estimate(options, files, machine).findings
            fix = next((f.fix for f in found if f.level is Level.BAD and f.fix), "")
            if not fix:
                break
            options.update(P.options(fix))
        if template != "gpu" and whole(options.get("n-cpu-moe"), 0) == 0:
            options.pop("n-cpu-moe", None)
        return options

    def put_back(self, name: str, version: Version) -> str:
        """The section as it was. A default it inherited then and that has changed since goes in as a
        setting of its own, so that the model runs as it did."""
        defaults = P.options(self._presets().sections.get(P.DEFAULTS, ""))
        own, set_here = P.options(version.text), {long_name(k) for k in P.options(version.text)}
        changed = [f"{k} = {v}" for k, v in version.settings.items()
                   if k not in own and long_name(k) not in set_here and defaults.get(k) != v]
        self._write(name, "\n".join(x for x in (version.text.rstrip("\n"), *changed) if x))
        newer = [k for k in defaults if k not in version.settings]
        return f"Defaults set since then still apply: {', '.join(newer)}." if newer else ""
