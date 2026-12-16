"""What the presets tabs read and write, apart from the widgets: the files, the tools' --help,
the running services, benchmarks. A store runs in the orchestrator, where the files are; the GUI
calls it over the control API (client.remote_store), on a desktop as for a headless orchestrator on
another machine, so every call takes and returns plain data.

- LlamaStore: llama-server's --models-preset file and --models-dir.
- StrataStore: strata-presets.ini (the defaults) and PolyStrata's strata-*.json profiles.
"""

from __future__ import annotations

import html
import json
import logging
import os
from enum import StrEnum
from pathlib import Path

from . import benchmark as B
from . import completion
from . import presets as P
from . import strata_presets as S
from .background import background
from .benchmarks.framework import suite as bench_suite
from .config import ServiceConfig, ServiceKind
from .config_history import Snapshot
from .control import CALL_TIMEOUT, RpcError
from .estimate_llama import normal

log = logging.getLogger(__name__)



class PresetsKind(StrEnum):
    """Which presets a store (and its Settings tab) edits; also the name in its API calls
    (store.<kind>.<method>)."""

    LLAMA = "llama"  # llama-server's --models-preset file
    STRATA = "strata"  # PolyStrata's profiles and strata-presets.ini

class StoreError(RpcError):
    """A refusal to show the user (over the control API it arrives as its message)."""


class Store:
    kind = ""
    # The calls a remote GUI may make (control.ControlService checks them), and how long it waits for each.
    REMOTE = dict.fromkeys((
        "load", "installed", "model_files", "write", "remove", "remove_question", "completions",
        "key_data", "preview_extra", "undocumented", "bench_start", "bench_state", "bench_stop", "bench_forget",
    ), CALL_TIMEOUT)
    CHANGES = frozenset({"write", "remove"})  # ... and those that change configs (control.py)

    def __init__(self, config, orch=None):
        self.orch = orch
        self.svc = self.service(config)
        self._job: B.Job | None = None

    @classmethod
    def service(cls, config) -> ServiceConfig | None:
        """The service whose configs the store holds (the first of its kind)."""
        return next((s for s in config.services if s.kind == cls.SERVICE_KIND), None)

    # --- what every store answers (each returns plain data)

    def load(self) -> dict:
        """{"path", "header", "sections"}: the file as the editors show it."""
        raise NotImplementedError

    def installed(self) -> list[str]:
        return []

    def snapshots(self) -> dict[str, Snapshot]:
        """Each config as it is on disk now, for its history (config_history.py)."""
        raise NotImplementedError

    def model_files(self, name: str, own: str) -> list[str]:
        """The .gguf files behind `name` (its section `own` as edited), model first."""
        return []

    def write(self, header: str, sections: dict[str, str]) -> str | None:
        """Save. Returns a note for the user about what else happens (or None)."""
        raise NotImplementedError

    def remove(self, name: str) -> str | None:
        """Delete a model's config from disk. Returns what is saved now (or None: the tab knows)."""
        raise NotImplementedError

    def remove_question(self, name: str) -> str:
        return ""

    def completions(self, name: str | None) -> list[completion.Entry]:
        return []

    def key_data(self, name: str | None) -> dict:
        """What judging a key in `name`'s editor needs (see judge_llama / judge_strata)."""
        return {}

    def preview_extra(self, name: str, shown: list[str]) -> list[str]:
        return []

    def undocumented(self) -> list[str]:
        return []

    # --- benchmarks (one at a time per store)

    def backend(self, model: str, defaults: str, own: str) -> B.Backend:
        raise StoreError("this tool cannot be benchmarked")

    def bench_start(self, model: str, defaults: str, own: str, combos: list[dict[str, str]]) -> None:
        if self._job is not None and not self._job.finished:
            raise StoreError(f"a benchmark of {self._job.model} is running")
        if bench_suite.Suite.current is not None:  # it has the GPU to itself: this would only wait
            raise StoreError("a benchmark is running (Performance → Benchmarks)")
        if self.orch is None:
            raise StoreError("benchmarks run through the orchestrator; it is not running")
        try:
            backend = self.backend(model, defaults, own)
        except B.BenchError as e:
            raise StoreError(f"cannot benchmark {model}: {e}") from None
        self._job = B.Job(model, backend, combos)
        self._job.start()

    def bench_state(self) -> dict | None:
        return self._job.state() if self._job is not None else None

    def bench_stop(self) -> None:
        if self._job is not None:
            self._job.request_stop()

    def bench_forget(self) -> None:
        """The tab has shown the outcome of a finished benchmark."""
        if self._job is not None and self._job.finished:
            self._job = None


# ----- llama.cpp ----------------------------------------------------------------------------


class LlamaStore(Store):
    kind = PresetsKind.LLAMA
    SERVICE_KIND = ServiceKind.LLAMACPP

    def __init__(self, config, orch=None):
        super().__init__(config, orch)
        self.path = P.preset_path(self.svc)
        self._keys: dict[str, completion.Entry] | None = None
        self._entries: list[completion.Entry] | None = None

    def load(self) -> dict:
        presets = P.Presets.load(self.path)
        for name in [n for n in presets.sections if n.endswith(B.BENCH_TAG)]:
            del presets.sections[name]  # left by a benchmark that never finished; saving drops it
        return {"path": str(self.path), "header": presets.header, "sections": presets.sections}

    def snapshots(self) -> dict[str, Snapshot]:
        """Each section with the defaults it inherits: they apply to it as well."""
        presets = P.Presets.load(self.path)
        try:
            changed = self.path.stat().st_mtime
        except OSError:
            changed = None
        defaults = presets.sections.get(P.DEFAULTS, "")
        return {name: Snapshot(body, {**P.inherited(defaults, body), **P.options(body)}, changed)
                for name, body in presets.sections.items() if name != P.DEFAULTS and not name.endswith(B.BENCH_TAG)}

    def _adapter(self):
        if self.orch is None or self.svc is None:
            return None
        return self.orch.adapters.get(self.svc.id)

    def installed(self) -> list[str]:
        """Models in --models-dir, the sections that name a file that exists (model = ...), and what
        the running router can load from disk (cached downloads). Not every name the router lists: it
        lists each preset section, even one whose model file was deleted."""
        installed = set(P.model_names(P.models_dir(self.svc)))
        installed |= {name for name, body in P.Presets.load(self.path).sections.items()
                      if name != P.DEFAULTS and (path := self.file_in(body)) is not None and path.is_file()}
        adapter = self._adapter()
        try:
            if adapter is not None and hasattr(adapter, "models_on_disk"):
                installed |= set(adapter.models_on_disk())
        except Exception:  # noqa: BLE001 - the list from disk is enough
            log.debug("llama.cpp model list unavailable", exc_info=True)
        return sorted(n for n in installed if not n.endswith(B.BENCH_TAG))

    def file_in(self, body: str) -> Path | None:
        """The model file a section names itself (model = ..., m = ...); None: the router finds it by the
        section's name."""
        value = normal(P.options(body)).get("model")
        if not value:
            return None
        return self.svc.resolve_path(value) if self.svc is not None else Path(os.path.expanduser(value))

    def model_files(self, name: str, own: str) -> list[str]:
        """The model as its preset names it (model / m), else as --models-dir holds it, else as the
        router reports it; then the projector and draft the preset names."""
        if self.svc is None:
            return []
        opts = P.options(own)

        def named(*keys: str) -> list[Path]:
            return [self.svc.resolve_path(opts[k]) for k in keys if opts.get(k)]

        files = named("model", "m") or P.model_files(P.models_dir(self.svc), name)
        adapter = self._adapter()
        if not files and adapter is not None and hasattr(adapter, "model_file") and (path := adapter.model_file(name)):
            files = [Path(path)]
        files += named("mmproj", "mm", "model-draft", "md")
        return [str(p) for i, p in enumerate(files) if p.is_file() and p not in files[:i]]

    def write(self, header: str, sections: dict[str, str]) -> str | None:
        try:
            with B.PRESETS_LOCK:
                disabled = P.Presets.load(self.path).disabled  # the editors do not show them
                P.Presets(header, dict(sections), disabled).save(self.path)
        except OSError as e:
            raise StoreError(f"Could not write {self.path}:\n{e}") from None
        self.reload()

    def remove(self, name: str) -> str | None:
        with B.PRESETS_LOCK:
            on_disk = P.Presets.load(self.path)
            if on_disk.sections.pop(name, None) is not None:
                try:
                    on_disk.save(self.path)
                except OSError as e:
                    raise StoreError(f"Could not write {self.path}:\n{e}") from None
                self.reload()
        on_disk.sections.setdefault(P.DEFAULTS, "")
        return P.Presets(on_disk.header, on_disk.sections).dumps()  # as the editors know it

    def remove_question(self, name: str) -> str:
        return f"Remove the settings for <b>{html.escape(name)}</b> from<br>{html.escape(str(self.path))}?"

    def _binary(self) -> str | None:
        argv = self.svc.argv() if self.svc else []
        return argv[0] if argv else None

    def completions(self, name: str | None) -> list[completion.Entry]:
        if self._entries is None:
            binary = self._binary()
            self._entries = completion.llama_entries(binary) if binary else []
            if self._entries:  # keys only presets take
                self._entries += [e for e in completion.LLAMA_PRESET_ONLY if e.name != "version"]
        return self._entries

    def key_data(self, name: str | None) -> dict:
        if self._keys is None:
            binary = self._binary()
            self._keys = completion.llama_keys(binary) if binary else {}
        return {"keys": self._keys, "names": [e.name for e in self.completions(None)]}

    def reload(self) -> None:
        """Have a running router re-read the preset file (GET /models?reload=1)."""
        if self.svc is None or not self.svc.url:
            return
        from .adapters import AdapterError, service_json
        from .processes import listening

        svc = self.svc
        url = svc.url.rstrip("/") + "/models?reload=1"

        def run() -> None:
            if not listening(svc):
                return
            try:
                service_json(svc, "GET", url, timeout=30)
            except AdapterError as e:
                log.warning("llama.cpp did not reload presets: %s", e)

        background(run, name="llama-reload-presets")

    def backend(self, model: str, defaults: str, own: str) -> B.Backend:
        if self.svc is None:
            raise B.BenchError("there is no llama.cpp service")
        return B.LlamaBackend(self.orch, self.svc, self.path, model, defaults, own)


def judge_llama(data: dict, key: str) -> tuple[completion.Entry | None, str | None]:
    """(what `key` is, what is wrong with it) for a llama.cpp preset line."""
    keys = data.get("keys") or {}
    if not keys:  # no --help to go by: say nothing
        return None, None
    if (entry := keys.get(key)) is not None:
        return entry, None
    hint = completion.suggest(key, data.get("names") or [])
    problem = f"llama-server has no setting called {key}." + (f" Did you mean {hint}?" if hint else "")
    return (keys.get(hint) if hint else None), problem


# ----- PolyStrata ---------------------------------------------------------------------------


class StrataStore(Store):
    kind = PresetsKind.STRATA
    SERVICE_KIND = ServiceKind.POLYSTRATA

    def __init__(self, config, orch=None):
        super().__init__(config, orch)
        self.path = S.STRATA_PRESETS_PATH
        self.directory = S.profiles_dir(self.svc)
        if not B.Job.active:
            B.remove_stale(self.directory)  # test profiles a benchmark that never finished left
        self._profiles = S.profiles(self.directory)
        self._key_cache: tuple | None = None

    @property
    def profiles(self) -> dict[str, list[Path]]:
        """model name -> its profile files, as of the last load()."""
        return self._profiles

    def disabled(self) -> dict[str, Path]:
        """The profiles taken out of use: model name -> file."""
        return S.disabled(self.directory)

    def snapshots(self) -> dict[str, Snapshot]:
        out = {}
        for name, paths in self._profiles.items():
            try:
                text, changed = paths[0].read_text(encoding="utf-8-sig"), paths[0].stat().st_mtime
                settings = S.flatten(json.loads(text))
            except (OSError, ValueError, AttributeError) as e:
                log.warning("Cannot read %s: %s", paths[0], e)
                continue
            for key in S.NOT_SETTINGS:
                settings.pop(key, None)
            out[name] = Snapshot(text, settings, changed)
        return out

    def load(self) -> dict:
        self._profiles = S.profiles(self.directory)  # profiles come and go (setup, removal)
        presets = S.load(self.path)
        for name, paths in self._profiles.items():
            own = S.own_settings(paths[0])
            presets.sections[name] = "\n".join(S.render(k, v) for k, v in own.items())
        return {"path": str(self.path), "header": presets.header, "sections": presets.sections}

    def installed(self) -> list[str]:
        """Profiles whose model files are all on disk; the rest show as not installed."""
        return sorted(name for name, paths in self._profiles.items() if all(S.installed(p) for p in paths))

    def model_files(self, name: str, own: str) -> list[str]:
        files: list[Path] = []
        for path in self._profiles.get(name, []):
            files += [p for p in S.gguf_files(path) if p not in files]
        return [str(p) for p in files]

    def write(self, header: str, sections: dict[str, str]) -> str | None:
        defaults = sections.get(P.DEFAULTS, "")
        try:
            S.save_defaults(defaults, self.path)
            models = {n: b for n, b in sections.items() if n != P.DEFAULTS}
            changed = S.apply(defaults, self.directory, models)
        except OSError as e:
            raise StoreError(f"Could not write the profiles:\n{e}") from None
        if changed:
            log.info("Strata settings: updated %s", ", ".join(changed))
        return self.apply_to_running(changed)

    def apply_to_running(self, changed: list[str]) -> str | None:
        """PolyStrata reads a profile when it starts and when it switches to a model; the model it
        has now (loaded or, with --lazy, not yet) keeps what it read, even through an unload and
        reload (the engine restarts with the same command). So when that model's profile changed,
        PolyStrata is restarted, once it is idle, and the next request starts the model with the new
        settings. Other profiles are read afresh when PolyStrata switches to them."""
        if not changed or self.orch is None or self.svc is None:
            return None
        from .adapters import AdapterError
        from .processes import listening

        adapter = self.orch.adapters.get(self.svc.id)
        if adapter is None or not listening(self.svc):
            return None  # not running: its next start reads the profiles as they are now
        try:
            current = adapter.current_entry()
        except AdapterError as e:
            log.warning("Could not ask PolyStrata which model it has: %s", e)
            return None
        if current is None or Path(str(current.get("config") or "")).name not in changed:
            return None
        self.orch.restart_when_idle(self.svc.id, f"the settings of {current['id']} changed")
        return f"PolyStrata restarts (once idle) to use the new settings of {current['id']}."

    def starts_with(self, path: Path) -> bool:
        """PolyStrata's service names this profile in its command (--config)."""
        start = S.config_profile(self.svc)
        return start is not None and path.resolve() == start.resolve()

    def not_the_start(self, paths: list[Path]) -> None:
        """Refuse to take away the profile PolyStrata starts with."""
        if start := next((p for p in paths if self.starts_with(p)), None):
            raise StoreError(
                f"{start.name} is the profile PolyStrata starts with (--config in the PolyStrata service).\n"
                "Point the service at another profile first."
            )

    def remove(self, name: str) -> str | None:
        paths = self._profiles.get(name, [])
        self.not_the_start(paths)
        try:
            for path in paths:
                S.remove_profile(path)
        except OSError as e:
            raise StoreError(f"Could not delete the profile:\n{e}") from None
        self._profiles.pop(name, None)
        return None

    def remove_question(self, name: str) -> str:
        files = [p for path in self._profiles.get(name, []) for p in S.profile_files(path)]
        listed = "<br>".join(html.escape(str(p)) for p in files)
        return (
            f"The model files of <b>{html.escape(name)}</b> are not on disk.<br>"
            f"Delete its PolyStrata profile?<br><br>{listed}"
        )

    # --- keys

    def engine(self, path: Path) -> str | None:
        cfg = S.read(path) or {}
        exe = cfg.get("exe")
        if not exe:
            return None
        return exe if os.path.isabs(exe) else os.path.join(cfg.get("cwd") or str(path.parent), exe)

    def _engines(self, name: str | None) -> list[str]:
        paths = self._profiles.get(name, []) if name else [p for ps in self._profiles.values() for p in ps]
        return list(dict.fromkeys(e for e in map(self.engine, paths) if e))  # each engine once, in order

    def _profile_keys(self) -> tuple:
        """(completable keys, undocumented guesses, documented keys, tops PolyStrata reads or None)."""
        if self._key_cache is None:
            root = completion.polystrata_root(self.directory)
            documented = completion.documented_keys(root)
            in_use = completion.keys_in_use([S.own_settings(p) for ps in self._profiles.values() for p in ps])
            keys = documented + [e for e in in_use if e.name not in {d.name for d in documented}]
            undocumented = completion.undocumented_keys(root, {e.name for e in keys}, S.HIDDEN_TOP)
            # What tells a known key from a mistyped one: documented keys, keys setup writes, and
            # (best effort) every key PolyStrata's code reads. Without a checkout, nothing is judged.
            read_tops = (
                sorted(set(completion.undocumented_keys(root, set())) | completion.setup_keys(root)
                       | S.HIDDEN_TOP | S.PROTECTED)
                if root is not None else None
            )
            self._key_cache = (keys, undocumented, {e.name: e for e in documented}, read_tops)
        return self._key_cache

    def completions(self, name: str | None) -> list[completion.Entry]:
        flags = [entry for exe in self._engines(name) for entry in completion.engine_entries(exe)]
        return flags + self._profile_keys()[0]

    def key_data(self, name: str | None) -> dict:
        flags: dict[str, completion.Entry] = {}
        for exe in self._engines(name):
            for k, v in completion.engine_flags(exe).items():
                flags.setdefault(k, v)
        _keys, _und, documented, read_tops = self._profile_keys()
        return {"flags": flags, "documented": documented, "read_tops": read_tops}

    def undocumented(self) -> list[str]:
        return self._profile_keys()[1]

    def preview_extra(self, name: str, shown: list[str]) -> list[str]:
        lines = []
        for path in self._profiles.get(name, []):
            setup = {k: v for k, v in S.hidden_settings(path).items() if k not in set(shown)}
            if setup:
                lines.append(f"; paths and setup's keys ({path.name}), not changed here:")
                lines += [S.render(k, v) for k, v in setup.items()]
        return lines

    def backend(self, model: str, defaults: str, own: str) -> B.Backend:
        paths = self._profiles.get(model)
        if self.svc is None or not paths:
            raise B.BenchError("it has no PolyStrata profile")
        return B.StrataBackend(self.orch, self.svc, paths[0], model, defaults, own)


def judge_strata(data: dict, key: str) -> tuple[completion.Entry | None, str | None]:
    """(what `key` is, what is wrong with it) for a PolyStrata profile line."""
    if key.startswith("-"):
        flags = data.get("flags") or {}
        if not flags:  # no engine --help to go by
            return None, None
        if key in flags:
            return flags[key], None
        hint = completion.suggest(key, [k for k in flags if k.startswith("--")])
        return (flags.get(hint) if hint else None), f"The engine has no flag {key}." + (
            f" Did you mean {hint}?" if hint else "")
    documented = data.get("documented") or {}
    if key in documented:
        return documented[key], None
    read_tops = data.get("read_tops")
    if read_tops is None:
        return None, None
    top = key.split(".", 1)[0]
    # A block PolyStrata documents (sampling.*) only takes the keys it documents; other blocks
    # (vision.*, env.*) are read as a whole.
    documented_block = any(d.startswith(top + ".") for d in documented)
    if top in read_tops and not (documented_block and "." in key):
        return None, None
    hint = completion.suggest(key, [*documented, *read_tops])
    problem = (
        f"PolyStrata does not document a key {key}, and its code does not seem to read one."
        + (f" Did you mean {hint}?" if hint else "")
    )
    return (documented.get(hint) if hint else None), problem


STORES = {PresetsKind.LLAMA: LlamaStore, PresetsKind.STRATA: StrataStore}


def make_stores(config, orch) -> dict[str, Store]:
    return {kind: cls(config, orch) for kind, cls in STORES.items()}


def store_for(kind: str, config, orch):
    """The store a tab uses: the orchestrator's, over the control API (client.remote_store); with no
    orchestrator (tests of the tab alone), one on the files directly."""
    return orch.store(kind) if orch is not None else STORES[kind](config, None)
