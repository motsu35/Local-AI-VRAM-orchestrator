"""Strata / PolyStrata profile presets: shared defaults plus each profile's own settings.

PolyStrata reads one run config per model (strata-<model>.json, written by its setup) and has
no shared defaults. The orchestrator adds them, the way llama.cpp's [*] preset works:

- A model's settings are the ones in its own strata-<model>.json. The Settings tab shows and
  edits them there as preset lines; nothing about them is stored elsewhere.
- The defaults ([*] in strata-presets.ini) are written into every profile that does not set
  the key itself. Which keys came from the defaults is remembered (state/strata_applied.json),
  so changing or removing a default updates or removes it again, and a profile's own value
  always wins.
- Paths and setup's bookkeeping (exe, --model, tokenizer, vision.mmproj, ...) are hidden from
  the editor and never touched unless a line names them.

Preset lines:

    --max-context = 131072            engine flag in "args" (value replaced, or appended)
    --vision                          engine switch without a value
    reasoning_effort = medium         top-level key; values are JSON if they parse, else text
    sampling.temperature = 0.6        nested key
    !--no-draft / !idle_unload_s      removed (in [*]: from profiles that do not set it)
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections.abc import Callable
from pathlib import Path

from .config import STATE_DIR, STRATA_PRESETS_PATH, ServiceConfig
from .presets import DEFAULTS, Presets

log = logging.getLogger(__name__)

APPLIED_PATH = STATE_DIR / "strata_applied.json"

REMOVE = "\0remove"  # option value: take the key / flag out
SWITCH = "\0switch"  # option value: an engine flag without a value
# Keys the presets may not set: they hold what setup wrote, or the whole argument list.
PROTECTED = {"args", "args_written"}
# Top-level keys that are setup's: hidden from the editor (as are values that are absolute paths).
HIDDEN_TOP = {"exe", "args", "args_written", "cwd", "tokenizer", "log", "lib_dirs", "model_name", "display_name"}

# Setup's record of what it wrote, not settings: a change to it changes nothing the model does.
NOT_SETTINGS = ("args_written", "log")

HEADER = """\
; Strata / PolyStrata default settings, written by the orchestrator into every strata-<model>.json
; that does not set the key itself (on Save in Settings, and whenever it starts PolyStrata).
; Each model's own settings live in its strata-<model>.json; edit them in Settings -> Strata presets.
;
;   --flag = value      engine flag in "args"        --flag           engine switch (no value)
;   key = value         top-level key (JSON value)   sampling.top_k   nested key
;   !--flag / !key      remove it

version = 1
"""


# ----- presets file ---------------------------------------------------------------------


def load(path: Path = STRATA_PRESETS_PATH) -> Presets:
    """The defaults file. Model sections are not kept here (the profiles hold them)."""
    if not path.exists():
        return Presets(header=HEADER, sections={DEFAULTS: ""})
    p = Presets.load(path)
    return Presets(header=p.header, sections={DEFAULTS: p.sections.get(DEFAULTS, "")})


def save_defaults(defaults: str, path: Path = STRATA_PRESETS_PATH) -> None:
    current = load(path)
    Presets(header=current.header, sections={DEFAULTS: defaults}).save(path)


def options(body: str) -> dict[str, str]:
    """key -> value (or REMOVE / SWITCH) for the setting lines of a section body."""
    out = {}
    for line in body.splitlines():
        line = line.strip()
        if not line or line[0] in ";#":
            continue
        if line.startswith("!"):
            key = line[1:].strip()
            if key:
                out[key] = REMOVE
        elif "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
        elif line.startswith("--"):
            out[line] = SWITCH
    return out


def render(key: str, value: str) -> str:
    if value == REMOVE:
        return f"!{key}"
    if value == SWITCH:
        return key
    return f"{key} = {value}"


def problems_in(section: str, body: str) -> list[str]:
    out = []
    for line in body.splitlines():
        line = line.strip()
        if line and line[0] not in ";#!" and "=" not in line and not line.startswith("--"):
            out.append(f"[{section}] {line!r}: expected key = value, --flag, or !key")
    for key in options(body):
        if key in PROTECTED:
            out.append(f"[{section}] {key}: set engine flags as --flag = value lines instead")
    return out


def problems(presets: Presets) -> list[str]:
    return [p for section, body in presets.sections.items() for p in problems_in(section, body)]


# ----- profiles -------------------------------------------------------------------------


def profiles_dir(svc: ServiceConfig | None) -> Path | None:
    """The folder of the PolyStrata service's --config profile (where its strata-*.json live)."""
    if svc is None:
        return None
    if (config := config_profile(svc)) is not None:
        return config.parent
    return Path(svc.workdir()) if svc.cwd else None


def read(path: Path) -> dict | None:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("args"), list):
        return None
    return cfg


# A benchmark's temporary copies of a profile (benchmark.py) carry this in their file and model
# names; they are not the user's profiles.
BENCH_TAG = "~bench"


def profiles(directory: Path | None) -> dict[str, list[Path]]:
    """model name -> its profile files (named as PolyStrata names them: model_name, else the file)."""
    out: dict[str, list[Path]] = {}
    if directory is None:
        return out
    for p in sorted(directory.glob("strata-*.json")):
        if BENCH_TAG in p.name:
            continue
        cfg = read(p)
        if cfg is None:
            continue
        name = str(cfg.get("model_name") or p.stem.replace("strata-", "", 1))
        out.setdefault(name, []).append(p)
    return out


# A profile taken out of use: PolyStrata (like profiles() above) only looks for strata-*.json.
DISABLED = ".disabled"


def disabled(directory: Path | None) -> dict[str, Path]:
    """model name -> its disabled profile (strata-<model>.json.disabled)."""
    out: dict[str, Path] = {}
    for p in sorted(directory.glob(f"strata-*.json{DISABLED}")) if directory is not None else ():
        if (cfg := read(p)) is not None:
            out.setdefault(str(cfg.get("model_name") or enabled_path(p).stem.replace("strata-", "", 1)), p)
    return out


def enabled_path(path: Path) -> Path:
    """What a disabled profile is called in use."""
    return path.with_name(path.name.removesuffix(DISABLED))


def config_profile(svc: ServiceConfig | None) -> Path | None:
    """The profile the PolyStrata service starts with (its --config)."""
    return svc.path_arg("--config") if svc is not None else None


# Engine flags that name the model's own weights. A profile whose weights are gone from disk
# counts as not installed (its draft, expert profile and other extras do not decide it).
MODEL_FLAGS = ("--model", "--native", "--pack")


def model_files(path: Path, cfg: dict | None = None) -> list[Path]:
    """The weight files / pack folders a profile loads (relative ones from its cwd)."""
    cfg = read(path) if cfg is None else cfg
    if cfg is None:
        return []
    args = [str(a) for a in cfg.get("args", [])]
    base = Path(os.path.expanduser(str(cfg.get("cwd") or path.parent)))
    out = []
    for i, a in enumerate(args[:-1]):
        if a in MODEL_FLAGS and not args[i + 1].startswith("--"):
            p = Path(os.path.expanduser(args[i + 1]))
            out.append(p if p.is_absolute() else base / p)
    return out


def gguf_files(path: Path) -> list[Path]:
    """The .gguf files a profile names that are on disk: its model first, then the rest (drafts,
    the vision projector)."""
    cfg = read(path)
    if cfg is None:
        return []
    base = Path(os.path.expanduser(str(cfg.get("cwd") or path.parent)))
    named = [str(p) for p in model_files(path, cfg)]
    named += [str(a) for a in cfg.get("args", []) if str(a).endswith(".gguf")]
    vision = cfg.get("vision")
    if isinstance(vision, dict) and isinstance(vision.get("mmproj"), str):
        named.append(vision["mmproj"])
    out: list[Path] = []
    for value in named:
        p = Path(os.path.expanduser(value))
        p = p if p.is_absolute() else base / p
        if p.suffix == ".gguf" and p.is_file() and p not in out:
            out.append(p)
    return out


def map_strings(cfg: dict, new: Callable[[str], str | None]) -> tuple[dict, list[tuple[str, str]]]:
    """A copy of a profile with `new(value)` in place of each text value it is not None for (a path, as
    it stands or behind "--flag="), and what changed: (before, after), each once."""
    changed: dict[str, str] = {}

    def walk(node):
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        if not isinstance(node, str):
            return node
        flag, eq, value = node.partition("=") if node.startswith("--") else ("", "", node)
        if (after := new(value)) is None:
            return node
        changed[value] = after
        return flag + eq + after

    return walk(cfg), list(changed.items())


def installed(path: Path) -> bool:
    """The profile's model is on disk (every file it names with MODEL_FLAGS exists)."""
    return all(p.exists() for p in model_files(path))


def profile_files(path: Path) -> list[Path]:
    """A profile (in use or disabled) and its copies beside it (.bak, .setup-orig, .bak-*, .tmp); its
    log is kept."""
    copies = path.parent.glob(enabled_path(path).name + ".*")
    return [path, *sorted(p for p in copies if p.is_file() and p != path and not p.name.endswith(DISABLED))]


def remove_profile(path: Path, applied_path: Path = APPLIED_PATH) -> list[Path]:
    """Delete a profile and its copies, and forget which defaults went into it. Returns the
    files deleted (OSError if one could not be)."""
    removed = []
    for p in profile_files(path):
        p.unlink(missing_ok=True)
        removed.append(p)
        log.info("Strata profile removed: %s", p)
    move_applied(enabled_path(path), None, applied_path)
    return removed


def move_applied(path: Path, to: Path | None, applied_path: Path = APPLIED_PATH) -> None:
    """The record of which settings of a profile came from the defaults goes with its file (None: it is
    deleted)."""
    applied = _load_applied(applied_path)
    if (record := applied.pop(str(path), None)) is None:
        return
    if to is not None:
        applied[str(to)] = record
    applied_path.write_text(json.dumps(applied, indent=1, sort_keys=True))


# ----- reading and writing one setting --------------------------------------------------

_MISSING = [False, None]


def _flag_index(args: list, flag: str) -> int | None:
    try:
        return args.index(flag)
    except ValueError:
        return None


def _has_value(args: list, i: int) -> bool:
    return i + 1 < len(args) and not str(args[i + 1]).startswith("--")


def get(cfg: dict, key: str) -> list:
    """[present, value]; an engine switch without a value reads as [True, SWITCH]."""
    if key.startswith("--"):
        args = cfg.get("args", [])
        i = _flag_index(args, key)
        if i is None:
            return list(_MISSING)
        return [True, str(args[i + 1]) if _has_value(args, i) else SWITCH]
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.get(p) if isinstance(node, dict) else None
    if not isinstance(node, dict) or leaf not in node:
        return list(_MISSING)
    return [True, node[leaf]]


def put(cfg: dict, key: str, state: list) -> None:
    """Set a key to [present, value] (as get() returns it). An engine flag keeps its place."""
    present, value = state
    if key.startswith("--"):
        args = cfg.setdefault("args", [])
        i = _flag_index(args, key)
        new = ([key] if value == SWITCH else [key, str(value)]) if present else []
        if i is None:
            args.extend(new)
        else:
            args[i : i + (2 if _has_value(args, i) else 1)] = new
        return
    *parents, leaf = key.split(".")
    node = cfg
    chain = []
    for p in parents:
        if not isinstance(node.get(p), dict):
            if not present:
                return
            node[p] = {}
        chain.append((node, p))
        node = node[p]
    if present:
        node[leaf] = value
    else:
        node.pop(leaf, None)
        for parent, name in reversed(chain):  # drop parents the removal left empty
            if parent[name]:
                break
            del parent[name]


def wanted(key: str, value: str) -> list:
    """The [present, value] a preset line asks for."""
    if value == REMOVE:
        return list(_MISSING)
    if key.startswith("--"):
        return [True, value]  # engine arguments are text; SWITCH stays as is
    try:
        return [True, json.loads(value)]
    except ValueError:
        return [True, value]


def _text(value) -> str:
    """A JSON value as a preset line's value (strings bare unless they would read as JSON)."""
    if isinstance(value, str):
        try:
            json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, ensure_ascii=False)


def flatten(cfg: dict) -> dict[str, str]:
    """Every setting of a profile as preset lines: engine flags, then keys (nested ones dotted)."""
    out: dict[str, str] = {}
    args = [str(a) for a in cfg.get("args", [])]
    i = 0
    while i < len(args):
        if args[i].startswith("--"):
            if _has_value(args, i):
                out[args[i]] = args[i + 1]
                i += 2
                continue
            out[args[i]] = SWITCH
        i += 1

    def walk(node: dict, prefix: str) -> None:
        for k, v in node.items():
            if not prefix and k == "args":
                continue
            if isinstance(v, dict) and v:
                walk(v, f"{prefix}{k}.")
            else:
                out[prefix + k] = _text(v)

    walk(cfg, "")
    return out


def hidden(key: str, value: str) -> bool:
    return ("." not in key and key in HIDDEN_TOP) or value.startswith("/")


# ----- a profile's own settings, and applying --------------------------------------------


def _load_applied(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _from_defaults(cfg: dict, record: dict) -> set[str]:
    """Keys whose current value the defaults wrote (and nobody has changed since)."""
    return {k for k, rec in record.items() if get(cfg, k) == rec.get("applied")}


def own_settings(path: Path, applied_path: Path = APPLIED_PATH) -> dict[str, str]:
    """The profile's own editable settings: everything but hidden keys and defaults' values."""
    cfg = read(path)
    if cfg is None:
        return {}
    inherited = _from_defaults(cfg, _load_applied(applied_path).get(str(path), {}))
    return {k: v for k, v in flatten(cfg).items() if not hidden(k, v) and k not in inherited}


def hidden_settings(path: Path) -> dict[str, str]:
    cfg = read(path)
    return {k: v for k, v in flatten(cfg).items() if hidden(k, v)} if cfg else {}


def apply(
    defaults: str,
    directory: Path | None,
    models: dict[str, str] | None = None,
    applied_path: Path = APPLIED_PATH,
) -> list[str]:
    """Write every profile in `directory` as its own settings (`models[name]` when given, else
    what the file says now) plus the defaults for the keys it does not set.

    Returns the files that changed."""
    if directory is None:
        return []
    applied = _load_applied(applied_path)
    changed = []
    for name, paths in profiles(directory).items():
        for path in paths:
            cfg = read(path)
            if cfg is None:
                continue
            before = json.dumps(cfg)
            new_record = merge(cfg, applied.get(str(path), {}), defaults, models.get(name) if models else None)
            if new_record:
                applied[str(path)] = new_record
            else:
                applied.pop(str(path), None)
            if json.dumps(cfg) != before:
                write(path, cfg)
                changed.append(path.name)
    applied_path.parent.mkdir(parents=True, exist_ok=True)
    applied_path.write_text(json.dumps(applied, indent=1, sort_keys=True))
    return changed


def merge(cfg: dict, record: dict, defaults: str, model: str | None) -> dict:
    """Make `cfg` (a profile, changed in place) its own settings plus the defaults for the keys
    it does not set. model: the profile's own settings as preset lines, or None to keep what
    the profile has. record: what the defaults wrote into it last time. Returns the new record."""
    d_opts = {k: v for k, v in options(defaults).items() if k not in PROTECTED}
    inherited = _from_defaults(cfg, record)
    own_now = {k: v for k, v in flatten(cfg).items() if not hidden(k, v) and k not in inherited}
    m_opts = own_now if model is None else {k: v for k, v in options(model).items() if k not in PROTECTED}
    new_record = {}
    # Keys this run decides: the model's, the defaults', and what either set before.
    # Hidden keys are only touched when a line names them.
    for key in dict.fromkeys([*own_now, *sorted(inherited), *m_opts, *d_opts]):
        if key in m_opts:
            target = wanted(key, m_opts[key])
        elif key in d_opts:
            target = wanted(key, d_opts[key])
            if target[0]:
                new_record[key] = {"applied": target}
        else:
            target = list(_MISSING)  # deleted from the model, and no default for it
        if get(cfg, key) != target:
            put(cfg, key, target)
    return new_record


def rendered(path: Path, defaults: str, model: str, applied_path: Path = APPLIED_PATH) -> dict | None:
    """The profile at `path` as apply() would write it for these settings, without writing it."""
    cfg = read(path)
    if cfg is None:
        return None
    merge(cfg, _load_applied(applied_path).get(str(path), {}), defaults, model)
    return cfg


def dumps(cfg: dict) -> str:
    return json.dumps(cfg, indent=1, ensure_ascii=False) + "\n"


def write(path: Path, cfg: dict) -> None:
    """Write a profile; the one it replaces, if any, is kept beside it as .bak."""
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))  # as PolyStrata's own page does
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(cfg), encoding="utf-8")
    tmp.replace(path)
    log.info("Strata settings written to %s", path)
