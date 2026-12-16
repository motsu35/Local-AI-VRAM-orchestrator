"""New Strata / PolyStrata profiles: from a template, or from another profile.

from_template() writes what PolyStrata's setup would for the model's engine, with the settings the
template is about; from_profile() takes a profile over to another model (or the same one, as a variant):
its settings stay, every path that belonged to its model becomes the new model's.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

from .config import arg_value
from .estimate import GiB, Machine, Weights, trained_context
from .estimate_strata import RAM_KEPT_FREE, is_poly
from .strata_packs import EXPERT_PROFILE, TOKENIZER


class TemplateError(Exception):
    pass


@dataclass(frozen=True)
class Shape:
    """What a template trades: how long the context is, and how much of it stays in VRAM (0: all)."""

    id: str
    title: str
    text: str
    context: int
    resident: int


SHAPES = (
    Shape("balanced", "Balanced", "64K of context, half of it kept in VRAM; the rest of the card goes to experts.",
          65536, 32768),
    Shape("long-context", "Long context, fewer experts in VRAM",
          "128K of context, 64K of it kept in VRAM, so long conversations stay quick and more experts run on the CPU.",
          131072, 65536),
    Shape("max-experts", "Short context, most experts in VRAM",
          "16K of context: the fastest answers, for short conversations.", 16384, 0),
)
NATIVE_LEAST_RESIDENT = 20480  # strata's --kv-resident takes no less

# The KV format each strata-poly model family reads in half the size (its --help); others: full precision.
POLY_KV = {"qwen35moe": "q8_0", "qwen4exp": "q8_0", "flint": "q8_0", "inkling2": "q8_0", "inkling2_loop": "q8_0",
           "gemma4": "int8"}
ENGINES = {True: "engine/strata", False: "engine-poly/strata-poly"}  # native pack? -> its engine in the checkout

# The flags that only mean something with a draft head (<model>/strata/rt).
_DRAFT_HEAD = ("--mtp", "--spec", "--spec-min-p", "--mtp-max-t")


@dataclass
class Target:
    """The model a profile is for, with everything a profile names of it."""

    weights: Path  # the first shard
    arch: str
    native: bool
    pack: Path
    vision: Path | None
    draft: Path | None  # a draft model (GGUF)
    draft_head: Path | None  # strata's own draft layer (<model>/strata/rt)


def _set(args: list[str], flag: str, value: str | None) -> None:
    """Set a flag's value in an argument list, or take the flag out (None)."""
    if flag in args:
        i = args.index(flag)
        has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
        args[i : i + (2 if has_value else 1)] = [] if value is None else [flag, value]
    elif value is not None:
        args += [flag, value]


def _name(cfg: dict, target: Target, name: str, folder: Path) -> dict:
    cfg["model_name"] = name
    cfg["display_name"] = name
    cfg["arch"] = target.arch
    cfg["log"] = str(folder / f"strata-{name}.log")
    return cfg


def _vision(cfg: dict, target: Target, exe: str | None, threads: int) -> None:
    """The profile reads pictures when the model has a vision projector and the engine a reader for it."""
    if target.vision is None or not exe:
        cfg.pop("vision", None)
        return
    old = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
    cfg["vision"] = {"exe": exe, "gpu": False, "max_tokens": 300, "threads": threads, **old,
                     "mmproj": str(target.vision), "model": str(target.weights)}


def from_profile(source: dict, target: Target, name: str, folder: Path) -> dict:
    """`source`'s settings for `target`."""
    if is_poly(source) == target.native:
        raise TemplateError("That config is for PolyStrata's other engine, so its settings do not carry over to this "
                            "model. Pick a config of a similar model, or start from a template.")
    cfg = copy.deepcopy(source)
    for key in ("aliases", "args_written", "port"):
        cfg.pop(key, None)
    args = [str(a) for a in cfg.get("args", [])]
    old_pack = pack_of(source)
    if target.native:
        _set(args, "--native", str(target.weights))
        _set(args, "--pack", str(target.pack))
        if arg_value(args, "--ple-gguf") is not None:
            _set(args, "--ple-gguf", None)  # the engine finds it among the model's own files
        if target.draft_head is not None and "--mtp" in args:
            _set(args, "--mtp", str(target.draft_head))
        elif target.draft_head is None:
            for flag in _DRAFT_HEAD:
                _set(args, flag, None)
        if target.vision is None:
            _set(args, "--vision", None)
    else:
        _set(args, "--model", str(target.weights))
        if "--draft-model" in args:
            _set(args, "--draft-model", str(target.draft) if target.draft is not None else None)
    learned = arg_value(args, "--expert-profile")
    if learned and old_pack is not None and Path(learned).is_relative_to(old_pack):
        _set(args, "--expert-profile", str(target.pack / EXPERT_PROFILE))  # the counts are each model's own
    cfg["args"] = args
    cfg["tokenizer"] = str(target.pack / TOKENIZER)
    vision = cfg.get("vision") if isinstance(cfg.get("vision"), dict) else {}
    _vision(cfg, target, vision.get("exe"), vision.get("threads") or 8)
    return _name(cfg, target, name, folder)


def pack_of(cfg: dict) -> Path | None:
    args = [str(a) for a in cfg.get("args", [])]
    if pack := arg_value(args, "--pack"):
        return Path(pack)
    tokenizer = Path(str(cfg.get("tokenizer") or ""))
    return tokenizer.parent if tokenizer.name == TOKENIZER else None


def from_template(shape: Shape, target: Target, name: str, folder: Path, root: Path, like: dict | None,
                  machine: Machine, weights: Weights, meta: dict, flags: set[str]) -> dict:
    """`folder`: where the profiles are; `root`: the PolyStrata checkout; `like`: a profile for the same
    engine, for what depends on the installation (library folders, the vision reader); `flags`: those the
    engine takes (empty: not known), so that none is written that it would refuse."""
    exe = Path(str(like["exe"])) if like else root / ENGINES[target.native]
    if not exe.is_file():
        raise TemplateError(f"{exe} does not exist: PolyStrata's engine for this model is not installed. Run its setup "
                            "for a model of this family first.")
    context = min(shape.context, trained_context(meta) or shape.context)
    resident = shape.resident if shape.resident < context else 0
    in_ram = weights.experts < max(0, machine.ram_free - RAM_KEPT_FREE)
    cores = machine.cores or 8
    if target.native:
        args = ["--pack", str(target.pack), "--native", str(target.weights)]
        shared = root / "data" / "expert-profile.bin"
        wanted = [("--expert-profile", str(shared))] if shared.is_file() else []
        wanted += [("--expert-cache", "auto"), ("--prefill", "auto"), ("--max-context", str(context)), ("--kv", "int8")]
        if resident:
            wanted.append(("--kv-resident", str(max(resident, NATIVE_LEAST_RESIDENT))))
        if target.draft_head is not None:
            wanted += [("--mtp", str(target.draft_head)), ("--spec", "4"), ("--spec-min-p", "0.5")]
        if not in_ram:
            budget = max(4, (machine.ram_free - RAM_KEPT_FREE) // GiB)
            wanted.append(("--resident-budget-gib", str(budget)))
        if target.vision is not None:
            wanted.append(("--vision", None))
    else:
        args = ["--model", str(target.weights)]
        wanted = [("--max-context", str(context)), ("--expert-profile", str(target.pack / EXPERT_PROFILE))]
        if target.draft is not None:
            wanted.append(("--draft-model", str(target.draft)))
        if target.arch in POLY_KV:
            wanted.append(("--kv", POLY_KV[target.arch]))
        if resident:
            wanted.append(("--kv-resident", str(resident)))
        wanted += [("--vram-pool", None), ("--threads", str(cores))]
        if in_ram:
            wanted.append(("--lock-experts", None))
    for flag, value in wanted:
        if not flags or flag in flags or flag == "--resident-budget-gib":  # it is not in strata's --help
            args += [flag] if value is None else [flag, value]
    cfg: dict = {"exe": str(exe), "args": args}
    if sampling := _sampling(meta):
        cfg["sampling"] = sampling
    cfg["cwd"] = str(like.get("cwd") or root) if like else str(root)
    cfg["tokenizer"] = str(target.pack / TOKENIZER)
    cfg["lib_dirs"] = list(like.get("lib_dirs") or []) if like else []
    _name(cfg, target, name, folder)
    reader = exe.with_name("strata-vision")
    _vision(cfg, target, str(reader) if reader.is_file() else None, cores)
    return cfg


def _sampling(meta: dict) -> dict:
    """The sampling settings the model's file recommends, by the names a profile uses."""
    names = {"temp": "temperature", "temperature": "temperature", "top_k": "top_k", "top_p": "top_p", "min_p": "min_p"}
    out = {}
    for key, name in names.items():
        value = meta.get(f"general.sampling.{key}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = round(value, 4) if isinstance(value, float) else value
    return out
