"""What a Strata / PolyStrata profile will do on this machine (see estimate.py).

Strata's engines keep the dense weights in VRAM and cache as many routed experts as fit beside them; the
others are computed by the CPU from RAM, or read from the SSD when RAM cannot hold them. So what decides
the speed is how much room the experts get, and what takes it away as a conversation grows:

- strata-poly gives the KV cache VRAM as the context grows, and the expert cache shrinks by as much
  (--kv-whole: all of it at load; --kv-resident N: only N tokens' worth, the rest streams from RAM);
- strata (native packs) sets the KV cache aside at load (--kv-grow: as poly does).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import gguf
from .config import arg_value
from .estimate import SPARE, Estimate, GiB, Level, Machine, Weights, cpu_threads, gb, tokens, trained_context, whole
from .gguf import MiB
from .memory_report import CACHED, ModelFiles, strata_rows

# Bytes per element of the engines' KV formats (their --help); gguf.KV_TYPE_BYTES has ggml's own.
KV_FORMATS = {"fp16": 2.0, "int8": 66 / 64, "int8k": 1.5, "fp8": 1.0, "q8_0": 34 / 32, "q4_0": 18 / 32,
              "k8v4": (66 / 64) * 816 / 1056}
CONTEXT_OVERHEAD = 400 * MiB  # the CUDA context, graphs and small buffers
PROMPT_TOKEN = int(1.4 * MiB)  # strata-poly: VRAM per token of --prompt-batch (its --help)
NATIVE_RESERVE = 1176 * MiB  # strata: what its automatic expert cache leaves free for what comes after it
RAM_KEPT_FREE = 4 * GiB  # both engines leave the system about this much
HYPER = "Hyper-connections"  # memory_report.WEIGHT_KINDS
_STARTED = re.compile(r"engine started: (.+)")


@dataclass
class LastLoad:
    """What the engine's log says of its last start with the same arguments."""

    experts_vram: int  # bytes
    note: str  # "2,248 of 10,496 experts"


def last_load(log: Path, args: list[str]) -> LastLoad | None:
    """The last start in `log`, if it ran with these engine arguments."""
    try:
        text = log.read_text(errors="replace")[-2_000_000:]
    except OSError:
        return None
    starts = _STARTED.findall(text)
    if not starts or not _same_args(starts[-1], args):
        return None
    row = next((r for r in strata_rows(text)[0] if r.label == CACHED), None)
    return LastLoad(row.vram, row.note) if row is not None and row.vram else None


def _same_args(command: str, args: list[str]) -> bool:
    """The command line holds exactly the profile's flags and values (the server adds --serve)."""
    ran = command.split()[1:]
    return sorted(a for a in ran if a != "--serve") == sorted(" ".join(args).split())


def is_poly(cfg: dict) -> bool:
    return Path(str(cfg.get("exe") or "")).name.startswith("strata-poly")


def estimate(cfg: dict, files: ModelFiles, meta: dict, machine: Machine, flags: set[str],
             last: LastLoad | None = None, draft_head: int = 0) -> Estimate:
    """`files`, `meta`: the model's tensors by kind and its metadata; `flags`: those the engine takes
    (empty: its --help could not be read), so nothing is suggested that it would refuse; `draft_head`:
    the size of the strata engine's own draft layer (--mtp), which stays in VRAM."""
    est = Estimate()
    args = [str(a) for a in cfg.get("args", [])]
    poly = is_poly(cfg)
    has = lambda flag: not flags or flag in flags  # noqa: E731
    arg = lambda flag: arg_value(args, flag)  # noqa: E731
    w = Weights.of(files)
    ctx = whole(arg("--max-context"), 8192 if poly else 4096)
    if (trained := trained_context(meta)) and ctx > trained:
        est.add(Level.WARN, f"The context ({ctx:,}) is larger than the {trained:,} tokens the model was trained for; "
                            "answers get worse beyond that.", f"--max-context = {trained}")
    if not machine.vram:
        est.add(Level.WARN, "The GPU cannot be read, so there is nothing to compare the model with.")
        return est
    if not w.experts:
        est.add(Level.WARN, "The model's header shows no routed experts: nothing here can be estimated for it.")
        return est

    # --- how much room the experts get
    kv_format = arg("--kv") or "fp16"
    # The line that halves a full-precision KV cache: strata and Gemma 4 on strata-poly have a name of their own.
    smaller_kv = "--kv = q8_0" if poly and meta.get("general.architecture") != "gemma4" else "--kv = int8"
    per_token = _kv_per_token(meta, kv_format)
    resident = whole(arg("--kv-resident"), 0)
    in_vram = min(ctx, resident) if resident else ctx  # the tokens whose KV cache is in VRAM at most
    kv_full = per_token * in_vram
    at_load = kv_full if ("--kv-whole" in args if poly else "--kv-grow" not in args) else 0
    grows = kv_full - at_load
    gpu_vision = w.vision if (cfg.get("vision") or {}).get("gpu") else 0
    fixed = w.dense + w.draft + draft_head + gpu_vision + CONTEXT_OVERHEAD
    if poly:
        reserve = whole(arg("--vram-reserve-mib"), 0) * MiB or min(768 * MiB, max(256 * MiB, machine.vram // 32))
        fixed += whole(arg("--prompt-batch"), 1024) * PROMPT_TOKEN + whole(arg("--stage-mib"), 128) * MiB + reserve
    else:
        fixed += NATIVE_RESERVE + files.total(HYPER)  # it keeps a second copy of those, for checking drafts
    room = machine.vram_free - fixed - at_load
    if last is not None and last.experts_vram < w.experts * 0.98:
        room = last.experts_vram
    if room <= 0:
        est.add(Level.BAD, f"The model's dense weights and buffers alone need about {gb(fixed + at_load)}, and "
                           f"{gb(machine.vram_free)} of VRAM is free: it may not load.",
                smaller_kv if at_load > GiB else "")
    start, full = (max(0, min(w.experts, room - x)) for x in (0, grows))
    spare = room - w.experts

    share = lambda n: f"{n * 100 / w.experts:.0f}%"  # noqa: E731
    value = f"≈{share(start)} ({gb(start)} of {gb(w.experts)})"
    if grows and full < start:
        value += f", ≈{share(full)} with the context full"
    est.figure("Experts in VRAM", value, f"measured on its last load: {last.note}" if last is not None
               else f"{gb(machine.vram_free)} of VRAM is free for the model")

    # --- what the context costs
    if per_token:
        est.figure("KV cache", f"{gb(per_token * ctx)} for {ctx:,} tokens",
                   f"{per_token / 1024:.1f} KB per token, {kv_format}" + (f"; {in_vram:,} tokens of it in VRAM"
                                                                          if in_vram < ctx else ""))
        if not grows:
            est.figure("Context before experts leave VRAM", "all of it", "the KV cache has its VRAM from the start")
        elif spare >= grows:
            est.figure("Context before experts leave VRAM", "all of it", "everything fits")
        elif spare > 0:
            est.figure("Context before experts leave VRAM", f"{tokens(spare / per_token)} tokens")
        else:
            expert = _expert_size(w, meta)
            per_10k = f": every 10,000 tokens take the room of ~{10_000 * per_token / expert:,.0f} experts" if expert else ""
            est.figure("Context before experts leave VRAM", "none", "the experts already fill the card" + per_10k)

    # --- VRAM
    if spare - grows > SPARE:
        more = int((spare - grows) / per_token) if per_token else 0
        bigger = min(trained or ctx, ctx + more) // 1024 * 1024
        text = f"About {gb(spare - grows)} of VRAM stays unused even with the context full"
        if bigger > ctx:
            est.add(Level.TIP, f"{text}: there is room for a longer context, or a larger quantisation of the model.",
                    f"--max-context = {bigger}")
        else:
            est.add(Level.TIP, f"{text}: a larger quantisation of the model would fit.")
    elif spare >= grows:
        est.add(Level.GOOD, "Every expert fits in VRAM, with the whole context.")
    else:
        if poly and "--vram-pool" not in args and has("--vram-pool"):
            est.add(Level.TIP, "The experts do not all fit. A VRAM pool hands memory back and forth between the expert "
                               "cache and the context in small pieces, so more experts stay in VRAM while the context "
                               "is short.", "--vram-pool")
        if grows > 0.15 * max(start, 1) and not resident and ctx >= 65536 and has("--kv-resident"):
            est.add(Level.TIP, f"A full context takes {gb(grows)} from the experts. Keeping only the newest tokens' KV "
                               "cache in VRAM (the rest streams from RAM) leaves that room to them.",
                    "--kv-resident = 32768")
        if not poly and at_load > GiB and not resident and has("--kv-grow"):
            est.add(Level.TIP, f"The KV cache takes {gb(at_load)} at load, whatever the conversation needs. Letting it "
                               "grow leaves that room to the experts until then.", "--kv-grow")
        if kv_format == "fp16" and per_token * in_vram > GiB:
            est.add(Level.TIP, f"The KV cache is stored in full precision. Half the size would free "
                               f"{gb(per_token * in_vram / 2)} for experts (not every model's engine path takes it).", smaller_kv)
        if gpu_vision:
            est.add(Level.TIP, f"Reading pictures on the GPU keeps {gb(gpu_vision)} from the experts.", "vision.gpu = false")
        extra = whole(arg("--vram-reserve-mib"), 0) * MiB
        if poly and extra > 1024 * MiB:
            est.add(Level.TIP, f"{gb(extra)} of VRAM is kept free beside the experts; 256 MB is enough when nothing "
                               "else needs it.", "--vram-reserve-mib = 256")

    # --- the experts outside VRAM: RAM, then the SSD, and the CPU that computes them
    outside = w.experts - full
    if outside > 0.01 * w.experts:
        _outside(est, args, poly, outside, machine, has)
    return est


def _outside(est: Estimate, args: list[str], poly: bool, outside: int, machine: Machine, has) -> None:
    arg = lambda flag: arg_value(args, flag)  # noqa: E731
    free = max(0, machine.ram_free - RAM_KEPT_FREE)
    if poly:
        asked, flag = whole(arg("--ram-experts-mib"), 0) * MiB, "--ram-experts-mib"
    else:
        try:
            asked, flag = int(float(arg("--resident-budget-gib") or 0) * GiB), "--resident-budget-gib"
        except ValueError:
            asked, flag = 0, "--resident-budget-gib"
    held = min(outside, free, asked if asked > 0 else outside)
    est.figure("Experts in RAM", gb(held), f"{gb(free)} of RAM is free for them")
    missing = outside - held
    if missing > 0.02 * outside:
        text = f"About {gb(missing)} of the experts fit in neither VRAM nor RAM and are read from the SSD, which is many "\
               "times slower."
        if held == asked and asked < min(outside, free):
            better = min(outside, free)
            unit = f"{better // MiB}" if poly else f"{better // GiB}"
            est.add(Level.BAD, f"{text} {flag} holds them to {gb(asked)}; there is room for more.", f"{flag} = {unit}")
        else:
            est.add(Level.BAD, f"{text} A smaller quantisation, or closing programs that use RAM, avoids it.")
    elif poly and "--lock-experts" not in args and has("--lock-experts"):
        est.add(Level.TIP, "The experts in RAM can be pushed out to the SSD when other programs need memory. Locking "
                           "them keeps the speed steady.", "--lock-experts")
    if poly:
        # Its default: 70% of the logical CPUs.
        cpu_threads(est, machine, whole(arg("--threads")), int(machine.threads * 0.7), "--threads",
                    "Computing experts on the CPU")
        if not any(f in args for f in ("--cold-lut", "--cold-q2-lut")) and has("--cold-lut"):
            est.add(Level.TIP, "The CPU computes the experts outside VRAM. Repacking them at load lets it do that faster "
                               "(a longer load, about the same RAM).", "--cold-lut")
        if arg("--expert-swaps") == "0":
            est.add(Level.WARN, "The expert cache stays as it was loaded, so experts this conversation keeps using stay on "
                                "the CPU.", "--expert-swaps = 64")
    elif "--no-pool" in args:
        est.add(Level.BAD, "The CPU expert pool is off: experts outside VRAM are skipped.", "!--no-pool")
    else:
        cpu_threads(est, machine, whole(arg("--pool-workers")) or None, max(1, machine.cores - 1), "--pool-workers",
                    "Computing experts on the CPU")


def _kv_per_token(meta: dict, kv_format: str) -> float:
    """Bytes of KV cache per token of context."""
    try:
        return gguf.kv_cache_bytes(meta, 1024, "f16", "f16") / 1024 * KV_FORMATS.get(kv_format, 2.0) / 2.0
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _expert_size(w: Weights, meta: dict) -> float:
    per_layer = whole(meta.get(f"{meta.get('general.architecture', '')}.expert_count"), 0)
    return w.experts / (per_layer * len(w.experts_by_layer)) if per_layer and w.experts_by_layer else 0.0
