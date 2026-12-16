"""Performance → Memory: where the VRAM, RAM and disk of a service's loaded model go.

Three views of one model:
- resources: VRAM, RAM and Disk, each with how much of the whole is in use (the card, the PC; the
  disk's read bandwidth) and the parts that take it: weights, KV cache, compute buffers, other
  programs, ...;
- placement: each kind of weight with how much of it is in VRAM, in RAM and only on disk;
- weights: the kinds of weights, from the model files.

Each figure says where it comes from (Source), and nothing is guessed (unknown: None):
- FILE: the model's GGUF files: the weights by kind (token and per-layer embeddings, attention,
  dense feed-forward, experts, output head, ...), the vision projector and the draft model.
- REPORTED: what the tool says. llama.cpp reports, when a model loads, per device the bytes of its
  weights, its context (the KV cache) and its compute buffers (llama_events.py); PolyStrata's
  engine writes in its log the experts it keeps in VRAM and the pinned RAM that holds the rest.
- MAP: from the memory map of the process that loaded the model (weight_placement.py): which of
  its tensors are in VRAM, in RAM and still only on disk.
- MEASURED: the service's processes and the whole machine, as the driver and the system count them.
- DERIVED: measured minus reported: memory the tool holds but does not report (the CUDA context and
  driver, memory its allocator reserved but does not use, the program and its libraries).

build(orch, sid) runs in the orchestrator, where the files and processes are; the GUI asks over
the control API (memory_report).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import psutil

from . import gguf, weight_placement
from .adapters import AdapterError, RouterAdapter
from .config import ServiceKind, arg_value

log = logging.getLogger(__name__)

GiB = 1024**3
MiB = 1024**2


class Source(StrEnum):
    FILE = "model file"
    REPORTED = "reported"
    MAP = "memory map"
    MEASURED = "measured"
    DERIVED = "measured − reported"


@dataclass
class UsageRow:
    """One part of a resource: bytes, or bytes/s for a rate; `children` break it down."""

    label: str
    size: int | None
    source: Source = Source.REPORTED
    note: str = ""
    rate: bool = False
    flags: str = ""  # the engine flags that change it, and how they are set (flags_text)
    children: list[UsageRow] = field(default_factory=list)


@dataclass
class Resource:
    name: str  # VRAM | RAM | Disk
    used: int | None  # in use of the whole now (Disk: bytes/s read now)
    total: int | None  # the whole (Disk: the fastest disk interface's bandwidth)
    rate: bool = False
    rows: list[UsageRow] = field(default_factory=list)
    note: str = ""


@dataclass
class WeightPlace:
    """A kind of weight and where it is (None: not known)."""

    label: str
    total: int
    vram: int | None = None
    ram: int | None = None
    disk: int | None = None
    tensors: int = 0
    source: Source = Source.MAP


@dataclass
class WeightRow:
    label: str
    size: int  # bytes in the file(s)
    tensors: int = 0


@dataclass
class MemoryReport:
    service: str
    model: str  # "" when none is loaded
    resources: list[Resource] = field(default_factory=list)
    placement: list[WeightPlace] = field(default_factory=list)
    weights: list[WeightRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class MemoryRow:
    """A part as a tool reports it, in VRAM and / or RAM (before it is put under its resources)."""

    label: str
    vram: int | None = None
    ram: int | None = None
    source: Source = Source.REPORTED
    note: str = ""


# ----- weights by kind, from the GGUF tensors -----------------------------------------------------

# First match wins. Names as llama.cpp's GGUF converter writes them.
WEIGHT_KINDS: list[tuple[str, re.Pattern]] = [
    ("Per-layer embeddings (PLE)", re.compile(r"^per_layer_|^blk\.\d+\.(inp_gate|proj|per_layer|ple_)")),
    ("Built-in draft layers (MTP)", re.compile(r"\.nextn\.|^mtp\.")),
    ("Token embeddings", re.compile(r"^token_embd\.")),
    ("Output head", re.compile(r"^output\.")),
    ("Norms", re.compile(r"norm")),
    ("Routed experts (MoE)", re.compile(r"_exps(\.|$)")),
    ("Shared experts", re.compile(r"_shexp(\.|$)")),
    ("Expert router", re.compile(r"\.ffn_gate_inp(\.|$)|exp_probs_b")),
    ("Recurrent / SSM layers", re.compile(r"\.ssm_")),
    ("Hyper-connections", re.compile(r"(^|\.)(output_)?hc_")),
    ("Attention", re.compile(r"\.attn_|\.indexer\.")),
    ("Dense feed-forward", re.compile(r"\.ffn_(gate|up|down|gate_up)(\.|$)")),
]
OTHER = "Other"
VISION = "Vision projector"
DRAFT = "Draft model"
EXPERTS = "Routed experts (MoE)"


def weight_kind(name: str) -> str:
    return next((label for label, pattern in WEIGHT_KINDS if pattern.search(name)), OTHER)


@dataclass
class ModelFiles:
    """A model's tensors by kind: the model's own kinds, then VISION and DRAFT (each a whole file)."""

    kinds: dict[str, list[gguf.TensorInfo]] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)  # every file, shards included
    size: int = 0  # bytes on disk, all of them

    def weights(self) -> list[WeightRow]:
        rows = [WeightRow(k, sum(t.nbytes for t in ts), len(ts)) for k, ts in self.kinds.items()]
        model = sorted((r for r in rows if r.label not in (VISION, DRAFT)), key=lambda r: -r.size)
        return model + [r for r in rows if r.label in (VISION, DRAFT)]

    def total(self, kind: str) -> int:
        return sum(t.nbytes for t in self.kinds.get(kind, []))


def read_files(files: list[Path]) -> ModelFiles:
    """The first file is the model (unless it is a vision projector: GGUF architecture "clip");
    the others are its vision projector or a draft model."""
    out = ModelFiles()
    for i, path in enumerate(files):
        try:
            h = gguf.header(path)
        except (OSError, gguf.GGUFError, ValueError) as e:
            log.warning("Memory report: cannot read %s: %s", path, e)
            continue
        out.files += [p for p in h.paths if p not in out.files]
        out.size += h.file_size
        clip = h.metadata.get("general.architecture") == "clip"
        if i == 0 and not clip:
            for t in h.tensors:
                out.kinds.setdefault(weight_kind(t.name), []).append(t)
        else:
            out.kinds.setdefault(VISION if clip else DRAFT, []).extend(h.tensors)
    return out


def file_weights(files: list[Path]) -> tuple[list[WeightRow], dict[str, int]]:
    """The weights by kind of `files` (read_files), and {VISION, DRAFT: bytes}."""
    m = read_files(files)
    return m.weights(), {k: m.total(k) for k in (VISION, DRAFT) if k in m.kinds}


# ----- what the tools report --------------------------------------------------------------------------


def llama_rows(memory: dict, args: list[str], vision: int) -> tuple[list[MemoryRow], list[str]]:
    """Rows from llama.cpp's report: {"n_ctx", "devices": [{"kind": device | host | buffer_type,
    "name", "model", "context", "compute"}]}. The vision projector is not in it (llama.cpp's own
    note): its file size, where --no-mmproj-offload says."""
    vram = {"model": 0, "context": 0, "compute": 0}
    ram = {"model": 0, "context": 0, "compute": 0}
    others: list[MemoryRow] = []
    for d in memory.get("devices", []):
        if d.get("kind") == "device":
            target = vram
        elif d.get("kind") == "host":
            target = ram
        else:
            total = sum(int(d.get(k) or 0) for k in ("model", "context", "compute"))
            if total:
                others.append(MemoryRow(f"Other buffers ({d.get('name')})", None, total, Source.REPORTED,
                                        "a buffer type llama.cpp does not place on a GPU"))
            continue
        for k in target:
            target[k] += int(d.get(k) or 0)
    n_ctx = int(memory.get("n_ctx") or 0)
    kv = vram["context"] + ram["context"]
    kv_note = f"{n_ctx:,} tokens of context" if n_ctx else ""
    types = [t for t in (arg_value(args, "--cache-type-k", "-ctk"), arg_value(args, "--cache-type-v", "-ctv")) if t]
    if types:
        kv_note += f", cache types {' / '.join(types)}"
    if n_ctx and kv:
        kv_note += f", {kv / n_ctx / 1024:.1f} KiB per token"
    rows = [
        MemoryRow("Model weights", vram["model"], ram["model"], Source.REPORTED,
                  "in RAM: weights llama.cpp keeps on the CPU (memory-mapped ones count once read)"),
        MemoryRow("KV cache (context)", vram["context"], ram["context"], Source.REPORTED, kv_note.lstrip(", ")),
        MemoryRow("Compute buffers", vram["compute"], ram["compute"], Source.REPORTED,
                  "scratch memory for one batch of tokens"),
        *others,
    ]
    if vision:
        on_cpu = "--no-mmproj-offload" in args
        rows.append(MemoryRow(VISION, 0 if on_cpu else vision, vision if on_cpu else 0, Source.FILE,
                              "its file size: llama.cpp leaves it out of its report"))
    return rows, []


_LOG_POOL = re.compile(r"VRAM pool: (\d+) MiB claimed")
_LOG_IN_VRAM = re.compile(r"(\d+) of (\d+) routed experts in VRAM \(([\d.]+) GiB\)")
_LOG_CACHE = re.compile(r"the expert cache \d+ -> (\d+) experts \(([\d.]+) GiB\)")
_LOG_PINNED = re.compile(r"the (\d+) experts outside VRAM in ([\d.]+) GiB of pinned memory")
_LOG_REPACK = re.compile(r"repacked \d+ cold experts .*?\(([\d.]+) GiB -> ([\d.]+) GiB")
_LOG_KV = re.compile(r"KV resident: (\d+) cells in VRAM, (\d+) in pinned RAM")
# The strata engine (native packs) says it in its own words.
_LOG_SLOTS = re.compile(r"expert cache (\d+) slots, ([\d.]+) GiB of VRAM")
_LOG_RESIDENT = re.compile(r"resident RAM mode: ([\d.]+) GiB of experts in RAM")
_STARTED = "engine started:"
CACHED, OUTSIDE = "Routed experts cached in VRAM", "Routed experts outside VRAM"


def strata_rows(log_text: str) -> tuple[list[MemoryRow], list[str]]:
    """Rows from the engine's log since its last start: the routed experts it keeps in VRAM and
    the pinned RAM that holds the others. Only what the engine says plainly."""
    text = log_text[log_text.rfind(_STARTED):] if _STARTED in log_text else log_text
    rows: list[MemoryRow] = []
    notes: list[str] = []
    in_vram = _LOG_IN_VRAM.findall(text)
    resized = _LOG_CACHE.findall(text)
    if in_vram:
        held, total, gib = in_vram[-1]
        if resized:  # the cache grew or shrank since loading: the latest size counts
            held, gib = resized[-1]
        rows.append(MemoryRow(CACHED, int(float(gib) * GiB), 0, Source.REPORTED,
                              f"{int(held):,} of {int(total):,} experts"))
    if pinned := _LOG_PINNED.findall(text):
        count, gib = pinned[-1]
        note = f"{int(count):,} experts, pinned (never paged out)"
        if repack := _LOG_REPACK.findall(text):
            before, after = repack[-1]
            note += f"; repacked for the CPU from {before} to {after} GiB"
        rows.append(MemoryRow(OUTSIDE, 0, int(float(gib) * GiB), Source.REPORTED, note))
    if not in_vram and (slots := _LOG_SLOTS.findall(text)):
        held, gib = slots[-1]
        rows.append(MemoryRow(CACHED, int(float(gib) * GiB), 0, Source.REPORTED, f"{int(held):,} experts"))
        if resident := _LOG_RESIDENT.findall(text):
            rows.append(MemoryRow(OUTSIDE, 0, int(float(resident[-1]) * GiB), Source.REPORTED,
                                  "kept in RAM; the rest are read from the model's files"))
    if kv := _LOG_KV.findall(text):
        in_vram_cells, in_ram_cells = kv[-1]
        notes.append(f"KV cache: {int(in_vram_cells):,} cells in VRAM and {int(in_ram_cells):,} in pinned RAM "
                     "(PolyStrata does not report their size; they are in 'not accounted for').")
    if pool := _LOG_POOL.findall(text):
        notes.append(f"The engine claimed a VRAM pool of {int(pool[-1]):,} MiB for the run (its weights, KV cache "
                     "and buffers are allocated from it).")
    return rows, notes


# ----- the engine flags that change each part ---------------------------------------------------------


@dataclass(frozen=True)
class Flag:
    names: tuple[str, ...]  # the first is how it is shown; the rest are its other spellings
    switch: bool = False  # on or off by being there (no value); its names include the opposite


def _f(*names: str) -> Flag:
    return Flag(names)


def _switch(*names: str) -> Flag:
    return Flag(names, True)


def flags_text(flags: list[Flag], args: list[str]) -> str:
    """"Flags set: --ctx-size 65536, --cache-type-k q8_0; not set: --parallel" from the arguments
    the engine runs with."""
    given, missing = [], []
    for flag in flags:
        if flag.switch:
            present = next((n for n in flag.names if n in args), None)
            (given if present else missing).append(present or flag.names[0])
            continue
        value = arg_value(args, *flag.names)
        if value is None:
            present = next((n for n in flag.names if n in args), None)  # an optional value left out
            (given if present else missing).append(present or flag.names[0])
        else:
            given.append(f"{flag.names[0]} {value}" if not value.startswith("-") else flag.names[0])
    parts = ([f"set: {', '.join(given)}"] if given else []) + ([f"not set: {', '.join(missing)}"] if missing else [])
    return "Flags " + "; ".join(parts) if parts else ""


# llama-server's spellings, as its --help gives them.
_NGL = _f("--n-gpu-layers", "-ngl", "--gpu-layers")
_NCMOE, _CMOE = _f("--n-cpu-moe", "-ncmoe"), _switch("--cpu-moe", "-cmoe")
_OT, _FIT, _FITT = _f("--override-tensor", "-ot"), _f("--fit", "-fit"), _f("--fit-target", "-fitt")
_TS, _SM, _MG, _DEV = _f("--tensor-split", "-ts"), _f("--split-mode", "-sm"), _f("--main-gpu", "-mg"), _f("--device", "-dev")
_LM, _LZM = _f("--load-mode", "-lm"), _f("--lazy-mode", "-lzm")
_REPACK = _switch("--no-repack", "-nr", "--repack")
_CTX, _CTK, _CTV = _f("--ctx-size", "-c"), _f("--cache-type-k", "-ctk"), _f("--cache-type-v", "-ctv")
_NP = _f("--parallel", "-np")
_KVU = _switch("--kv-unified", "-kvu", "--no-kv-unified", "-no-kvu")
_SWA = _switch("--swa-full")
_KVO = _switch("--no-kv-offload", "-nkvo", "--kv-offload", "-kvo")
_B, _UB, _FA = _f("--batch-size", "-b"), _f("--ubatch-size", "-ub"), _f("--flash-attn", "-fa")
_M, _MM, _MMO = _f("--model", "-m"), _f("--mmproj", "-mm"), _switch("--no-mmproj-offload", "--mmproj-offload")
_MD = _f("--model-draft", "-md", "--spec-draft-model")
_NGLD = _f("--n-gpu-layers-draft", "-ngld", "--gpu-layers-draft", "--spec-draft-ngl")
_KV_FLAGS = [_CTX, _CTK, _CTV, _NP, _KVU, _SWA, _KVO]

# (resource or "*", part) -> the flags that change it. Disk parts by key: read, files, disk, drop.
LLAMA_FLAGS: dict[tuple[str, str], list[Flag]] = {
    ("VRAM", "Model weights"): [_NGL, _NCMOE, _CMOE, _OT, _FIT, _FITT, _TS, _SM, _MG, _DEV, _MD, _NGLD],
    ("RAM", "Model weights"): [_NCMOE, _CMOE, _OT, _NGL, _LM, _LZM, _REPACK],
    ("*", "KV cache (context)"): _KV_FLAGS,
    ("*", "Compute buffers"): [_B, _UB, _FA, _CTX],
    ("*", VISION): [_MM, _MMO],
    ("Disk", "read"): [_LM, _LZM],
    ("Disk", "files"): [_M, _MM, _MD],
    ("Disk", "disk"): [_LM, _LZM, _NGL, _NCMOE, _CMOE, _OT],
    ("Disk", "drop"): [_LM],
}

# PolyStrata's engine (strata-poly --help).
_VRES, _VPOOL = _f("--vram-reserve-mib"), _switch("--vram-pool")
_PROFILE, _SWAPS = _f("--expert-profile"), _f("--expert-swaps")
_LOCK, _STAGE = _switch("--lock-experts"), _f("--stage-mib")
_SKV, _SKVR, _SCTX = _f("--kv"), _f("--kv-resident"), _f("--max-context")
_SPB, _SBATCH, _SCONV = _f("--prompt-batch"), _f("--batch"), _f("--conversation-cache-mib")
STRATA_FLAGS: dict[tuple[str, str], list[Flag]] = {
    ("*", CACHED): [_VRES, _VPOOL, _PROFILE, _SWAPS],
    ("*", OUTSIDE): [_LOCK, _SWAPS, _STAGE],
    # PolyStrata does not report its dense weights, KV cache and buffers apart: they are in here.
    ("*", "Not accounted for"): [_SKV, _SKVR, _SCTX, _SPB, _SBATCH, _SCONV, _VRES],
    ("Disk", "read"): [_LOCK, _SWAPS],
    ("Disk", "files"): [_f("--model")],
    ("Disk", "disk"): [_LOCK, _SWAPS],
}


def flag_lookup(table: dict[tuple[str, str], list[Flag]], args: list[str]):
    """(resource, part) -> the flags text for that part, from `table`."""
    def lookup(resource: str, part: str) -> str:
        flags = table.get((resource, part)) or table.get(("*", part))
        return flags_text(flags, args) if flags else ""

    return lookup


def _no_flags(_resource: str, _part: str) -> str:
    return ""


# ----- where the weights are ---------------------------------------------------------------------------


def llama_placement(m: ModelFiles, pids, args: list[str]) -> list[WeightPlace] | None:
    """From the memory map of the llama.cpp process that loaded the model; the vision projector
    (read into buffers, not mapped) where --no-mmproj-offload says."""
    mapped = [t for kind, ts in m.kinds.items() if kind != VISION for t in ts]
    where = weight_placement.placement(pids, mapped)
    if where is None:
        return None
    out = []
    for kind, ts in m.kinds.items():
        total = sum(t.nbytes for t in ts)
        if kind == VISION:
            on_cpu = "--no-mmproj-offload" in args
            out.append(WeightPlace(kind, total, 0 if on_cpu else total, total if on_cpu else 0, 0, len(ts),
                                   Source.FILE))
            continue
        vram = ram = disk = 0
        for t in ts:
            v, r, d = where.get((t.file, t.name), (0, 0, 0))
            vram, ram, disk = vram + v, ram + r, disk + d
        out.append(WeightPlace(kind, total, vram, ram, disk, len(ts), Source.MAP))
    return out


def unknown_placement(m: ModelFiles) -> list[WeightPlace]:
    return [WeightPlace(k, sum(t.nbytes for t in ts), None, None, None, len(ts), Source.FILE)
            for k, ts in m.kinds.items()]


def strata_placement(m: ModelFiles, rows: list[MemoryRow]) -> list[WeightPlace]:
    """The routed experts, where the engine says; the other weights: not reported (None)."""
    parts = {r.label: r for r in rows}
    out = unknown_placement(m)
    for place in out:
        if place.label == EXPERTS and (CACHED in parts or OUTSIDE in parts):
            place.vram = parts[CACHED].vram if CACHED in parts else 0
            place.ram = parts[OUTSIDE].ram if OUTSIDE in parts else 0
            place.disk = max(0, place.total - place.vram - place.ram)
            place.source = Source.REPORTED
    return out


def _sort_placement(places: list[WeightPlace]) -> list[WeightPlace]:
    model = sorted((p for p in places if p.label not in (VISION, DRAFT)), key=lambda p: -p.total)
    return model + [p for p in places if p.label in (VISION, DRAFT)]


# ----- the machine ------------------------------------------------------------------------------------


@dataclass
class Measured:
    vram: int | None  # the service's processes
    ram: int | None
    disk_rate: int | None  # bytes/s the service reads now
    card_used: int | None
    card_total: int | None
    ram_used: int
    ram_total: int
    disk_now: int | None  # bytes/s the whole machine reads now
    disk_limit: int | None


def measure(orch, sid: str) -> Measured:
    st = orch.proc_status.get(sid)
    pids = set(st.pids) if st is not None else set()
    snap = orch.gpu.snapshot()
    vram = sum(snap.per_pid.get(pid, 0) for pid in pids) if snap.available and pids else None
    vm = psutil.virtual_memory()
    now = time.monotonic()
    recent = orch.timeline.window(now - 1.5, now)
    last = recent[-1] if recent else None
    service = last.services.get(sid) if last is not None else None
    limit = orch.timeline.limits.disk
    return Measured(
        vram=vram, ram=(orch.rss(pids) or None) if pids else None,
        disk_rate=int(service.values.get("disk", 0)) if service is not None else None,
        card_used=snap.used if snap.available else None, card_total=snap.total if snap.available else None,
        ram_used=vm.total - vm.available, ram_total=vm.total,
        disk_now=int(last.system.get("disk", 0)) if last is not None else None,
        disk_limit=int(limit) if limit else None,
    )


def resources(name: str, parts: list[MemoryRow], m: Measured, files: ModelFiles | None,
              places: list[WeightPlace], derived_note: str, flags=_no_flags,
              locked: bool | None = None) -> list[Resource]:
    """VRAM, RAM and Disk, each with the service's parts, what they leave unexplained, and the
    other programs. `flags(resource, part)`: the engine flags that change a part. `locked`: the
    weights in RAM are locked there (True), may go back to disk when RAM is short (False), or the
    tool does not say (None)."""
    out = []
    for res, measured, used, total, attr in (
        ("VRAM", m.vram, m.card_used, m.card_total, "vram"),
        ("RAM", m.ram, m.ram_used, m.ram_total, "ram"),
    ):
        rows = [UsageRow(p.label, getattr(p, attr), p.source, p.note, flags=flags(res, p.label))
                for p in parts if getattr(p, attr) is not None]
        known = sum(r.size or 0 for r in rows)
        if rows and measured is not None:
            rows.append(UsageRow("Not accounted for", measured - known, Source.DERIVED, derived_note,
                                 flags=flags(res, "Not accounted for")))
        elif measured is not None:
            rows.append(UsageRow(f"{name} (all of it)", measured, Source.MEASURED,
                                 "it does not report its memory in parts"))
        if used is not None and measured is not None:
            rows.append(UsageRow("Other programs and services", max(0, used - measured), Source.MEASURED,
                                 "everything else in use" + (" (RAM: the page cache, which the system can "
                                                             "reclaim, is not counted as in use)"
                                                             if res == "RAM" else "")))
        note = f"{name}: {_size(measured)} of it (measured)" if measured is not None else f"{name} holds none"
        out.append(Resource(res, used, total, False, rows, note))
    disk_rows = []
    if m.disk_rate is not None:
        disk_rows.append(UsageRow(f"Read by {name} now", m.disk_rate, Source.MEASURED, rate=True,
                                  flags=flags("Disk", "read")))
    if m.disk_now is not None:
        disk_rows.append(UsageRow("Read by other programs now", max(0, m.disk_now - (m.disk_rate or 0)),
                                  Source.MEASURED, rate=True))
    if files is not None and files.files:
        disk_rows.append(UsageRow("Model files", files.size, Source.FILE,
                                  ", ".join(Path(f).name for f in files.files), flags=flags("Disk", "files")))
    if places:
        disk_rows.append(_by_kind(
            "Weights only on disk (read when first used)", places, "disk",
            "weights not in VRAM or RAM: read from the model file when a request needs them (slow)",
            flags("Disk", "disk")))
        if locked:
            disk_rows.append(UsageRow("Weights in RAM that could go back to disk", 0, Source.REPORTED,
                                      "none: the weights in RAM are locked there", flags=flags("Disk", "drop")))
        elif locked is False:
            disk_rows.append(_by_kind(
                "Weights in RAM that could go back to disk", places, "ram",
                "memory-mapped weights in RAM: when RAM runs short the system drops them, and they are read "
                "from disk again when needed", flags("Disk", "drop")))
    out.append(Resource("Disk", m.disk_now, m.disk_limit, True, disk_rows,
                        "read bandwidth now, of the fastest disk interface's"))
    return out


def _by_kind(label: str, places: list[WeightPlace], attr: str, note: str, flags: str) -> UsageRow:
    """A group row: the weights by kind with their bytes in `attr` (None for a kind: not known)."""
    children = [UsageRow(p.label, getattr(p, attr), p.source) for p in places if getattr(p, attr) != 0]
    known = [c.size for c in children if c.size is not None]
    size = sum(known) if known or not children else None
    source = Source.MAP if any(p.source == Source.MAP for p in places) else Source.REPORTED
    return UsageRow(label, size, source, note + ("; ? for weights the tool does not place"
                                                if any(c.size is None for c in children) else ""),
                    flags=flags, children=children)


def _size(n: int | None) -> str:
    return "?" if n is None else f"{n / GiB:.2f} GB" if abs(n) >= GiB else f"{n / MiB:.0f} MB"


# ----- the report ---------------------------------------------------------------------------------


def build(orch, sid: str) -> list[MemoryReport]:
    """One report per loaded model of service `sid` (a service with none: what it holds anyway)."""
    proc = orch.procs.get(sid)
    if proc is None:
        return []
    cfg = proc.cfg
    adapter = orch.adapters.get(sid)
    m = measure(orch, sid)
    loaded = adapter.loaded_models() if isinstance(adapter, RouterAdapter) else []
    if not loaded:
        report = MemoryReport(cfg.name, "")
        if cfg.kind not in (ServiceKind.LLAMACPP, ServiceKind.POLYSTRATA):
            report.notes.append(f"{cfg.name} does not report its memory in parts: only the totals are known.")
        elif m.vram or m.ram:
            report.notes.append("No model is loaded; this is what the service holds without one.")
        report.resources = resources(cfg.name, [], m, None, [], "")
        return [report]
    reports = []
    for model in loaded:
        if cfg.kind == ServiceKind.LLAMACPP:
            reports.append(_llama(adapter, cfg, model, m, orch.proc_status.get(sid)))
        elif cfg.kind == ServiceKind.POLYSTRATA:
            reports.append(_strata(adapter, cfg, model, m))
    if len(reports) > 1:
        for r in reports:
            r.notes.append(f"{len(reports)} models are loaded: the measured figures are the service's, for all of them.")
    return reports


def _llama(adapter, cfg, model: str, m: Measured, status) -> MemoryReport:
    report = MemoryReport(cfg.name, model)
    args = adapter.model_args(model)
    files = read_files([Path(p) for p in (arg_value(args, "--model", "-m"), arg_value(args, "--mmproj", "-mm"),
                                          arg_value(args, "--model-draft", "-md")) if p])
    report.weights = files.weights()
    pids = sorted(status.pids) if status is not None else []
    places = llama_placement(files, pids, args)
    if places is None:
        places = unknown_placement(files)
        report.notes.append("Where each weight is cannot be read: llama.cpp does not map the model file "
                            "(started with --no-mmap), or the model is not loaded by this service's processes.")
    report.placement = _sort_placement(places)
    memory = adapter.memory_reported(model)
    parts: list[MemoryRow] = []
    if memory is None:
        report.notes.append(
            "llama.cpp reports a model's memory when it loads it, and this orchestrator was not following then "
            "(or this llama.cpp does not report it). Unload the model and load it again to see where its memory goes."
        )
    else:
        parts, notes = llama_rows(memory, args, files.total(VISION))
        report.notes += notes
        reported = next(p.vram for p in parts if p.label == "Model weights")
        mapped = sum(p.vram or 0 for p in places if p.label != VISION and p.source == Source.MAP)
        if places and mapped and abs(mapped - reported) > max(0.05 * reported, 256 * MiB):
            report.notes.append(
                f"The memory map puts {_size(mapped)} of weights in VRAM, llama.cpp reports {_size(reported)}: "
                "weights it repacked for the CPU (no longer mapped) count as VRAM in the table on the left.")
    load_mode = arg_value(args, "--load-mode", "-lm") or "auto"
    locked = "mlock" in load_mode if places and any(p.source == Source.MAP for p in places) else None
    report.resources = resources(cfg.name, parts, m, files, places,
                                 "in VRAM: the CUDA context and driver, and memory reserved but not in use; "
                                 "in RAM: the program, its libraries and the runtime",
                                 flag_lookup(LLAMA_FLAGS, args), locked)
    return report


def strata_log(config: Path) -> Path:
    """The engine's log: beside the profile, with its name (strata-x.json → strata-x.log)."""
    return config.with_suffix(".log")


def _strata(adapter, cfg, model: str, m: Measured) -> MemoryReport:
    from . import strata_presets as S

    report = MemoryReport(cfg.name, model)
    try:
        entry = adapter.current_entry()
    except AdapterError as e:
        entry = None
        log.warning("Memory report: PolyStrata did not say which model it runs: %s", e)
    config = Path(str(entry.get("config"))) if entry and entry.get("config") else None
    if config is None:
        report.notes.append("PolyStrata did not say which profile it runs.")
        report.resources = resources(cfg.name, [], m, None, [], "")
        return report
    files = read_files(S.gguf_files(config))
    report.weights = files.weights()
    try:
        text = strata_log(config).read_text(errors="replace")[-2_000_000:]
    except OSError:
        text = ""
    parts, notes = strata_rows(text)
    report.notes += notes
    if not parts:
        report.notes.append(f"The engine's log ({strata_log(config).name}) says nothing about its memory yet.")
    report.placement = _sort_placement(strata_placement(files, parts))
    report.notes.append("PolyStrata reports where its routed experts are; for its other weights it does not "
                        "(shown as ?).")
    args = [str(a) for a in (S.read(config) or {}).get("args", [])]
    report.resources = resources(cfg.name, parts, m, files, report.placement,
                                 "dense weights, the KV cache and buffers (PolyStrata does not report them apart), "
                                 "the CUDA context; in RAM also the program and the model's mapped files",
                                 flag_lookup(STRATA_FLAGS, args))  # it says where its experts are, no more
    return report
