"""Performance → Memory: where a loaded model's VRAM and RAM go.

Each figure says where it comes from (Source), and nothing is guessed:
- FILE: the model's GGUF files: its weights by kind (token and per-layer embeddings, attention,
  dense feed-forward, experts, output head, ...), the vision projector and the draft model.
- REPORTED: what the tool says. llama.cpp reports, when a model loads, per device the bytes of its
  weights, its context (the KV cache) and its compute buffers (llama_events.py); PolyStrata's
  engine writes in its log how many experts it keeps in VRAM and how much pinned RAM holds the rest.
- MEASURED: the service's processes, as the driver (VRAM) and the system (RAM) count them.
- DERIVED: measured minus reported: memory the tool holds but does not report (the CUDA context and
  driver, memory its allocator reserved but does not use, libraries).

build(orch, sid) runs in the orchestrator, where the files and processes are; the GUI asks over
the control API (memory_report).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from . import gguf
from .adapters import AdapterError, RouterAdapter
from .config import ServiceKind, arg_value

log = logging.getLogger(__name__)

GiB = 1024**3
MiB = 1024**2


class Source(StrEnum):
    FILE = "model file"
    REPORTED = "reported"
    MEASURED = "measured"
    DERIVED = "measured − reported"


@dataclass
class MemoryRow:
    label: str
    vram: int | None = None  # bytes (None: none there, or not known)
    ram: int | None = None
    source: Source = Source.REPORTED
    note: str = ""


@dataclass
class WeightRow:
    label: str
    size: int  # bytes in the file(s)
    tensors: int = 0


@dataclass
class MemoryReport:
    service: str
    model: str  # "" when none is loaded
    placement: list[MemoryRow] = field(default_factory=list)  # where it lives
    weights: list[WeightRow] = field(default_factory=list)  # what the weights are
    notes: list[str] = field(default_factory=list)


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


def weight_kind(name: str) -> str:
    return next((label for label, pattern in WEIGHT_KINDS if pattern.search(name)), OTHER)


def weights_of(header: gguf.Header) -> list[WeightRow]:
    """A model's tensors summed by kind, largest first."""
    rows: dict[str, WeightRow] = {}
    for t in header.tensors:
        row = rows.setdefault(weight_kind(t.name), WeightRow(weight_kind(t.name), 0))
        row.size += t.nbytes
        row.tensors += 1
    return sorted(rows.values(), key=lambda r: -r.size)


def file_weights(files: list[Path]) -> tuple[list[WeightRow], dict[str, int]]:
    """The model's weights by kind (its first file), and one row each for a vision projector
    (GGUF architecture "clip") and a draft model (any other file). Also {VISION, DRAFT: bytes}."""
    rows: list[WeightRow] = []
    extra: dict[str, int] = {}
    for i, path in enumerate(files):
        try:
            h = gguf.header(path)
        except (OSError, gguf.GGUFError, ValueError) as e:
            log.warning("Memory report: cannot read %s: %s", path, e)
            continue
        if i == 0 and h.metadata.get("general.architecture") != "clip":
            rows += weights_of(h)
            continue
        kind = VISION if h.metadata.get("general.architecture") == "clip" else DRAFT
        size = sum(t.nbytes for t in h.tensors)
        extra[kind] = extra.get(kind, 0) + size
        rows.append(WeightRow(f"{kind} ({Path(h.paths[0]).name})", size, len(h.tensors)))
    return rows, extra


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
        MemoryRow("Model weights", vram["model"] or None, ram["model"] or None, Source.REPORTED,
                  "in RAM: weights llama.cpp keeps on the CPU (memory-mapped ones count once read)"
                  if ram["model"] else ""),
        MemoryRow("KV cache (context)", vram["context"] or None, ram["context"] or None, Source.REPORTED,
                  kv_note.lstrip(", ")),
        MemoryRow("Compute buffers", vram["compute"] or None, ram["compute"] or None, Source.REPORTED,
                  "scratch memory for one batch of tokens"),
        *others,
    ]
    if vision:
        on_cpu = "--no-mmproj-offload" in args
        rows.append(MemoryRow(VISION, None if on_cpu else vision, vision if on_cpu else None, Source.FILE,
                              "its file size: llama.cpp leaves it out of its report"))
    return rows, []


_POOL = re.compile(r"VRAM pool: (\d+) MiB claimed")
_IN_VRAM = re.compile(r"(\d+) of (\d+) routed experts in VRAM \(([\d.]+) GiB\)")
_CACHE = re.compile(r"the expert cache \d+ -> (\d+) experts \(([\d.]+) GiB\)")
_PINNED = re.compile(r"the (\d+) experts outside VRAM in ([\d.]+) GiB of pinned memory")
_REPACK = re.compile(r"repacked \d+ cold experts .*?\(([\d.]+) GiB -> ([\d.]+) GiB")
_STARTED = "engine started:"


def strata_rows(log_text: str) -> tuple[list[MemoryRow], list[str]]:
    """Rows from the engine's log since its last start: the routed experts it keeps in VRAM and
    the pinned RAM that holds the others. Only what the engine says plainly."""
    text = log_text[log_text.rfind(_STARTED):] if _STARTED in log_text else log_text
    rows: list[MemoryRow] = []
    notes: list[str] = []
    in_vram = _IN_VRAM.findall(text)
    resized = _CACHE.findall(text)
    if in_vram:
        held, total, gib = in_vram[-1]
        if resized:  # the cache grew or shrank since loading: the latest size counts
            held, gib = resized[-1]
        rows.append(MemoryRow("Routed experts cached in VRAM", int(float(gib) * GiB), None, Source.REPORTED,
                              f"{int(held):,} of {int(total):,} experts"))
    if pinned := _PINNED.findall(text):
        count, gib = pinned[-1]
        size = int(float(gib) * GiB)
        note = f"{int(count):,} experts, pinned (never paged out)"
        if repack := _REPACK.findall(text):
            before, after = repack[-1]
            note += f"; repacked for the CPU from {before} to {after} GiB"
        rows.append(MemoryRow("Routed experts outside VRAM", None, size, Source.REPORTED, note))
    if pool := _POOL.findall(text):
        notes.append(f"The engine claimed a VRAM pool of {int(pool[-1]):,} MiB for the run (its weights, KV cache "
                     "and buffers are allocated from it).")
    return rows, notes


# ----- the report ---------------------------------------------------------------------------------


def _measured(orch, sid: str) -> tuple[int | None, int | None]:
    st = orch.proc_status.get(sid)
    if st is None or not st.pids:
        return None, None
    snap = orch.gpu.snapshot()
    vram = sum(snap.per_pid.get(pid, 0) for pid in st.pids) if snap.available else None
    return vram, orch.rss(set(st.pids)) or None


def _finish(report: MemoryReport, vram: int | None, ram: int | None, derived_note: str) -> MemoryReport:
    """Add what the parts do not explain, and the measured totals."""
    known_vram = sum(r.vram or 0 for r in report.placement)
    known_ram = sum(r.ram or 0 for r in report.placement)
    if report.placement and (vram or ram):
        rest_vram = vram - known_vram if vram is not None else None
        rest_ram = ram - known_ram if ram is not None else None
        report.placement.append(MemoryRow("Not accounted for", rest_vram, rest_ram, Source.DERIVED, derived_note))
        if (rest_vram or 0) < 0 or (rest_ram or 0) < 0:
            report.notes.append("A negative 'not accounted for' means the tool reports more than the system counts: "
                                "memory it reserved but has not touched yet, or model pages not read into RAM.")
    report.placement.append(MemoryRow("Total (measured)", vram, ram, Source.MEASURED,
                                      "the service's processes, as the driver and the system count them"))
    return report


def build(orch, sid: str) -> list[MemoryReport]:
    """One report per loaded model of service `sid` (a service with none: what it holds anyway)."""
    proc = orch.procs.get(sid)
    if proc is None:
        return []
    cfg = proc.cfg
    adapter = orch.adapters.get(sid)
    vram, ram = _measured(orch, sid)
    loaded = adapter.loaded_models() if isinstance(adapter, RouterAdapter) else []
    if not loaded:
        report = MemoryReport(cfg.name, "")
        if cfg.kind not in (ServiceKind.LLAMACPP, ServiceKind.POLYSTRATA) and (vram or ram):
            report.notes.append(f"{cfg.name} does not report its memory in parts: only the totals are known.")
        elif vram or ram:
            report.notes.append("No model is loaded; this is what the service holds without one.")
        return [_finish(report, vram, ram, "")] if (vram or ram) else []
    reports = []
    for model in loaded:
        if cfg.kind == ServiceKind.LLAMACPP:
            reports.append(_llama(adapter, cfg, model, vram, ram))
        elif cfg.kind == ServiceKind.POLYSTRATA:
            reports.append(_strata(adapter, cfg, model, vram, ram))
    if len(reports) > 1:
        for r in reports:
            r.notes.append(f"{len(reports)} models are loaded: the measured totals are the service's, for all of them.")
    return reports


def _llama(adapter, cfg, model: str, vram, ram) -> MemoryReport:
    report = MemoryReport(cfg.name, model)
    args = adapter.model_args(model)
    files = [Path(p) for p in (arg_value(args, "--model", "-m"), arg_value(args, "--mmproj", "-mm"),
                               arg_value(args, "--model-draft", "-md")) if p]
    report.weights, extra = file_weights(files)
    memory = adapter.memory_reported(model)
    if memory is None:
        report.notes.append(
            "llama.cpp reports a model's memory when it loads it, and this orchestrator was not following then "
            "(or this llama.cpp does not report it). Unload the model and load it again to see where its memory goes."
        )
        return _finish(report, vram, ram, "")
    report.placement, notes = llama_rows(memory, args, extra.get(VISION, 0))
    report.notes += notes
    return _finish(report, vram, ram, "in VRAM: the CUDA context and driver, and memory reserved but not in use; "
                                      "in RAM: the program, its libraries and the runtime")


def strata_log(config: Path) -> Path:
    """The engine's log: beside the profile, with its name (strata-x.json → strata-x.log)."""
    return config.with_suffix(".log")


def _strata(adapter, cfg, model: str, vram, ram) -> MemoryReport:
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
        return _finish(report, vram, ram, "")
    report.weights, _extra = file_weights(S.gguf_files(config))
    try:
        text = strata_log(config).read_text(errors="replace")[-2_000_000:]
    except OSError:
        text = ""
    report.placement, notes = strata_rows(text)
    report.notes += notes
    if not report.placement:
        report.notes.append(f"The engine's log ({strata_log(config).name}) says nothing about its memory yet.")
    return _finish(report, vram, ram, "dense weights, the KV cache and buffers (PolyStrata does not report them "
                                      "apart), the CUDA context; in RAM also the program and the model's mapped files")
