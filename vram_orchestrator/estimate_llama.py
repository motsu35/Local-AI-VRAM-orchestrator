"""What a llama.cpp preset will do on this machine (see estimate.py).

llama-server puts the last n-gpu-layers layers on the GPU (the others run on the CPU), keeps the routed
experts of the first n-cpu-moe layers on the CPU, and allocates the KV cache for the whole context at
load. So a config fits or it does not, and what can be tuned is which weights stay on the CPU.
"""

from __future__ import annotations

from .estimate import SPARE, Estimate, GiB, Level, Machine, Weights, cpu_threads, gb, tokens, trained_context, whole
from .gguf import BASE_OVERHEAD, kv_cache_bytes
from .memory_report import ModelFiles
from .presets import DEFAULTS
from .presets import options as options_of

# A preset may spell a setting any way llama-server does: every spelling -> the long one.
_SPELLINGS = {
    "c": "ctx-size", "ngl": "n-gpu-layers", "gpu-layers": "n-gpu-layers", "ncmoe": "n-cpu-moe", "cmoe": "cpu-moe",
    "ctk": "cache-type-k", "ctv": "cache-type-v", "t": "threads", "ot": "override-tensor", "m": "model",
    "mm": "mmproj", "md": "model-draft", "spec-draft-model": "model-draft", "lm": "load-mode", "ub": "ubatch-size",
    "nkvo": "no-kv-offload", "np": "parallel", "fa": "flash-attn",
}
_OFF = {"0", "off", "false", "no", "disabled"}


def long_name(key: str) -> str:
    return _SPELLINGS.get(key, key)


def normal(options: dict[str, str]) -> dict[str, str]:
    """One section's options by their long names, as llama-server takes them: `no-x = on` reads as
    `x = off`, and of two names for one option the one that sorts last counts."""
    out = {}
    for key, value in sorted(options.items()):
        key = long_name(key)
        if key.startswith("no-"):
            key, value = key[3:], "on" if value.strip().lower() in _OFF else "off"
        out[key] = value
    return out


def effective(sections: dict[str, str], name: str) -> dict[str, str]:
    """A model's options by their long names, the defaults ([*]) it inherits included."""
    return {**normal(options_of(sections.get(DEFAULTS, ""))), **normal(options_of(sections.get(name, "")))}


def estimate(options: dict[str, str], files: ModelFiles, meta: dict, machine: Machine, margin: int) -> Estimate:
    """`options`: the model's settings with the defaults it inherits, by their long names (normal).
    `margin`: the VRAM the orchestrator keeps free."""
    est = Estimate()
    opts = options
    on = lambda key, default: opts.get(key, default).strip().lower() not in _OFF  # noqa: E731
    w = Weights.of(files)
    arch = str(meta.get("general.architecture", ""))
    layers = whole(meta.get(f"{arch}.block_count"), 0)
    trained = trained_context(meta)
    asked = whole(opts.get("ctx-size"), 0)
    ctx = asked or trained
    if trained and asked > trained:
        est.add(Level.WARN, f"The context ({asked:,}) is larger than the {trained:,} tokens the model was trained for; "
                            "answers get worse beyond that.", f"ctx-size = {trained}")
    if not machine.vram:
        est.add(Level.WARN, "The GPU cannot be read, so there is nothing to compare the model with.")
        return est
    if not layers or not (w.dense or w.experts):
        est.add(Level.WARN, "The model's header does not say enough to estimate anything for it.")
        return est

    ctk, ctv = opts.get("cache-type-k", "f16"), opts.get("cache-type-v", "f16")
    try:
        per_token = kv_cache_bytes(meta, 1024, ctk, ctv) / 1024
        lighter = kv_cache_bytes(meta, 1024, "q8_0", "q8_0") / 1024
    except (TypeError, ValueError, ZeroDivisionError):
        per_token = lighter = 0.0

    ngl = opts.get("n-gpu-layers", "auto").strip().lower()
    chosen_by_tool = ngl == "auto"  # it looks at the free VRAM when the model loads
    gpu_layers = min(layers + 1, whole(ngl, layers + 1)) if ngl not in ("auto", "all") else layers + 1
    cpu_experts = layers if "cpu-moe" in opts and on("cpu-moe", "on") else whole(opts.get("n-cpu-moe"), 0)
    vision = w.vision if on("mmproj-offload", "on") else 0
    room = machine.vram_free - margin

    def need(gpu_layers: int, cpu_experts: int, ctx: int, per_token: float = per_token) -> int:
        """VRAM with the last `gpu_layers` layers on the GPU (the output head is the last of them) and the
        experts of the first `cpu_experts` layers on the CPU."""
        first = max(0, layers + 1 - gpu_layers)
        inside = sum(w.dense_by_layer.values())
        dense = sum(n for layer, n in w.dense_by_layer.items() if layer >= first)
        dense += w.dense - inside if gpu_layers > 0 else 0
        experts = sum(n for layer, n in w.experts_by_layer.items() if layer >= max(first, cpu_experts))
        kv = per_token * ctx * max(0, layers - first) / layers if on("kv-offload", "on") else 0
        return int(dense + experts + kv + vision + w.draft + BASE_OVERHEAD)

    needed = need(gpu_layers, cpu_experts, ctx)
    everything = w.dense + w.experts
    est.figure("VRAM needed", f"≈{gb(needed)} of {gb(max(0, room))} free",
               f"weights, {tokens(ctx)} tokens of KV cache and buffers" if ctx else "")
    if per_token:
        est.figure("KV cache", f"{gb(per_token * ctx)} for {ctx:,} tokens",
                   f"{per_token / 1024:.1f} KB per token, {ctk} / {ctv}" if ctk != ctv else
                   f"{per_token / 1024:.1f} KB per token, {ctk}")
    if "override-tensor" in opts:
        est.add(Level.TIP, "override-tensor places some weights by name; this estimate does not follow it.")

    # --- does it fit, and what to change
    def fewest_cpu_experts() -> int | None:
        """The fewest layers of experts on the CPU that still fit (None: not even all of them)."""
        return next((n for n in range(layers + 1) if need(gpu_layers, n, ctx) <= room), None)

    def longest(cpu_experts: int) -> int:
        """The most context that fits with the experts of so many layers on the CPU."""
        over = need(gpu_layers, cpu_experts, ctx) - room
        return int(ctx - over / per_token) // 1024 * 1024 if per_token else 0

    if needed > room and chosen_by_tool:
        est.add(Level.TIP, f"It is about {gb(needed - room)} larger than the free VRAM; llama.cpp decides at load what "
                           "stays on the CPU (n-gpu-layers = auto), so its speed depends on what else uses the card then.",
                _fit_line(w, fewest_cpu_experts()))
    elif needed > room:
        text = f"About {gb(needed - room)} too much for the free VRAM: it may fail to load, or push other programs out."
        if w.experts and (n := fewest_cpu_experts()) is not None:
            est.add(Level.BAD, f"{text} Keeping the experts of {n} layers on the CPU makes it fit.", f"n-cpu-moe = {n}")
        elif w.experts and (most := longest(layers)) >= 4096:
            est.add(Level.BAD, f"{text} With every expert on the CPU, {tokens(most)} tokens of context would fit.",
                    f"n-cpu-moe = {layers}\nctx-size = {most}")
        elif lighter and lighter < per_token and need(gpu_layers, cpu_experts, ctx, lighter) <= room:
            est.add(Level.BAD, f"{text} A smaller KV cache makes it fit (it needs flash attention).",
                    "cache-type-k = q8_0\ncache-type-v = q8_0")
        elif (most := longest(cpu_experts)) >= 4096:
            est.add(Level.BAD, f"{text} {tokens(most)} tokens of context would fit.", f"ctx-size = {most}")
        else:
            n = next((n for n in range(gpu_layers, -1, -1) if need(n, cpu_experts, ctx) <= room), 0)
            est.add(Level.BAD, f"{text} {n} of its {layers} layers would fit; the rest then run on the CPU, slowly. "
                               "A smaller quantisation is usually the better choice.", f"n-gpu-layers = {n}")
    else:
        spare = room - needed
        if w.experts and cpu_experts and (n := fewest_cpu_experts()) is not None and n < cpu_experts:
            est.add(Level.TIP, f"About {gb(spare)} of VRAM stays unused while the experts of {cpu_experts} layers run on "
                               f"the CPU. Those of {cpu_experts - n} more layers fit on the GPU, which is faster.",
                    f"n-cpu-moe = {n}")
        elif spare > SPARE:
            more = ctx + int(spare / per_token) if per_token else ctx
            bigger = min(trained or more, more) // 1024 * 1024
            if bigger > ctx * 1.1:
                est.add(Level.TIP, f"About {gb(spare)} of VRAM stays unused: there is room for a longer context, or a "
                                   "larger quantisation of the model.", f"ctx-size = {bigger}")
            else:
                est.add(Level.TIP, f"About {gb(spare)} of VRAM stays unused: a larger quantisation would fit.")
        else:
            est.add(Level.GOOD, "It fits in the free VRAM, and uses it well.")
    if not asked and trained:
        est.add(Level.TIP, f"No context size is set, so llama.cpp goes by the {trained:,} tokens the model was trained for "
                           "(less, if it fits itself to the free VRAM). A fixed size keeps its memory use predictable.",
                "ctx-size = 32768")
    if per_token > lighter * 1.5 and (per_token - lighter) * ctx > GiB / 2:
        est.add(Level.TIP, f"The KV cache is stored in {ctk} / {ctv}. In q8_0 it would free {gb((per_token - lighter) * ctx)}, "
                           "with hardly any difference in the answers (it needs flash attention).",
                "cache-type-k = q8_0\ncache-type-v = q8_0")

    # --- what runs on the CPU
    in_vram = need(gpu_layers, cpu_experts, 0) - vision - w.draft - BASE_OVERHEAD
    on_cpu = max(everything - in_vram, needed - room if chosen_by_tool else 0)
    if on_cpu > 0.02 * everything:
        est.figure("Weights on the CPU", f"{gb(on_cpu)} of {gb(everything)}")
        if on_cpu > machine.ram_free:
            est.add(Level.BAD, f"{gb(on_cpu)} of weights stays in RAM, and {gb(machine.ram_free)} is free: the rest is read "
                               "from the disk over and over. A smaller quantisation avoids it.")
        if not w.experts:
            est.add(Level.WARN, "Part of every layer's work is done by the CPU, which slows the whole model down. A "
                                "quantisation that fits in VRAM is much faster.")
        cpu_threads(est, machine, _threads(opts), machine.cores, "threads", "Running layers on the CPU")
    return est


def _fit_line(w: Weights, cpu_experts: int | None) -> str:
    return f"n-gpu-layers = all\nn-cpu-moe = {cpu_experts}" if w.experts and cpu_experts else ""


def _threads(opts: dict[str, str]) -> int | None:
    n = whole(opts.get("threads"))
    return n if n and n > 0 else None  # -1: llama.cpp's own choice
