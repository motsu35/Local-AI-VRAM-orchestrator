"""Gate ComfyUI-style `load_models_gpu` (ComfyUI and Forge Neo share this code lineage).

Before models are moved to the GPU, the VRAM they still need is requested from the
orchestrator; the call blocks until it is granted.
"""

from __future__ import annotations

import functools
import logging

import vram_orch_client as client

log = logging.getLogger("vram_orchestrator")


def _needed_bytes(mm, models, memory_required) -> int:
    unique = []
    for m in models:
        for x in [m, *m.model_patches_models()]:
            if x not in unique:
                unique.append(x)
    total = 0
    for m in unique:
        device = m.load_device
        if mm.is_device_cpu(device):
            continue
        total += mm.LoadedModel(m).model_memory_required(device)
    if total <= 0:
        return 0
    extra = max(mm.minimum_inference_memory(), memory_required + mm.extra_reserved_memory())
    return int(total * 1.1 + extra)


def _label(models) -> str:
    names = []
    for m in models:
        inner = getattr(m, "model", None)
        names.append(type(inner if inner is not None else m).__name__)
    return "+".join(names) or "model"


def install(mm, service: str, check_abort=None) -> None:
    """Wrap mm.load_models_gpu. `mm` is comfy.model_management or backend.memory_management."""
    original = mm.load_models_gpu
    if getattr(original, "_vram_orchestrator", False):
        return

    @functools.wraps(original)
    def load_models_gpu(models, memory_required=0, *args, **kwargs):
        try:
            need = _needed_bytes(mm, models, memory_required)
        except Exception:  # noqa: BLE001 - never break model loading because of the estimate
            log.exception("[vram-orchestrator] could not estimate VRAM need; not gating this load")
            need = 0
        if need > 0:
            client.acquire(service, _label(models), need, check_abort)
        result = original(models, memory_required, *args, **kwargs)
        if need > 0:
            client.loaded(service)
        return result

    load_models_gpu._vram_orchestrator = True
    mm.load_models_gpu = load_models_gpu
    log.info("[vram-orchestrator] gating model loads as service %r via %s", service, client.URL)
