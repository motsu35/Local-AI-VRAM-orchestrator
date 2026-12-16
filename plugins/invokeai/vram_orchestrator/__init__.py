"""InvokeAI custom node pack (no nodes): asks the VRAM Orchestrator before the model cache
moves a model into VRAM.

Install by symlinking this directory into <INVOKEAI_ROOT>/nodes/ (see plugins/install_plugins.sh).
"""

import functools
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import vram_orch_client  # noqa: E402
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache  # noqa: E402

GB = 2**30
SERVICE = vram_orch_client.service_id("invokeai")
try:
    # InvokeAI shows only loggers it set up: give "vram_orchestrator" (this file's and the
    # client's "waiting for GPU memory" messages) InvokeAI's own handlers.
    from invokeai.backend.util.logging import InvokeAILogger  # noqa: E402

    log = InvokeAILogger.get_logger("vram_orchestrator")
except Exception:  # noqa: BLE001 - logging must never stop the plugin from loading
    log = logging.getLogger("vram_orchestrator")

_original = ModelCache._load_locked_model

if not getattr(_original, "_vram_orchestrator", False):

    @functools.wraps(_original)
    def _load_locked_model(self, cache_entry, working_mem_bytes=None, **kwargs):
        # InvokeAI 7 moves a model in passes of at most 1 GiB, one call each: the later ones carry
        # stream_started_at, and every pass but the last returns False. (InvokeAI 6 makes one call,
        # which returns None.) The whole move is one load to the orchestrator: ask before the first
        # pass only. Waiting halfway could deadlock, behind a tool that waits for this job to end.
        first_pass = kwargs.get("stream_started_at") is None
        model = cache_entry.cached_model
        need = model.total_bytes() - model.cur_vram_bytes()
        if first_pass and need > 0:
            working = max(working_mem_bytes or 0, int(self._execution_device_working_mem_gb * GB))
            vram_orch_client.acquire(SERVICE, cache_entry.key, need + working)
        result = _original(self, cache_entry, working_mem_bytes, **kwargs)
        settled = result is not False
        if settled and (need > 0 or not first_pass):
            vram_orch_client.loaded(SERVICE)
        return result

    _load_locked_model._vram_orchestrator = True
    ModelCache._load_locked_model = _load_locked_model
    log.info("[vram-orchestrator] gating model loads as service %r via %s", SERVICE, vram_orch_client.URL)
