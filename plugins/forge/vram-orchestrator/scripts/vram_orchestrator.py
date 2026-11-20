"""Forge Neo extension: asks the VRAM Orchestrator before loading models onto the GPU, and
adds two routes the orchestrator uses:

  GET  /vram-orchestrator/status   -> {"busy": bool, "model": checkpoint name}
  POST /vram-orchestrator/unload   {"force": bool}

Install by symlinking plugins/forge/vram-orchestrator into Forge's extensions/ directory.
"""

import logging
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "common"))

import vram_orch_client  # noqa: E402
import vram_orch_comfy_hook  # noqa: E402
from backend import memory_management as mm  # noqa: E402
from modules import script_callbacks, shared  # noqa: E402

# Forge logs at ERROR by default (SD_WEBUI_LOG_LEVEL), which hides this plugin's messages:
# "gating model loads" and "waiting for GPU memory". Give them their own output.
_log = logging.getLogger("vram_orchestrator")
if not _log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _log.addHandler(_handler)
    _log.setLevel(logging.INFO)
    _log.propagate = False


def _check_abort():
    if shared.state.interrupted:
        raise InterruptedError("cancelled while waiting for GPU memory")


vram_orch_comfy_hook.install(mm, vram_orch_client.service_id("forge"), check_abort=_check_abort)


def _busy() -> bool:
    return bool(shared.state.job)


def _unload(force: bool) -> None:
    if force and _busy():
        shared.state.interrupt()
        deadline = time.monotonic() + 30
        while _busy() and time.monotonic() < deadline:
            time.sleep(0.5)
    if _busy():
        return  # a new job started; the orchestrator will ask again when it is idle
    mm.unload_all_models()
    mm.soft_empty_cache(force=True)


def _register_routes(_demo, app):
    @app.get("/vram-orchestrator/status")
    def status():
        return {"busy": _busy(), "model": str(getattr(shared.opts, "sd_model_checkpoint", "") or "")}

    @app.post("/vram-orchestrator/unload")
    def unload(body: dict | None = None):
        force = bool((body or {}).get("force"))
        threading.Thread(target=_unload, args=(force,), daemon=True).start()
        return {"ok": True}


script_callbacks.on_app_started(_register_routes)
