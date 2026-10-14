"""ComfyUI custom node (no nodes): asks the VRAM Orchestrator before loading models onto the GPU.

Install by symlinking this directory into ComfyUI/custom_nodes/ (see plugins/install_plugins.sh).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "common"))

import comfy.model_management as mm  # noqa: E402
import vram_orch_client  # noqa: E402
import vram_orch_comfy_hook  # noqa: E402

vram_orch_comfy_hook.install(
    mm,
    vram_orch_client.service_id("comfyui"),
    # Lets "Cancel" in the ComfyUI queue abort a job that is waiting for memory.
    check_abort=mm.throw_exception_if_processing_interrupted,
)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
