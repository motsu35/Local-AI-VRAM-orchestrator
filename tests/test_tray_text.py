"""The tray menu's VRAM figure for a service (vram_orchestrator.tray._vram_text)."""

from vram_orchestrator.tray import _vram_text

GB = 1024**3


def test_vram_shown_with_and_without_a_model():
    assert _vram_text({"usage": int(6.8 * GB), "held": int(6.4 * GB), "loaded": True}) == "6.8 GB"
    # ComfyUI after unloading: its CUDA context, which only stopping the process frees.
    assert _vram_text({"usage": int(0.41 * GB), "held": 0, "loaded": False}) == "0.4 GB, no model"
    assert _vram_text({"usage": 10 * 1024**2, "loaded": False}) == ""  # a few MB: nothing to show
    assert _vram_text({"state": "stopped"}) == ""
