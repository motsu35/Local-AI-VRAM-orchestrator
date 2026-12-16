"""plugins/invokeai: one request and one "loaded" per model load, whichever InvokeAI it patches."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

PLUGINS = Path(__file__).resolve().parents[1] / "plugins"
MODEL_CACHE = "invokeai.backend.model_manager.load.model_cache.model_cache"
GB = 2**30


class Model:
    def __init__(self, total, in_vram=0):
        self.total, self.in_vram = total, in_vram

    def total_bytes(self):
        return self.total

    def cur_vram_bytes(self):
        return self.in_vram


def entry(total, in_vram=0):
    return types.SimpleNamespace(key="model-key:unet", cached_model=Model(total, in_vram))


def cache_v6():
    """ModelCache as in InvokeAI 6: the whole model in one call, which returns nothing."""

    class ModelCache:
        _execution_device_working_mem_gb = 3

        def _load_locked_model(self, cache_entry, working_mem_bytes=None):
            cache_entry.cached_model.in_vram = cache_entry.cached_model.total

        def lock(self, cache_entry, working_mem_bytes=None):
            self._load_locked_model(cache_entry, working_mem_bytes)

    return ModelCache


def cache_v7():
    """ModelCache as in InvokeAI 7: passes of at most max_move_bytes; False until the last one."""

    class ModelCache:
        _execution_device_working_mem_gb = 3
        passes = 0

        def _load_locked_model(self, cache_entry, working_mem_bytes=None, max_move_bytes=None,
                               stream_started_at=None, offload_ledger=None):
            assert offload_ledger == "ledger"
            self.passes += 1
            model = cache_entry.cached_model
            left = model.total - model.in_vram
            model.in_vram += min(left, max_move_bytes or left)
            return model.in_vram == model.total

        def lock(self, cache_entry, working_mem_bytes=None):
            paced = {"max_move_bytes": GB, "offload_ledger": "ledger"}
            settled = self._load_locked_model(cache_entry, working_mem_bytes, **paced)
            while not settled:
                settled = self._load_locked_model(cache_entry, working_mem_bytes, stream_started_at=1.0, **paced)

    return ModelCache


@pytest.fixture(params=[cache_v6, cache_v7], ids=["invokeai6", "invokeai7"])
def patched(request, monkeypatch):
    """A patched ModelCache, and what the plugin told the orchestrator."""
    parts = MODEL_CACHE.split(".")
    for i in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:i]), types.ModuleType(parts[i - 1]))
    cls = sys.modules[MODEL_CACHE].ModelCache = request.param()
    monkeypatch.delenv("VRAM_ORCH_SERVICE", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("invokeai_plugin", PLUGINS / "invokeai/vram_orchestrator/__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    calls = []
    client = plugin.vram_orch_client
    monkeypatch.setattr(client, "acquire", lambda svc, model, n: calls.append(("acquire", svc, model, n)))
    monkeypatch.setattr(client, "loaded", lambda svc: calls.append(("loaded", svc)))
    return cls(), calls


def test_a_load_is_one_request_and_one_loaded(patched):
    cache, calls = patched
    model = entry(5 * GB, in_vram=GB)
    cache.lock(model)
    assert model.cached_model.in_vram == 5 * GB
    assert getattr(cache, "passes", 4) == 4  # InvokeAI 7 still paces the move
    assert calls == [("acquire", "invokeai", "model-key:unet", 7 * GB), ("loaded", "invokeai")]


def test_working_memory_the_job_asks_for_is_requested(patched):
    cache, calls = patched
    cache.lock(entry(GB), 6 * GB)
    assert calls[0] == ("acquire", "invokeai", "model-key:unet", 7 * GB)


def test_a_model_already_in_vram_asks_for_nothing(patched):
    cache, calls = patched
    cache.lock(entry(GB, in_vram=GB))
    assert calls == []
