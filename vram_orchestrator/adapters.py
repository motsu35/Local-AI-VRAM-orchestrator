"""Per-tool HTTP adapters: busy state, unloading, and (for llama.cpp) model listing/loading."""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from . import gguf
from .config import STATE_DIR, ServiceConfig

log = logging.getLogger(__name__)


class AdapterError(Exception):
    pass


def http_json(method: str, url: str, body: dict | None = None, timeout: float = 3.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        raise AdapterError(f"{method} {url}: HTTP {e.code} {e.read()[:200]!r}") from e
    except (urllib.error.URLError, OSError) as e:
        raise AdapterError(f"{method} {url}: {e}") from e
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode(errors="replace")


@dataclass
class PollResult:
    reachable: bool = False
    busy: bool = False
    detail: dict = field(default_factory=dict)


class Adapter:
    # True when the tool itself postpones an unload until its current job finishes.
    defers_unload = False

    def __init__(self, cfg: ServiceConfig):
        self.cfg = cfg

    def url(self, path: str) -> str:
        return self.cfg.url.rstrip("/") + path

    def poll(self) -> PollResult:
        return PollResult(reachable=True)

    def unload(self, force: bool) -> None:
        pass

    def models(self) -> list[str]:
        return []

    def load(self, model: str) -> None:
        raise AdapterError(f"{self.cfg.name} cannot load a specific model on request")

    def estimate(self, model: str) -> int | None:
        return None

    def observe_usage(self, held: int, busy: bool) -> None:
        pass


class GenericAdapter(Adapter):
    pass


class ComfyAdapter(Adapter):
    defers_unload = True  # /free is applied by the prompt worker between prompts

    def poll(self) -> PollResult:
        q = http_json("GET", self.url("/queue"))
        running = len(q.get("queue_running", []))
        pending = len(q.get("queue_pending", []))
        return PollResult(True, busy=running > 0, detail={"running": running, "pending": pending})

    def unload(self, force: bool) -> None:
        if force:
            http_json("POST", self.url("/interrupt"), {})
        http_json("POST", self.url("/free"), {"unload_models": True, "free_memory": True})


class InvokeAdapter(Adapter):
    def poll(self) -> PollResult:
        st = http_json("GET", self.url("/api/v1/queue/default/status"))
        q = st.get("queue", {})
        return PollResult(
            True,
            busy=q.get("in_progress", 0) > 0,
            detail={"in_progress": q.get("in_progress", 0), "pending": q.get("pending", 0)},
        )

    def unload(self, force: bool) -> None:
        if force:
            current = http_json("GET", self.url("/api/v1/queue/default/current"))
            if isinstance(current, dict) and current.get("item_id") is not None:
                http_json("PUT", self.url(f"/api/v1/queue/default/i/{current['item_id']}/cancel"))
        http_json("POST", self.url("/api/v2/models/empty_model_cache"))
        if force:
            # Models still locked by the cancelled job are skipped; sweep again once it stops.
            def retry():
                time.sleep(3)
                try:
                    http_json("POST", self.url("/api/v2/models/empty_model_cache"))
                except AdapterError as e:
                    log.warning("InvokeAI second cache sweep failed: %s", e)

            threading.Thread(target=retry, daemon=True).start()


class ForgeAdapter(Adapter):
    """Talks to the routes added by plugins/forge/vram-orchestrator."""

    def poll(self) -> PollResult:
        st = http_json("GET", self.url("/vram-orchestrator/status"))
        return PollResult(True, busy=bool(st.get("busy")), detail=st)

    def unload(self, force: bool) -> None:
        http_json("POST", self.url("/vram-orchestrator/unload"), {"force": force})


def _arg(args: list[str], *names: str) -> str | None:
    for i, a in enumerate(args[:-1]):
        if a in names:
            return args[i + 1]
    return None


class LlamaAdapter(Adapter):
    """llama-server in router mode (--models-dir / --models-preset, --models-max 1)."""

    MEASURED_PATH = STATE_DIR / "llama_measured.json"

    def __init__(self, cfg: ServiceConfig):
        super().__init__(cfg)
        self._models: dict[str, dict] = {}
        self._measured: dict[str, int] = self._load_measured()
        self._settle: tuple[str, int] | None = None

    def _load_measured(self) -> dict[str, int]:
        try:
            return json.loads(self.MEASURED_PATH.read_text())
        except (OSError, ValueError):
            return {}

    def _save_measured(self) -> None:
        self.MEASURED_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.MEASURED_PATH.write_text(json.dumps(self._measured, indent=1, sort_keys=True))

    def _refresh(self) -> None:
        data = http_json("GET", self.url("/models"))
        self._models = {m["id"]: m for m in data.get("data", [])}

    def _status(self, model: str) -> str:
        return self._models.get(model, {}).get("status", {}).get("value", "unknown")

    def loaded_models(self) -> list[str]:
        return [m for m in self._models if self._status(m) in ("loaded", "loading")]

    def poll(self) -> PollResult:
        self._refresh()
        busy = False
        for model in self.loaded_models():
            if self._status(model) == "loading":
                busy = True
                continue
            try:
                slots = http_json("GET", self.url(f"/slots?model={urllib.parse.quote(model)}&autoload=false"))
            except AdapterError:
                continue
            if isinstance(slots, list) and any(s.get("is_processing") for s in slots):
                busy = True
        return PollResult(True, busy=busy, detail={"loaded": self.loaded_models()})

    def unload(self, force: bool) -> None:
        # Graceful vs. forced is decided by the scheduler (it waits for idle slots first).
        for model in self.loaded_models():
            http_json("POST", self.url("/models/unload"), {"model": model})

    def models(self) -> list[str]:
        if not self._models:
            try:
                self._refresh()
            except AdapterError:
                return []
        return sorted(self._models)

    def load(self, model: str) -> None:
        http_json("POST", self.url("/models/load"), {"model": model}, timeout=10)

    def _key(self, model: str) -> str | None:
        args = self._models.get(model, {}).get("status", {}).get("args", [])
        if not args:
            return None
        ctx = _arg(args, "--ctx-size", "-c") or "default"
        ctk = _arg(args, "--cache-type-k", "-ctk") or "f16"
        ctv = _arg(args, "--cache-type-v", "-ctv") or "f16"
        return f"{model}|ctx={ctx}|k={ctk}|v={ctv}"

    def is_loaded(self, model: str) -> bool:
        return self._status(model) == "loaded"

    def is_known(self, model: str) -> bool:
        if model not in self._models:
            try:
                self._refresh()
            except AdapterError:
                return False
        return model in self._models

    def estimate(self, model: str) -> int | None:
        key = self._key(model)
        if key and key in self._measured:
            return self._measured[key]
        args = self._models.get(model, {}).get("status", {}).get("args", [])
        path = _arg(args, "--model", "-m")
        if not path:
            return None
        ctx = _arg(args, "--ctx-size", "-c")
        try:
            est = gguf.estimate(
                path,
                int(ctx) if ctx else None,
                _arg(args, "--cache-type-k", "-ctk") or "f16",
                _arg(args, "--cache-type-v", "-ctv") or "f16",
                _arg(args, "--mmproj", "-mm"),
            )
        except (OSError, gguf.GGUFError, ValueError) as e:
            log.warning("Could not estimate %s: %s", model, e)
            return None
        log.info(
            "Estimated %s: weights %.2f GB + KV %.2f GB + overhead %.2f GB",
            model, est.weights / 2**30, est.kv_cache / 2**30, est.overhead / 2**30,
        )
        return est.total

    def observe_usage(self, held: int, busy: bool) -> None:
        """Record real VRAM use once a single loaded model's usage is stable."""
        loaded = [m for m in self._models if self._status(m) == "loaded"]
        if len(loaded) != 1 or held <= 0:
            self._settle = None
            return
        model = loaded[0]
        prev = self._settle
        self._settle = (model, held)
        if prev is None or prev[0] != model or abs(prev[1] - held) > 64 * 1024**2:
            return
        key = self._key(model)
        # Busy generations grow the compute buffers; keep the peak seen.
        if key and held > self._measured.get(key, 0):
            self._measured[key] = held
            self._save_measured()


ADAPTERS = {
    "llamacpp": LlamaAdapter,
    "comfyui": ComfyAdapter,
    "invokeai": InvokeAdapter,
    "forge": ForgeAdapter,
    "generic": GenericAdapter,
}


def make_adapter(cfg: ServiceConfig) -> Adapter:
    return ADAPTERS.get(cfg.kind, GenericAdapter)(cfg)
