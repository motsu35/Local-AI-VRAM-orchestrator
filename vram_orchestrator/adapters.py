"""Per-tool HTTP adapters: busy state, unloading, and (for llama.cpp / PolyStrata) model listing/loading."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import psutil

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


class RouterAdapter(Adapter):
    """A server that lists several models and loads one by name (llama.cpp router, PolyStrata).

    Requests name a model, so the orchestrator can look up an estimate for it and confirm
    the load by the model's status. Subclasses fill `self._models` (id -> entry) in
    `_refresh()` and say how to read an entry's status and memory key.
    """

    MEASURED_PATH = STATE_DIR / "measured.json"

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
        raise NotImplementedError

    def _status(self, model: str) -> str:
        """loaded | loading | unloaded | unknown"""
        raise NotImplementedError

    def _key(self, model: str) -> str | None:
        """Key for measured usage: changes when settings that change the footprint change."""
        raise NotImplementedError

    def resolve(self, name: str) -> str | None:
        """The model id a request's `model` names, or None if this server does not serve it."""
        if not self.is_known(name):
            return None
        return name

    def loaded_models(self) -> list[str]:
        return [m for m in self._models if self._status(m) in ("loaded", "loading")]

    def models(self) -> list[str]:
        if not self._models:
            try:
                self._refresh()
            except AdapterError:
                return []
        return sorted(self._models)

    def is_loaded(self, model: str) -> bool:
        return self._status(model) == "loaded"

    def is_known(self, model: str) -> bool:
        if model not in self._models:
            try:
                self._refresh()
            except AdapterError:
                return False
        return model in self._models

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


class LlamaAdapter(RouterAdapter):
    """llama-server in router mode (--models-dir / --models-preset, --models-max 1)."""

    MEASURED_PATH = STATE_DIR / "llama_measured.json"

    def _refresh(self) -> None:
        data = http_json("GET", self.url("/models"))
        self._models = {m["id"]: m for m in data.get("data", [])}

    def _status(self, model: str) -> str:
        return self._models.get(model, {}).get("status", {}).get("value", "unknown")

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


class PolyStrataAdapter(RouterAdapter):
    """PolyStrata's serve/server.py, started with --switch-on-request and --lazy through
    plugins/polystrata/launch.py (which asks the orchestrator before each model load).

    --switch-on-request lists every strata-*.json beside the start config and loads the one
    a request names (one model in memory at a time). --lazy keeps the engine unloaded until
    the first request, so nothing reaches the GPU before the orchestrator grants it.

    The engine's expert cache (`--expert-cache auto`) grows into whatever VRAM is free when
    it starts, so a model's footprint is "the rest of the card" more often than not. The
    estimate is the full model (all experts resident, capped to the card by the scheduler),
    and the measured peak replaces it after the first load.
    """

    MEASURED_PATH = STATE_DIR / "polystrata_measured.json"
    # POST /v1/unload?wait=N waits this long for a request that slipped in after the poll.
    UNLOAD_WAIT_S = 120
    # A switch stops the old engine and starts the new one; that takes minutes for big models.
    LOAD_TIMEOUT_S = 900
    # Without a readable GGUF: the scheduler caps any request to what the card can hold, and
    # the expert cache would fill the card anyway.
    WHOLE_CARD = 1 << 40

    def __init__(self, cfg: ServiceConfig):
        super().__init__(cfg)
        self._names: dict[str, str] = {}  # lower-case id / alias / config name -> id
        self._configs: dict[str, tuple[float, dict]] = {}  # config path -> (mtime, parsed)

    def _refresh(self) -> None:
        data = http_json("GET", self.url("/api/models"), timeout=10)
        if not isinstance(data, dict):
            raise AdapterError(f"GET {self.url('/api/models')}: unexpected answer {data!r:.200}")
        models = {}
        names = {}
        for e in data.get("models", []):
            if e.get("status") == "unavailable" and not e.get("current"):
                continue  # PolyStrata cannot run it; a request for it is refused there
            mid = e["id"]
            models[mid] = e
            config = Path(e.get("config") or "")
            for n in (mid, config.name, config.stem, *e.get("aliases", ())):
                if n:
                    names.setdefault(n.lower(), mid)
        self._models, self._names = models, names

    def _status(self, model: str) -> str:
        e = self._models.get(model)
        if e is None:
            return "unknown"
        if e.get("status") == "loading":
            return "loading"  # a switch to it is running
        if e.get("current"):
            return "loaded" if e.get("status") == "loaded" else "unloaded"
        return "unloaded"

    def resolve(self, name: str) -> str | None:
        # The same names PolyStrata switches on (serve/models.py resolve()): id, alias or
        # config file name, whole. Any other name is answered by the loaded model there,
        # which an Open WebUI connection never sends, so it is left unmanaged.
        if not name:
            return None
        if name.lower() not in self._names:
            try:
                self._refresh()
            except AdapterError:
                return None
        return self._names.get(name.lower())

    def is_known(self, model: str) -> bool:
        return self.resolve(model) is not None

    def poll(self) -> PollResult:
        self._refresh()
        st = http_json("GET", self.url("/v1/status"))
        activity = st.get("activity", {}) if isinstance(st, dict) else {}
        in_flight = int(activity.get("in_flight") or 0)
        loading = any(self._status(m) == "loading" for m in self._models)
        return PollResult(
            True,
            busy=in_flight > 0 or loading,
            detail={"loaded": self.loaded_models(), "in_flight": in_flight},
        )

    def unload(self, force: bool) -> None:
        if force:
            self._kill_engine()
            return
        # The scheduler sends a graceful unload only once the server looked idle; a request
        # that arrived since is waited for instead of failing with 409.
        http_json(
            "POST", self.url(f"/v1/unload?wait={self.UNLOAD_WAIT_S}"), {}, timeout=self.UNLOAD_WAIT_S + 15
        )

    def _kill_engine(self) -> None:
        """PolyStrata has no way to cancel a running request, so a forced unload ends the
        engine processes (strata, strata-poly, strata-vision). The server stays up, reports
        the model unloaded, and starts the engine again with the next request."""
        port = self.cfg.port()
        server = next(
            (
                c.pid
                for c in psutil.net_connections(kind="tcp")
                if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid
            ),
            None,
        )
        if server is None:
            raise AdapterError(f"no process listens on port {port}")
        engines = [p for p in psutil.Process(server).children(recursive=True) if p.name().startswith("strata")]
        if not engines:
            # Nothing running; the plain unload is all there is to do.
            http_json("POST", self.url("/v1/unload"), {})
            return
        for p in engines:
            log.info("Force unload: terminating %s (pid %d)", p.name(), p.pid)
            p.terminate()
        _gone, alive = psutil.wait_procs(engines, timeout=10)
        for p in alive:
            p.kill()

    def load(self, model: str) -> None:
        http_json("POST", self.url("/v1/load"), {"model": model}, timeout=self.LOAD_TIMEOUT_S)

    def _config(self, model: str) -> dict:
        path = self._models.get(model, {}).get("config")
        if not path:
            return {}
        try:
            mtime = os.path.getmtime(path)
            cached = self._configs.get(path)
            if cached is None or cached[0] != mtime:
                cached = (mtime, json.loads(Path(path).read_text(encoding="utf-8-sig")))
                self._configs[path] = cached
            return cached[1] if isinstance(cached[1], dict) else {}
        except (OSError, ValueError) as e:
            log.warning("Could not read %s: %s", path, e)
            return {}

    def _key(self, model: str) -> str | None:
        cfg = self._config(model)
        args = [str(a) for a in cfg.get("args", [])]
        if not args:
            return None
        ctx = _arg(args, "--max-context", "--ctx") or "default"
        cache = _arg(args, "--expert-cache") or "auto"
        reserve = _arg(args, "--vram-reserve-mib") or "0"
        vision = "gpu" if (cfg.get("vision") or {}).get("gpu") else "cpu"
        return f"{model}|ctx={ctx}|experts={cache}|reserve={reserve}|vision={vision}"

    def estimate(self, model: str) -> int | None:
        key = self._key(model)
        if key and key in self._measured:
            return self._measured[key]
        cfg = self._config(model)
        args = [str(a) for a in cfg.get("args", [])]
        # strata-poly takes --model; the Strata engine (Qwen3.8 packs) takes --native.
        path = _arg(args, "--model", "--native")
        if not path:
            return self.WHOLE_CARD
        if not os.path.isabs(path):
            path = os.path.join(cfg.get("cwd") or os.path.dirname(self._models[model]["config"]), path)
        ctx = _arg(args, "--max-context", "--ctx")
        vision = cfg.get("vision") or {}
        try:
            est = gguf.estimate(
                path,
                int(ctx) if ctx and ctx.isdigit() else None,
                mmproj=vision.get("mmproj") if vision.get("gpu") else None,
            )
        except (OSError, gguf.GGUFError, ValueError) as e:
            log.warning("Could not estimate %s (asking for the whole card): %s", model, e)
            return self.WHOLE_CARD
        log.info(
            "Estimated %s: weights %.2f GB + KV %.2f GB + overhead %.2f GB (expert cache takes free VRAM)",
            model, est.weights / 2**30, est.kv_cache / 2**30, est.overhead / 2**30,
        )
        return est.total


ADAPTERS = {
    "llamacpp": LlamaAdapter,
    "polystrata": PolyStrataAdapter,
    "comfyui": ComfyAdapter,
    "invokeai": InvokeAdapter,
    "forge": ForgeAdapter,
    "generic": GenericAdapter,
}


def make_adapter(cfg: ServiceConfig) -> Adapter:
    return ADAPTERS.get(cfg.kind, GenericAdapter)(cfg)
