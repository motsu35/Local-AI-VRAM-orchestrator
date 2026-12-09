"""Per-tool HTTP adapters: busy state, unloading, and (for llama.cpp / PolyStrata) model listing/loading."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from . import gguf
from .background import background
from .config import STATE_DIR, ServiceConfig, ServiceKind, arg_value
from .llama_events import RouterEvents

log = logging.getLogger(__name__)


class AdapterError(Exception):
    pass


def http_json(method: str, url: str, body: dict | None = None, timeout: float = 3.0,
              headers: dict[str, str] | None = None):
    """A JSON call. Calls to a service go through service_json (or Adapter.http_json), which add
    the service's API key; `headers` never appear in an error message."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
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


def _first_key(value) -> str:
    """The first key of a list of them: a comma-separated string, or a list."""
    keys = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    return next((str(k).strip() for k in keys if str(k).strip()), "")


def _key_from_file(path: Path | None) -> str:
    """The first key in a keys file (one per line; # starts a comment)."""
    if path is None:
        return ""
    try:
        lines = path.read_text().splitlines()
    except OSError as e:
        log.warning("Cannot read the API key file %s: %s", path, e)
        return ""
    return next((line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")), "")


def _env(cfg: ServiceConfig, name: str) -> str:
    """An environment variable as the service sees it: its own settings, else inherited."""
    return cfg.resolved_env().get(name, "")


def _env_path(cfg: ServiceConfig, name: str) -> Path | None:
    value = _env(cfg, name)
    return cfg.resolve_path(value) if value else None


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


class Adapter:
    # True when the tool itself postpones an unload until its current job finishes.
    defers_unload = False

    def __init__(self, cfg: ServiceConfig):
        self.cfg = cfg

    def url(self, path: str) -> str:
        return self.cfg.url.rstrip("/") + path

    @classmethod
    def auth_headers(cls, cfg: ServiceConfig) -> dict[str, str]:
        """What the orchestrator's own calls to the service must send to be let in: the API key
        the service was started with, found the way the tool finds it ({}: none)."""
        return {}

    def close(self) -> None:
        """The orchestrator no longer uses this adapter (service removed or changed, or quitting)."""

    def http_json(self, method: str, url: str, body: dict | None = None, timeout: float = 3.0):
        """http_json, with the service's API key."""
        return http_json(method, url, body, timeout, self.auth_headers(self.cfg))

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

    def model_name(self, requested: str, result: PollResult) -> str:
        """The name of the model the service works with, for the performance view.
        `requested` is the largest load a plugin asked for during the current job."""
        return requested


class GenericAdapter(Adapter):
    pass


class ComfyAdapter(Adapter):
    defers_unload = True  # /free is applied by the prompt worker between prompts

    def poll(self) -> PollResult:
        q = self.http_json("GET", self.url("/queue"))
        running = len(q.get("queue_running", []))
        pending = len(q.get("queue_pending", []))
        return PollResult(True, busy=running > 0, detail={"running": running, "pending": pending})

    def unload(self, force: bool) -> None:
        if force:
            self.http_json("POST", self.url("/interrupt"), {})
        self.http_json("POST", self.url("/free"), {"unload_models": True, "free_memory": True})


class InvokeAdapter(Adapter):
    def __init__(self, cfg: ServiceConfig):
        super().__init__(cfg)
        self._names: dict[str, str] = {}

    def model_name(self, requested: str, result: PollResult) -> str:
        # The plugin names a load by the model cache key: "<model key>[:<submodel>]".
        key = requested.split(":", 1)[0]
        if not key:
            return requested
        if key not in self._names:
            try:
                info = self.http_json("GET", self.url(f"/api/v2/models/i/{urllib.parse.quote(key)}"))
                self._names[key] = str(info.get("name") or requested) if isinstance(info, dict) else requested
            except AdapterError:
                return requested
        return self._names[key]

    def poll(self) -> PollResult:
        st = self.http_json("GET", self.url("/api/v1/queue/default/status"))
        q = st.get("queue", {})
        return PollResult(
            True,
            busy=q.get("in_progress", 0) > 0,
            detail={"in_progress": q.get("in_progress", 0), "pending": q.get("pending", 0)},
        )

    def unload(self, force: bool) -> None:
        if force:
            current = self.http_json("GET", self.url("/api/v1/queue/default/current"))
            if isinstance(current, dict) and current.get("item_id") is not None:
                self.http_json("PUT", self.url(f"/api/v1/queue/default/i/{current['item_id']}/cancel"))
        self.http_json("POST", self.url("/api/v2/models/empty_model_cache"))
        if force:
            # Models still locked by the cancelled job are skipped; sweep again once it stops.
            def retry():
                time.sleep(3)
                try:
                    self.http_json("POST", self.url("/api/v2/models/empty_model_cache"))
                except AdapterError as e:
                    log.warning("InvokeAI second cache sweep failed: %s", e)

            background(retry, name="invokeai-sweep")


class ForgeAdapter(Adapter):
    """Talks to the routes added by plugins/forge/vram-orchestrator."""

    @classmethod
    def auth_headers(cls, cfg: ServiceConfig) -> dict[str, str]:
        """--api-auth user:password[,user2:password2]: HTTP basic auth, with the first pair."""
        pair = _first_key(cfg.arg("--api-auth"))
        if ":" not in pair:
            return {}
        return {"Authorization": "Basic " + base64.b64encode(pair.encode()).decode()}

    def poll(self) -> PollResult:
        st = self.http_json("GET", self.url("/vram-orchestrator/status"))
        return PollResult(True, busy=bool(st.get("busy")), detail=st)

    def unload(self, force: bool) -> None:
        self.http_json("POST", self.url("/vram-orchestrator/unload"), {"force": force})

    def model_name(self, requested: str, result: PollResult) -> str:
        return str(result.detail.get("model") or "") or requested


def _slot_context(slot: dict) -> int:
    """Tokens in a llama.cpp slot's context: the prompt plus what it generated so far."""
    nxt = slot.get("next_token")
    if isinstance(nxt, list):
        nxt = nxt[0] if nxt else {}
    decoded = (nxt or {}).get("n_decoded", 0) if isinstance(nxt, dict) else 0
    return int(slot.get("n_prompt_tokens") or 0) + int(decoded or 0)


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
        self._estimates_logged: dict[str, int] = {}

    def _log_estimate(self, model: str, total: int, text: str, level: int = logging.INFO) -> None:
        """Log an estimate once, not on every retry of a waiting request."""
        if self._estimates_logged.get(model) != total:
            self._estimates_logged[model] = total
            log.log(level, "%s", text)

    def model_name(self, requested: str, result: PollResult) -> str:
        loaded = [m for m in self._models if self._status(m) in ("loaded", "loading")]
        return loaded[0] if loaded else requested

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
        """The model id a request's `model` names, or None if this server does not serve it.
        Raises AdapterError when the server does not answer (its models cannot be known)."""
        if name not in self._models:
            self._refresh()
        return name if name in self._models else None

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

    @classmethod
    def auth_headers(cls, cfg: ServiceConfig) -> dict[str, str]:
        """llama-server's key: --api-key (a list: the first), --api-key-file, or the same through
        $LLAMA_API_KEY / $LLAMA_ARG_API_KEY_FILE."""
        return _bearer(
            _first_key(cfg.arg("--api-key"))
            or _key_from_file(cfg.path_arg("--api-key-file"))
            or _first_key(_env(cfg, "LLAMA_API_KEY"))
            or _key_from_file(_env_path(cfg, "LLAMA_ARG_API_KEY_FILE"))
        )

    MEASURED_PATH = STATE_DIR / "llama_measured.json"

    def __init__(self, cfg: ServiceConfig):
        super().__init__(cfg)
        # Each model's memory as llama.cpp reports it when it loads (llama_events.py).
        self.events = RouterEvents(self.url("/models/sse"), lambda: self.auth_headers(self.cfg))

    def close(self) -> None:
        self.events.close()

    def memory_reported(self, model: str) -> dict | None:
        """{"n_ctx", "devices": [{"kind", "name", "model", "context", "compute", ...}]} as llama.cpp
        reported it when `model` loaded (None: not reported to this orchestrator)."""
        return self.events.memory(model)

    def model_args(self, model: str) -> list[str]:
        """The arguments the router starts `model` with, if it has said."""
        return [str(a) for a in self._models.get(model, {}).get("status", {}).get("args", [])]

    def _refresh(self) -> None:
        data = self.http_json("GET", self.url("/models"))
        self._models = {m["id"]: m for m in data.get("data", [])}

    def _status(self, model: str) -> str:
        return self._models.get(model, {}).get("status", {}).get("value", "unknown")

    def poll(self) -> PollResult:
        self._refresh()
        self.events.ensure_running()  # it answers: follow its events
        busy = False
        detail: dict = {"loaded": self.loaded_models()}
        for model in self.loaded_models():
            if self._status(model) == "loading":
                busy = True
                continue
            try:
                slots = self.http_json("GET", self.url(f"/slots?model={urllib.parse.quote(model)}&autoload=false"))
            except AdapterError:
                continue
            if not isinstance(slots, list):
                continue
            working = [s for s in slots if isinstance(s, dict) and s.get("is_processing")]
            if working:
                busy = True
                used = max(_slot_context(s) for s in working)
                detail["ctx"] = used
                detail["n_ctx"] = working[0].get("n_ctx")
            elif slots and isinstance(slots[0], dict) and slots[0].get("n_ctx"):
                detail["n_ctx"] = slots[0]["n_ctx"]
        return PollResult(True, busy=busy, detail=detail)

    def unload(self, force: bool) -> None:
        # Graceful vs. forced is decided by the scheduler (it waits for idle slots first).
        for model in self.loaded_models():
            self.http_json("POST", self.url("/models/unload"), {"model": model})

    def load(self, model: str) -> None:
        self.http_json("POST", self.url("/models/load"), {"model": model}, timeout=10)

    def model_file(self, model: str) -> str | None:
        """The --model path the router starts `model` with, if it has said."""
        return arg_value(self._models.get(model, {}).get("status", {}).get("args", []), "--model", "-m")

    def models_on_disk(self) -> list[str]:
        """The models whose weights are there: downloads in the router's cache, and models whose
        --model file exists. The router also lists every --models-preset section, even one whose
        model file is gone (no --model at all), so models() alone cannot tell."""
        self.models()  # fetch the list if it was never fetched
        out = []
        for name, entry in self._models.items():
            path = self.model_file(name)
            if entry.get("source") == "cache" or (path and os.path.isfile(os.path.expanduser(path))):
                out.append(name)
        return sorted(out)

    def _key(self, model: str) -> str | None:
        args = self._models.get(model, {}).get("status", {}).get("args", [])
        if not args:
            return None
        ctx = arg_value(args, "--ctx-size", "-c") or "default"
        ctk = arg_value(args, "--cache-type-k", "-ctk") or "f16"
        ctv = arg_value(args, "--cache-type-v", "-ctv") or "f16"
        return f"{model}|ctx={ctx}|k={ctk}|v={ctv}"

    def estimate(self, model: str) -> int | None:
        key = self._key(model)
        if key and key in self._measured:
            return self._measured[key]
        args = self._models.get(model, {}).get("status", {}).get("args", [])
        path = arg_value(args, "--model", "-m")
        if not path:
            return None
        ctx = arg_value(args, "--ctx-size", "-c")
        try:
            est = gguf.estimate(
                path,
                int(ctx) if ctx else None,
                arg_value(args, "--cache-type-k", "-ctk") or "f16",
                arg_value(args, "--cache-type-v", "-ctv") or "f16",
                arg_value(args, "--mmproj", "-mm"),
            )
        except (OSError, gguf.GGUFError, ValueError) as e:
            self._log_estimate(model, -1, f"Could not estimate {model}: {e}", logging.WARNING)
            return None
        self._log_estimate(
            model,
            est.total,
            f"Estimated {model}: weights {est.weights / 2**30:.2f} GB + KV {est.kv_cache / 2**30:.2f} GB"
            f" + overhead {est.overhead / 2**30:.2f} GB",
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

    @classmethod
    def auth_headers(cls, cfg: ServiceConfig) -> dict[str, str]:
        """PolyStrata's key: --api-key (also $STRATA_API_KEY), else "api_key" in the config it starts
        with (a comma-separated string or a list: the first)."""
        key = _first_key(cfg.arg("--api-key")) or _first_key(_env(cfg, "STRATA_API_KEY"))
        if not key and (start := cfg.path_arg("--config")) is not None:
            try:
                key = _first_key(json.loads(start.read_text()).get("api_key"))
            except (OSError, ValueError, AttributeError):
                pass
        return _bearer(key)

    def current_entry(self) -> dict | None:
        """The model PolyStrata has now (loaded or, with --lazy, not yet), asked afresh: its
        /api/models entry (id, config file, ...). Raises AdapterError when it does not answer."""
        self._refresh()
        return next((e for e in self._models.values() if e.get("current")), None)

    def _refresh(self) -> None:
        data = self.http_json("GET", self.url("/api/models"), timeout=10)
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
            self._refresh()  # AdapterError: the server does not answer
        return self._names.get(name.lower())

    def is_known(self, model: str) -> bool:
        try:
            return self.resolve(model) is not None
        except AdapterError:
            return False

    def poll(self) -> PollResult:
        self._refresh()
        st = self.http_json("GET", self.url("/v1/status"))
        activity = st.get("activity", {}) if isinstance(st, dict) else {}
        in_flight = int(activity.get("in_flight") or 0)
        loading = any(self._status(m) == "loading" for m in self._models)
        detail = {"loaded": self.loaded_models(), "in_flight": in_flight}
        # The profile's --max-context, until PolyStrata's output names the window size.
        for model in detail["loaded"]:
            ctx = arg_value([str(a) for a in self._config(model).get("args", [])], "--max-context", "--ctx")
            if ctx and ctx.isdigit():
                detail["n_ctx"] = int(ctx)
        return PollResult(True, busy=in_flight > 0 or loading, detail=detail)

    def unload(self, force: bool) -> None:
        if force:
            self._kill_engine()
            return
        # The scheduler sends a graceful unload only once the server looked idle; a request
        # that arrived since is waited for instead of failing with 409.
        self.http_json(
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
            self.http_json("POST", self.url("/v1/unload"), {})
            return
        for p in engines:
            log.info("Force unload: terminating %s (pid %d)", p.name(), p.pid)
            p.terminate()
        _gone, alive = psutil.wait_procs(engines, timeout=10)
        for p in alive:
            p.kill()

    def load(self, model: str) -> None:
        self.http_json("POST", self.url("/v1/load"), {"model": model}, timeout=self.LOAD_TIMEOUT_S)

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
        ctx = arg_value(args, "--max-context", "--ctx") or "default"
        cache = arg_value(args, "--expert-cache") or "auto"
        reserve = arg_value(args, "--vram-reserve-mib") or "0"
        vision = "gpu" if (cfg.get("vision") or {}).get("gpu") else "cpu"
        return f"{model}|ctx={ctx}|experts={cache}|reserve={reserve}|vision={vision}"

    def estimate(self, model: str) -> int | None:
        key = self._key(model)
        if key and key in self._measured:
            return self._measured[key]
        cfg = self._config(model)
        args = [str(a) for a in cfg.get("args", [])]
        # strata-poly takes --model; the Strata engine (Qwen3.8 packs) takes --native.
        path = arg_value(args, "--model", "--native")
        if not path:
            return self.WHOLE_CARD
        if not os.path.isabs(path):
            path = os.path.join(cfg.get("cwd") or os.path.dirname(self._models[model]["config"]), path)
        ctx = arg_value(args, "--max-context", "--ctx")
        vision = cfg.get("vision") or {}
        try:
            est = gguf.estimate(
                path,
                int(ctx) if ctx and ctx.isdigit() else None,
                mmproj=vision.get("mmproj") if vision.get("gpu") else None,
            )
        except (OSError, gguf.GGUFError, ValueError) as e:
            self._log_estimate(model, -1, f"Could not estimate {model} (asking for the whole card): {e}", logging.WARNING)
            return self.WHOLE_CARD
        self._log_estimate(
            model,
            est.total,
            f"Estimated {model}: weights {est.weights / 2**30:.2f} GB + KV {est.kv_cache / 2**30:.2f} GB"
            f" + overhead {est.overhead / 2**30:.2f} GB (expert cache takes free VRAM)",
        )
        return est.total


ADAPTERS = {
    ServiceKind.LLAMACPP: LlamaAdapter,
    ServiceKind.POLYSTRATA: PolyStrataAdapter,
    ServiceKind.COMFYUI: ComfyAdapter,
    ServiceKind.INVOKEAI: InvokeAdapter,
    ServiceKind.FORGE: ForgeAdapter,
    ServiceKind.GENERIC: GenericAdapter,
}


def make_adapter(cfg: ServiceConfig) -> Adapter:
    return ADAPTERS.get(cfg.kind, GenericAdapter)(cfg)


def auth_headers(cfg: ServiceConfig) -> dict[str, str]:
    """The headers the service's API key needs (its kind's Adapter.auth_headers)."""
    return ADAPTERS.get(cfg.kind, GenericAdapter).auth_headers(cfg)


def service_json(cfg: ServiceConfig, method: str, url: str, body: dict | None = None, timeout: float = 3.0):
    """A call to a service from outside its adapter (presets, benchmarks): with its API key."""
    return http_json(method, url, body, timeout, auth_headers(cfg))
