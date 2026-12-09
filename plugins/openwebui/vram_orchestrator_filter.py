"""
title: VRAM Orchestrator gate
description: Waits for the VRAM Orchestrator to approve loading a llama.cpp / PolyStrata model before the request is sent.
version: 0.3.1
requirements:
"""

# Install: Open WebUI > Admin Panel > Functions > "+" (or Import), paste this file, save,
# then enable it and mark it Global so it runs for every model. Models that none of the
# listed services serve are passed through untouched.

import asyncio
import json
import time
import urllib.error
import urllib.request

from pydantic import BaseModel, Field


def _post(url: str, payload: dict, timeout: float = 5.0):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None


class Filter:
    class Valves(BaseModel):
        priority: int = Field(default=0, description="Filter order (lower runs first).")
        orchestrator_url: str = Field(default="http://127.0.0.1:9555", description="VRAM Orchestrator API.")
        service: str = Field(
            default="llama,polystrata",
            description="Orchestrator service IDs to ask, comma-separated; the first one that serves the model gates it.",
        )
        connection_prefix: str = Field(
            default="", description="Prefix IDs of those connections in Open WebUI, comma-separated, if you set any."
        )
        max_wait_seconds: int = Field(default=1800, description="Give up waiting after this long and send anyway.")

    def __init__(self):
        self.valves = self.Valves()
        self._service_of: dict[str, str] = {}  # model id -> the service that gated it last

    def _services(self) -> list[str]:
        return [s.strip() for s in self.valves.service.split(",") if s.strip()]

    def _model_id(self, body: dict, model: dict | None) -> str:
        model = model or {}
        model_id = (
            (model.get("info") or {}).get("base_model_id")  # workspace model built on a base model
            or (model.get("openai") or {}).get("id")
            or body.get("model", "")
        )
        for prefix in (p.strip() for p in self.valves.connection_prefix.split(",")):
            if prefix and model_id.startswith(prefix + "."):
                return model_id[len(prefix) + 1 :]
        return model_id

    async def inlet(self, body: dict, __event_emitter__=None, __model__: dict | None = None) -> dict:
        model_id = self._model_id(body, __model__)
        url = self.valves.orchestrator_url.rstrip("/") + "/v1/request"
        services = self._services()
        if self._service_of.get(model_id) in services:  # ask the one that served it last first
            services.remove(self._service_of[model_id])
            services.insert(0, self._service_of[model_id])
        started = time.monotonic()
        waited = False
        while True:
            resp = None
            errors = []  # services that should gate the model and cannot: said if no other takes it
            for service in services:
                resp = await asyncio.to_thread(_post, url, {"service": service, "model": model_id})
                if resp is None:
                    break  # orchestrator not running
                status = resp.get("status")
                if status == "error":
                    errors.append(resp.get("message", ""))
                    continue  # it may be another service's model: ask the next one
                if status != "unmanaged":
                    self._service_of[model_id] = service
                    services = [service]  # keep polling the service that claimed it
                    break
            status = (resp or {}).get("status")
            if resp is None or (status in ("unmanaged", "error") and errors):
                # Not gated: say so in the chat (the request still goes, as without an orchestrator),
                # so a model that fails to load is not a mystery.
                why = (f"VRAM Orchestrator not reachable at {self.valves.orchestrator_url}" if resp is None
                       else "VRAM Orchestrator could not gate this request: " + "; ".join(dict.fromkeys(errors)))
                if __event_emitter__:
                    await __event_emitter__({"type": "status", "data": {"description": why, "done": True}})
                break
            if status != "wait":
                break  # granted, or no service serves this model: send as usual
            if time.monotonic() - started > self.valves.max_wait_seconds:
                break
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": (f"Waiting for GPU memory (queue position {resp.get('position')}): "
                                            if resp.get("position") else "Waiting: ") + resp.get("message", ""),
                            "done": False,
                        },
                    }
                )
            waited = True
            await asyncio.sleep(float(resp.get("retry_after", 1.0)))
        if waited and __event_emitter__:
            await __event_emitter__(
                {"type": "status", "data": {"description": "GPU memory ready, loading model", "done": True}}
            )
        return body

    async def outlet(self, body: dict, __model__: dict | None = None) -> dict:
        service = self._service_of.get(self._model_id(body, __model__))
        if service:
            url = self.valves.orchestrator_url.rstrip("/") + "/v1/activity"
            await asyncio.to_thread(_post, url, {"service": service}, 2.0)
        return body
