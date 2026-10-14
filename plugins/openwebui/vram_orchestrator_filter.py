"""
title: VRAM Orchestrator gate
description: Waits for the VRAM Orchestrator to approve loading a llama.cpp model before the request is sent.
version: 0.1.0
requirements:
"""

# Install: Open WebUI > Admin Panel > Functions > "+" (or Import), paste this file, save,
# then enable it and mark it Global so it runs for every model. Models that llama.cpp
# does not serve are passed through untouched.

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
        service: str = Field(default="llama", description="Service ID of llama.cpp in the orchestrator.")
        connection_prefix: str = Field(
            default="", description="Prefix ID of the llama.cpp connection in Open WebUI, if you set one."
        )
        max_wait_seconds: int = Field(default=1800, description="Give up waiting after this long and send anyway.")

    def __init__(self):
        self.valves = self.Valves()

    def _model_id(self, body: dict, model: dict | None) -> str:
        model = model or {}
        model_id = (
            (model.get("info") or {}).get("base_model_id")  # workspace model built on a base model
            or (model.get("openai") or {}).get("id")
            or body.get("model", "")
        )
        prefix = self.valves.connection_prefix
        if prefix and model_id.startswith(prefix + "."):
            model_id = model_id[len(prefix) + 1 :]
        return model_id

    async def inlet(self, body: dict, __event_emitter__=None, __model__: dict | None = None) -> dict:
        model_id = self._model_id(body, __model__)
        url = self.valves.orchestrator_url.rstrip("/") + "/v1/request"
        payload = {"service": self.valves.service, "model": model_id}
        started = time.monotonic()
        waited = False
        while True:
            resp = await asyncio.to_thread(_post, url, payload)
            status = (resp or {}).get("status")
            if resp is None or status != "wait":
                break  # granted, unmanaged, or orchestrator not running: send as usual
            if time.monotonic() - started > self.valves.max_wait_seconds:
                break
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Waiting for GPU memory (queue position {resp.get('position')}): "
                            f"{resp.get('message', '')}",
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

    async def outlet(self, body: dict) -> dict:
        url = self.valves.orchestrator_url.rstrip("/") + "/v1/activity"
        await asyncio.to_thread(_post, url, {"service": self.valves.service}, 2.0)
        return body
