"""Client for the VRAM Orchestrator API. Standard library only, so it can be imported by
any tool's Python environment.

If the orchestrator is not running, every call fails open: the tool loads as if no
orchestrator existed.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request

URL = os.environ.get("VRAM_ORCH_URL", "http://127.0.0.1:9555").rstrip("/")

log = logging.getLogger("vram_orchestrator")


def service_id(default: str) -> str:
    """The orchestrator sets VRAM_ORCH_SERVICE for processes it launches."""
    return os.environ.get("VRAM_ORCH_SERVICE", default)


def _post(path: str, payload: dict, timeout: float = 5.0) -> dict | None:
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError):
        return None


# Whether the last request went through the orchestrator. Logged only when it changes, so the
# tool's log says once that loads are gated (or not) instead of once per request.
_state: str | None = None


def _set_state(state: str, message: str) -> None:
    global _state
    if state != _state:
        _state = state
        (log.info if state == "gated" else log.warning)("[vram-orchestrator] %s", message)


def acquire(service: str, model: str, nbytes: int, check_abort=None) -> None:
    """Block until the orchestrator allows loading `nbytes` of VRAM.

    check_abort: optional callable, invoked while waiting; raise from it to cancel.
    """
    started = time.monotonic()
    while True:
        resp = _post("/v1/request", {"service": service, "model": model, "bytes": int(nbytes)})
        if resp is None:
            _set_state("unreachable", f"orchestrator unreachable at {URL}; model loads are NOT gated")
            return
        status = resp.get("status")
        if status == "error":  # it should gate this, and cannot (the reason is in its message)
            _set_state("error", f"the orchestrator cannot gate {service!r}: {resp.get('message', '')}; "
                                "model loads are NOT gated")
            return
        if status == "unmanaged":
            _set_state(
                "unmanaged",
                f"the orchestrator does not manage {service!r} ({resp.get('message', '')}); model loads are NOT gated",
            )
            return
        _set_state("gated", f"model loads are gated by the orchestrator at {URL}")
        if status != "wait":
            log.debug("[vram-orchestrator] %s: granted after %.0fs", model, time.monotonic() - started)
            return
        log.debug(
            "[vram-orchestrator] %s waiting for GPU memory (queue position %s): %s",
            model,
            resp.get("position"),
            resp.get("message", ""),
        )
        if check_abort is not None:
            check_abort()
        time.sleep(float(resp.get("retry_after", 1.0)))


def loaded(service: str) -> None:
    _post("/v1/loaded", {"service": service}, timeout=2.0)


def activity(service: str) -> None:
    _post("/v1/activity", {"service": service}, timeout=2.0)


def release(service: str) -> None:
    _post("/v1/release", {"service": service}, timeout=2.0)
