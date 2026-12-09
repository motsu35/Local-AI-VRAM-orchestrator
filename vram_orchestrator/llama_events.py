"""Following a llama-server router's event stream (GET /models/sse) for the memory each model
uses: when a model finishes loading, its instance reports per device how many bytes hold its
weights ("model"), its context (the KV cache) and its compute buffers, and the router passes the
report on in a status_change event. That is the only time it is told, so the orchestrator follows
the stream all along and keeps each model's last report (Performance → Memory).

A llama.cpp too old for the stream (404) is not asked again. A connection that drops is made again
after a pause; the router replays its last event to a new client.
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
from collections.abc import Callable
from urllib.parse import urlparse

from .background import background

log = logging.getLogger(__name__)

READ_TIMEOUT = 300.0  # seconds without an event before the connection is made again
RETRY = 5.0


class RouterEvents:
    def __init__(self, url: str, headers: Callable[[], dict[str, str]]):
        """`url`: the router's /models/sse; `headers`: the service's API key (adapters.auth_headers)."""
        self.url = url
        self.headers = headers
        self.unsupported = False  # this llama.cpp has no event stream
        self._memory: dict[str, dict] = {}  # model -> {"n_ctx": ..., "devices": [...]}
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._thread: threading.Thread | None = None
        self._conn: http.client.HTTPConnection | None = None

    def ensure_running(self) -> None:
        """Follow the stream (called while the router answers)."""
        if self.unsupported or self._closed.is_set() or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = background(self._run, name="llama-events")

    def memory(self, model: str) -> dict | None:
        with self._lock:
            return self._memory.get(model)

    def close(self) -> None:
        self._closed.set()
        conn = self._conn
        if conn is not None and conn.sock is not None:
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)  # unblocks the read
            except OSError:
                pass

    # ----- the stream -------------------------------------------------------------------------

    def _run(self) -> None:
        u = urlparse(self.url)
        while not self._closed.is_set():
            conn = http.client.HTTPConnection(u.hostname, u.port, timeout=READ_TIMEOUT)
            self._conn = conn
            try:
                conn.request("GET", u.path or "/", headers={"Accept": "text/event-stream", **self.headers()})
                resp = conn.getresponse()
                if resp.status == 404:
                    log.info("llama.cpp at %s has no event stream: no memory reports", self.url)
                    self.unsupported = True
                    return
                if resp.status != 200:
                    raise OSError(f"HTTP {resp.status}")
                data: list[str] = []
                for raw in resp:
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif not line and data:
                        self.take("\n".join(data))
                        data = []
            except (OSError, http.client.HTTPException) as e:
                if not self._closed.is_set():
                    log.debug("llama.cpp event stream at %s: %s", self.url, e)
            finally:
                conn.close()
                self._conn = None
            self._closed.wait(RETRY)

    def take(self, text: str) -> None:
        """One event's JSON: {"model", "event", "data": {"status", "memory"?}}."""
        try:
            event = json.loads(text)
        except ValueError:
            return
        if not isinstance(event, dict) or event.get("event") != "status_change":
            return
        model, data = event.get("model"), event.get("data") or {}
        if not isinstance(model, str) or not isinstance(data, dict):
            return
        with self._lock:
            if isinstance(data.get("memory"), dict):
                self._memory[model] = data["memory"]
            elif data.get("status") == "unloaded":
                self._memory.pop(model, None)
