"""Local HTTP API used by the plugins.

POST /v1/request   {service, model, bytes?}  -> {status: granted|wait|unmanaged, retry_after, position, message}
POST /v1/loaded    {service}                 the granted load finished
POST /v1/activity  {service}                 the service did some work (resets its idle timer)
POST /v1/release   {service}                 the service is done and unloading on its own
GET  /v1/status                              full state, for debugging
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .orchestrator import Orchestrator

log = logging.getLogger(__name__)


def serve(orch: Orchestrator, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # route through logging instead of stderr
            log.debug("api: " + fmt, *args)

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/status":
                self._send(200, orch.status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length") or 0)
                data = json.loads(self.rfile.read(length) or b"{}")
                service = str(data["service"])
            except (ValueError, KeyError):
                self._send(400, {"error": "expected JSON body with 'service'"})
                return
            path = self.path.rstrip("/")
            if path == "/v1/request":
                nbytes = data.get("bytes")
                decision = orch.request(service, str(data.get("model") or ""), int(nbytes) if nbytes else None)
                self._send(200, asdict(decision))
            elif path == "/v1/loaded":
                orch.loaded(service)
                self._send(200, {"ok": True})
            elif path == "/v1/activity":
                orch.activity(service)
                self._send(200, {"ok": True})
            elif path == "/v1/release":
                orch.release(service)
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="api", daemon=True).start()
    log.info("API listening on http://%s:%d", host, port)
    return server
