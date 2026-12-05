"""Local HTTP API used by the plugins.

POST /v1/request   {service, model, bytes?}  -> {status: granted|wait|unmanaged, retry_after, position, message}
POST /v1/loaded    {service}                 the granted load finished
POST /v1/activity  {service}                 the service did some work (resets its idle timer)
POST /v1/release   {service}                 the service is done and unloading on its own
GET  /v1/status                              full state, for debugging

Only the plugins call it (from Python, never from a browser), so requests that look like they come
from a web page are refused: a cross-site page could otherwise make the tools unload their models
(POST with a text/plain body needs no CORS preflight), or read /v1/status through DNS rebinding.
- POST bodies must be Content-Type: application/json (which a page can only send after a CORS
  preflight this server never answers), a JSON object, and at most MAX_BODY bytes.
- Any request carrying an Origin header (browsers add it; urllib does not) is refused.
- While bound to loopback, the Host header must name a loopback address.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .orchestrator import Orchestrator

log = logging.getLogger(__name__)

MAX_BODY = 64 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _host_name(header: str) -> str:
    """The name part of a Host header: "localhost:9555" -> "localhost", "[::1]:9555" -> "::1"."""
    header = header.strip().lower()
    if header.startswith("["):
        return header[1:].split("]", 1)[0]
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def refusal(method: str, headers, bound_to_loopback: bool) -> str | None:
    """Why a request is refused, or None to serve it."""
    if headers.get("Origin") is not None:
        return "requests from web pages are not accepted"
    if bound_to_loopback and _host_name(headers.get("Host") or "") not in LOOPBACK_HOSTS:
        return "unexpected Host header"
    if method == "POST":
        ctype = (headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            return "Content-Type must be application/json"
    return None


def serve(orch: Orchestrator, host: str, port: int) -> ThreadingHTTPServer:
    loopback = host in LOOPBACK_HOSTS or host.startswith("127.")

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

        def _refused(self, method: str) -> bool:
            reason = refusal(method, self.headers, loopback)
            if reason:
                log.warning("api: refused %s %s: %s", method, self.path, reason)
                self._send(403, {"error": reason})
                return True
            return False

        def do_GET(self):
            if self._refused("GET"):
                return
            if self.path.rstrip("/") == "/v1/status":
                self._send(200, orch.status())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self._refused("POST"):
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= MAX_BODY:
                    raise ValueError("body too large")
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict) or not isinstance(data.get("service"), str):
                    raise ValueError("no service")
                service = data["service"]
                nbytes = data.get("bytes")
                nbytes = int(nbytes) if nbytes not in (None, "") else None
                if nbytes is not None and nbytes < 0:
                    raise ValueError("negative bytes")
            except (ValueError, TypeError):
                self._send(400, {"error": "expected a JSON object with 'service' (and optional 'model', 'bytes')"})
                return
            path = self.path.rstrip("/")
            if path == "/v1/request":
                decision = orch.request(service, str(data.get("model") or ""), nbytes or None)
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
