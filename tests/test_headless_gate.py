"""The gate, where a headless orchestrator had it fail silently: a request it should gate but
cannot (the tool does not list its models: down, or refusing it, e.g. an API key) is an "error"
said in the tray, the Open WebUI chat and the plugin's log; the plugins in the services it starts
are told where its API is."""

import asyncio
import importlib.util
import json
import logging
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

REPO = Path(__file__).resolve().parent.parent


def test_a_request_that_cannot_be_gated_is_an_error_said_once():
    from vram_orchestrator.orchestrator import Orchestrator

    cfg = Config(general=GlobalConfig(api_port=0), services=[
        ServiceConfig("llama", "llama.cpp", "llamacpp", "llama-server", url="http://127.0.0.1:1")])
    orch = Orchestrator(cfg)
    try:
        orch.drain_events()
        first = orch.request("llama", "Qwen", None)
        again = orch.request("llama", "Qwen", None)
        assert first.status == again.status == "error"
        assert "llama.cpp did not say which models it serves" in first.message and "not gated" in first.message
        events = [e.message for e in orch.drain_events()]
        assert len(events) == 1 and events[0] == first.message  # one notification, not one per request
    finally:
        orch.shutdown()


def test_services_are_told_where_the_plugin_api_is(tmp_path, monkeypatch):
    from vram_orchestrator import processes

    assert GlobalConfig(api_host="0.0.0.0", api_port=9600).api_url() == "http://127.0.0.1:9600"
    assert GlobalConfig(api_host="192.0.2.10").api_url() == "http://192.0.2.10:9555"
    assert GlobalConfig(api_host="::1").api_url() == "http://[::1]:9555"
    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    out = tmp_path / "env.txt"
    proc = processes.ManagedProcess(ServiceConfig("x", "X", "generic", f"sh -c 'echo $VRAM_ORCH_URL > {out}'"))
    proc.api_url = "http://127.0.0.1:9600"
    proc.start()
    proc.proc.wait(10)
    assert out.read_text().strip() == "http://127.0.0.1:9600"


# ----- the plugins ----------------------------------------------------------------------------------


class Answer(BaseHTTPRequestHandler):
    reply: dict = {}

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps(self.reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def api():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def load_filter():
    """The Open WebUI filter, with a stand-in for pydantic (Open WebUI has the real one)."""
    fake = types.ModuleType("pydantic")

    class BaseModel:
        pass

    fake.BaseModel = BaseModel
    fake.Field = lambda default=None, **_: default
    sys.modules.setdefault("pydantic", fake)
    spec = importlib.util.spec_from_file_location("owui_filter", REPO / "plugins/openwebui/vram_orchestrator_filter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Filter()


def run_inlet(flt, url):
    said = []

    async def emit(event):
        said.append(event["data"]["description"])

    flt.valves.orchestrator_url = url
    asyncio.run(flt.inlet({"model": "Qwen"}, emit))
    return said


def test_filter_says_when_the_request_is_not_gated(api):
    flt = load_filter()
    assert run_inlet(flt, "http://127.0.0.1:1") == ["VRAM Orchestrator not reachable at http://127.0.0.1:1"]
    Answer.reply = {"status": "error", "message": "llama.cpp did not say which models it serves (HTTP 401)"}
    assert run_inlet(flt, api) == ["VRAM Orchestrator could not gate this request: llama.cpp did not say which "
                                   "models it serves (HTTP 401)"]
    Answer.reply = {"status": "granted"}
    assert run_inlet(flt, api) == []


def test_plugin_client_logs_an_error_as_not_gated(api, monkeypatch, caplog):
    sys.path.insert(0, str(REPO / "plugins" / "common"))
    try:
        import vram_orch_client as client
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(client, "URL", api)
    monkeypatch.setattr(client, "_state", None)
    Answer.reply = {"status": "error", "message": "no models listed"}
    with caplog.at_level(logging.WARNING, logger="vram_orchestrator"):
        client.acquire("llama", "Qwen", 1)
    assert "cannot gate 'llama': no models listed; model loads are NOT gated" in caplog.text
