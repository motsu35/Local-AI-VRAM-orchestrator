"""The gate, where a headless orchestrator had it fail silently: a request it should gate but
cannot (the tool does not list its models: down, or refusing it, e.g. an API key) is an "error"
said in the tray, the Open WebUI chat and the plugin's log; the plugins in the services it starts
are told where its API is."""

import asyncio
import importlib.util
import json
import logging
import socket
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig

REPO = Path(__file__).resolve().parent.parent


class Refuses(BaseHTTPRequestHandler):
    """A llama-server that refuses the orchestrator (an API key it does not send)."""

    def do_GET(self):
        body = b'{"error":{"message":"Invalid API Key","code":401}}'
        self.send_response(401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def orch_with(tmp_path, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    made = []

    def make(url, listen=""):
        cfg = Config(general=GlobalConfig(api_port=0), services=[
            ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url=url, listen=listen)])
        o = Orchestrator(cfg)
        made.append(o)
        o.drain_events()
        return o

    yield make
    for o in made:
        o.shutdown()
        o.wait_stopped(2)


def test_a_router_that_is_not_running_is_not_gated_and_not_an_error(orch_with):
    o = orch_with("http://127.0.0.1:1")
    d = o.request("llama", "Qwen", None)
    assert (d.status, d.message) == ("unmanaged", "llama.cpp is not running") and not o.drain_events()


def test_one_started_on_demand_is_started_and_the_request_waits(orch_with, monkeypatch):
    o = orch_with("http://127.0.0.1:1", listen="127.0.0.1:0")
    started = []
    monkeypatch.setattr(o, "ensure_running", started.append)
    d = o.request("llama", "Qwen", None)
    assert (d.status, d.message) == ("wait", "starting llama.cpp")
    deadline = time.monotonic() + 2
    while not started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert started == ["llama"]


def test_a_started_router_that_never_answers_at_its_url_is_an_error_naming_it(orch_with, monkeypatch):
    from vram_orchestrator import orchestrator

    o = orch_with("http://127.0.0.1:1")
    o.start_service("llama")  # its process runs; nothing answers at the URL
    assert o.request("llama", "Qwen", None).status == "wait"  # starting: give it time
    monkeypatch.setattr(orchestrator, "STARTING_TOO_LONG", 0.0)
    d = o.request("llama", "Qwen", None)
    assert d.status == "error" and "nothing answers at http://127.0.0.1:1" in d.message and "--host" in d.message
    assert [e.message for e in o.drain_events()] == [d.message]


def test_a_router_that_refuses_is_an_error_said_once(orch_with):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Refuses)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        o = orch_with(f"http://127.0.0.1:{srv.server_address[1]}")
        first, again = o.request("llama", "Qwen", None), o.request("llama", "Qwen", None)
        assert first.status == again.status == "error" and "HTTP 401" in first.message
        assert [e.message for e in o.drain_events()] == [first.message]  # once, not per request
    finally:
        srv.shutdown()
        srv.server_close()


def test_up_means_answering_where_the_url_says(tmp_path):
    from vram_orchestrator.processes import listening

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        assert listening(ServiceConfig("x", "X", url=f"http://127.0.0.1:{port}"))
        # Listening on 127.0.0.1 only: not where a URL naming another address says.
        assert not listening(ServiceConfig("x", "X", url=f"http://127.0.0.2:{port}"))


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
    reply: dict = {}  # the answer, or {service: answer}

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = self.reply.get(asked.get("service"), self.reply) if "status" not in self.reply else self.reply
        body = json.dumps(reply).encode()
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
    # llama.cpp cannot say, PolyStrata serves the model: gated by PolyStrata, nothing to say
    Answer.reply = {"llama": {"status": "error", "message": "llama.cpp is down"}, "polystrata": {"status": "granted"}}
    assert run_inlet(flt, api) == []
    # neither serves it, and llama.cpp could not say: said
    Answer.reply = {"llama": {"status": "error", "message": "llama.cpp is down"},
                    "polystrata": {"status": "unmanaged"}}
    assert run_inlet(flt, api) == ["VRAM Orchestrator could not gate this request: llama.cpp is down"]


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
