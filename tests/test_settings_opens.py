"""Settings opens through the real client whatever runs: every tab built with a service of each
kind up (adopted: a stand-in this test starts listens on its port). The GUI's stand-ins in other
tests cannot catch a tab reading something the real client does not have; this does."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import shiboken6

from vram_orchestrator import control
from vram_orchestrator.client import OrchestratorClient
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig, ServiceKind


class Answer(BaseHTTPRequestHandler):
    def _json(self):
        body = json.dumps({}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _json

    def log_message(self, *a):
        pass


@pytest.fixture
def stand_in():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("kind", list(ServiceKind))
def test_settings_opens_with_a_service_of_each_kind_up(qapp, stand_in, tmp_path, kind):
    from vram_orchestrator.orchestrator import Orchestrator
    from vram_orchestrator.settings_dialog import SettingsDialog

    cfg = Config(general=GlobalConfig(api_port=0), services=[
        ServiceConfig("up", "Up", kind, f"tool --models-dir {tmp_path}", url=f"http://127.0.0.1:{stand_in}"),
        ServiceConfig("down", "Down", ServiceKind.GENERIC, "true", url="http://127.0.0.1:1"),
    ])
    orch = Orchestrator(cfg)
    try:
        orch.tick()
        client = OrchestratorClient.in_process(control.ControlService(orch, headless=False))
        assert client.procs["up"].is_up() and client.procs["up"].external
        d = SettingsDialog(client.config, client)
        try:
            d.tabs.setCurrentIndex(d.tabs.count() - 2)  # Performance: timeline and profiler panel
            qapp.processEvents()
        finally:
            d.reject()
            shiboken6.delete(d)
    finally:
        orch.shutdown()  # stops nothing: the stand-in was not started by it
