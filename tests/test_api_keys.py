"""A service started with an API key: the orchestrator finds the key the way the tool does and
sends it on its own calls (polling, unloading, reloading presets, benchmarks)."""

import ast
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vram_orchestrator.adapters import (
    AdapterError,
    LlamaAdapter,
    auth_headers,
    service_json,
)
from vram_orchestrator.config import ServiceConfig, ServiceKind

PACKAGE = Path(__file__).resolve().parent.parent / "vram_orchestrator"


def svc(kind, command, env=None, cwd=""):
    return ServiceConfig("s", "S", kind, command, cwd=cwd, env=env or {}, url="http://127.0.0.1:1")


def bearer(cfg):
    return auth_headers(cfg).get("Authorization", "")


def test_llama_finds_its_key_every_way_it_takes_one(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_API_KEY", raising=False)
    monkeypatch.delenv("LLAMA_ARG_API_KEY_FILE", raising=False)
    L = ServiceKind.LLAMACPP
    assert bearer(svc(L, "llama-server --port 8081")) == ""
    assert bearer(svc(L, "llama-server --api-key k1,k2 --port 8081")) == "Bearer k1"
    assert bearer(svc(L, "llama-server --api-key=k3")) == "Bearer k3"
    (tmp_path / "keys").write_text("# keys\n\nfrom-file\nsecond\n")
    assert bearer(svc(L, "llama-server --api-key-file keys", cwd=str(tmp_path))) == "Bearer from-file"
    assert bearer(svc(L, "llama-server", env={"LLAMA_API_KEY": "from-env"})) == "Bearer from-env"
    assert bearer(svc(L, "llama-server", env={"LLAMA_ARG_API_KEY_FILE": str(tmp_path / "keys")})) == "Bearer from-file"
    monkeypatch.setenv("LLAMA_API_KEY", "inherited")  # the service inherits the orchestrator's environment
    assert bearer(svc(L, "llama-server")) == "Bearer inherited"
    assert bearer(svc(L, "llama-server --api-key-file missing")) == "Bearer inherited"


def test_polystrata_finds_its_key_in_the_command_env_or_start_config(tmp_path, monkeypatch):
    monkeypatch.delenv("STRATA_API_KEY", raising=False)
    P = ServiceKind.POLYSTRATA
    start = tmp_path / "strata-m.json"
    start.write_text(json.dumps({"exe": "x", "args": [], "api_key": ["cfg-key", "other"]}))
    assert bearer(svc(P, f"python launch.py --config {start}")) == "Bearer cfg-key"
    assert bearer(svc(P, f"python launch.py --config {start} --api-key arg-key")) == "Bearer arg-key"
    assert bearer(svc(P, f"python launch.py --config {start}", env={"STRATA_API_KEY": "env-key"})) == "Bearer env-key"
    start.write_text(json.dumps({"exe": "x", "args": []}))
    assert bearer(svc(P, f"python launch.py --config {start}")) == ""


def test_forge_api_auth_is_basic_auth_and_others_send_nothing():
    cfg = svc(ServiceKind.FORGE, "python launch.py --api --api-auth me:pw,you:x")
    assert auth_headers(cfg) == {"Authorization": "Basic " + base64.b64encode(b"me:pw").decode()}
    assert auth_headers(svc(ServiceKind.COMFYUI, "python main.py --api-key nope")) == {}
    assert auth_headers(svc(ServiceKind.GENERIC, "x --api-key nope")) == {}


class KeyedServer(BaseHTTPRequestHandler):
    """A llama-server stand-in that answers only with the right key."""

    key = "s3cret"
    seen: list = []

    def _answer(self):
        type(self).seen.append((self.command, self.path))
        if self.headers.get("Authorization") != f"Bearer {self.key}":
            body, code = b'{"error":{"message":"Invalid API Key","code":401}}', 401
        else:
            body, code = json.dumps({"data": []}).encode(), 200
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, *a):
        pass


@pytest.fixture
def keyed():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), KeyedServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    KeyedServer.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_the_orchestrators_calls_carry_the_key(keyed):
    cfg = ServiceConfig("llama", "llama.cpp", ServiceKind.LLAMACPP, "llama-server --api-key s3cret", url=keyed)
    LlamaAdapter(cfg)._refresh()  # GET /models
    assert service_json(cfg, "GET", keyed + "/models?reload=1") == {"data": []}

    without = ServiceConfig("llama", "llama.cpp", ServiceKind.LLAMACPP, "llama-server", url=keyed)
    with pytest.raises(AdapterError) as e:
        service_json(without, "GET", keyed + "/models?reload=1")
    assert "401" in str(e.value) and "s3cret" not in str(e.value)


def test_every_call_to_a_service_goes_through_the_key():
    """Outside adapters.py nothing calls http_json itself: service_json or an adapter adds the key."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else None
                if name == "http_json" and path.name != "adapters.py":
                    found.append(f"{path.name}:{node.lineno}")
    assert not found, found
    tree = ast.parse((PACKAGE / "adapters.py").read_text())
    bare = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "http_json"]
    assert len(bare) == 2, f"adapters.py calls http_json without the key at lines {bare}"  # the two wrappers
