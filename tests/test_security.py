"""Hardening: the local API refuses web pages, the root helper runs only from a root-owned copy
with its temporary files in a private directory, and nothing listens on the network by default."""

import http.client
import importlib.util
import json
import os
import pwd
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from vram_orchestrator import api, gpu_counters
from vram_orchestrator.config import default_config
from vram_orchestrator.proxy import parse_listen
from vram_orchestrator.scheduler import Decision

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("gpu_counters_helper", ROOT / "helpers" / "gpu_counters_helper.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


# ----- the local API ---------------------------------------------------------------------------


@pytest.fixture
def server():
    calls = []
    orch = SimpleNamespace(
        status=lambda: {"services": []},
        request=lambda sid, model, nbytes: calls.append(("request", sid, model, nbytes)) or Decision("granted"),
        loaded=lambda sid: calls.append(("loaded", sid)),
        activity=lambda sid: calls.append(("activity", sid)),
        release=lambda sid: calls.append(("release", sid)),
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = api.serve(orch, "127.0.0.1", port)
    yield port, calls
    srv.shutdown()
    srv.server_close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    conn.request(method, path, body=data, headers=headers or {})
    resp = conn.getresponse()
    return resp.status, json.loads(resp.read() or b"{}")


JSON = {"Content-Type": "application/json"}


def test_plugin_requests_still_work(server):
    port, calls = server
    assert call(port, "POST", "/v1/request", {"service": "comfyui", "model": "sdxl", "bytes": 1024}, JSON)[0] == 200
    assert call(port, "POST", "/v1/loaded", {"service": "comfyui"}, JSON)[0] == 200
    assert call(port, "GET", "/v1/status")[0] == 200
    assert calls == [("request", "comfyui", "sdxl", 1024), ("loaded", "comfyui")]


def test_web_pages_are_refused(server):
    port, calls = server
    # A cross-site form or fetch without a preflight: text/plain body.
    status, body = call(port, "POST", "/v1/release", b'{"service": "comfyui"}', {"Content-Type": "text/plain"})
    assert status == 403 and "Content-Type" in body["error"]
    # Anything a browser sends carries an Origin.
    assert call(port, "POST", "/v1/release", {"service": "comfyui"}, {**JSON, "Origin": "https://evil.example"})[0] == 403
    # DNS rebinding: the page's own host name arrives in the Host header.
    assert call(port, "GET", "/v1/status", headers={"Host": "evil.example:9555"})[0] == 403
    assert calls == []


def test_bad_bodies_are_rejected(server):
    port, calls = server
    for body in (b"[1, 2]", b'{"service": 5}', b'{"service": "a", "bytes": -1}', b'{"service": "a", "bytes": "x"}'):
        assert call(port, "POST", "/v1/request", body, JSON)[0] == 400
    big = json.dumps({"service": "a", "pad": "x" * (api.MAX_BODY + 1)}).encode()
    assert call(port, "POST", "/v1/request", big, JSON)[0] == 400
    assert calls == []


def test_host_check():
    hdr = lambda **h: {k.replace("_", "-"): v for k, v in h.items()}  # noqa: E731
    assert api.refusal("GET", hdr(Host="127.0.0.1:9555"), True) is None
    assert api.refusal("GET", hdr(Host="localhost:9555"), True) is None
    assert api.refusal("GET", hdr(Host="[::1]:9555"), True) is None
    assert api.refusal("GET", hdr(Host="192.168.1.10:9555"), True) is not None
    assert api.refusal("GET", hdr(Host="192.168.1.10:9555"), False) is None  # bound to the LAN on purpose


# ----- the root helper -------------------------------------------------------------------------


def test_helper_checks_every_directory_above_nsys(tmp_path):
    assert helper.safe_root_file("/usr/bin/true")
    inner = tmp_path / "bin"
    inner.mkdir()
    with pytest.raises(ValueError, match="owned by root"):
        helper.root_only(str(inner))  # under a directory the user owns


def test_helper_gives_nsys_a_private_tmpdir(tmp_path):
    seen = []
    h = helper.Helper("/usr/bin/nsys", pwd.getpwuid(os.getuid()), str(tmp_path),
                      run=lambda argv: seen.append(argv) or (0, ""))
    assert h.env["TMPDIR"] == str(tmp_path)  # not the shared /tmp/nsys-root
    assert set(h.env) == {"PATH", "TMPDIR", "HOME", "LANG"}  # nothing else from the caller


def test_helper_starts_in_isolated_mode():
    assert Path(ROOT / "helpers" / "gpu_counters_helper.py").read_text().startswith("#!/usr/bin/python3 -I\n")


def test_orchestrator_runs_only_the_installed_root_owned_helper(tmp_path):
    assert gpu_counters.helper_command("/usr/bin/nsys")[:2] == ["pkexec", str(gpu_counters.HELPER)]
    assert "not installed" in gpu_counters.helper_problem(tmp_path / "missing")
    mine = tmp_path / "gpu-counters-helper"
    mine.write_text("x")
    assert "owned and writable only by root" in gpu_counters.helper_problem(mine)  # yours: never run as root
    true = Path("/usr/bin/true")
    assert "another version" in gpu_counters.helper_problem(true, source=mine)
    assert gpu_counters.helper_problem(true, source=true) == ""


# ----- nothing on the network by default --------------------------------------------------------


def test_defaults_stay_on_this_machine():
    assert parse_listen("8931") == ("127.0.0.1", 8931)
    assert parse_listen("0.0.0.0:3000") == ("0.0.0.0", 3000)  # only when asked for
    for svc in default_config().services:
        assert "0.0.0.0" not in svc.command and "0.0.0.0" not in svc.listen, svc.id
        assert "@latest" not in svc.command, svc.id
        assert "--allowed-hosts '*'" not in svc.command, svc.id


def test_example_config_loads_and_stays_on_this_machine():
    from vram_orchestrator.config import Config

    cfg = Config.load(ROOT / "config.example.toml")
    assert cfg.general.api_host == "127.0.0.1"
    assert {s.id for s in cfg.services} >= {"llama", "polystrata", "comfyui", "openwebui", "playwright-mcp"}
    for svc in cfg.services:
        assert "0.0.0.0" not in svc.command and "0.0.0.0" not in svc.listen, svc.id
        assert "@latest" not in svc.command, svc.id
