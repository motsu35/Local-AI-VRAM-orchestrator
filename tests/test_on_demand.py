import socket
import sys
import time
import urllib.request

from vram_orchestrator import processes
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.orchestrator import Orchestrator


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def test_started_on_first_connection_and_stopped_when_idle(tmp_path, monkeypatch):
    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    (tmp_path / "hello.txt").write_text("hello from backend")
    backend, public = free_port(), free_port()
    svc = ServiceConfig(
        id="web",
        name="On-demand web",
        command=f"{sys.executable} -m http.server {backend} --bind 127.0.0.1",
        cwd=str(tmp_path),
        url=f"http://127.0.0.1:{backend}",
        listen=f"127.0.0.1:{public}",
        idle_timeout=1,
    )
    orch = Orchestrator(Config(general=GlobalConfig(), services=[svc]))
    try:
        orch.tick()
        assert orch.proc_status["web"].state == "stopped"
        assert orch.status()["services"][0]["address"] == f"lo:{public}"  # the listener, even asleep

        # First request cold-starts the backend and is answered through the proxy.
        body = urllib.request.urlopen(f"http://127.0.0.1:{public}/hello.txt", timeout=30).read()
        assert body == b"hello from backend"
        orch.tick()
        assert orch.proc_status["web"].state == "running"

        # A second request reuses the running backend.
        assert urllib.request.urlopen(f"http://127.0.0.1:{public}/hello.txt", timeout=5).read() == body

        # No traffic for idle_timeout -> stopped with SIGTERM.
        time.sleep(1.2)
        orch.tick()

        def stopped():
            orch.tick()
            return orch.proc_status["web"].state == "stopped"

        assert wait_for(stopped)

        # And it comes back on the next connection.
        assert urllib.request.urlopen(f"http://127.0.0.1:{public}/hello.txt", timeout=30).read() == body
    finally:
        orch.stop_service("web")
        orch.proxy.shutdown()
        wait_for(lambda: orch.procs["web"].status().state == "stopped")


def test_restart_stops_then_starts_a_new_process(tmp_path, monkeypatch):
    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    port = free_port()
    svc = ServiceConfig(
        id="web",
        name="Web",
        command=f"{sys.executable} -m http.server {port} --bind 127.0.0.1",
        cwd=str(tmp_path),
        url=f"http://127.0.0.1:{port}",
    )
    orch = Orchestrator(Config(general=GlobalConfig(), services=[svc]))
    proc = orch.procs["web"]
    try:
        proc.start()
        assert wait_for(lambda: proc.status().state == "running")
        old_pid = proc.status().pid
        orch.tick()
        assert orch.status()["services"][0]["address"] == f"lo:{port}"
        orch.restart_service("web")
        assert wait_for(lambda: proc.status().state == "running")
        assert proc.status().pid != old_pid
        assert proc.crashed is None  # a restart is not a crash
    finally:
        orch.stop_service("web")
        orch.proxy.shutdown()
        wait_for(lambda: proc.status().state == "stopped")
