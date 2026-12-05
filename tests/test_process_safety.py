"""A stop only ever signals a process this orchestrator started, or the one it adopted and has
checked is still that process serving the service: never whatever listens on the port now. (A
stop by port once ended the user's own services.) Every process here is started by the test."""

import socket
import subprocess
import sys
import time

import pytest

from vram_orchestrator import processes
from vram_orchestrator.config import ServiceConfig
from vram_orchestrator.processes import ManagedProcess


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(port: int) -> subprocess.Popen:
    """A stand-in for a service started elsewhere: listens on the port, in its own group."""
    p = subprocess.Popen([sys.executable, "-c", f"""
import socket, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", {port})); s.listen()
time.sleep(60)
"""], start_new_session=True)
    deadline = time.monotonic() + 5
    while not processes.port_open(port):
        assert time.monotonic() < deadline, "stand-in did not listen"
        time.sleep(0.05)
    return p


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    port = free_port()
    started = []

    def make():
        p = serve(port)
        started.append(p)
        return p

    yield ManagedProcess(ServiceConfig("x", "x", "generic", "true", url=f"http://127.0.0.1:{port}")), make
    for p in started:
        p.kill()
        p.wait()


def test_adopted_process_is_stopped_when_asked(svc):
    mp, make = svc
    other = make()
    assert mp.status().state == "external" and mp.external_pid == other.pid
    mp.stop()
    assert other.wait(5) is not None


def test_own_only_leaves_a_process_started_elsewhere_alone(svc):
    mp, make = svc
    other = make()
    mp.status()
    mp.stop(own_only=True)  # what quitting and the idle stop do
    time.sleep(0.3)
    assert other.poll() is None and mp.stop_requested_at is None


def test_a_new_process_on_the_port_is_never_signalled(svc):
    mp, make = svc
    first = make()
    mp.status()
    first.kill()
    first.wait()
    second = make()  # something else now listens on the same port, unseen by status()
    mp.stop()
    time.sleep(0.3)
    assert second.poll() is None and mp.adopted is None


def test_a_reused_pid_is_never_signalled(svc):
    mp, make = svc
    other = make()
    mp.status()
    mp.adopted = (other.pid, mp.adopted[1] - 100)  # the pid now belongs to a later process
    mp.kill()
    time.sleep(0.3)
    assert other.poll() is None


def test_nothing_adopted_means_nothing_signalled(svc):
    mp, make = svc
    other = make()  # listening, but status() never looked
    mp.stop()
    mp.kill()
    time.sleep(0.3)
    assert other.poll() is None


def test_quitting_leaves_services_started_elsewhere_running(tmp_path, monkeypatch):
    from vram_orchestrator.config import Config, GlobalConfig
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    port = free_port()
    other = serve(port)
    try:
        cfg = Config(general=GlobalConfig(api_port=0, stop_services_on_quit=True),
                     services=[ServiceConfig("x", "x", "generic", "true", url=f"http://127.0.0.1:{port}")])
        o = Orchestrator(cfg, headless=True)  # headless: always stops its services on quit
        assert o.procs["x"].status().state == "external"
        o.shutdown()
        o.wait_stopped(1.0)
        time.sleep(0.3)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
