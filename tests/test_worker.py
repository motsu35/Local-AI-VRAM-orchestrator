"""Reload / stop worker process: a GUI restarting or stopping a headless orchestrator."""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6

from vram_orchestrator import control
from vram_orchestrator.__main__ import systemd_unit, unit_from_cgroup

REPO = Path(__file__).resolve().parent.parent


def test_unit_from_cgroup():
    assert unit_from_cgroup("0::/user.slice/user-1000.slice/user@1000.service/app.slice/vram-orchestrator.service\n") \
        == "vram-orchestrator.service"
    assert unit_from_cgroup("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-konsole.scope") is None


def test_no_unit_outside_systemd(monkeypatch):
    monkeypatch.delenv("INVOCATION_ID", raising=False)
    assert systemd_unit() is None


def test_control_api_passes_the_request_on():
    asked = []
    svc = control.ControlService(SimpleNamespace(), worker_action=asked.append)
    svc.dispatch("restart_worker", [])
    svc.dispatch("stop_worker", [])
    assert asked == ["restart", "stop"]
    with pytest.raises(control.RpcError, match="does not offer worker"):
        control.ControlService(SimpleNamespace()).dispatch("restart_worker", [])


@pytest.fixture
def daemon():
    """A real headless orchestrator, not under systemd, with nothing to manage."""
    d = Path(tempfile.mkdtemp(prefix="vo-w-"))
    (d / "config.toml").write_text("[general]\napi_port = 0\n")
    env = {**os.environ, "VRAM_ORCH_CONFIG": str(d / "config.toml"), "VRAM_ORCH_STATE": str(d / "state"),
           "VRAM_ORCH_SOCKET": str(d / "c.sock"), "PYTHONPATH": str(REPO)}
    env.pop("INVOCATION_ID", None)
    proc = subprocess.Popen([sys.executable, "-m", "vram_orchestrator", "--headless"], cwd=REPO, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    yield proc, d
    if proc.poll() is None:
        proc.kill()
        proc.wait()
    shutil.rmtree(d, ignore_errors=True)


def _up(path: Path, timeout: float = 20) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.socket(socket.AF_UNIX) as s:
                s.connect(str(path))
            return True
        except OSError:
            time.sleep(0.2)
    return False


def test_reload_and_stop_a_worker_not_under_systemd(daemon):
    from vram_orchestrator.client import SocketTransport

    proc, d = daemon
    sock = d / "c.sock"
    assert _up(sock)
    client = SocketTransport(sock)
    client.call("restart_worker")
    deadline = time.monotonic() + 30
    log = d / "state" / "orchestrator.log"
    while "Starting again" not in (log.read_text() if log.exists() else ""):
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.2)
    assert _up(sock) and proc.poll() is None  # the same process, started again in its place
    hello = SocketTransport(sock).call("hello")
    assert hello["headless"] is True and hello["features"] == ["worker"]

    SocketTransport(sock).call("stop_worker")
    assert proc.wait(30) == 0 and not sock.exists()


def fake_remote(config):
    """A headless orchestrator on another machine, as Settings sees it."""
    from tests.fakes import fake_view
    from vram_orchestrator.control import Feature

    calls = []
    return fake_view(config=config, local=False, headless=True, host="me@vm",
                     supports=lambda f: f is Feature.WORKER, calls=calls,
                     restart_worker=lambda: calls.append("restart"), stop_worker=lambda: calls.append("stop"))


def test_settings_buttons_only_for_a_remote_worker(qapp, monkeypatch):
    from PySide6.QtCore import Signal
    from PySide6.QtWidgets import QMessageBox, QWidget

    from vram_orchestrator.config import Config
    from vram_orchestrator.settings_dialog import SettingsDialog

    local = SettingsDialog(Config())
    assert local.worker_restart is None and local.worker_stop is None
    local.reject()
    shiboken6.delete(local)

    import vram_orchestrator.settings_dialog as sd

    class Blank(QWidget):  # only the buttons matter here
        show_config = Signal(str, str)

        def __init__(self, *a, **k):
            super().__init__()

        def benchmark_running(self):
            return False

        def has_changes(self):
            return False

        def settings_into(self, config):
            pass

    for name in ("LlamaPage", "StrataPage", "GpuProcessesTab", "PerformanceTab", "LogsPage"):
        monkeypatch.setattr(sd, name, Blank)
    orch = fake_remote(Config())
    asked = []
    answer = [QMessageBox.No]
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or answer[0])
    d = SettingsDialog(Config(), orch)
    try:
        assert d.worker_restart.text() == "Reload worker process" and d.worker_stop.text() == "Stop worker process"
        d.worker_stop.click()
        assert "systemctl --user start vram-orchestrator.service" in asked[0] and "reboot" in asked[0]
        assert orch.calls == []  # No: nothing happens
        answer[0] = QMessageBox.Yes
        d.worker_stop.click()
        d.worker_restart.click()  # no question for a reload
        assert orch.calls == ["stop", "restart"] and len(asked) == 2
    finally:
        d.reject()
        shiboken6.delete(d)
