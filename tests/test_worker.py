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
    svc = control.ControlService(SimpleNamespace(), Path("x"), worker_action=asked.append)
    svc.dispatch("restart_worker", [])
    svc.dispatch("stop_worker", [])
    assert asked == ["restart", "stop"]
    with pytest.raises(control.RpcError, match="cannot restart itself"):
        control.ControlService(SimpleNamespace(), Path("x")).dispatch("restart_worker", [])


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
    from vram_orchestrator import remote

    proc, d = daemon
    sock = d / "c.sock"
    assert _up(sock)
    client = remote.ControlClient(sock)
    client.call("restart_worker")
    deadline = time.monotonic() + 30
    log = d / "state" / "orchestrator.log"
    while "Starting again" not in (log.read_text() if log.exists() else ""):
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.2)
    assert _up(sock) and proc.poll() is None  # the same process, started again in its place
    assert remote.ControlClient(sock).call("hello")["headless"] is True

    remote.ControlClient(sock).call("stop_worker")
    assert proc.wait(30) == 0 and not sock.exists()


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class FakeRemote:
    remote = True
    host = "me@vm"

    def __init__(self, config):
        from vram_orchestrator.logs import sources

        self.config = config
        self.calls = []
        self.procs = {}
        self.log_sources = lambda: sources(self)

    def restart_worker(self):
        self.calls.append("restart")

    def stop_worker(self):
        self.calls.append("stop")

    def __getattr__(self, name):  # anything else the tabs ask for: nothing there
        raise AttributeError(name)


def test_settings_buttons_only_for_a_remote_worker(qapp, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from vram_orchestrator.config import Config
    from vram_orchestrator.settings_dialog import SettingsDialog

    local = SettingsDialog(Config())
    assert local.worker_restart is None and local.worker_stop is None
    local.reject()
    shiboken6.delete(local)

    import vram_orchestrator.settings_dialog as sd

    class Blank(sd.QWidget):  # only the buttons matter here
        def __init__(self, *a, **k):
            super().__init__()

        def benchmark_running(self):
            return False

    for name in ("LlamaPresetsTab", "StrataPresetsTab", "GpuProcessesTab", "PerformanceTab", "LogsTab"):
        monkeypatch.setattr(sd, name, Blank)
    orch = FakeRemote(Config())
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
