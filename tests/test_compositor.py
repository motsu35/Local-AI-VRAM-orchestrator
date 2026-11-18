import os
import sys
import time

import pytest

from vram_orchestrator import compositor, processes
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.orchestrator import Orchestrator

STATUS = """Compositing on:      {current} ({vendor})
Automatic switching: on

GPUs:
{nv} 0000:01:00.0   nvidia   /dev/dri/renderD129  screens: DP-3
{amd} 0000:6c:00.0   amd      /dev/dri/renderD128  screens: HDMI-A-1
"""


def status_text(current: str) -> str:
    on_nv = current == "0000:01:00.0"
    return STATUS.format(
        current=current, vendor="nvidia" if on_nv else "amd", nv="*" if on_nv else " ", amd=" " if on_nv else "*"
    )


def test_parse_status():
    s = compositor.parse_status(status_text("0000:6c:00.0"))
    assert s.current == "0000:6c:00.0" and s.auto == "on"
    assert [(g.pci, g.vendor, g.integrated) for g in s.gpus] == [
        ("0000:01:00.0", "nvidia", False),
        ("0000:6c:00.0", "amd", True),
    ]
    assert s.current_kind == "integrated"
    assert compositor.parse_status(status_text("0000:01:00.0")).current_kind == "discrete"
    with pytest.raises(compositor.CompositorError):
        compositor.parse_status("kwin-gpu: live GPU switching is not available")


def test_auto_switch_acts_only_on_transitions():
    a = compositor.AutoSwitch()
    assert a.update(True, False) is None  # startup with nothing running: leave the GPU alone
    assert a.update(True, True) == "integrated"
    assert a.update(True, True) is None
    assert a.update(True, False) == "discrete"
    assert a.update(True, False) is None
    # Startup with a flagged service already running.
    a.reset()
    assert a.update(True, True) == "integrated"
    # Master switch off: nothing, and turning it back on looks afresh.
    assert a.update(False, False) is None
    assert a.update(True, True) == "integrated"


@pytest.fixture
def fake_kwin_gpu(tmp_path, monkeypatch):
    """A kwin-gpu on PATH that keeps its state in a file and logs every switch."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    state, calls = tmp_path / "current", tmp_path / "calls"
    state.write_text("0000:01:00.0")
    script = bindir / "kwin-gpu"
    script.write_text(
        f"""#!{sys.executable}
import sys
STATUS = {STATUS!r}
cur = open({str(state)!r}).read()
arg = sys.argv[1] if len(sys.argv) > 1 else "status"
if arg == "status":
    nv = cur == "0000:01:00.0"
    print(STATUS.format(current=cur, vendor="nvidia" if nv else "amd", nv="*" if nv else " ", amd=" " if nv else "*"))
else:
    open({str(calls)!r}, "a").write(arg + "\\n")
    cur = {{"integrated": "0000:6c:00.0", "discrete": "0000:01:00.0"}}.get(arg, arg)
    open({str(state)!r}, "w").write(cur)
    print("Compositing on", cur)
"""
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(processes, "LOG_DIR", tmp_path / "logs")
    return lambda: calls.read_text().split() if calls.exists() else []


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return False


def sleeper(sid: str, flagged: bool) -> ServiceConfig:
    return ServiceConfig(
        id=sid, name=sid, command=f"{sys.executable} -c 'import time; time.sleep(60)'", switch_compositor=flagged
    )


def test_orchestrator_switches_with_flagged_services(fake_kwin_gpu):
    services = [sleeper("a", True), sleeper("b", True), sleeper("plain", False)]
    orch = Orchestrator(Config(general=GlobalConfig(auto_switch_compositor=True), services=services))
    try:
        assert orch.compositor_available
        orch.tick()
        orch.start_service("plain")  # not flagged: no switch
        orch.tick()
        time.sleep(0.5)
        assert fake_kwin_gpu() == []

        orch.start_service("a")
        assert wait_for(lambda: fake_kwin_gpu() == ["integrated"])
        orch.start_service("b")
        orch.tick()
        orch.stop_service("a")
        assert wait_for(lambda: not orch.procs["a"].is_up())
        orch.tick()
        time.sleep(0.5)
        assert fake_kwin_gpu() == ["integrated"]  # b still runs

        orch.stop_service("b")
        assert wait_for(lambda: not orch.procs["b"].is_up())
        orch.tick()
        assert wait_for(lambda: fake_kwin_gpu() == ["integrated", "discrete"])
        assert wait_for(lambda: (orch.status()["compositor"] or {}).get("kind") == "discrete")
    finally:
        for sid in list(orch.procs):
            orch.kill_service(sid)
        orch.shutdown()


def test_master_switch_off_never_switches(fake_kwin_gpu):
    orch = Orchestrator(Config(general=GlobalConfig(auto_switch_compositor=False), services=[sleeper("a", True)]))
    try:
        orch.tick()
        orch.start_service("a")
        orch.tick()
        time.sleep(1.0)
        assert fake_kwin_gpu() == []
        # The tray's manual switch still works, and a switch to the current GPU is skipped.
        orch.switch_compositor("integrated")
        orch.switch_compositor("integrated")
        assert fake_kwin_gpu() == ["integrated"]
        assert orch.status()["compositor"]["kind"] == "integrated"
    finally:
        orch.kill_service("a")
        orch.shutdown()


@pytest.mark.parametrize("on_exit, expected", [(False, ["integrated"]), (True, ["integrated", "discrete"])])
def test_quit_switches_back_only_when_asked(fake_kwin_gpu, on_exit, expected):
    general = GlobalConfig(auto_switch_compositor=True, stop_services_on_quit=True, compositor_discrete_on_exit=on_exit)
    orch = Orchestrator(Config(general=general, services=[sleeper("a", True)]))
    try:
        orch.tick()
        orch.start_service("a")
        assert wait_for(lambda: fake_kwin_gpu() == ["integrated"])
        orch.shutdown()
        assert fake_kwin_gpu() == expected
    finally:
        orch.kill_service("a")
