"""The control API (codec, socket, calls) and the GUI's client of it, in-process and over a socket."""

import json
import os
import shutil
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import pytest
import shiboken6

from vram_orchestrator import control
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.timeline import Limits, Sample, ServiceSample

control.register_defaults()


# ----- codec ------------------------------------------------------------------------------------


def test_codec_round_trip_keeps_types():
    s = Sample(1.5, {"gpu": 3.0}, {"svc": ServiceSample("generating", ("disk",), {"cpu": 1.0}, {"phase": ("a", "b")})})
    value = {"samples": [s], "per_pid": {12: 34}, "pair": (1, "x"), "set": {1, 2}, "path": Path("/a/b"),
             "inf": float("-inf"), "limits": Limits(1.0, 2.0, 3.0), "__looks_like_a_tag": 1}
    back = control.loads(control.dumps(value))
    assert back["samples"][0] == s and isinstance(back["samples"][0].services["svc"].mods, tuple)
    assert back["per_pid"] == {12: 34} and back["pair"] == (1, "x") and back["set"] == {1, 2}
    assert back["path"] == Path("/a/b") and back["inf"] == float("-inf") and back["limits"] == Limits(1.0, 2.0, 3.0)
    assert back["__looks_like_a_tag"] == 1


def test_codec_refuses_unknown_types():
    from dataclasses import dataclass

    @dataclass
    class Secret:
        x: int = 1

    with pytest.raises(TypeError):
        control.dumps(Secret())
    with pytest.raises(ValueError, match="unknown type"):
        control.decode({"__dc__": "Popen", "f": {"args": ["rm"]}})
    with pytest.raises(TypeError):
        control.dumps(object())


def test_socket_path_rules(monkeypatch, tmp_path):
    monkeypatch.setenv("VRAM_ORCH_SOCKET", str(tmp_path / "x.sock"))
    assert control.socket_path() == tmp_path / "x.sock"
    monkeypatch.delenv("VRAM_ORCH_SOCKET")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert control.socket_path() == tmp_path / "vram-orchestrator.sock"
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    assert control.socket_path() == Path(f"/tmp/vram-orchestrator-{os.getuid()}/control.sock")


def test_find_socket_snippet_finds_the_same_places(tmp_path):
    import subprocess

    sock = tmp_path / "vram-orchestrator.sock"
    env = {"PATH": os.environ["PATH"], "XDG_RUNTIME_DIR": str(tmp_path)}
    assert subprocess.run(["sh", "-c", control.FIND_SOCKET], env=env).returncode == 3  # nothing there yet
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(sock))
    try:
        r = subprocess.run(["sh", "-c", control.FIND_SOCKET], env=env, capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout == str(sock)
    finally:
        s.close()


# ----- a real orchestrator behind the control API ---------------------------------------------


@pytest.fixture
def short_tmp():
    # Unix socket paths are limited to 108 bytes; pytest's tmp_path can be longer.
    import tempfile

    d = Path(tempfile.mkdtemp(prefix="vo-"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def server(short_tmp, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", short_tmp / "logs")  # not this checkout's state/logs

    cfg = Config(general=GlobalConfig(api_port=0), services=[
        ServiceConfig(id="sleeper", name="Sleeper", kind="generic", command=f"{sys.executable} -c 'import time; time.sleep(60)'"),
    ])
    orch = Orchestrator(cfg, headless=True, config_path=short_tmp / "config.toml")
    path = short_tmp / "c.sock"
    srv = control.serve(control.ControlService(orch), path)
    yield orch, srv, path
    control.stop(srv)
    orch.shutdown()
    orch.wait_stopped(5)


def test_socket_is_private_and_single(server, short_tmp):
    _orch, srv, path = server
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(RuntimeError, match="already listens"):
        control.serve(control.ControlService(_orch), path)


def test_stale_socket_is_replaced(short_tmp):
    path = short_tmp / "stale.sock"
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(path))
    s.close()  # a file, nobody listening: what a killed daemon leaves
    control._prepare(path)
    assert not path.exists()


def test_private_folder_must_be_ours_alone(short_tmp):
    d = short_tmp / "vram-orchestrator-1000"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    with pytest.raises(RuntimeError, match="not a private folder"):
        control._prepare(d / "control.sock")


def connect(server, how: str):
    """The GUI's client of `server`: over its socket as for another machine ("socket"), or in this
    process as on a desktop ("in_process")."""
    from vram_orchestrator.client import OrchestratorClient, SocketTransport

    orch, _srv, path = server
    if how == "in_process":
        return OrchestratorClient.in_process(control.ControlService(orch))
    transport = SocketTransport(path)
    return OrchestratorClient(transport, transport.call("hello"), "vm")


@pytest.mark.parametrize("how", ["socket", "in_process"])
def test_client_sees_and_drives_the_orchestrator(server, how):
    orch, _srv, _path = server
    ro = connect(server, how)
    assert ro.local is (how == "in_process") and ro.headless is True
    assert ro.config.services[0].id == "sleeper"
    assert abs(ro.transport.offset) < 0.5  # same machine: the clocks agree
    assert [s["id"] for s in ro.status()["services"]] == ["sleeper"]
    if how == "socket":
        assert ro.status()["remote"] == {"host": "vm", "connected": True, "error": ""}
    else:
        assert "remote" not in ro.status()

    ro.start_service("sleeper")
    deadline = time.monotonic() + 10
    while not (ro.procs.get("sleeper") and ro.procs["sleeper"].is_up()):
        assert time.monotonic() < deadline
        time.sleep(0.1)
        ro.poll()
    assert not ro.procs["sleeper"].external  # started by the orchestrator, not adopted
    log_file = ro.log_file("sleeper")  # the log itself here, a copy for another machine
    assert "starting" in log_file.read_text() and (log_file == orch.procs["sleeper"].log_path) is ro.local

    ro.stop_service("sleeper")
    deadline = time.monotonic() + 10
    while ro.procs["sleeper"].is_up():
        assert time.monotonic() < deadline
        time.sleep(0.1)
        ro.poll()

    # Logs: listed and read over the control API, for the Logs tab.
    assert [src["id"] for src in ro.log_sources()] == ["orchestrator", "sleeper"]
    [answer] = ro.read_logs([["sleeper", False, None]])
    assert "starting:" in answer["text"] and answer["reset"]
    assert ro.read_logs([["sleeper", False, answer["offset"]]])[0]["text"] == ""

    # The timeline arrives in pieces: each poll only what is new.
    orch.timeline.samples.append(Sample(time.monotonic(), {"gpu": 7.0}, {}))
    ro.poll()
    assert ro.timeline.samples and ro.timeline.samples[-1].system == {"gpu": 7.0}
    n = len(ro.timeline.samples)
    ro.poll()
    assert len(ro.timeline.samples) == n
    ro.timeline.hold = True
    time.sleep(0.3)
    assert orch.timeline.hold is True

    orch.notify("warning", "something happened")
    ro.poll()
    assert [e.message for e in ro.drain_events()] == ["something happened"]


def test_calls_outside_the_api_are_refused(server):
    from vram_orchestrator.client import SocketTransport
    from vram_orchestrator.control import RpcError

    client = SocketTransport(server[2])
    for method, args in [("dispatch", ["hello", []]), ("stores", []), ("features", []), ("_known", ["x"]),
                         ("__init__", []), ("switch_compositor", ["integrated"]), ("counters_start", []),
                         ("store.llama._reload", []), ("store.llama.backend", ["m", "", ""]), ("store.nope.load", []),
                         ("start_service", ["no-such-service"])]:
        with pytest.raises(RpcError):
            client.call(method, *args)


def test_models_are_managed_over_the_socket(server, tmp_path):
    """The whole round: list, organize, a new config, its history; on the orchestrator's machine."""
    from tests.model_files import llama_config, model
    from vram_orchestrator import presets as P
    from vram_orchestrator.client import OrchestratorClient, SocketTransport
    from vram_orchestrator.presets_store import StoreError

    models, ini = tmp_path / "m", tmp_path / "p.ini"
    model(models / "a-Q4_0.gguf", "llama")
    ini.write_text("version = 1\n\n[a-Q4_0]\nctx-size = 4096\n")
    server[0].tracker.history.folder = tmp_path / "history"
    transport = SocketTransport(server[2])
    ro = OrchestratorClient(transport, transport.call("hello"), "me@vm")
    ro.apply_config(llama_config(models, ini))
    manager = ro.manager("llama")
    plan = manager.organize_plan("")
    assert manager.organize("", plan.token, [plan.models[0].key]) == "1 model moved."
    (row,) = manager.overview("").models
    assert row.folder == "a-Q4_0" and [c.name for c in row.configs] == ["a-Q4_0"]
    manager.new_config("", row.key, "a-long", "", "a-Q4_0")
    assert P.options(P.Presets.load(ini).sections["a-long"])["model"] == row.key
    details = manager.details("a-long")
    assert len(details.versions) == 1 and details.versions[0].first  # noted at once
    assert ro.clear_config_history() == 2
    with pytest.raises(StoreError, match="no config nope"):
        manager.details("nope")
    with pytest.raises(AttributeError):
        manager.put_back
    with pytest.raises(control.RpcError, match="no such call"):
        ro.call("models.llama.put_back", "a-long", None)


def test_config_saved_through_the_api_is_written_and_applied(server, short_tmp):
    orch, _srv, _path = server
    ro = connect(server, "socket")
    cfg = ro.config
    cfg.services[0].name = "Renamed"
    ro.apply_config(cfg)
    assert orch.config.services[0].name == "Renamed"
    assert 'name = "Renamed"' in (short_tmp / "config.toml").read_text()


def test_clock_offset_follows_the_server(short_tmp):
    """The server's monotonic clock is not this one: the client learns the difference."""
    from http.server import BaseHTTPRequestHandler

    from vram_orchestrator.client import SocketTransport

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def address_string(self):
            return "local"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"result": None, "now": time.monotonic() + 1000.0}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    path = short_tmp / "skew.sock"
    srv = control._UnixHTTPServer(str(path), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        client = SocketTransport(path)
        client.call("hello")
        assert client.offset == pytest.approx(1000.0, abs=0.2)
    finally:
        srv.shutdown()
        srv.server_close()


# ----- the SSH tunnel, with a stand-in for ssh ------------------------------------------------


FAKE_SSH = """#!{python}
import os, sys
args = sys.argv[1:]
if "-G" in args:
    print("hostname vm.example.org")
    sys.exit(0)
if "-N" in args:
    local, remote = args[args.index("-L") + 1].split(":", 1)
    os.execvp("socat", ["socat", "UNIX-LISTEN:" + local + ",fork,mode=600", "UNIX-CONNECT:" + remote])
os.execvp("sh", ["sh", "-c", args[-1]])
"""


@pytest.fixture
def fake_ssh(short_tmp):
    if shutil.which("socat") is None:
        pytest.skip("socat is not installed")
    path = short_tmp / "ssh"
    path.write_text(FAKE_SSH.format(python=sys.executable))
    path.chmod(0o755)
    return str(path)


def test_tunnel_finds_the_socket_and_forwards_it(server, fake_ssh, monkeypatch, short_tmp):
    from vram_orchestrator import remote

    monkeypatch.setenv("VRAM_ORCH_SOCKET", str(server[2]))  # where the "remote" daemon listens
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_tmp))
    tunnel = remote.SshTunnel("me@vm", ssh=fake_ssh)
    tunnel.start()
    try:
        assert stat.S_IMODE(tunnel.local_path.parent.stat().st_mode) == 0o700
        from vram_orchestrator.client import SocketTransport

        assert SocketTransport(tunnel.local_path).call("hello")["headless"] is True
        assert tunnel.hostname() == "vm.example.org"
    finally:
        tunnel.close()
    assert not tunnel.local_path.exists() and not tunnel.alive()


def test_tunnel_says_when_nothing_runs_there(fake_ssh, monkeypatch, short_tmp):
    from vram_orchestrator import remote

    monkeypatch.setenv("VRAM_ORCH_SOCKET", str(short_tmp / "nothing.sock"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_tmp))
    with pytest.raises(remote.TunnelError, match="No headless VRAM Orchestrator is running on me@vm"):
        remote.SshTunnel("me@vm", ssh=fake_ssh).start()


def test_tunnel_reports_ssh_failures(short_tmp, monkeypatch):
    from vram_orchestrator import remote

    failing = short_tmp / "ssh"
    failing.write_text("#!/bin/sh\necho 'me@vm: Permission denied (publickey).' >&2\nexit 255\n")
    failing.chmod(0o755)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_tmp))
    with pytest.raises(remote.TunnelError, match="(?s)Permission denied.*key only"):
        remote.SshTunnel("me@vm", ssh=str(failing)).start()


def test_ssh_never_asks_for_a_password():
    from vram_orchestrator import remote

    opts = dict(zip(remote.SSH_OPTIONS[1::2], [None] * len(remote.SSH_OPTIONS)))
    assert {"BatchMode=yes", "PasswordAuthentication=no", "KbdInteractiveAuthentication=no"} <= set(opts)


# ----- the GUI on a remote orchestrator --------------------------------------------------------


def test_settings_gray_out_what_is_for_the_desktop(server, qapp):
    from vram_orchestrator.client import OrchestratorClient, SocketTransport
    from vram_orchestrator.form_tools import DESKTOP_ONLY
    from vram_orchestrator.settings_dialog import SettingsDialog

    transport = SocketTransport(server[2])
    ro = OrchestratorClient(transport, transport.call("hello"), "me@vm")
    d = SettingsDialog(ro.config, ro)
    try:
        assert d.windowTitle().endswith("— me@vm")
        for box in (d.general.login, d.general.stop_on_quit, d.general.auto_compositor, d.general.compositor_exit,
                    d.services.f_compositor):
            assert not box.isEnabled() and box.toolTip().startswith(DESKTOP_ONLY), box.text()
        assert d.general.speed_seconds.isEnabled() and d.general.margin.isEnabled()
        assert d.llama_page.presets.store.__class__.__name__ == "Remote"  # over the control API
    finally:
        d.reject()
        shiboken6.delete(d)  # as the tray does: left to exit, PySide deletes it out of order


def test_tray_on_this_machine_has_no_host(server, qapp):
    from vram_orchestrator.tray import Tray

    tray = Tray(qapp, connect(server, "in_process"))
    try:
        texts = [a.text() for a in tray.menu.actions()]
        assert texts[-1] == "Quit" and not texts[0].startswith("On ")
        assert tray._browser_url("http://127.0.0.1:8081/x") == "http://127.0.0.1:8081/x"
    finally:
        tray.close()


def test_tray_names_the_host_and_opens_pages_there(server, qapp):
    from vram_orchestrator.client import OrchestratorClient, SocketTransport
    from vram_orchestrator.tray import Tray

    transport = SocketTransport(server[2])
    ro = OrchestratorClient(transport, transport.call("hello"), "me@vm")
    tray = Tray(qapp, ro)
    try:
        texts = [a.text() for a in tray.menu.actions()]
        assert texts[0] == "On me@vm" and texts[-1] == "Quit (me@vm keeps running)"
        assert tray.icon.toolTip().startswith("VRAM Orchestrator on me@vm")
        assert tray._browser_url("http://127.0.0.1:8081/x") == "http://vm:8081/x"
        assert tray._browser_url("http://10.0.0.5:8081") == "http://10.0.0.5:8081"
        ro.connected, ro.error = False, "ssh ended"
        tray.rebuild_menu()
        assert tray.menu.actions()[0].text() == "On me@vm — not connected, retrying…"
    finally:
        tray.close()


def test_logs_tab_reads_a_remote_orchestrators_logs(server, qapp):
    from vram_orchestrator.logs_tab import LogsTab

    orch, _srv, _path = server
    orch.procs["sleeper"].log.write("===== starting: sleeper")
    tab = LogsTab(connect(server, "socket"))
    names = [tab.sources.item(i).text() for i in range(tab.sources.count())]
    assert names == ["VRAM Orchestrator", "Sleeper", "All logs", "", "Request logs"]
    orch.log_request("sleeper", "10.0.0.2", "POST", "/v1/chat/completions", "Qwen", 1.0)
    tab.sources.setCurrentRow(4)  # the request logs, read where the orchestrator runs
    assert "From: 10.0.0.2\tPOST /v1/chat/completions\tQwen (waited 1 s)" in tab.text.toPlainText()
    tab.sources.setCurrentRow(1)
    assert tab.text.toPlainText().endswith("===== starting: sleeper")
    orch.procs["sleeper"].log.write("===== stopped (exit code 0)")
    tab.refresh()
    assert tab.text.toPlainText().endswith("===== stopped (exit code 0)")
    orch.procs["sleeper"].log.raw_path.parent.mkdir(parents=True, exist_ok=True)
    orch.procs["sleeper"].log.raw_path.write_text("console\n")
    tab.clear.click()  # one service's log: no question, both files emptied on the server
    assert orch.procs["sleeper"].log_path.read_text() == "" and tab.text.toPlainText() == ""
    assert orch.procs["sleeper"].log.raw_path.read_text() == ""
    shiboken6.delete(tab)


def test_gpu_processes_tab_over_the_api(server, qapp, monkeypatch):
    """The GPU processes tab's calls (process info, memory, ending a process) through a real server."""
    import subprocess

    from vram_orchestrator.gpu import GpuSnapshot
    from vram_orchestrator.gpu_tab import GpuProcessesTab

    orch, _srv, path = server
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        snap = GpuSnapshot(total=8 << 30, free=4 << 30, per_pid={victim.pid: 1 << 30}, kinds={victim.pid: "compute"})
        monkeypatch.setattr(orch.gpu, "snapshot", lambda: snap)
        ro = connect(server, "socket")

        name, user, cmd = ro.process_info(victim.pid)
        assert name.startswith("python") and "time.sleep(60)" in cmd and user

        tab = GpuProcessesTab(ro)
        tab.refresh()
        assert tab.table.topLevelItemCount() == 1 and "time.sleep" in tab.table.topLevelItem(0).text(6)
        shiboken6.delete(tab)

        with pytest.raises(PermissionError, match="does not use the GPU"):
            ro.kill_pid(os.getpid(), False)  # not holding GPU memory: refused
        ro.kill_pid(victim.pid, False)
        assert victim.wait(5) == -15
    finally:
        if victim.poll() is None:
            victim.kill()


def test_client_follows_a_restarted_orchestrator(server):
    """A new run of the orchestrator (it restarted, or its machine rebooted and its clock started
    again near zero): the client forgets what it kept of the old run, so the timeline goes on."""
    from vram_orchestrator.client import InProcess, OrchestratorClient

    orch, _srv, _path = server
    transport = InProcess(control.ControlService(orch))
    ro = OrchestratorClient(transport, transport.call("hello"))
    old = ro.instance
    orch.timeline.samples.append(Sample(time.monotonic(), {"gpu": 1.0}, {}))
    ro.poll()
    ro.timeline.samples[-1].t += 10_000  # the old run's clock, far ahead of the new one's
    ro.profiler.version = 7
    transport.service = control.ControlService(orch)  # the new run
    orch.timeline.samples.append(Sample(time.monotonic(), {"gpu": 2.0}, {}))
    ro.poll()
    assert ro.instance != old and ro.timeline.samples and ro.timeline.samples[-1].system == {"gpu": 2.0}
    assert all(s.t < time.monotonic() + 1 for s in ro.timeline.samples)  # nothing of the old run
    assert ro.profiler.version != 7


def test_losing_the_worker_is_a_warning_and_getting_it_back_a_success(server):
    """Toasts: a lost connection is a warning (the worker may just be restarting), the
    reconnection a green check."""
    from vram_orchestrator.client import InProcess, OrchestratorClient
    from vram_orchestrator.events import EventLevel

    class Flaky(InProcess):
        down = False

        def call(self, method, *args, timeout=None):
            if self.down:
                raise ConnectionError("lost the connection: refused")
            return super().call(method, *args)

    orch, _srv, _path = server
    transport = Flaky(control.ControlService(orch))
    ro = OrchestratorClient(transport, transport.call("hello"), "vm")
    ro.start()
    try:
        transport.down = True
        deadline = time.monotonic() + 5
        while ro.connected and time.monotonic() < deadline:
            time.sleep(0.05)
        transport.down = False
        deadline = time.monotonic() + 10  # it tries again every 3 s
        while not ro.connected and time.monotonic() < deadline:
            time.sleep(0.05)
        levels = [(e.level, e.message.split(":")[0]) for e in ro.drain_events() if "vm" in e.message]
        assert levels == [(EventLevel.WARNING, "Lost the connection to vm"), (EventLevel.SUCCESS, "Connected to vm again.")]
    finally:
        ro.shutdown()


def test_each_level_has_its_toast_icon(qapp):
    from PySide6.QtWidgets import QSystemTrayIcon

    from vram_orchestrator.events import EventLevel
    from vram_orchestrator.tray_icons import check_icon, toast_icon

    assert toast_icon(EventLevel.ERROR) == QSystemTrayIcon.Critical
    assert toast_icon(EventLevel.WARNING) == QSystemTrayIcon.Warning
    assert toast_icon(EventLevel.INFO) == QSystemTrayIcon.Information
    assert toast_icon(EventLevel.SUCCESS) is check_icon() and not check_icon().isNull()


def test_notify_logs_every_level(server, caplog):
    import logging

    from vram_orchestrator.events import EventLevel

    orch, _srv, _path = server
    with caplog.at_level(logging.INFO, logger="vram_orchestrator"):
        orch.notify(EventLevel.SUCCESS, "it went well")
    assert "it went well" in caplog.text and orch.drain_events()[-1].level == EventLevel.SUCCESS
