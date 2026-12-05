"""The tray app for a headless orchestrator on another machine (--remote [USER@]HOST).

SshTunnel asks HOST over SSH where the daemon's control socket is (control.FIND_SOCKET), then
forwards it to a private local socket with `ssh -N -L local.sock:remote.sock`. SSH does the
authentication, by key only: BatchMode turns password and keyboard-interactive prompts off, and
an unknown host key is refused (connect with plain ssh once to accept it).

The GUI then talks to it exactly as to an orchestrator on this machine (client.py), over that
socket. What the daemon does not offer (it has no desktop) shows as desktop-only.
"""

from __future__ import annotations

import hashlib
import logging
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

from . import control
from .control import RpcError

log = logging.getLogger(__name__)

SSH_OPTIONS = [
    "-o", "BatchMode=yes",  # never ask for a password or passphrase: keys (or an agent) only
    "-o", "PasswordAuthentication=no",
    "-o", "KbdInteractiveAuthentication=no",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=3",
]


class TunnelError(Exception):
    pass


# ----- the SSH tunnel --------------------------------------------------------------------------


def _private_dir() -> Path:
    run = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(run) if run and Path(run).is_dir() else Path(f"/tmp/vram-orchestrator-{os.getuid()}")
    d = base / "vram-orchestrator-remote"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    return d


class SshTunnel:
    def __init__(self, target: str, remote_socket: str | None = None, ssh: str = "ssh"):
        self.target = target
        self.remote_socket = remote_socket
        self.ssh = ssh
        name = hashlib.sha1(target.encode()).hexdigest()[:12]  # socket paths are short (108 bytes)
        self.local_path = _private_dir() / f"{name}.sock"
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()

    def _find_socket(self) -> str:
        try:
            r = subprocess.run([self.ssh, *SSH_OPTIONS, self.target, control.FIND_SOCKET],
                               capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise TunnelError(f"Could not run ssh: {e}") from None
        if r.returncode == 3:
            raise TunnelError(
                f"No headless VRAM Orchestrator is running on {self.target}.\n"
                "Start it there (helpers/install_headless_service.sh, or systemctl --user start vram-orchestrator)."
            )
        if r.returncode != 0 or not r.stdout.strip():
            raise TunnelError(f"ssh {self.target} failed:\n{(r.stderr or r.stdout).strip()}\n\n{_ssh_hint()}")
        return r.stdout.strip()

    def start(self) -> None:
        with self._lock:
            self._start()

    def _start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        remote = self.remote_socket or self._find_socket()
        try:
            self.local_path.unlink()
        except FileNotFoundError:
            pass
        cmd = [self.ssh, *SSH_OPTIONS, "-N", "-T", "-o", "ExitOnForwardFailure=yes",
               "-o", "StreamLocalBindUnlink=yes", "-L", f"{self.local_path}:{remote}", self.target]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, preexec_fn=lambda: os.umask(0o077))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                err = self.proc.stderr.read().decode(errors="replace").strip() if self.proc.stderr else ""
                raise TunnelError(f"ssh {self.target} ended: {err or 'no reason given'}\n\n{_ssh_hint()}")
            if self.local_path.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.connect(str(self.local_path))
                    return
                except OSError:
                    pass
            time.sleep(0.1)
        self.close()
        raise TunnelError(f"ssh {self.target} did not open the tunnel in time")

    def hostname(self) -> str:
        """The address `target` stands for (an alias's HostName in ~/.ssh/config), for opening a
        service's page in this machine's browser. ssh -G reads the config without connecting."""
        try:
            r = subprocess.run([self.ssh, "-G", self.target], capture_output=True, text=True, timeout=10,
                               stdin=subprocess.DEVNULL)
            for line in r.stdout.splitlines():
                if line.startswith("hostname "):
                    return line.split(" ", 1)[1].strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
        return self.target.rsplit("@", 1)[-1]

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self) -> None:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None
            try:
                self.local_path.unlink()
            except FileNotFoundError:
                pass


def _ssh_hint() -> str:
    return (
        "The connection uses your SSH key only (no passwords). Check that `ssh HOST` logs in without a "
        "prompt: the key is in ~/.ssh or your ssh-agent, and the host key was accepted once."
    )


# ----- the app -----------------------------------------------------------------------------------


def main_remote(target: str, remote_socket: str | None = None) -> int:
    import signal
    import sys

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

    from . import desktop
    from .__main__ import single_instance, teardown
    from .client import OrchestratorClient, SocketTransport
    from .tray import Tray

    app = QApplication(sys.argv)
    app.setApplicationName(f"VRAM Orchestrator ({target})")
    app.setDesktopFileName(desktop.APP_ID)
    app.setWindowIcon(QIcon(str(desktop.ICON)))
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    title = f"VRAM Orchestrator — {target}"

    lock = single_instance(f"remote-{hashlib.sha1(target.encode()).hexdigest()[:12]}.lock")
    if lock is None:
        QMessageBox.information(None, title, f"A VRAM Orchestrator window for {target} is already open.")
        return 1
    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, title, "No system tray is available.")
        return 1
    tunnel = SshTunnel(target, remote_socket)
    try:
        tunnel.start()
        transport = SocketTransport(tunnel.local_path)
        hello = transport.call("hello")
    except (TunnelError, ConnectionError, RpcError, OSError) as e:
        tunnel.close()
        QMessageBox.critical(None, title, f"Could not connect to {target}:\n\n{e}")
        return 1
    if hello.get("protocol") != control.PROTOCOL:
        tunnel.close()
        QMessageBox.critical(
            None, title,
            f"The orchestrator on {target} speaks version {hello.get('protocol')} of the control API, this one "
            f"{control.PROTOCOL}. Update both to the same version.",
        )
        return 1
    orch = OrchestratorClient(transport, hello, target, tunnel)
    tray = Tray(app, orch)
    orch.start()
    wake = QTimer()
    wake.timeout.connect(lambda: None)  # lets Python handle SIGINT while Qt's loop runs
    wake.start(500)
    log.info("Connected to %s (%s)", target, hello.get("host"))
    code = app.exec()
    orch.shutdown()
    teardown(app, tray, wake)
    return code
