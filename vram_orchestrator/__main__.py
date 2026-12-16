"""Entry point.

    python -m vram_orchestrator                  the tray app, managing this machine
    python -m vram_orchestrator --headless       no GUI: a daemon (e.g. a systemd user service on a
                                                 VM) that a GUI elsewhere connects to
    python -m vram_orchestrator --remote USER@HOST
                                                 the tray app for a headless orchestrator on HOST,
                                                 reached over SSH (key login only)
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import logging.handlers
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .background import background
from .config import APP_DIR, CONFIG_PATH, STATE_DIR, Config, ensure_files

log = logging.getLogger("vram_orchestrator")


def setup_logging() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # Logs, console output and profiler captures can hold paths, model names and prompts: yours only.
    STATE_DIR.chmod(0o700)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    file_handler = logging.handlers.RotatingFileHandler(
        STATE_DIR / "orchestrator.log", maxBytes=2_000_000, backupCount=2
    )
    file_handler.setFormatter(fmt)
    stream = logging.StreamHandler()
    stream.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(stream)


def single_instance(name: str = "orchestrator.lock"):
    lock = open(STATE_DIR / name, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    return lock


def teardown(app, tray, *timers) -> None:
    """Delete the Qt objects in order before the interpreter exits (see Tray.close)."""
    for t in timers:
        t.stop()
    tray.close()
    app.shutdown()  # PySide: deletes the QApplication and what is left, before Python's own cleanup


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="vram_orchestrator", description="VRAM Orchestrator")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true",
                      help="run without a GUI (a daemon); a GUI elsewhere connects with --remote")
    mode.add_argument("--remote", metavar="[USER@]HOST",
                      help="show and control the headless orchestrator on HOST, over SSH (key login only)")
    p.add_argument("--remote-socket", metavar="PATH",
                   help="with --remote: the control socket's path on HOST, if not where it is looked for")
    p.add_argument("--uninstall", action="store_true",
                   help="remove what the orchestrator installed outside its folder (with --headless: its "
                        "systemd service too), and optionally the services' own folders and plugins")
    args = p.parse_args(argv)
    if args.uninstall and args.remote:
        p.error("--uninstall runs on the machine to uninstall from, not with --remote")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.uninstall:
        if not sys.stdin.isatty():
            print("Run the uninstaller in a terminal: it asks what to remove.", file=sys.stderr)
            return 1
        from .uninstall import main as uninstall

        return uninstall(headless=args.headless)
    setup_logging()
    if args.remote:
        from .remote import main_remote

        return main_remote(args.remote, args.remote_socket)
    lock = single_instance()
    if lock is None:
        log.error("VRAM Orchestrator is already running")
        return 1
    if args.headless:
        return main_headless()

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

    from . import control, desktop
    from .client import OrchestratorClient
    from .tray import Tray

    app = QApplication(sys.argv)
    app.setApplicationName("VRAM Orchestrator")
    app.setDesktopFileName(desktop.APP_ID)
    app.setWindowIcon(QIcon(str(desktop.ICON)))
    app.setQuitOnLastWindowClosed(False)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())

    if not QSystemTrayIcon.isSystemTrayAvailable():
        QMessageBox.critical(None, "VRAM Orchestrator", "No system tray is available.")
        return 1

    try:
        orch, server = start_core(headless=False)
    except OSError as e:
        QMessageBox.critical(None, "VRAM Orchestrator", str(e))
        return 1
    # The GUI talks to the orchestrator through the control API, in this process: the same way
    # as to a headless one on another machine.
    client = OrchestratorClient.in_process(control.ControlService(orch, headless=False))
    tray = Tray(app, client)
    restart = threading.Event()
    orch.updater.restart = restart.set
    orch.start()
    client.start()

    # Let Python handle SIGINT/SIGTERM promptly while Qt's loop runs, and notice a restart asked for on
    # another thread (an update).
    from PySide6.QtCore import QTimer

    wake = QTimer()
    wake.timeout.connect(lambda: app.exit(0) if restart.is_set() else None)
    wake.start(500)

    code = app.exec()
    log.info("Shutting down")
    client.shutdown()
    orch.shutdown(stop_services=restart.is_set())
    if restart.is_set():  # the services are gone before the new version looks for them
        orch.wait_stopped(orch.config.general.stop_timeout)
    server.shutdown()
    teardown(app, tray, wake)
    if restart.is_set():
        start_again()
    return code


def start_again(*args: str) -> None:
    """Start the orchestrator anew in this process's place. The lock and the sockets close with it."""
    log.info("Starting again")
    logging.shutdown()
    os.chdir(APP_DIR)  # where "-m vram_orchestrator" finds it
    os.execv(sys.executable, [sys.executable, "-m", "vram_orchestrator", *args])


def start_core(headless: bool):
    """What both modes run: this machine's files (from the examples on a first start), the
    orchestrator, and the plugin API. Raises OSError when the plugin API's port is taken."""
    from . import api
    from .orchestrator import Orchestrator

    for path in ensure_files():
        log.info("Wrote %s from its example", path)
    config = Config.load(CONFIG_PATH)
    orch = Orchestrator(config, headless=headless, config_path=CONFIG_PATH)
    try:
        server = api.serve(orch, config.general.api_host, config.general.api_port)
    except OSError as e:
        raise OSError(f"Cannot listen on port {config.general.api_port}: {e}") from None
    return orch, server


def main_headless() -> int:
    """The orchestrator without Qt: plugin API, control API on a Unix socket, services. Runs until
    SIGTERM / SIGINT; its services stop with it."""
    from . import control

    try:
        orch, server = start_core(headless=True)
    except OSError as e:
        log.error("%s", e)
        return 1
    stop = threading.Event()
    restart = threading.Event()

    def worker_action(action: str) -> None:
        """From a GUI over the control API: restart or stop this worker, once the call has been
        answered. Under systemd through systemctl, so the unit's state stays right."""
        unit = systemd_unit()

        def run() -> None:
            time.sleep(0.5)
            if unit and shutil.which("systemctl"):
                log.info("%s requested from a GUI: systemctl --user %s %s", action, action, unit)
                subprocess.run(["systemctl", "--user", "--no-block", action, unit], check=False)
            else:
                log.info("%s requested from a GUI", action)
                if action == "restart":
                    restart.set()
                stop.set()

        background(run, name="worker-action")

    orch.updater.restart = lambda: worker_action("restart")
    try:
        ctl = control.serve(control.ControlService(orch, headless=True, worker_action=worker_action))
    except (OSError, RuntimeError) as e:
        log.error("Cannot open the control socket: %s", e)
        server.shutdown()
        return 1
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    orch.start()
    log.info("Headless orchestrator running (config %s)", CONFIG_PATH)
    while not stop.wait(1.0):
        pass
    log.info("Shutting down")
    control.stop(ctl)
    orch.shutdown()  # stops the services (always, when headless)
    orch.wait_stopped(orch.config.general.stop_timeout)
    server.shutdown()
    if restart.is_set():  # not under systemd: start again in this process's place
        start_again("--headless")
    return 0


def systemd_unit() -> str | None:
    """The systemd unit this process runs in (vram-orchestrator.service), if any."""
    if not os.environ.get("INVOCATION_ID"):  # systemd sets it for the processes of a unit
        return None
    try:
        return unit_from_cgroup(Path("/proc/self/cgroup").read_text())
    except OSError:
        return None


def unit_from_cgroup(text: str) -> str | None:
    """"0::/user.slice/.../user@1000.service/app.slice/vram-orchestrator.service" -> the last service."""
    for part in reversed(text.strip().split("/")):
        if part.endswith(".service") and not part.startswith("user@"):
            return part
    return None


if __name__ == "__main__":
    sys.exit(main())
