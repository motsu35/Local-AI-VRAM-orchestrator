"""Entry point: VRAM Orchestrator tray app."""

from __future__ import annotations

import fcntl
import logging
import logging.handlers
import shutil
import signal
import sys

from .config import APP_DIR, CONFIG_PATH, LLAMA_PRESETS_PATH, STATE_DIR, Config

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


def single_instance():
    lock = open(STATE_DIR / "orchestrator.lock", "w")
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


def main() -> int:
    setup_logging()
    lock = single_instance()
    if lock is None:
        log.error("VRAM Orchestrator is already running")
        return 1

    if not LLAMA_PRESETS_PATH.exists():
        shutil.copy(APP_DIR / "llama-presets.example.ini", LLAMA_PRESETS_PATH)
    config = Config.load(CONFIG_PATH)

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

    from . import api, desktop
    from .orchestrator import Orchestrator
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

    orch = Orchestrator(config)
    try:
        server = api.serve(orch, config.general.api_host, config.general.api_port)
    except OSError as e:
        QMessageBox.critical(None, "VRAM Orchestrator", f"Cannot listen on port {config.general.api_port}: {e}")
        return 1

    def on_config_saved(new_config: Config) -> None:
        new_config.save(CONFIG_PATH)
        orch.apply_config(new_config)

    tray = Tray(app, orch, config, on_config_saved)
    orch.start()

    # Let Python handle SIGINT/SIGTERM promptly while Qt's loop runs.
    from PySide6.QtCore import QTimer

    wake = QTimer()
    wake.timeout.connect(lambda: None)
    wake.start(500)

    code = app.exec()
    log.info("Shutting down")
    orch.shutdown()
    server.shutdown()
    teardown(app, tray, wake)
    return code


if __name__ == "__main__":
    sys.exit(main())
