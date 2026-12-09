"""Shared test setup. Before the package is imported, every file the orchestrator reads or writes
(config.toml, the presets files, state/, the control socket, ~/.config autostart entries, ~/.ssh)
points into a temporary folder, so no test can touch this machine's real setup however it is
written. Tests that need a clean folder of their own still use tmp_path."""

import os
import shutil
import tempfile
from pathlib import Path

import pytest

ROOT = Path(tempfile.mkdtemp(prefix="vo-tests-"))
for name in ("home", "config", "state", "run"):
    (ROOT / name).mkdir()
(ROOT / "run").chmod(0o700)
os.environ.update(
    VRAM_ORCH_CONFIG=str(ROOT / "config" / "config.toml"),
    VRAM_ORCH_STATE=str(ROOT / "state"),
    VRAM_ORCH_SOCKET=str(ROOT / "run" / "vram-orchestrator.sock"),
    HOME=str(ROOT / "home"),
    XDG_CONFIG_HOME=str(ROOT / "home" / ".config"),
    XDG_DATA_HOME=str(ROOT / "home" / ".local" / "share"),
    XDG_RUNTIME_DIR=str(ROOT / "run"),
    QT_QPA_PLATFORM="offscreen",
)

_APP: list = []  # the QApplication outlives every widget, or garbage collection crashes Qt


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    if not _APP:
        _APP.append(QApplication.instance() or QApplication([]))
    return _APP[0]


@pytest.fixture
def root_program() -> Path:
    """A program owned by root along its whole path, for the root helper's checks: /usr/bin/true, or
    /bin/true where /bin is not merged into /usr/bin (Alpine). Only system folders are searched."""
    found = shutil.which("true", path="/usr/bin:/bin")
    if found is None:
        pytest.skip("no root-owned 'true' in /usr/bin or /bin")
    return Path(found)


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(ROOT, ignore_errors=True)
