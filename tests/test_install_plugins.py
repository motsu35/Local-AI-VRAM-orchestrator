"""plugins/install_plugins.sh, driven through a pseudo-terminal as a person would use it."""

import os
import pty
import re
import select
import shutil
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b[()][A-Z0-9]|\x1b[=>]")
UP, DOWN, KILL_LINE = b"\x1b[A", b"\x1b[B", b"\x15"


@pytest.fixture
def sandbox(tmp_path):
    """A copy of plugins/ in an app folder, and tools in folders of their own."""
    app = tmp_path / "a" / "b" / "app"
    app.mkdir(parents=True)
    shutil.copytree(REPO / "plugins", app / "plugins", ignore=shutil.ignore_patterns(".install.conf", "__pycache__"))
    tools = tmp_path / "tools"
    (tools / "ComfyUI" / "custom_nodes").mkdir(parents=True)
    (tools / "invoke").mkdir()
    (tools / "invoke" / "invokeai.yaml").touch()
    (tools / "forge" / "extensions").mkdir(parents=True)
    return app / "plugins", tools


class Terminal:
    def __init__(self, script: Path, env: dict):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.environ.update(env)
            os.execv("/bin/bash", ["bash", str(script)])
        self.out = b""
        self.read(1.0)

    def read(self, seconds: float = 0.3) -> None:
        end = time.time() + seconds
        while time.time() < end:
            ready, _, _ = select.select([self.fd], [], [], 0.05)
            if ready:
                try:
                    self.out += os.read(self.fd, 65536)
                except OSError:
                    return

    def send(self, data: bytes, seconds: float = 0.3) -> None:
        os.write(self.fd, data)
        self.read(seconds)

    @property
    def text(self) -> str:
        return ANSI.sub("", self.out.decode(errors="replace"))

    def close(self) -> int:
        self.read(0.5)
        _, status = os.waitpid(self.pid, 0)
        return os.waitstatus_to_exitcode(status)


def test_pick_tools_give_folders_link_and_print_the_filter(sandbox, tmp_path):
    plugins, tools = sandbox
    term = Terminal(plugins / "install_plugins.sh", {"TERM": "xterm", "VRAM_ORCH_CONFIG": str(tmp_path / "none.toml")})
    assert "[ ] ComfyUI" in term.text and "[x] Open WebUI" in term.text  # nothing found where Stability Matrix puts it
    term.send(b" ")  # ComfyUI
    term.send(DOWN + b" ")  # InvokeAI
    term.send(DOWN + b" ")  # Forge
    term.send(UP + UP + UP + UP)  # wraps round to Open WebUI
    term.send(b"\r", 0.8)
    term.send(KILL_LINE + f"{tools}/Comf".encode() + b"\t", 0.6)  # Tab completes the folder
    term.send(b"\r")
    term.send(KILL_LINE + f"{tools}/invoke/nodes".encode() + b"\r")  # the plugin folder itself is fine too
    term.send(KILL_LINE + f"{tools}/nope".encode() + b"\r")
    assert "no such folder. Try again" in term.text
    term.send(KILL_LINE + f"{tools}/forge".encode() + b"\r", 1.0)
    assert "Press Enter to print the filter" in term.text
    assert "Admin Panel > Functions > Create" in term.text and "set it to Global" in term.text
    term.send(b"\r", 0.8)
    assert term.close() == 0
    assert "class Filter:" in term.text.split("Press Enter to print the filter")[-1]

    links = [tools / "ComfyUI/custom_nodes/vram_orchestrator", tools / "invoke/nodes/vram_orchestrator",
             tools / "forge/extensions/vram-orchestrator"]
    assert all(p.is_symlink() and p.resolve().parent.parent == plugins.resolve() for p in links)
    conf = (plugins / ".install.conf").read_text()
    assert f"path_comfyui={tools}/ComfyUI" in conf and f"path_invokeai={tools}/invoke" in conf

    # --uninstall takes the remembered folders, and leaves everything else alone.
    (tools / "forge/extensions/other").mkdir()
    r = subprocess.run(["bash", str(plugins / "install_plugins.sh"), "--uninstall"], capture_output=True, text=True)
    assert r.returncode == 0 and not any(p.exists() or p.is_symlink() for p in links)
    assert (tools / "forge/extensions/other").is_dir()


def test_a_real_folder_in_the_way_is_left_alone(sandbox, tmp_path):
    plugins, tools = sandbox
    (tools / "ComfyUI/custom_nodes/vram_orchestrator").mkdir()  # someone's own copy
    (plugins / ".install.conf").write_text(f"want_comfyui=1\npath_comfyui={tools}/ComfyUI\nwant_openwebui=0\n")
    term = Terminal(plugins / "install_plugins.sh", {"TERM": "xterm", "VRAM_ORCH_CONFIG": str(tmp_path / "none.toml")})
    assert "[x] ComfyUI" in term.text  # remembered from last time
    term.send(b"\r", 0.8)
    term.send(b"\r", 1.0)  # the remembered folder is offered: accept it
    assert term.close() == 0
    assert "exists and is not a link; left as it is" in term.text and "Done." in term.text
    assert not (tools / "ComfyUI/custom_nodes/vram_orchestrator").is_symlink()


def test_needs_a_terminal(sandbox):
    plugins, _tools = sandbox
    r = subprocess.run(["bash", str(plugins / "install_plugins.sh")], stdin=subprocess.DEVNULL, capture_output=True,
                       text=True)
    assert r.returncode == 1 and "Run this in a terminal" in r.stderr
