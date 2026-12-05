"""./run_orchestrator.sh --uninstall, driven through a pseudo-terminal in a sandbox: a copy of the
app inside a made-up home folder, with tools of its own. systemctl and sudo are stand-ins that only
write down how they were called; nothing outside the sandbox is touched."""

import os
import pty
import re
import select
import shutil
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
DOWN = b"\x1b[B"


@pytest.fixture
def sandbox(tmp_path):
    home = tmp_path / "home"
    ai = home / "ai"
    app = ai / "functionals" / "vram_orchestrator"
    app.mkdir(parents=True)
    for name in ("vram_orchestrator", "plugins", "helpers"):
        shutil.copytree(REPO / name, app / name, ignore=shutil.ignore_patterns("__pycache__", ".install.conf"))
    # Tools
    (ai / "llama.cpp" / ".git").mkdir(parents=True)
    (ai / "llama.cpp" / "build" / "bin").mkdir(parents=True)
    (ai / "llama.cpp" / "build" / "bin" / "llama-server").touch()
    (ai / "_llm_models").mkdir()
    (ai / "_llm_models" / "m.gguf").touch()
    comfy = ai / "sm" / "Data" / "Packages" / "ComfyUI"
    (comfy / "venv" / "bin").mkdir(parents=True)
    (comfy / "venv" / "bin" / "python").touch()
    (comfy / "custom_nodes").mkdir()
    (comfy / "custom_nodes" / "vram_orchestrator").symlink_to(app / "plugins" / "comfyui" / "vram_orchestrator")
    (comfy / "custom_nodes" / "someone_elses").mkdir()
    (ai / "polystrata" / ".git").mkdir(parents=True)
    (ai / "polystrata" / "terminal" / ".venv" / "bin").mkdir(parents=True)
    (ai / "polystrata" / "terminal" / ".venv" / "bin" / "python").touch()
    (home / ".open-webui").mkdir()
    (app / "config.toml").write_text(textwrap.dedent(f"""\
        [[services]]
        id = "llama"
        name = "llama.cpp"
        kind = "llamacpp"
        command = "{ai}/llama.cpp/build/bin/llama-server --models-dir {ai}/_llm_models --port 8081"
        cwd = "{ai}"

        [[services]]
        id = "comfyui"
        name = "ComfyUI"
        kind = "comfyui"
        command = "{comfy}/venv/bin/python main.py"
        cwd = "{comfy}"

        [[services]]
        id = "openwebui"
        name = "Open WebUI"
        kind = "generic"
        command = "uvx --python 3.11 open-webui@0.6.36 serve"
        cwd = "{ai}"
        env = {{ DATA_DIR = "{home}/.open-webui" }}

        [[services]]
        id = "polystrata"
        name = "PolyStrata"
        kind = "polystrata"
        command = "{ai}/polystrata/terminal/.venv/bin/python {app}/plugins/polystrata/launch.py --config x.json"
        cwd = "{ai}/polystrata/terminal"
        enabled = false

        [[services]]
        id = "shell"
        name = "Something in the top folder"
        kind = "generic"
        command = "{ai}/run-something.sh"
        cwd = "{ai}"
    """))
    (ai / "run-something.sh").touch()
    # What the orchestrator put outside its folder
    config_home = home / ".config"
    (config_home / "systemd" / "user").mkdir(parents=True)
    (config_home / "systemd" / "user" / "vram-orchestrator.service").write_text("[Service]\n")
    (config_home / "autostart").mkdir(parents=True)
    (config_home / "autostart" / "vram-orchestrator.desktop").write_text("[Desktop Entry]\n")
    run = tmp_path / "run"
    (run / "vram-orchestrator-remote").mkdir(parents=True)
    helper = tmp_path / "usr" / "libexec" / "vram-orchestrator"
    helper.mkdir(parents=True)
    calls = tmp_path / "calls.txt"
    for name in ("systemctl", "sudo"):
        fake = tmp_path / name
        fake.write_text(f"#!/bin/sh\necho \"{name} $*\" >> {calls}\n")
        fake.chmod(0o755)
    env = {
        "HOME": str(home), "XDG_CONFIG_HOME": str(config_home), "XDG_DATA_HOME": str(home / ".local/share"),
        "XDG_RUNTIME_DIR": str(run), "VRAM_ORCH_STATE": str(app / "state"), "VRAM_ORCH_CONFIG": str(app / "config.toml"),
        "TERM": "xterm", "PATH": os.environ["PATH"],
    }
    (app / "state").mkdir()
    start = textwrap.dedent(f"""\
        import sys
        sys.path.insert(0, {str(app)!r})
        from pathlib import Path
        import vram_orchestrator.uninstall as U
        U.SYSTEMCTL = [{str(tmp_path / 'systemctl')!r}, "--user"]
        U.SUDO = [{str(tmp_path / 'sudo')!r}]
        U.HELPER_FILES = [Path({str(helper)!r})]
        sys.exit(U.main(headless=True))
    """)
    return SimpleSandbox(tmp_path, home, ai, app, comfy, calls, env, start)


class SimpleSandbox:
    def __init__(self, tmp, home, ai, app, comfy, calls, env, start):
        self.tmp, self.home, self.ai, self.app, self.comfy, self.calls, self.env, self.start = (
            tmp, home, ai, app, comfy, calls, env, start)


class Terminal:
    def __init__(self, argv: list[str], env: dict, cwd: Path):
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(cwd)
            os.execve(argv[0], argv, env)
        self.out = b""
        self.read(1.5)

    def read(self, seconds: float = 0.4) -> None:
        end = time.time() + seconds
        while time.time() < end:
            ready, _, _ = select.select([self.fd], [], [], 0.05)
            if ready:
                try:
                    self.out += os.read(self.fd, 65536)
                except OSError:
                    return

    def send(self, data: bytes, seconds: float = 0.5) -> None:
        os.write(self.fd, data)
        self.read(seconds)

    @property
    def text(self) -> str:
        return ANSI.sub("", self.out.decode(errors="replace"))

    def screen(self) -> str:
        """What is on the screen now: since the last clear."""
        return self.text.rsplit("VRAM Orchestrator: uninstall", 1)[-1]

    def close(self) -> int:
        self.read(0.5)
        _, status = os.waitpid(self.pid, 0)
        return os.waitstatus_to_exitcode(status)


def test_uninstall_end_to_end(sandbox):
    sb = sandbox
    term = Terminal([sys.executable, "-I", "-c", sb.start], sb.env, sb.app)
    first = term.screen()
    for what in ("headless systemd user service", "start on login", "remote connections' sockets",
                 "GPU counter helper (installed as root)", "(needs sudo)", "headless service is stopped first"):
        assert what in first, what
    term.send(b"y\r", 1.5)

    summary = term.screen()
    assert f"program: still on disk at {sb.ai}/llama.cpp" in summary
    assert f"models: still on disk at {sb.ai}/_llm_models" in summary
    assert f"program: still on disk at {sb.comfy}  (installed by Stability Matrix" in summary
    assert "runs through uvx" in summary and f"data: still on disk at {sb.home}/.open-webui" in summary
    assert "PolyStrata (disabled)" in summary and f"program: still on disk at {sb.ai}/polystrata" in summary
    assert "you choose which ones on the next screen" in summary.lower()
    assert "(holds the orchestrator itself)" in summary  # the top folder, through the last service
    term.send(b"y\r", 1.0)

    rows = term.screen()
    assert "Space tick or untick" in rows and "Enter delete the ticked ones" in rows
    assert str(sb.ai) + "\n" not in rows.replace("  (", "\n")  # the top folder is never offered
    # Rows: llama program, llama models, ComfyUI, Open WebUI data, PolyStrata. Tick llama.cpp and
    # Open WebUI's data.
    term.send(b" ")
    term.send(DOWN + DOWN + DOWN + b" ")
    assert term.screen().count("[x]") == 2
    term.send(b"\r", 1.0)
    assert f"deleted {sb.ai}/llama.cpp" in term.text and f"deleted {sb.home}/.open-webui" in term.text
    term.send(b"\r", 1.0)  # Press Enter to continue

    plugins = term.screen()
    assert f"ComfyUI: {sb.comfy}/custom_nodes/vram_orchestrator" in plugins
    term.send(b"y\r", 2.0)

    final = term.screen()
    assert "The uninstall was successful." in final
    assert f"rm -r {sb.app}" in final and "Press Enter to quit the uninstaller" in final
    assert "delete the \"VRAM Orchestrator gate\" filter" not in final  # its data went: nothing to tell
    assert "loginctl disable-linger" in final and "serve/server.py" in final
    term.send(b"\r")
    assert term.close() == 0

    # What is gone and what stays
    assert not (sb.ai / "llama.cpp").exists() and not (sb.home / ".open-webui").exists()
    assert (sb.ai / "_llm_models" / "m.gguf").exists() and (sb.ai / "polystrata").exists()
    assert (sb.ai / "run-something.sh").exists() and sb.app.exists()
    assert not (sb.comfy / "custom_nodes" / "vram_orchestrator").is_symlink()
    assert (sb.comfy / "custom_nodes" / "someone_elses").is_dir()
    assert not (sb.home / ".config/systemd/user/vram-orchestrator.service").exists()
    assert not (sb.home / ".config/autostart/vram-orchestrator.desktop").exists()
    assert not (sb.tmp / "run" / "vram-orchestrator-remote").exists()
    calls = sb.calls.read_text().splitlines()
    assert calls[0] == "systemctl --user disable --now vram-orchestrator.service"
    assert "systemctl --user daemon-reload" in calls
    assert f"sudo {sb.app}/helpers/install_gpu_counters_helper.sh --uninstall" in calls


def test_saying_no_changes_nothing(sandbox):
    sb = sandbox
    term = Terminal([sys.executable, "-I", "-c", sb.start], sb.env, sb.app)
    term.send(b"\r", 1.0)  # default: no
    assert "Nothing was changed." in term.text
    assert term.close() == 0
    assert (sb.home / ".config/autostart/vram-orchestrator.desktop").exists()
    assert not sb.calls.exists()


def test_judge_never_offers_shared_or_outside_folders(tmp_path, monkeypatch):
    from vram_orchestrator import uninstall as U
    from vram_orchestrator.config import ServiceConfig

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    tool = tmp_path / "home" / "tools" / "x"
    (tool / "bin").mkdir(parents=True)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    reports = [
        U.ServiceReport(ServiceConfig("a", "A", "generic", ""), [U.Found("program", tool)]),
        U.ServiceReport(ServiceConfig("b", "B", "generic", ""), [U.Found("program", tmp_path / "home" / "tools")]),
        U.ServiceReport(ServiceConfig("c", "C", "generic", ""), [U.Found("data", outside)]),
        U.ServiceReport(ServiceConfig("d", "D", "generic", ""), [U.Found("data", tmp_path / "home")]),
        U.ServiceReport(ServiceConfig("e", "E", "generic", ""), [U.Found("data", tmp_path / "home" / "gone")]),
    ]
    U.judge(reports)
    verdicts = [(f.removable, f.why) for r in reports for f in r.found]
    assert verdicts[0] == (True, "")
    assert verdicts[1] == (False, "holds other services' folders")
    assert verdicts[2][0] is False and "outside your home folder" in verdicts[2][1]
    assert verdicts[3][0] is False
    assert verdicts[4] == (False, "not on disk")


def test_program_folders(tmp_path):
    from vram_orchestrator import uninstall as U
    from vram_orchestrator.config import ServiceConfig

    (tmp_path / "llama.cpp" / ".git").mkdir(parents=True)
    svc = ServiceConfig("l", "l", "llamacpp", "")
    assert U.program_dir(svc, tmp_path / "llama.cpp/build/bin/llama-server") == tmp_path / "llama.cpp"
    (tmp_path / "poly" / ".git").mkdir(parents=True)
    assert U.program_dir(svc, tmp_path / "poly/terminal/.venv/bin/python") == tmp_path / "poly"  # its checkout
    comfy = ServiceConfig("c", "c", "comfyui", "", cwd=str(tmp_path / "Comfy"))
    assert U.program_dir(comfy, tmp_path / "Comfy/venv/bin/python") == tmp_path / "Comfy"
