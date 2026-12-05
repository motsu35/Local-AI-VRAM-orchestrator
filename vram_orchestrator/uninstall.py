"""Uninstaller: ./run_orchestrator.sh --uninstall (desktop) or --headless --uninstall (a VM).

1. Removes what the orchestrator put outside its own folder: the headless systemd user service,
   the start-menu and autostart entries, the GPU counter helper (root; asks sudo), its sockets,
   and test profiles a benchmark left beside PolyStrata's.
2. Shows where each configured service (enabled or not) still is on disk, and offers to delete
   any of them (a list: ↑/↓, Space, Enter).
3. For the tools left on disk, offers to remove the orchestrator's plugins from them.
4. Says how it went, and that `rm -r <this folder>` finishes the job.

Nothing is deleted that contains this folder, another service's folder or your home folder, or
lies outside your home folder.
"""

from __future__ import annotations

import fcntl
import os
import shlex
import shutil
import subprocess
import sys
import termios
import time
import tty
from dataclasses import dataclass, field
from pathlib import Path

from .config import (
    APP_DIR,
    CONFIG_PATH,
    STATE_DIR,
    Config,
    ServiceConfig,
    ServiceKind,
    expand,
)

UNIT_NAME = "vram-orchestrator.service"
HELPER_FILES = [Path("/usr/local/libexec/vram-orchestrator"),
                Path("/usr/share/polkit-1/actions/org.vram-orchestrator.gpu-counters.policy")]
SYSTEMCTL = ["systemctl", "--user"]
SUDO = ["sudo"]
PLUGIN_LINKS = {  # kind -> where its plugin is linked, inside the tool's folder
    ServiceKind.COMFYUI: [("custom_nodes", "vram_orchestrator")],
    ServiceKind.INVOKEAI: [("nodes", "vram_orchestrator"), ("invokeai-root/nodes", "vram_orchestrator")],
    ServiceKind.FORGE: [("extensions", "vram-orchestrator")],
}
VENV_NAMES = ("venv", ".venv", "env")


# ----- what the orchestrator itself left outside its folder -----------------------------------


@dataclass
class Leftover:
    what: str
    path: Path
    root: bool = False  # needs sudo


def _config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def _data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")


def unit_path() -> Path:
    return _config_home() / "systemd" / "user" / UNIT_NAME


def own_leftovers(config: Config) -> list[Leftover]:
    from . import benchmark, strata_presets

    uid = os.getuid()
    run = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}")
    found = [
        Leftover("headless systemd user service", unit_path()),
        Leftover("start-menu entry", _data_home() / "applications" / "vram-orchestrator.desktop"),
        Leftover("start on login (autostart entry)", _config_home() / "autostart" / "vram-orchestrator.desktop"),
        Leftover("control socket", run / "vram-orchestrator.sock"),
        Leftover("remote connections' sockets", run / "vram-orchestrator-remote"),
        Leftover("sockets folder", Path(f"/tmp/vram-orchestrator-{uid}")),
    ]
    found += [Leftover("GPU counter helper (installed as root)", p, root=True) for p in HELPER_FILES]
    for svc in config.services:
        if svc.kind == ServiceKind.POLYSTRATA:
            for p in benchmark.stale_files(strata_presets.profiles_dir(svc)):
                found.append(Leftover("benchmark test profile", p))
    return [f for f in found if f.path.exists() or f.path.is_symlink()]


# ----- where the services are --------------------------------------------------------------------


@dataclass
class Found:
    what: str  # program, models, data
    path: Path
    removable: bool = True
    why: str = ""  # why not, or a remark


@dataclass
class ServiceReport:
    svc: ServiceConfig
    found: list[Found] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _repo_root(path: Path) -> Path:
    """The git checkout `path` belongs to, if it is at most two folders up; else `path`."""
    for cand in (path, path.parent, path.parent.parent):
        if (cand / ".git").exists():
            return cand
    return path


def program_dir(svc: ServiceConfig, exe: Path) -> Path:
    """The folder a tool is installed in, from the program its command runs."""
    parts = exe.parts
    if "build" in parts:  # e.g. llama.cpp/build/bin/llama-server
        root = Path(*parts[: len(parts) - 1 - parts[::-1].index("build")])
    elif exe.parent.name == "bin" and (exe.parent.parent.name in VENV_NAMES
                                       or (exe.parent.parent / "pyvenv.cfg").exists()):
        root = exe.parent.parent.parent  # the folder holding the virtualenv
    elif svc.workdir() and svc.kind in PLUGIN_LINKS:
        root = Path(svc.workdir())
    else:
        root = exe.parent
    return _repo_root(root)


def _arg(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv[:-1]):
        if a == flag:
            return argv[i + 1]
    return None


def report(svc: ServiceConfig) -> ServiceReport:
    rep = ServiceReport(svc)
    try:
        argv = svc.argv()
    except ValueError:
        argv = []
    exe = argv[0] if argv else ""
    if not exe:
        rep.notes.append("it has no command")
    elif os.sep not in exe:
        if exe in ("uvx", "uv"):
            rep.notes.append("runs through uvx: nothing of its own on disk, only uv's shared cache (~/.cache/uv)")
        elif exe in ("npx", "npm"):
            rep.notes.append("runs through npx: nothing of its own on disk, only npm's shared cache (~/.npm/_npx)")
            if "playwright" in svc.command:
                rep.notes.append("Playwright's browsers are in ~/.cache/ms-playwright (shared by every Playwright)")
        else:
            where = shutil.which(exe)
            rep.notes.append(f"runs {exe} from your PATH ({where or 'not found'}); not removed here")
    else:
        rep.found.append(Found("program", program_dir(svc, Path(exe))))
    if svc.kind == ServiceKind.LLAMACPP and (models := _arg(argv, "--models-dir")):
        rep.found.append(Found("models", Path(models)))
    for key, value in svc.env.items():
        if key.endswith(("_DIR", "_ROOT", "_HOME")) and key not in ("VIRTUAL_ENV",):
            rep.found.append(Found("data", Path(expand(value))))
    # Data inside the program's folder goes with it; one path once.
    programs = [f.path for f in rep.found if f.what == "program"]
    seen: list[Path] = []
    kept = []
    for f in rep.found:
        if f.what != "program" and any(_inside(f.path, p) for p in programs):
            continue
        if f.path not in seen:
            seen.append(f.path)
            kept.append(f)
    rep.found = kept
    return rep


def _inside(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


def judge(reports: list[ServiceReport]) -> None:
    """Mark what may be deleted, and say why not for the rest."""
    home = Path.home().resolve()
    app = APP_DIR.resolve()
    every = [f.path for r in reports for f in r.found]
    for rep in reports:
        for f in rep.found:
            path = f.path
            if not path.exists():
                f.removable, f.why = False, "not on disk"
            elif path.is_symlink():
                f.removable, f.why = False, "a link; delete it yourself"
            elif not path.is_dir():
                f.removable, f.why = False, "not a folder"
            else:
                real = path.resolve()
                if real == home or not real.is_relative_to(home):
                    f.removable, f.why = False, "outside your home folder (or is it): delete it yourself"
                elif real == app or app.is_relative_to(real) or real.is_relative_to(app):
                    f.removable, f.why = False, "holds the orchestrator itself"
                elif any(o.exists() and o.resolve() != real and o.resolve().is_relative_to(real) for o in every):
                    f.removable, f.why = False, "holds other services' folders"
            if f.removable and "/Data/Packages/" in str(f.path):
                f.why = "installed by Stability Matrix: it will still list it"


# ----- plugins -------------------------------------------------------------------------------


def plugin_links(svc: ServiceConfig, program: Path | None) -> list[Path]:
    """The orchestrator's plugin links in a tool's folder (links into this folder's plugins/)."""
    plugins = (APP_DIR / "plugins").resolve()
    bases = [b for b in (program, Path(svc.workdir()) if svc.workdir() else None) if b is not None]
    if "INVOKEAI_ROOT" in svc.env:
        bases.append(Path(expand(svc.env["INVOKEAI_ROOT"])))
    out = []
    for base in bases:
        for sub, name in PLUGIN_LINKS.get(svc.kind, []):
            link = base / sub / name
            if link.is_symlink() and Path(os.path.realpath(link)).is_relative_to(plugins) and link not in out:
                out.append(link)
    return out


# ----- the terminal ----------------------------------------------------------------------------


class Screen:
    def __init__(self, out=sys.stdout, inp=sys.stdin):
        self.out, self.inp = out, inp

    def clear(self, title: str) -> None:
        self.out.write("\x1b[2J\x1b[H")
        self.print(f"VRAM Orchestrator: uninstall{title}\n")

    def print(self, text: str = "") -> None:
        self.out.write(text + "\n")
        self.out.flush()

    def yes_no(self, question: str) -> bool:
        self.out.write(f"{question} [y/N] ")
        self.out.flush()
        answer = self.inp.readline().strip().lower()
        return answer in ("y", "yes")

    def enter(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()
        self.inp.readline()

    def _key(self) -> str:
        """One key press (an arrow key's whole escape sequence). The terminal is in cbreak mode."""
        fd = self.inp.fileno()
        ch = os.read(fd, 1)
        if ch == b"\x1b":
            ch += os.read(fd, 1)
            if ch == b"\x1b[":
                ch += os.read(fd, 1)
        return ch.decode(errors="replace")

    def pick(self, title: str, rows: list[str]) -> set[int]:
        """Rows to tick: ↑/↓ move, Space ticks, Enter confirms. Returns the ticked rows."""
        ticked: set[int] = set()
        cursor = 0
        fd = self.inp.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)  # for the whole list: switching per key loses keys typed in a row
        self.out.write("\x1b[?25l")
        try:
            while True:
                self.clear(title)
                self.print("↑/↓ move   Space tick or untick   Enter delete the ticked ones\n")
                for i, row in enumerate(rows):
                    mark = "[x]" if i in ticked else "[ ]"
                    line = f"{mark} {row}"
                    self.print(f" \x1b[7m> {line}\x1b[0m" if i == cursor else f"   {line}")
                key = self._key()
                if key in ("\x1b[A", "k"):
                    cursor = (cursor - 1) % len(rows)
                elif key in ("\x1b[B", "j"):
                    cursor = (cursor + 1) % len(rows)
                elif key == " ":
                    ticked ^= {cursor}
                elif key in ("\r", "\n"):
                    return ticked
                elif key in ("\x03", "q"):
                    return set()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            self.out.write("\x1b[?25h")
            self.out.flush()


# ----- steps ----------------------------------------------------------------------------------


def _locked() -> bool:
    """A GUI or headless orchestrator of this folder is running."""
    try:
        with open(STATE_DIR / "orchestrator.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    except OSError:
        return False


def _run(cmd: list[str], errors: list[str], what: str, quiet: bool = False) -> bool:
    try:
        r = subprocess.run(cmd, capture_output=quiet, text=True, stdin=None if not quiet else subprocess.DEVNULL)
    except OSError as e:
        errors.append(f"{what}: {e}")
        return False
    if r.returncode != 0:
        detail = (r.stderr or "").strip() if quiet else ""
        errors.append(f"{what}: {shlex.join(cmd)} exited with {r.returncode}" + (f" ({detail})" if detail else ""))
        return False
    return True


def remove_own(leftovers: list[Leftover], screen: Screen, errors: list[str]) -> None:
    unit = unit_path()
    if any(lo.path == unit for lo in leftovers):
        _run([*SYSTEMCTL, "disable", "--now", UNIT_NAME], errors, "stopping the systemd service", quiet=True)
    root_files = [lo for lo in leftovers if lo.root]
    for lo in leftovers:
        if lo.root:
            continue
        try:
            if lo.path.is_dir() and not lo.path.is_symlink():
                shutil.rmtree(lo.path)
            else:
                lo.path.unlink()
            screen.print(f"  ✓ removed {lo.what}: {lo.path}")
        except OSError as e:
            errors.append(f"{lo.what}: could not remove {lo.path}: {e}")
            screen.print(f"  ✗ {lo.what}: {e}")
    if any(lo.path == unit for lo in leftovers):
        _run([*SYSTEMCTL, "daemon-reload"], errors, "reloading systemd", quiet=True)
    if root_files:
        screen.print("  The GPU counter helper was installed as root: sudo asks for your password.")
        helper = APP_DIR / "helpers" / "install_gpu_counters_helper.sh"
        if _run([*SUDO, str(helper), "--uninstall"], errors, "removing the GPU counter helper"):
            screen.print("  ✓ removed the GPU counter helper")


def main(headless: bool = False, screen: Screen | None = None) -> int:
    screen = screen or Screen()
    errors: list[str] = []
    notes: list[str] = []
    title = " (headless)" if headless else ""
    config = Config.load(CONFIG_PATH) if CONFIG_PATH.exists() else Config()

    # --- 1. the orchestrator itself
    screen.clear(title)
    if _locked() and not unit_path().exists():
        screen.print("The VRAM Orchestrator is running. Quit it first (tray menu → Quit, or stop the headless")
        screen.print("one), then run the uninstaller again.")
        return 1
    leftovers = own_leftovers(config)
    screen.print(f"This uninstalls the VRAM Orchestrator in\n  {APP_DIR}\n")
    if leftovers:
        screen.print("It removes what it put outside that folder:")
        for lo in leftovers:
            screen.print(f"  - {lo.what}: {lo.path}" + ("  (needs sudo)" if lo.root else ""))
    else:
        screen.print("It put nothing outside that folder that is still there.")
    if unit_path().exists():
        screen.print("\nThe headless service is stopped first, and the services it runs with it.")
    screen.print()
    if not screen.yes_no("Uninstall?"):
        screen.print("Nothing was changed.")
        return 0
    screen.print()
    remove_own(leftovers, screen, errors)
    deadline = time.monotonic() + 30
    while _locked() and time.monotonic() < deadline:
        time.sleep(0.5)  # the stopped headless orchestrator stopping its services
    if headless or leftovers and any(lo.path == unit_path() for lo in leftovers):
        notes.append("Lingering is still on for your user (other services may use it). If you turned it on only "
                     "for this: loginctl disable-linger $USER")

    # --- 2. where the services are
    reports = [report(s) for s in config.services]
    judge(reports)
    screen.clear(title)
    if not reports:
        screen.print("No services are configured.")
    else:
        screen.print("Your services (all of them, enabled or not), and what of them is on disk:\n")
        for rep in reports:
            state = "" if rep.svc.enabled else " (disabled)"
            screen.print(f"{rep.svc.name}{state}")
            for f in rep.found:
                status = "still on disk at" if f.path.exists() else "not found at"
                screen.print(f"  {f.what}: {status} {f.path}" + (f"  ({f.why})" if f.why else ""))
            for note in rep.notes:
                screen.print(f"  {note}")
            screen.print()
    removable = [(rep, f) for rep in reports for f in rep.found if f.removable]
    removed: list[Path] = []
    if removable:
        screen.print("They are separate programs: uninstalling the orchestrator leaves them where they are.")
        if screen.yes_no("Would you like to remove any of them? (You choose which ones on the next screen.)"):
            rows = [f"{rep.svc.name} — {f.what}: {f.path}" + (f"  ({f.why})" if f.why else "") for rep, f in removable]
            ticked = screen.pick(title + ": remove services", rows)
            screen.clear(title)
            for i in sorted(ticked):
                rep, f = removable[i]
                try:
                    shutil.rmtree(f.path)
                    removed.append(f.path)
                    screen.print(f"  ✓ deleted {f.path}")
                except OSError as e:
                    errors.append(f"{rep.svc.name}: could not delete {f.path}: {e}")
                    screen.print(f"  ✗ {f.path}: {e}")
            if not ticked:
                screen.print("  Nothing deleted.")
            screen.enter("\nPress Enter to continue. ")

    # --- 3. plugins in the tools that are left
    left = []
    for rep in reports:
        program = next((f.path for f in rep.found if f.what == "program"), None)
        if program is not None and not program.exists():
            continue
        links = plugin_links(rep.svc, program)
        if links:
            left.append((rep, links))
    remembered = (APP_DIR / "plugins" / ".install.conf").exists()
    if left or remembered:
        screen.clear(title)
        screen.print("The orchestrator's gating plugins are still in these tools:")
        for rep, links in left:
            for link in links:
                screen.print(f"  {rep.svc.name}: {link}")
        if remembered:
            screen.print("  and in the folders plugins/install_plugins.sh remembers")
        screen.print("\nWithout the orchestrator they do nothing, but they stay in the tools' plugin lists.")
        if screen.yes_no("Remove the VRAM Orchestrator plugins from them?"):
            if (APP_DIR / "plugins" / "install_plugins.sh").exists():
                _run(["bash", str(APP_DIR / "plugins" / "install_plugins.sh"), "--uninstall"], errors,
                     "the plugin uninstaller")
            for rep, links in left:
                for link in links:
                    if link.is_symlink():
                        try:
                            link.unlink()
                            screen.print(f"removed {link}")
                        except OSError as e:
                            errors.append(f"{rep.svc.name}: could not remove {link}: {e}")

    for rep in reports:
        gone = any(f.path in removed for f in rep.found)  # its program or its data (Open WebUI's filters)
        if "open-webui" in rep.svc.command and not gone:
            notes.append(f"{rep.svc.name}: delete the \"VRAM Orchestrator gate\" filter in Admin Panel → Functions.")
        if rep.svc.kind == ServiceKind.POLYSTRATA and not gone and "launch.py" in rep.svc.command:
            notes.append(f"{rep.svc.name}: it was started through this folder's plugins/polystrata/launch.py; "
                         "start it with its own serve/server.py from now on. Its strata-*.json.bak backups "
                         "(made when settings were saved) are yours to delete.")

    # --- 4. done
    screen.clear(title)
    if errors:
        screen.print("The uninstall finished, but some steps went wrong:")
        for e in errors:
            screen.print(f"  ✗ {e}")
    else:
        screen.print("The uninstall was successful.")
    for note in notes:
        screen.print(f"\n- {note}")
    screen.print("\nTo finish, remove the orchestrator's folder (its settings, logs and plugins) once this exits:")
    screen.print(f"\n    rm -r {shlex.quote(str(APP_DIR))}\n")
    screen.enter("Press Enter to quit the uninstaller. ")
    return 1 if errors else 0
