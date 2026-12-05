"""Applications on this desktop that open text files (for Settings → General → Log viewer), from
their .desktop entries (the XDG application folders, Flatpak's exports included), and opening a
file with one of them or with a command."""

from __future__ import annotations

import configparser
import os
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

TEXT_TYPES = {"text/plain", "text/x-log"}
_FIELD_CODES = {"%f", "%F", "%u", "%U"}  # where the file goes
_DROPPED_CODES = {"%i", "%c", "%k", "%d", "%D", "%n", "%N", "%v", "%m"}


@dataclass(frozen=True)
class App:
    id: str  # the .desktop file's name, e.g. org.kde.kate.desktop
    name: str
    exec: str  # its Exec line


def application_dirs() -> list[Path]:
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    data_dirs = [Path(d) for d in (os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":") if d]
    dirs = [data_home, data_home / "flatpak/exports/share", *data_dirs, Path("/var/lib/flatpak/exports/share")]
    return [d / "applications" for d in dict.fromkeys(dirs)]


def _read(path: Path) -> dict[str, str] | None:
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str  # keys are case-sensitive
    try:
        parser.read_string(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, configparser.Error):
        return None
    if "Desktop Entry" not in parser:
        return None
    return dict(parser["Desktop Entry"])


def text_editors() -> list[App]:
    """Applications that say they open plain text, by name. A user's own entry hides a system one
    of the same id, as in the menus."""
    found: dict[str, App] = {}
    hidden: set[str] = set()
    for d in application_dirs():
        try:
            files = sorted(d.glob("*.desktop"))
        except OSError:
            continue
        for path in files:
            if path.name in found or path.name in hidden:
                continue
            entry = _read(path)
            if entry is None:
                continue
            if entry.get("Hidden", "").lower() == "true" or entry.get("NoDisplay", "").lower() == "true":
                hidden.add(path.name)
                continue
            types = {t.strip() for t in entry.get("MimeType", "").split(";")}
            if entry.get("Type") == "Application" and types & TEXT_TYPES and entry.get("Exec"):
                found[path.name] = App(path.name, entry.get("Name") or path.stem, entry["Exec"])
    return sorted(found.values(), key=lambda a: a.name.lower())


def command_for(exec_line: str, path: Path | str) -> list[str]:
    """An Exec line with the file in place of its field code (or added at the end)."""
    try:
        parts = shlex.split(exec_line)
    except ValueError:
        parts = exec_line.split()
    out, placed = [], False
    for part in parts:
        if part in _FIELD_CODES:
            if not placed:
                out.append(str(path))
                placed = True
        elif part in _DROPPED_CODES:
            continue
        else:
            out.append(part.replace("%%", "%"))
    if not placed:
        out.append(str(path))
    return out


def open_with(path: Path | str, app_id: str = "", command: str = "") -> None:
    """Open `path` with the application `app_id`, or with `command` (a program, maybe with
    arguments). OSError / ValueError when neither can be run."""
    if app_id:
        app = next((a for a in text_editors() if a.id == app_id), None)
        if app is None:
            raise ValueError(f"{app_id} is no longer installed")
        argv = command_for(app.exec, path)
    else:
        if not command.strip():
            raise ValueError("no application is set")
        argv = [os.path.expanduser(a) for a in shlex.split(command)] + [str(path)]
    subprocess.Popen(argv, start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
