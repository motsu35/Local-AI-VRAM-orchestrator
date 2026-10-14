"""Start-menu entry and launch-on-login (XDG autostart)."""

from __future__ import annotations

import os
from pathlib import Path

from .config import APP_DIR

APP_ID = "vram-orchestrator"
LAUNCHER = APP_DIR / "run_orchestrator.sh"
ICON = APP_DIR / "icon.svg"

_data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
_config_home = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
MENU_ENTRY = _data_home / "applications" / f"{APP_ID}.desktop"
AUTOSTART_ENTRY = _config_home / "autostart" / f"{APP_ID}.desktop"


def _entry(autostart: bool) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Name=VRAM Orchestrator",
        "GenericName=GPU memory manager",
        "Comment=Shares GPU memory between llama.cpp, ComfyUI, InvokeAI and Forge",
        f"Exec={LAUNCHER}",
        f"Icon={ICON}",
        "Terminal=false",
        "Categories=Utility;System;",
        "StartupNotify=false",
    ]
    if autostart:
        lines.append("X-KDE-autostart-phase=2")
    return "\n".join(lines) + "\n"


def install_menu_entry() -> None:
    MENU_ENTRY.parent.mkdir(parents=True, exist_ok=True)
    MENU_ENTRY.write_text(_entry(autostart=False))


def autostart_enabled() -> bool:
    return AUTOSTART_ENTRY.exists()


def set_autostart(enabled: bool) -> None:
    if enabled:
        AUTOSTART_ENTRY.parent.mkdir(parents=True, exist_ok=True)
        AUTOSTART_ENTRY.write_text(_entry(autostart=True))
    else:
        AUTOSTART_ENTRY.unlink(missing_ok=True)
