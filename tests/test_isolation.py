"""conftest points every file the orchestrator uses into a temporary folder before the package is
imported. This checks that it worked for every module: no path any module resolved at import (a
state folder, a presets file, the autostart folder, the control socket) is this machine's real one."""

import importlib
import os
import pkgutil
import pwd
from pathlib import Path

import vram_orchestrator
from vram_orchestrator import config

TEST_ROOT = Path(os.environ["VRAM_ORCH_STATE"]).parent


def module_paths():
    for info in pkgutil.iter_modules(vram_orchestrator.__path__):
        if info.name == "__main__":
            continue
        module = importlib.import_module(f"vram_orchestrator.{info.name}")
        for name, value in vars(module).items():
            if isinstance(value, Path) and value.is_absolute():
                yield f"{info.name}.{name}", value


def is_real_setup(path: Path) -> bool:
    """This machine's own setup, what the orchestrator would use without conftest: the user's files
    in the project (its own files, read-only, are fine) and anything else in the real home folder."""
    app = config.APP_DIR
    user_files = [app / "config.toml", app / "llama-presets.ini", app / "strata-presets.ini", app / "state"]
    if any(path == f or path.is_relative_to(f) for f in user_files):
        return True
    return path.is_relative_to(Path(pwd.getpwuid(os.getuid()).pw_dir)) and not path.is_relative_to(app)


def test_no_module_resolved_a_path_into_the_real_setup():
    inside = [f"{where} = {path}" for where, path in module_paths() if is_real_setup(path)]
    assert not inside, "paths into this machine's real setup:\n" + "\n".join(inside)


def test_the_real_files_are_not_the_ones_in_use():
    assert config.CONFIG_PATH.is_relative_to(TEST_ROOT)
    assert config.STATE_DIR.is_relative_to(TEST_ROOT)
    assert config.LLAMA_PRESETS_PATH.parent == config.CONFIG_PATH.parent
    assert Path.home().is_relative_to(TEST_ROOT)
    from vram_orchestrator import control

    assert control.socket_path().is_relative_to(TEST_ROOT)
