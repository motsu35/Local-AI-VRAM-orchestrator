"""Updates of the orchestrator itself, from a git repository (Settings → General).

While GlobalConfig.check_updates is on, the Updater compares the main branch of update_url with the
commit in the app's own folder: when it starts, and every CHECK_EVERY after that. An update is there when
that commit is not part of this copy's history: a copy that is ahead (a branch with work of its own on
top) has nothing to get. Off, nothing touches the network.

Applying one fetches main, moves this copy forward to it, and restarts the orchestrator. The folder is
somebody's checkout, so:

- it is only ever fast-forwarded: a copy with commits main does not have, or with local edits to files
  the update changes, is left as it is, and the reason is said;
- the new version has to import (with its dependencies brought up to date) before anything is stopped;
  one that does not is taken back;
- only encrypted or local transports are used: what comes over them is run.
"""

from __future__ import annotations

import importlib
import logging
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .background import background
from .benchmarks.framework.suite import in_hand
from .config import APP_DIR, DEFAULT_UPDATE_URL
from .control import RpcError
from .events import EventLevel
from .strata_packs import PackJob

log = logging.getLogger(__name__)

CHECK_EVERY = 3600.0
FREE_CHECK = 2.0  # how often an update that waits looks whether it may restart
NETWORK_TIMEOUT = 120.0
INSTALL_TIMEOUT = 900.0
# A model in a service that never unloads by itself counts as in use this long after its last request.
IDLE_ENOUGH = 300.0
BRANCH = "refs/heads/main"
FETCHED = "refs/vram-orchestrator/update"  # where main is fetched to: no branch or remote of the user's
DEPENDENCIES = ("uv.lock", "pyproject.toml")


class UpdateError(RpcError):
    """Why an update could not be looked for or applied; this copy is as it was."""


class When(StrEnum):
    NOW = "now"  # whatever is running
    FREE = "free"  # once nothing is in use


class Phase(StrEnum):
    IDLE = "idle"
    WAITING = "waiting"  # to be applied once nothing is in use
    APPLYING = "applying"


@dataclass
class UpdateStatus:
    """What Settings shows."""

    current: str = ""  # this copy's commit
    latest: str = ""  # main's, as last seen
    available: bool = False
    checked: float = 0.0  # when (wall clock); 0: not yet
    phase: Phase = Phase.IDLE
    error: str = ""


def short(commit: str) -> str:
    return commit[:7]


# ----- git ------------------------------------------------------------------------------------------


class Checkout:
    """The folder the app runs from, as a git checkout."""

    def __init__(self, folder: Path = APP_DIR):
        self.folder = folder

    def _run(self, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
        # Nothing of a git command this runs under (a hook), no questions, and no transport that runs a
        # command or can be changed on the way.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env |= {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https:ssh:file", "LC_ALL": "C",
                "GIT_SSH_COMMAND": "ssh -o BatchMode=yes"}
        try:
            return subprocess.run(["git", "-C", str(self.folder), *args], env=env, capture_output=True, text=True,
                                  errors="replace", stdin=subprocess.DEVNULL, timeout=timeout)
        except FileNotFoundError:
            raise UpdateError("git is not installed") from None
        except subprocess.TimeoutExpired:
            raise UpdateError("git did not answer in time") from None

    def git(self, *args: str, timeout: float = 30.0) -> str:
        r = self._run(*args, timeout=timeout)
        if r.returncode != 0:
            said = [ln for ln in (r.stderr or r.stdout).splitlines() if ln.strip()]
            raise UpdateError("\n".join(said[:8]) or f"git {args[0]} failed")
        return r.stdout.strip()

    def head(self) -> str:
        """This copy's commit. The folder has to be the checkout itself, not just somewhere in one."""
        r = self._run("rev-parse", "--show-toplevel", "HEAD")
        lines = r.stdout.split("\n")
        if r.returncode != 0 or Path(lines[0]).resolve() != self.folder.resolve():
            raise UpdateError(f"{self.folder} is not a git checkout, so it cannot be compared or updated")
        return lines[1].strip()

    def latest(self, url: str) -> str:
        """The commit main is at in the repository `url`."""
        out = self.git("ls-remote", "--", url, BRANCH, timeout=NETWORK_TIMEOUT)
        commit = out.split("\t")[0] if out else ""
        if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
            raise UpdateError("the repository has no main branch")
        return commit

    def has(self, commit: str) -> bool:
        """`commit` is this copy's, or part of its history."""
        return self._run("merge-base", "--is-ancestor", commit, "HEAD").returncode == 0

    def fetch(self, url: str) -> str:
        self.git("fetch", "--no-tags", "--", url, f"+{BRANCH}:{FETCHED}", timeout=NETWORK_TIMEOUT)
        return self.git("rev-parse", FETCHED)

    def forward(self, commit: str) -> None:
        """Move this copy on to `commit`, keeping local edits to files it does not change."""
        if self._run("merge-base", "--is-ancestor", "HEAD", commit).returncode != 0:
            branch = self._run("branch", "--show-current").stdout.strip()
            raise UpdateError(f"this copy{f' (branch {branch})' if branch else ''} has commits the update does not have; "
                              "merge it yourself, or switch to main")
        self.git("merge", "--ff-only", "--quiet", commit)

    def back(self, commit: str) -> None:
        self.git("reset", "--quiet", "--keep", commit)

    def differ(self, a: str, b: str, files: tuple[str, ...]) -> bool:
        return self._run("diff", "--quiet", a, b, "--", *files).returncode != 0


# ----- making the new version ready ----------------------------------------------------------------------


def install_dependencies(folder: Path) -> None:
    """Bring the virtualenv to the versions uv.lock names, leaving what else is in it."""
    uv = shutil.which("uv") or next((str(p) for p in (Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv")
                                     if p.is_file()), None)
    if uv is None:
        raise UpdateError("the update needs other versions of its dependencies, and uv was not found to install them")
    _checked([uv, "sync", "--frozen", "--inexact"], folder, "its dependencies could not be installed")


def try_import(folder: Path) -> None:
    """The version in `folder` can start: its modules import, in a process of their own."""
    code = "import vram_orchestrator.__main__, vram_orchestrator.orchestrator, vram_orchestrator.tray"
    if not _has_gui():
        code = "import vram_orchestrator.__main__, vram_orchestrator.orchestrator"
    _checked([sys.executable, "-c", code], folder, "the new version does not start")


def _has_gui() -> bool:
    """Qt works here: on a server its libraries may be missing, and a headless orchestrator needs none."""
    return "PySide6.QtWidgets" in sys.modules


def _checked(argv: list[str], folder: Path, what: str) -> None:
    try:
        r = subprocess.run(argv, cwd=folder, capture_output=True, text=True, errors="replace",
                           stdin=subprocess.DEVNULL, timeout=INSTALL_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise UpdateError(f"{what}: {e}") from None
    if r.returncode != 0:
        log.error("%s:\n%s", " ".join(argv), r.stderr or r.stdout)
        last = [ln for ln in (r.stderr or r.stdout).splitlines() if ln.strip()][-1:]
        raise UpdateError(f"{what}: {last[0].strip() if last else f'exit code {r.returncode}'}")


def load_everything() -> None:
    """Import every module now: one imported for the first time after its file changed would be the new
    version's, in a process of the old one."""
    import vram_orchestrator

    # (What cannot be imported, such as a GUI module without Qt, is left out.)
    skipped = lambda name: log.debug("Not loaded: %s", name)  # noqa: E731
    for info in pkgutil.walk_packages(vram_orchestrator.__path__, "vram_orchestrator.", onerror=skipped):
        try:
            importlib.import_module(info.name)
        except Exception:  # noqa: BLE001 - a benchmark of the user's own may do anything
            skipped(info.name)


# ----- when, and what is in the way ------------------------------------------------------------------------


def in_use(status: dict) -> list[str]:
    """What a restart would interrupt, for the user to read: requests, loaded models, jobs. `status`:
    Orchestrator.status()."""
    names = {s["id"]: s["name"] for s in status["services"]}
    out = [f"{names[q['service']]}: a request is waiting for VRAM" for q in status["queue"] if q["service"] in names]
    for s in status["services"]:
        if s.get("busy"):
            out.append(f"{s['name']}: working on a request")
        elif s.get("loaded"):
            out.append(f"{s['name']}: a model is loaded")
    if in_hand():
        out.append("A benchmark is running")
    if PackJob.current is not None and not PackJob.current.finished:
        out.append(f"The pack of {PackJob.current.name} is being built")
    return out


def is_free(status: dict) -> bool:
    """Nothing is in use. A model its service never unloads by itself (idle timeout 0) would keep an
    update waiting for ever: it is out of use once it has had no request for IDLE_ENOUGH."""
    rest = [s for s in status["services"]
            if s.get("busy") or s.get("idle_timeout") != 0 or (s.get("idle_for") or 0.0) < IDLE_ENOUGH]
    return not in_use({**status, "services": rest})


class Updater:
    def __init__(self, orch, checkout: Checkout | None = None):
        self.orch = orch
        self.checkout = checkout or Checkout()
        # Restarts this process with its services stopped, once it is called (__main__); None: it cannot.
        self.restart: Callable[[], None] | None = None
        self.status = UpdateStatus()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._asked: tuple[bool, str] = (False, "")  # the settings of the last check
        self._next = 0.0
        self._said = False  # the user was told of an update: once is enough
        self._when: When | None = None

    def start(self) -> None:
        background(self._loop, name="updates")

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def settings_changed(self) -> None:
        """Look at the settings now: turned on, or another address, means a check at once."""
        self._wake.set()

    def _url(self) -> str:
        return self.orch.config.general.update_url.strip() or DEFAULT_UPDATE_URL

    # ----- the thread ------------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            self._tick(time.monotonic())
            if self._when is not None:
                self._wake.wait(FREE_CHECK)
            else:
                self._wake.wait(max(1.0, self._next - time.monotonic()) if self._asked[0] else None)

    def _tick(self, now: float) -> None:
        asked = (self.orch.config.general.check_updates, self._url())
        if asked != self._asked:
            self._asked, self._next = asked, now
            if self._when is None:
                self.status = UpdateStatus()
        if asked[0] and now >= self._next and self._when is None:
            self._next = now + CHECK_EVERY
            self.check()
        if self._when is When.NOW or (self._when is When.FREE and is_free(self.orch.status())):
            self._apply()

    def check(self) -> None:
        """Compare this copy with main. A failure (offline, say) is shown in Settings, not announced."""
        new = UpdateStatus(checked=time.time())
        try:
            new.current = self.checkout.head()
            new.latest = self.checkout.latest(self._url())
            new.available = not self.checkout.has(new.latest)
        except UpdateError as e:
            log.warning("Could not check for updates: %s", e)
            # What an earlier check found still holds.
            new.latest, new.available = self.status.latest, self.status.available
            new.error = f"Could not check for updates: {e}"
        self.status = new
        if new.available and not new.error:
            log.info("An update is available: %s (this copy: %s)", short(new.latest), short(new.current))
            if not self._said:
                self._said = True
                self.orch.notify(EventLevel.INFO, "A new update is available. Apply it in Settings → General.")

    # ----- applying ---------------------------------------------------------------------------

    def apply(self, when: When) -> None:
        with self._lock:
            if not self.status.available:
                raise UpdateError("There is no update to apply.")
            if self.restart is None:
                raise UpdateError("This orchestrator cannot restart itself.")
            if self.status.phase == Phase.APPLYING:
                raise UpdateError("The update is being applied already.")
            self._when = when
            self.status.phase, self.status.error = Phase.WAITING, ""
        self._wake.set()

    def cancel(self) -> None:
        """Do not wait any more. An update being applied goes on."""
        with self._lock:
            if self.status.phase == Phase.WAITING:
                self._when = None
                self.status.phase = Phase.IDLE
        self._wake.set()

    def _apply(self) -> None:
        with self._lock:
            if self._when is None:  # cancelled just now
                return
            when, self.status.phase = self._when, Phase.APPLYING
        try:
            self._bring_up_to_date()
        except UpdateError as e:
            log.error("The update was not applied: %s", e)
            with self._lock:
                self._when = None
                self.status.phase, self.status.error = Phase.IDLE, f"The update was not applied: {e}"
            self.orch.notify(EventLevel.ERROR, self.status.error)
            return
        # Something may have started meanwhile.
        while when is When.FREE and not is_free(self.orch.status()):
            if self._stop.wait(FREE_CHECK):
                return
        log.info("Restarting with the update")
        self._when = None
        self.restart()

    def _bring_up_to_date(self) -> None:
        git = self.checkout
        before = git.head()
        new = git.fetch(self._url())
        if git.has(new):
            return  # updated by hand: what is left is the restart
        load_everything()
        git.forward(new)
        changed = git.differ(before, new, DEPENDENCIES)
        try:
            if changed:
                install_dependencies(git.folder)
            try_import(git.folder)
        except UpdateError:
            git.back(before)
            if changed:
                try:
                    install_dependencies(git.folder)
                except UpdateError as e:
                    log.error("Back at %s, but not its dependencies: %s", short(before), e)
            raise
        log.info("Updated from %s to %s", short(before), short(new))
