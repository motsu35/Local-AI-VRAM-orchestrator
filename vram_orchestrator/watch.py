"""Noticing files that change outside the orchestrator, with Linux's inotify (through ctypes: no
extra dependency).

Folders are watched, not files: editors (and the orchestrator itself) save by writing a temporary
file and renaming it over the old one, which a watch on the file would lose. A Rule names a folder,
which of its entries matter, and the kind of change they make (Changed); a rule
with `subfolders` also watches the folders inside (a model folder holding its .gguf files). Changes
are handed on in one call per quiet second, so a model download or a burst of saves is one change.

Without inotify (another OS, or the watch limit reached) nothing is watched, and the log says so.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os
import select
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from .background import background

log = logging.getLogger(__name__)

IN_CLOSE_WRITE = 0x00000008
IN_MOVED_FROM = 0x00000040
IN_MOVED_TO = 0x00000080
IN_CREATE = 0x00000100
IN_DELETE = 0x00000200
IN_DELETE_SELF = 0x00000400
IN_MOVE_SELF = 0x00000800
IN_Q_OVERFLOW = 0x00004000
IN_IGNORED = 0x00008000
IN_ONLYDIR = 0x01000000
IN_ISDIR = 0x40000000
MASK = IN_CLOSE_WRITE | IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE | IN_DELETE_SELF | IN_MOVE_SELF
_EVENT = struct.Struct("iIII")  # wd, mask, cookie, len (then len bytes of name)
QUIET = 1.0  # seconds without events before the changes are handed on
LONGEST = 5.0  # ... or at the latest this long after the first one


class Changed(StrEnum):
    """What a change on disk is about (Orchestrator.file_versions counts each)."""

    CONFIG = "config"  # config.toml
    LLAMA = "llama"  # a llama.cpp presets file, or its models
    STRATA = "strata"  # PolyStrata's profiles, strata-presets.ini, or their models


@dataclass(frozen=True)
class Rule:
    folder: Path
    kind: Changed
    match: Callable[[str, bool], bool]  # (entry name, is a folder) -> it matters
    subfolders: bool = False  # also watch the folders in it; any .gguf change in them matters


def exactly(name: str) -> Callable[[str, bool], bool]:
    return lambda n, is_dir: n == name


def models(n: str, is_dir: bool) -> bool:
    """A model file or a model folder (a download's .part file only counts once renamed)."""
    return is_dir or n.endswith(".gguf")


class _Inotify:
    def __init__(self):
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        self._add = libc.inotify_add_watch
        self._add.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        self._rm = libc.inotify_rm_watch
        self._rm.argtypes = [ctypes.c_int, ctypes.c_int]
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))

    def add(self, folder: Path) -> int:
        wd = self._add(self.fd, os.fsencode(folder), MASK | IN_ONLYDIR)
        if wd < 0:
            raise OSError(ctypes.get_errno(), f"{folder}: {os.strerror(ctypes.get_errno())}")
        return wd

    def remove(self, wd: int) -> None:
        self._rm(self.fd, wd)

    def events(self):
        try:
            data = os.read(self.fd, 64 * 1024)
        except BlockingIOError:
            return
        i = 0
        while i + _EVENT.size <= len(data):
            wd, mask, _cookie, length = _EVENT.unpack_from(data, i)
            name = data[i + _EVENT.size : i + _EVENT.size + length].rstrip(b"\0").decode(errors="replace")
            i += _EVENT.size + length
            yield wd, mask, name

    def close(self) -> None:
        os.close(self.fd)


class Watcher:
    """Calls on_change(kinds) on its own thread when files that rules match change."""

    def __init__(self, on_change: Callable[[set[str]], None], quiet: float = QUIET):
        self.on_change = on_change
        self.quiet = quiet
        self._rules: list[Rule] = []
        self._lock = threading.Lock()
        self._ino: _Inotify | None = None
        self._watches: dict[int, tuple[Path, list[Rule], bool]] = {}  # wd -> (folder, rules, is a subfolder)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake_r, self._wake_w = os.pipe()

    @property
    def watching(self) -> list[Path]:
        with self._lock:
            return sorted({folder for folder, _rules, _sub in self._watches.values()})

    def set_rules(self, rules: list[Rule]) -> None:
        """Watch these folders (and only these) from now on."""
        with self._lock:
            self._rules = list(rules)
            if self._ino is None:
                return
            for wd in list(self._watches):
                self._ino.remove(wd)
            self._watches.clear()
            by_folder: dict[Path, list[Rule]] = {}
            for rule in self._rules:
                by_folder.setdefault(rule.folder, []).append(rule)
            for folder, folder_rules in by_folder.items():
                self._watch(folder, folder_rules, sub=False)
                if any(r.subfolders for r in folder_rules):
                    try:
                        subs = [e.path for e in os.scandir(folder) if e.is_dir()]
                    except OSError:
                        subs = []
                    for sub in subs:
                        self._watch(Path(sub), [r for r in folder_rules if r.subfolders], sub=True)

    def _watch(self, folder: Path, rules: list[Rule], sub: bool) -> None:
        if not folder.is_dir():
            return
        try:
            wd = self._ino.add(folder)
        except OSError as e:
            log.warning("Cannot watch %s for changes: %s", folder, e)
            return
        self._watches[wd] = (folder, rules, sub)

    def start(self) -> bool:
        try:
            self._ino = _Inotify()
        except (OSError, AttributeError) as e:
            log.warning("Changes made outside the orchestrator are not noticed (no inotify: %s)", e)
            return False
        self.set_rules(self._rules)
        self._thread = background(self._run, name="file-watch")
        return True

    def stop(self) -> None:
        self._stop.set()
        os.write(self._wake_w, b"x")
        if self._thread is not None:
            self._thread.join(2)
        if self._ino is not None:
            self._ino.close()
            self._ino = None

    def _run(self) -> None:
        pending: set[str] = set()
        first = last = 0.0
        while not self._stop.is_set():
            timeout = None
            if pending:
                timeout = max(0.0, min(last + self.quiet, first + LONGEST) - time.monotonic())
            ready, _, _ = select.select([self._ino.fd, self._wake_r], [], [], timeout)
            if self._stop.is_set():
                return
            if self._ino.fd in ready:
                kinds = self._read()
                if kinds:
                    now = time.monotonic()
                    first = first if pending else now
                    last = now
                    pending |= kinds
            if pending and (time.monotonic() >= last + self.quiet or time.monotonic() >= first + LONGEST):
                changed, pending = pending, set()
                try:
                    self.on_change(changed)
                except Exception:  # noqa: BLE001 - one bad handler must not stop the watching
                    log.exception("Handling changed files failed")

    def _read(self) -> set[str]:
        kinds: set[str] = set()
        with self._lock:
            for wd, mask, name in self._ino.events():
                if mask & IN_Q_OVERFLOW:  # too much at once: assume everything changed
                    kinds |= {r.kind for r in self._rules}
                    continue
                if mask & IN_IGNORED:
                    self._watches.pop(wd, None)
                    continue
                entry = self._watches.get(wd)
                if entry is None:
                    continue
                folder, rules, sub = entry
                is_dir = bool(mask & IN_ISDIR)
                if mask & (IN_DELETE_SELF | IN_MOVE_SELF):  # the folder itself went
                    kinds |= {r.kind for r in rules}
                    continue
                for rule in rules:
                    if (models(name, is_dir) if sub else rule.match(name, is_dir)):
                        kinds.add(rule.kind)
                if is_dir and not sub and mask & (IN_CREATE | IN_MOVED_TO):
                    subs = [r for r in rules if r.subfolders]
                    if subs:  # a new model folder: watch it too, for the files arriving in it
                        self._watch(folder / name, subs, sub=True)
        return kinds
