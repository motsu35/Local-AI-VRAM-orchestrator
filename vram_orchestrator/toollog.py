"""Each service's console output: a short log for people, and a line feed for the perf monitor.

A service writes its console output to `state/logs/raw/<id>.out` (opened O_APPEND, so the
service keeps running if the orchestrator quits, and the file can be emptied while it runs).
A tail thread reads that file line by line (tqdm's carriage-return updates count as lines),
hands every line to `on_line` (the perf monitor), and writes only the lines worth keeping to
`state/logs/<id>.log`:

- the orchestrator's own start / stop markers, and the tool's "listening on …" lines
- errors, with the whole traceback
- the plugins' `[vram-orchestrator]` lines, which say whether model loads are gated (the
  plugins and the orchestrator log those only when the state changes)

With `full` set, every line is written.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# The raw file is emptied once it is read up to here (the tail has seen every line).
RAW_LIMIT = 16 * 1024**2
POLL = 0.25
MAX_LINE = 64 * 1024

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ERROR = re.compile(
    r"\b(error|errors|exception|traceback|critical|fatal|failed|failure|panic|segmentation fault|"
    r"out of memory|outofmemory|cuda_error\w*)\b",
    re.I,
)
_LLAMA_ERROR = re.compile(r"^(\[\d+\] )?[\d.]+ E ")
_PY_ERROR = re.compile(r"\b[A-Z]\w*(Error|Exception)\b")  # RuntimeError, torch.OutOfMemoryError
_STARTUP = re.compile(
    r"(https?://\S+.*\b(running|listening|ready|gui)\b|\b(running|listening|ready|gui)\b.*https?://|"
    r"startup complete|startup time|starting server|shutting down|shutdown complete|"
    r"finished server process|\[strata\] (stopping|stopped)|received signal)",
    re.I,
)
_TRACEBACK = re.compile(r"^Traceback \(most recent call last\)")
_CHAINED = re.compile(r"^(During handling of the above exception|The above exception was the direct cause)")
GATE_TAG = "[vram-orchestrator]"
# Per-request plugin messages from older plugin versions; the state lines replace them.
_GATE_NOISE = re.compile(r"waiting for GPU memory|GPU memory granted after")


def clean(line: str) -> str:
    return _ANSI.sub("", line).rstrip()


class LogFilter:
    """Decides which console lines go into the short log."""

    def __init__(self):
        self._in_traceback = False

    def keep(self, line: str) -> bool:
        if self._in_traceback:
            if line[:1] in (" ", "\t") or not line or _CHAINED.match(line) or _TRACEBACK.match(line):
                return True
            self._in_traceback = False
            return True  # the exception message that ends the traceback
        if not line.strip():
            return False
        if _TRACEBACK.match(line):
            self._in_traceback = True
            return True
        if GATE_TAG in line:
            return not _GATE_NOISE.search(line)
        return bool(_ERROR.search(line) or _PY_ERROR.search(line) or _LLAMA_ERROR.match(line) or _STARTUP.search(line))


class ServiceLog:
    """The short log of one service, and the tail of its console output."""

    def __init__(self, path: Path, raw_path: Path, on_line: Callable[[str], None] | None = None):
        self.path = path
        self.raw_path = raw_path
        self.on_line = on_line
        self.full = False
        self._write_lock = threading.Lock()
        self._tail: threading.Thread | None = None
        self._stop = threading.Event()

    # ----- writing ----------------------------------------------------------------------

    def write(self, text: str) -> None:
        stamp = time.strftime("%F %T")
        with self._write_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", errors="replace") as f:
                f.write(f"[{stamp}] {text}\n")

    def marker(self, text: str) -> None:
        self.write(f"===== {text}")

    def note(self, text: str) -> None:
        """A line from the orchestrator about this service (gating state)."""
        self.write(f"{GATE_TAG} {text}")

    # ----- console output ---------------------------------------------------------------

    def open_raw(self):
        """A fresh, empty console file for a service being started. The caller passes it to Popen."""
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        open(self.raw_path, "wb").close()
        return open(self.raw_path, "ab", buffering=0)

    def attach(self, from_start: bool) -> None:
        """Follow the console file: from the start for a service just started, else from its end."""
        if self._tail is not None and self._tail.is_alive():
            if not self._stop.is_set():
                return  # already following
            self._tail.join(timeout=5)  # an earlier run's tail is finishing
        if not from_start and not self.raw_path.exists():
            return
        self._stop = threading.Event()
        self._tail = threading.Thread(
            target=self._run, args=(from_start, self._stop), name=f"tail-{self.path.stem}", daemon=True
        )
        self._tail.start()

    def detach(self, wait: bool = False) -> None:
        """Stop following once the rest of the file is read (wait: until that is done)."""
        self._stop.set()
        if wait and self._tail is not None and self._tail is not threading.current_thread():
            self._tail.join(timeout=5)

    @property
    def attached(self) -> bool:
        return self._tail is not None and self._tail.is_alive() and not self._stop.is_set()

    def _run(self, from_start: bool, stop: threading.Event) -> None:
        filt = LogFilter()
        offset = 0 if from_start else _size(self.raw_path)
        pending = b""
        while True:
            stopping = stop.is_set()
            size = _size(self.raw_path)
            if size < offset:  # emptied or replaced
                offset, pending = 0, b""
            if size > offset:
                try:
                    with open(self.raw_path, "rb") as f:
                        f.seek(offset)
                        chunk = f.read(size - offset)
                except OSError:
                    chunk = b""
                offset += len(chunk)
                pending = self._lines(pending + chunk, filt)
                if offset >= RAW_LIMIT and offset == _size(self.raw_path):
                    try:
                        os.truncate(self.raw_path, 0)
                        offset = 0
                    except OSError:
                        pass
                continue  # read again before sleeping: more may have arrived
            if stopping:
                if pending:
                    self._lines(pending + b"\n", filt)
                return
            stop.wait(POLL)

    def _lines(self, data: bytes, filt: LogFilter) -> bytes:
        parts = re.split(rb"\r\n|\r|\n", data)
        rest = parts.pop()
        if len(rest) > MAX_LINE:
            parts.append(rest)
            rest = b""
        for raw in parts:
            line = clean(raw.decode("utf-8", errors="replace"))
            if self.on_line is not None:
                try:
                    self.on_line(line)
                except Exception:  # noqa: BLE001 - a parser bug must not stop the log
                    log.exception("perf parser failed on %r", line[:200])
            if self.full or filt.keep(line):
                if line or self.full:
                    self.write(line)
        return rest


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0
