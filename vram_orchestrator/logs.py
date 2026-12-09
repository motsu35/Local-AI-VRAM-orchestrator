"""The Logs tab's data: which logs there are, reading them a piece at a time, and telling a
line's level and time. No Qt here: it runs where the logs are, in the GUI's process or in a
headless orchestrator (control.ControlService.read_logs).

Each service has two logs (toollog.py): the consolidated one people read
(state/logs/<id>.log: start / stop, errors with tracebacks, gating changes, each line stamped
[YYYY-MM-DD HH:MM:SS]) and its raw console output (state/logs/raw/<id>.out, no stamps, emptied
at each start). The orchestrator's own log (state/orchestrator.log) is a source too, and so are the
requests through the gate proxies (REQUESTS: every one when raw, else the first of each kind).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .toollog import clean

LEVELS = ("debug", "info", "warning", "error", "critical")
ORCHESTRATOR = "orchestrator"  # the orchestrator's own log, listed first
REQUESTS = "@requests"  # the gate proxies' requests (request_log.py); "@" is in no service ID
INITIAL_BYTES = 1024 * 1024  # the end of a log read when it is opened
CHUNK_BYTES = 4 * 1024 * 1024  # most read at once afterwards; more than that and the view starts over

# A level the tool wrote itself: INFO, [WARNING], WARNI (loguru's width), ERROR:, level=error ...
_WORD = re.compile(r"(?<![A-Za-z])(DEBUG|DEBU|INFO|WARNING|WARNI|WARN|ERROR|ERRO|CRITICAL|CRITI|FATAL)(?![a-z])")
_LOWER = re.compile(r"(?:level=|\[)(debug|info|warning|warn|error|critical|fatal)\b")
_LLAMA = re.compile(r"^(?:\[\d+\] )?[\d.]+ ([DIWE]) ")
_PY_ERROR = re.compile(r"\b[A-Z]\w*(Error|Exception)\b|^Traceback \(most recent call last\)")
_PY_WARNING = re.compile(r"\b[A-Z]\w*Warning\b")
_ERROR_WORDS = re.compile(
    r"\b(error|exception|failed|failure|fatal|panic|segmentation fault|out of memory|exited unexpectedly)\b", re.I
)
# A traceback's frames (indented, or loguru's "> File" for the failing one) and chaining notes.
_CONTINUATION = re.compile(r"^(\s|> |During handling of the above exception|The above exception was the direct cause)")
_STAMP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] ?")  # toollog's consolidated lines
_LOGGING_STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d+ ")  # Python logging (the orchestrator)
_OLD_MARKER = re.compile(r"^===== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) ")  # older consolidated logs
_WORD_LEVEL = {"DEBU": "debug", "WARNI": "warning", "WARN": "warning", "ERRO": "error", "CRITI": "critical",
               "FATAL": "critical"}
_LLAMA_LEVEL = {"D": "debug", "I": "info", "W": "warning", "E": "error"}


def level_of(line: str, previous: str = "info") -> str:
    """The level of a log line. A line that only continues the one above (a traceback's indented
    lines, the exception chaining notes) has that line's level."""
    text = _STAMP.sub("", line, count=1)
    if m := _LLAMA.match(text):
        return _LLAMA_LEVEL[m.group(1)]
    if m := _WORD.search(text[:120]):  # the level sits near the start; later it is just a word
        word = m.group(1)
        return _WORD_LEVEL.get(word, word.lower())
    if m := _LOWER.search(text[:120]):
        word = m.group(1)
        return {"warn": "warning", "fatal": "critical"}.get(word, word)
    if not text.strip() or _CONTINUATION.match(text):
        return previous
    if _PY_ERROR.search(text) or _ERROR_WORDS.search(text):
        return "error"
    if _PY_WARNING.search(text) or "NOT gated" in text:
        return "warning"
    return "info"


def without_time(line: str) -> str:
    """The line without its time stamp: what tells a repeated line from a new one."""
    for pattern in (_STAMP, _LOGGING_STAMP):
        line = pattern.sub("", line, count=1)
    return line


def time_of(line: str) -> str | None:
    """"YYYY-MM-DD HH:MM:SS" when the line is stamped (they sort as text), else None."""
    for pattern in (_STAMP, _LOGGING_STAMP, _OLD_MARKER):
        if m := pattern.match(line):
            return m.group(1)
    return None


def split_lines(text: str, raw: bool) -> list[str]:
    """Lines without colour codes; console output's carriage returns (progress bars) end lines too."""
    parts = re.split(r"\r\n|\r|\n", text) if raw else text.split("\n")
    return [clean(p) for p in parts]


def read_chunk(path: Path | None, offset: int | None, initial: int = INITIAL_BYTES, most: int = CHUNK_BYTES) -> dict:
    """The complete lines of `path` from `offset` on (None: the last `initial` bytes).

    Returns {"text", "offset" (where to go on from), "reset"}: reset means the file was emptied or
    rotated, or grew by more than `most`, so the reader should start over with this text."""
    if path is None:
        return {"text": "", "offset": 0, "reset": offset is None}
    try:
        size = path.stat().st_size
    except OSError:
        return {"text": "", "offset": 0, "reset": offset not in (None, 0)}
    reset = offset is None or offset > size or size - offset > most
    start = max(0, size - (initial if offset is None or offset > size else most)) if reset else offset
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(size - start)
    except OSError:
        return {"text": "", "offset": offset or 0, "reset": False}
    if reset and start > 0:  # started inside a line: drop its end
        first = re.search(rb"\r\n|\r|\n", data)
        data = data[first.end() :] if first else b""
        start = size - len(data)
    end = max(data.rfind(b"\n"), data.rfind(b"\r"))  # an unfinished last line waits for the next read
    data = data[: end + 1] if end >= 0 else b""
    return {"text": data.decode("utf-8", "replace"), "offset": start + len(data), "reset": reset}


def sources(orch) -> list[dict]:
    """[{"id", "name", "raw"}]: the orchestrator's own log, then each service's."""
    out = [{"id": ORCHESTRATOR, "name": "VRAM Orchestrator", "raw": False}]
    for sid, proc in list(orch.procs.items()):
        out.append({"id": sid, "name": proc.cfg.name, "raw": True})
    return out


def path_of(orch, sid: str, raw: bool, state_dir: Path) -> Path | None:
    if sid == ORCHESTRATOR:
        return state_dir / "orchestrator.log"  # one log, whichever kind is asked for
    if sid == REQUESTS:
        return orch.request_log.raw_path if raw else orch.request_log.path
    proc = orch.procs.get(sid)
    if proc is None:
        return None
    return proc.log.raw_path if raw else proc.log_path


def clear_logs(orch, sids: list[str], state_dir: Path) -> list[str]:
    """Empty these services' logs, the consolidated one and the console output both.

    The files are truncated, never removed: a running tool keeps its file open (appending), and
    its next line lands at the start of the empty file. A file that does not exist is left so.
    Returns what could not be emptied."""
    errors = []
    paths: list[Path] = []
    for sid in sids:
        for raw in (False, True):
            path = path_of(orch, sid, raw, state_dir)
            if path is not None and path not in paths:
                paths.append(path)
    for path in paths:
        try:
            os.truncate(path, 0)
        except FileNotFoundError:
            continue
        except OSError as e:
            errors.append(f"{path}: {e}")
    return errors


def read_logs(orch, requests: list, state_dir: Path) -> list[dict]:
    """Each request [sid, raw, offset] answered as read_chunk does (one call for every log shown)."""
    out = []
    for sid, raw, offset in requests:
        initial = INITIAL_BYTES if len(requests) == 1 else INITIAL_BYTES // 4
        out.append(read_chunk(path_of(orch, sid, bool(raw), state_dir), offset, initial))
    return out
