"""The requests that come through the VRAM gate proxies (proxy.py), for Settings → Logs → Request logs.

Two files, like a service's logs (logs.py reads them):
- raw/requests.out: every request.
- requests.log: the first request of each kind (the client's host, and the method and path: the API
  it uses) since the service last started. A restart forgets what was seen, so each kind shows
  once again after it.
Lines are stamped as the consolidated service logs are ([YYYY-MM-DD HH:MM:SS]).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)

MAX_RAW_BYTES = 8 * 1024 * 1024  # then the raw file starts over (the previous one kept as .1)


def line_for(name: str, client: str, method: str, path: str, model: str, waited: float | None,
             gave_up: bool = False) -> str:
    """Gate proxy (llama.cpp): From: 127.0.0.1 <tab> POST /v1/chat/completions <tab> Qwen (waited 12 s)"""
    text = f"Gate proxy ({name}): From: {client}\t{method} {path}"
    if model:
        text += f"\t{model}"
    if waited is not None:
        text += f" (client gave up after {waited:.0f} s)" if gave_up else f" (waited {waited:.0f} s)"
    return text


class RequestLog:
    def __init__(self, folder: Path):
        self.path = folder / "requests.log"
        self.raw_path = folder / "raw" / "requests.out"
        self._seen: dict[str, set[tuple[str, str, str]]] = defaultdict(set)  # service -> kinds since its start
        self._lock = threading.Lock()

    def new_run(self, sid: str) -> None:
        """The service (re)started: each kind of request is logged once again."""
        with self._lock:
            self._seen.pop(sid, None)

    def record(self, sid: str, name: str, client: str, method: str, path: str, model: str,
               waited: float | None, gave_up: bool = False) -> None:
        endpoint = path.split("?", 1)[0]
        stamped = time.strftime("[%Y-%m-%d %H:%M:%S] ") + line_for(name, client, method, endpoint, model, waited,
                                                                   gave_up) + "\n"
        with self._lock:
            kind = (client, method, endpoint)
            first = kind not in self._seen[sid]
            self._seen[sid].add(kind)
            try:
                self._append(self.raw_path, stamped, rotate=True)
                if first:
                    self._append(self.path, stamped)
            except OSError as e:
                log.warning("Could not write the request log: %s", e)

    @staticmethod
    def _append(path: Path, text: str, rotate: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if rotate and path.exists() and path.stat().st_size > MAX_RAW_BYTES:
            path.replace(path.with_name(path.name + ".1"))
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)
