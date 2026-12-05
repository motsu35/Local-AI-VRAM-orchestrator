"""Socket activation for on-demand services.

The orchestrator listens on the service's public address. The first connection starts the
service (on an internal port), and bytes are then forwarded both ways. The orchestrator
stops the service once no traffic has passed for its idle timeout. The proxy forwards raw
TCP, so HTTP, websockets and MCP all work through it.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

log = logging.getLogger(__name__)

CHUNK = 64 * 1024


@dataclass
class _Listener:
    sid: str
    host: str
    port: int
    backend_port: int
    server: asyncio.base_events.Server | None = None
    connections: int = 0
    last_activity: float = 0.0
    tasks: set = field(default_factory=set)


def parse_listen(listen: str) -> tuple[str, int]:
    """"host:port", or just "port" for this machine only (127.0.0.1). 0.0.0.0 opens it to the network."""
    host, _, port = listen.rpartition(":")
    return (host or "127.0.0.1").strip("[]"), int(port)


class ProxyManager:
    def __init__(self, ensure_running: Callable[[str], bool], on_error: Callable[[str], None]):
        """ensure_running(sid) starts the service if needed and blocks until its backend port
        accepts connections; returns False if it could not be started."""
        self._ensure_running = ensure_running
        self._on_error = on_error
        self._listeners: dict[str, _Listener] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="proxy", daemon=True)
        self._thread.start()

    # ----- called from other threads ----------------------------------------------------

    def sync(self, wanted: dict[str, tuple[str, int, int]]) -> None:
        """wanted: sid -> (listen host, listen port, backend port)."""
        asyncio.run_coroutine_threadsafe(self._sync(wanted), self._loop).result(timeout=10)

    def stats(self, sid: str) -> tuple[int, float] | None:
        """(open connections, monotonic time of last traffic) or None if not proxied."""
        lst = self._listeners.get(sid)
        return (lst.connections, lst.last_activity) if lst else None

    def shutdown(self) -> None:
        asyncio.run_coroutine_threadsafe(self._sync({}), self._loop).result(timeout=10)
        self._loop.call_soon_threadsafe(self._loop.stop)

    # ----- event loop side --------------------------------------------------------------

    async def _sync(self, wanted: dict[str, tuple[str, int, int]]) -> None:
        for sid, lst in list(self._listeners.items()):
            if wanted.get(sid) != (lst.host, lst.port, lst.backend_port):
                await self._close(lst)
                del self._listeners[sid]
        for sid, (host, port, backend_port) in wanted.items():
            if sid in self._listeners:
                continue
            lst = _Listener(sid, host, port, backend_port)
            try:
                lst.server = await asyncio.start_server(
                    lambda r, w, lst=lst: self._spawn(lst, r, w), host, port, reuse_address=True
                )
            except OSError as e:
                self._on_error(f"Cannot listen on {host}:{port} for {sid}: {e}")
                continue
            self._listeners[sid] = lst
            log.info("On-demand %s: listening on %s:%d -> 127.0.0.1:%d", sid, host, port, backend_port)

    async def _close(self, lst: _Listener) -> None:
        if lst.server:
            lst.server.close()
            await lst.server.wait_closed()
        for task in list(lst.tasks):
            task.cancel()

    def _spawn(self, lst: _Listener, reader, writer) -> None:
        task = asyncio.ensure_future(self._handle(lst, reader, writer))
        lst.tasks.add(task)
        task.add_done_callback(lst.tasks.discard)

    async def _handle(self, lst: _Listener, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        lst.connections += 1
        lst.last_activity = time.monotonic()
        backend_writer = None
        try:
            ok = await asyncio.get_running_loop().run_in_executor(None, self._ensure_running, lst.sid)
            if not ok:
                return
            backend_reader, backend_writer = await asyncio.open_connection("127.0.0.1", lst.backend_port)
            await asyncio.gather(
                self._pipe(lst, reader, backend_writer),
                self._pipe(lst, backend_reader, writer),
            )
        except (OSError, asyncio.IncompleteReadError) as e:
            log.debug("proxy %s: %s", lst.sid, e)
        finally:
            lst.connections -= 1
            lst.last_activity = time.monotonic()
            for w in (writer, backend_writer):
                if w is not None:
                    w.close()

    @staticmethod
    async def _pipe(lst: _Listener, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(CHUNK):
                lst.last_activity = time.monotonic()
                writer.write(data)
                await writer.drain()
            if writer.can_write_eof():
                writer.write_eof()  # pass on a half-close; the other direction keeps flowing
        except (ConnectionError, OSError):
            writer.close()
