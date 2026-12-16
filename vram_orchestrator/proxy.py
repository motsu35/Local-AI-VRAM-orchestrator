"""Addresses the orchestrator listens on for a service, and forwards to the service's URL.

Two kinds of route (RouteKind), on one event loop:
- ON_DEMAND, socket activation: the first connection starts the service; bytes are then forwarded
  raw both ways (HTTP, websockets and MCP all work). The orchestrator stops the service once no
  traffic has passed for its idle timeout.
- GATE, the VRAM gate proxy for llama.cpp and PolyStrata: HTTP. A request that names a model waits
  until the orchestrator grants it room in VRAM (as the plugins ask over the plugin API), then goes
  on to the service. Clients pointed at it need no plugin. One request per connection. A streamed
  chat completion that has to wait is answered at once with statuses saying why (Open WebUI shows
  them, apart from the message), then the service's answer follows. Every request is logged
  (request_log.py).

Traffic through either counts as the service's activity (idle unload, idle stop).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from . import http_wire
from .background import background
from .events import EventLevel

if TYPE_CHECKING:
    from .scheduler import Decision

log = logging.getLogger(__name__)

CHUNK = 64 * 1024
KEEPALIVE_SECONDS = 10.0  # a status stream that has nothing new says so this often


class RouteKind(StrEnum):
    ON_DEMAND = "on_demand"
    GATE = "gate"


@dataclass(frozen=True)
class Route:
    sid: str
    kind: RouteKind
    host: str  # where the orchestrator listens
    port: int
    backend_host: str  # where the service answers (its URL)
    backend_port: int
    start_first: bool = False  # start the service (on demand) before forwarding

    @property
    def key(self) -> tuple[str, RouteKind]:
        return self.sid, self.kind


class Backend(Protocol):
    """What the proxy asks of the orchestrator (orchestrator.Orchestrator)."""

    def ensure_running(self, sid: str) -> bool: ...
    def request(self, sid: str, model: str, nbytes: int | None) -> Decision: ...
    def activity(self, sid: str) -> None: ...
    def notify(self, level: EventLevel, message: str) -> None: ...
    def log_request(self, sid: str, client: str, method: str, path: str, model: str, waited: float | None,
                    gave_up: bool = False) -> None: ...


@dataclass
class _Listener:
    route: Route
    server: asyncio.base_events.Server | None = None
    connections: int = 0
    last_activity: float = 0.0
    tasks: set = field(default_factory=set)

    def touch(self) -> None:
        self.last_activity = time.monotonic()


def format_address(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


class ProxyManager:
    def __init__(self, backend: Backend):
        self.backend = backend
        self._routes: dict[tuple[str, RouteKind], Route] = {}
        self._listeners: dict[tuple[str, RouteKind], _Listener] = {}
        self._failed: dict[tuple[str, RouteKind], str] = {}  # why a route does not listen
        self._loop = asyncio.new_event_loop()
        self._thread = background(self._loop.run_forever, name="proxy")

    # ----- called from other threads ----------------------------------------------------

    def sync(self, routes: list[Route]) -> None:
        """Listen on exactly these routes (those already listening as asked are kept)."""
        asyncio.run_coroutine_threadsafe(self._sync(routes), self._loop).result(timeout=10)

    def stats(self, sid: str) -> tuple[int, float] | None:
        """(open connections, monotonic time of last traffic) over the service's routes, or None
        if it has none."""
        mine = [lst for key, lst in list(self._listeners.items()) if key[0] == sid]
        if not mine:
            return None
        return sum(lst.connections for lst in mine), max(lst.last_activity for lst in mine)

    def listeners(self, sid: str) -> dict[str, dict]:
        """For status(): each route of the service -> {"address": "host:port", "error": why it
        does not listen ("" when it does), "connections": open now}."""
        open_now = {key: lst.connections for key, lst in list(self._listeners.items())}
        return {
            kind: {"address": format_address(route.host, route.port), "error": self._failed.get((s, kind), ""),
                   "connections": open_now.get((s, kind), 0)}
            for (s, kind), route in list(self._routes.items()) if s == sid
        }

    def shutdown(self) -> None:
        asyncio.run_coroutine_threadsafe(self._sync([]), self._loop).result(timeout=10)
        self._loop.call_soon_threadsafe(self._loop.stop)

    # ----- event loop side --------------------------------------------------------------

    async def _sync(self, routes: list[Route]) -> None:
        wanted = {r.key: r for r in routes}
        self._routes = wanted
        for key, lst in list(self._listeners.items()):
            if wanted.get(key) != lst.route:
                await self._close(lst)
                del self._listeners[key]
        self._failed = {}
        for key, route in wanted.items():
            if key in self._listeners:
                continue
            lst = _Listener(route)
            try:
                lst.server = await asyncio.start_server(
                    lambda r, w, lst=lst: self._spawn(lst, r, w), route.host, route.port, reuse_address=True
                )
            except OSError as e:
                self._failed[key] = str(e)
                what = "the VRAM gate proxy" if route.kind is RouteKind.GATE else "on-demand starts"
                self.backend.notify(EventLevel.ERROR, f"Cannot listen on {format_address(route.host, route.port)} "
                                                      f"for {route.sid} ({what}): {e}")
                continue
            self._listeners[key] = lst
            log.info("%s %s: listening on %s -> %s", route.kind, route.sid, format_address(route.host, route.port),
                     format_address(route.backend_host, route.backend_port))

    async def _close(self, lst: _Listener) -> None:
        if lst.server:
            lst.server.close()
            await lst.server.wait_closed()
        for task in list(lst.tasks):
            task.cancel()

    def _spawn(self, lst: _Listener, reader, writer) -> None:
        handle = self._gate if lst.route.kind is RouteKind.GATE else self._forward
        task = asyncio.ensure_future(self._counted(lst, handle, reader, writer))
        lst.tasks.add(task)
        task.add_done_callback(lst.tasks.discard)

    async def _counted(self, lst: _Listener, handle, reader, writer) -> None:
        lst.connections += 1
        lst.touch()
        try:
            await handle(lst, reader, writer)
        except (OSError, asyncio.IncompleteReadError, http_wire.HttpError) as e:
            log.debug("proxy %s: %s", lst.route.sid, e)
        finally:
            lst.connections -= 1
            lst.touch()
            writer.close()

    async def _in_thread(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    # ----- on demand: raw bytes ---------------------------------------------------------

    async def _forward(self, lst: _Listener, reader, writer) -> None:
        route = lst.route
        if not await self._in_thread(self.backend.ensure_running, route.sid):
            return
        backend_reader, backend_writer = await asyncio.open_connection(route.backend_host, route.backend_port)
        try:
            await asyncio.gather(_pipe(lst, reader, backend_writer), _pipe(lst, backend_reader, writer))
        finally:
            backend_writer.close()

    # ----- the gate: HTTP, one request per connection --------------------------------------

    async def _gate(self, lst: _Listener, reader, writer) -> None:
        route = lst.route
        head = await http_wire.read_head(reader)
        if head is None:
            return
        if head.get("expect").lower() == "100-continue":  # curl, for large bodies: send it now
            writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            await writer.drain()
        body = await http_wire.read_body(reader, head)
        model = http_wire.model_of(head, body)
        client = (writer.get_extra_info("peername") or ("?",))[0]
        waited = None
        answered = False  # the gate began the answer itself (a stream of statuses while it waited)
        if model:
            # A streamed chat completion hears why it waits: Open WebUI shows the statuses.
            statuses = http_wire.asks_to_stream(body) and head.endpoint.endswith("/chat/completions")
            started = time.monotonic()
            # Finishes when the client hangs up while its request waits (it sends nothing more).
            hangup = asyncio.ensure_future(reader.read(1))
            try:
                answered = await self._wait_for_room(route.sid, model, hangup, writer if statuses else None)
            except _ClientGone:
                log.info("gate %s: the client gave up waiting for %s", route.sid, model)
                await self._log(route, client, head, model, time.monotonic() - started, gave_up=True)
                return
            finally:
                hangup.cancel()
            waited = time.monotonic() - started
        await self._log(route, client, head, model, waited)
        try:
            await self._forward_request(lst, head, body, writer, answered)
        finally:
            if model:
                await self._in_thread(self.backend.activity, route.sid)

    async def _forward_request(self, lst: _Listener, head: http_wire.Head, body: bytes | None, writer,
                               answered: bool) -> None:
        route = lst.route
        if route.start_first and not await self._in_thread(self.backend.ensure_running, route.sid):
            await _refuse(writer, answered, 503, "Service Unavailable", f"{route.sid} could not be started")
            return
        address = format_address(route.backend_host, route.backend_port)
        try:
            backend_reader, backend_writer = await asyncio.open_connection(route.backend_host, route.backend_port)
        except OSError as e:
            await _refuse(writer, answered, 502, "Bad Gateway", f"{route.sid} is not reachable at {address}: {e}")
            return
        try:
            backend_writer.write(head.for_next_hop(len(body) if body is not None else None).encode() + (body or b""))
            await backend_writer.drain()
            response = await http_wire.read_head(backend_reader)
            if response is None:
                await _refuse(writer, answered, 502, "Bad Gateway",
                              f"{route.sid} at {address} closed the connection without answering")
            elif not answered:
                writer.write(response.closing().encode())
                await _pipe(lst, backend_reader, writer)
            else:
                await _continue_answer(lst, response, backend_reader, writer, route.sid)
        finally:
            backend_writer.close()

    async def _wait_for_room(self, sid: str, model: str, hangup: asyncio.Future, statuses) -> bool:
        """Ask the orchestrator until the model may load (or the orchestrator cannot gate it: the
        request goes on as it would without the gate). The gate holds the request meanwhile, so it
        must notice a client that hangs up (_ClientGone), or it would load the model for nobody.

        `statuses`: the client's writer, to answer a streamed request at once with why it waits
        (then True: the answer has begun); None to wait silently."""
        shown = None  # the status last sent
        quiet_since = time.monotonic()
        while True:
            decision = await self._in_thread(self.backend.request, sid, model, None)
            if decision.status != "wait":
                if shown is not None:
                    statuses.write(http_wire.status_chunk(model, "GPU memory ready, loading model", True))
                    await _drain_or_gone(statuses)
                return shown is not None
            if statuses is not None:
                text = (f"Waiting for GPU memory (queue position {decision.position}): " if decision.position
                        else "Waiting: ") + decision.message
                if shown is None:
                    statuses.write(http_wire.EVENT_STREAM_HEAD.encode())
                if text != shown:
                    statuses.write(http_wire.status_chunk(model, text, False))
                    shown, quiet_since = text, time.monotonic()
                elif time.monotonic() - quiet_since > KEEPALIVE_SECONDS:
                    statuses.write(b": waiting\n\n")  # keeps idle timeouts away; clients skip comments
                    quiet_since = time.monotonic()
                await _drain_or_gone(statuses)
            done, _ = await asyncio.wait({hangup}, timeout=decision.retry_after or 1.0)
            if done:
                raise _ClientGone

    async def _log(self, route: Route, client: str, head: http_wire.Head, model: str, waited: float | None,
                   gave_up: bool = False) -> None:
        await self._in_thread(self.backend.log_request, route.sid, client, head.method, head.target, model,
                              waited, gave_up)


class _ClientGone(Exception):
    pass


async def _drain_or_gone(writer) -> None:
    try:
        await writer.drain()
    except ConnectionError as e:
        raise _ClientGone from e


async def _refuse(writer, answered: bool, status: int, reason: str, message: str) -> None:
    """Say why the request did not reach the service: an error answer, or, once the gate has begun
    the answer, an error in its stream."""
    writer.write(http_wire.error_chunk(message, status) if answered else http_wire.error_response(status, reason, message))
    await writer.drain()


async def _continue_answer(lst: _Listener, response: http_wire.Head, reader, writer, sid: str) -> None:
    """The service's answer, after the statuses the gate already sent: its body only (de-chunked; the
    gate's answer ends when the connection closes), or its error as an error in the stream."""
    parts = response.start.split(" ", 2)
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 502
    if status != 200:
        body = b""
        async for data in http_wire.iter_body(reader, response):
            body += data
            if len(body) > 64 * 1024:
                break
        message = http_wire.error_message(body, f"{sid} answered {response.start.partition(' ')[2]}")
        writer.write(http_wire.error_chunk(message, status))
        await writer.drain()
        return
    async for data in http_wire.iter_body(reader, response):
        lst.touch()
        writer.write(data)
        await writer.drain()


async def _pipe(lst: _Listener, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(CHUNK):
            lst.touch()
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()  # pass on a half-close; the other direction keeps flowing
    except (ConnectionError, OSError):
        writer.close()
