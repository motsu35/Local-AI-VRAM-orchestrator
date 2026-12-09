"""Just enough HTTP/1.1 for the gate proxy (proxy.py): read a request or response head, read a
request body (Content-Length or chunked), and find the model a request names.

The gate proxy sends one request per connection each way ("Connection: close"), so it never has
to find where a response ends: it forwards the response until the tool closes the connection.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field

MAX_HEAD = 64 * 1024
MAX_BODY = 1024 * 1024 * 1024  # chats with images are large; anything past this is refused
MAX_PARSED = 64 * 1024 * 1024  # a larger body is forwarded without looking for its model
# Headers about this hop only: the gate sets its own (RFC 9110 7.6.1).
HOP_HEADERS = ("connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade",
               "expect", "content-length")


class HttpError(Exception):
    pass


@dataclass
class Head:
    """A request line ("POST /v1/chat/completions HTTP/1.1") or status line, and the headers."""

    start: str
    headers: list[tuple[str, str]] = field(default_factory=list)

    def get(self, name: str, default: str = "") -> str:
        name = name.lower()
        return next((v for k, v in self.headers if k.lower() == name), default)

    @property
    def method(self) -> str:
        return self.start.split(" ", 1)[0].upper()

    @property
    def target(self) -> str:
        """A request's path, with its query."""
        parts = self.start.split(" ")
        return parts[1] if len(parts) > 1 else ""

    @property
    def endpoint(self) -> str:
        """A request's path, without its query: the API it uses."""
        return self.target.split("?", 1)[0]

    def for_next_hop(self, body_length: int | None) -> Head:
        """The same message for the other side of the gate: its own hop headers, one message per
        connection, the body (if any) with its length."""
        headers = [(k, v) for k, v in self.headers if k.lower() not in HOP_HEADERS]
        if body_length is not None:
            headers.append(("Content-Length", str(body_length)))
        headers.append(("Connection", "close"))
        return Head(self.start, headers)

    def closing(self) -> Head:
        """A response passed on byte for byte (its length or chunks as the tool sent them), saying
        the connection closes after it."""
        drop = ("connection", "keep-alive", "proxy-connection")
        return Head(self.start, [(k, v) for k, v in self.headers if k.lower() not in drop] + [("Connection", "close")])

    def encode(self) -> bytes:
        lines = [self.start, *(f"{k}: {v}" for k, v in self.headers)]
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")


async def read_head(reader: asyncio.StreamReader) -> Head | None:
    """The next message head; None when the other side closed before sending one."""
    try:
        raw = await reader.readuntil(b"\r\n\r\n")
    except asyncio.IncompleteReadError as e:
        if not e.partial.strip():
            return None
        raise HttpError("the connection closed in the middle of a message head") from e
    except asyncio.LimitOverrunError as e:
        raise HttpError("message head too large") from e
    if len(raw) > MAX_HEAD:
        raise HttpError("message head too large")
    lines = raw.decode("latin-1").split("\r\n")
    start = lines[0].strip()
    if not start:
        raise HttpError("empty request line")
    headers = []
    for line in lines[1:]:
        if not line:
            continue
        name, colon, value = line.partition(":")
        if not colon or not name.strip():
            raise HttpError(f"bad header line {line!r}")
        headers.append((name.strip(), value.strip()))
    return Head(start, headers)


async def read_body(reader: asyncio.StreamReader, head: Head) -> bytes | None:
    """A request's body, de-chunked; None when it has none."""
    if "chunked" in head.get("transfer-encoding").lower():
        return await _read_chunked(reader)
    length = head.get("content-length")
    if not length:
        return None
    try:
        n = int(length)
    except ValueError as e:
        raise HttpError(f"bad Content-Length {length!r}") from e
    if not 0 <= n <= MAX_BODY:
        raise HttpError("body too large")
    try:
        return await reader.readexactly(n)
    except asyncio.IncompleteReadError as e:
        raise HttpError("the connection closed in the middle of the body") from e


async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    body = bytearray()
    try:
        while True:
            size_line = await reader.readuntil(b"\r\n")
            try:
                size = int(size_line.split(b";", 1)[0].strip() or b"x", 16)
            except ValueError as e:
                raise HttpError(f"bad chunk size {size_line!r}") from e
            if size == 0:
                while (await reader.readuntil(b"\r\n")) != b"\r\n":  # trailers, dropped
                    pass
                return bytes(body)
            if len(body) + size > MAX_BODY:
                raise HttpError("body too large")
            body += await reader.readexactly(size)
            await reader.readexactly(2)  # the CRLF after the chunk
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError) as e:
        raise HttpError("bad chunked body") from e


def model_of(head: Head, body: bytes | None) -> str:
    """The model a request asks for: "model" in its JSON body ("" when it names none). The
    OpenAI-style endpoints, llama.cpp's own and its /models/load all name it there."""
    if head.method != "POST" or not body or len(body) > MAX_PARSED or not body.lstrip().startswith(b"{"):
        return ""
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return ""
    model = data.get("model") if isinstance(data, dict) else None
    return model if isinstance(model, str) else ""


def asks_to_stream(body: bytes | None) -> bool:
    """The request wants its answer streamed ("stream": true in its JSON body)."""
    if not body or len(body) > MAX_PARSED or not body.lstrip().startswith(b"{"):
        return False
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and data.get("stream") is True


async def iter_body(reader: asyncio.StreamReader, head: Head, chunk: int = 64 * 1024):
    """A response's body as it arrives, de-chunked: chunked, of a Content-Length, or until the
    connection closes."""
    if "chunked" in head.get("transfer-encoding").lower():
        try:
            while True:
                size_line = await reader.readuntil(b"\r\n")
                try:
                    size = int(size_line.split(b";", 1)[0].strip() or b"x", 16)
                except ValueError as e:
                    raise HttpError(f"bad chunk size {size_line!r}") from e
                if size == 0:
                    return
                while size:
                    data = await reader.readexactly(min(size, chunk))
                    size -= len(data)
                    yield data
                await reader.readexactly(2)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError) as e:
            raise HttpError("bad chunked body") from e
    length = head.get("content-length")
    left = int(length) if length.isdigit() else None
    while left is None or left > 0:
        data = await reader.read(chunk if left is None else min(chunk, left))
        if not data:
            return
        if left is not None:
            left -= len(data)
        yield data


# ----- server-sent events, for a streamed answer the gate begins itself ------------------------

EVENT_STREAM_HEAD = Head("HTTP/1.1 200 OK", [("Content-Type", "text/event-stream"), ("Cache-Control", "no-cache"),
                                              ("Connection", "close")])  # the body ends when the connection does


def sse(data: dict) -> bytes:
    return b"data: " + json.dumps(data).encode() + b"\n\n"


def status_chunk(model: str, description: str, done: bool) -> bytes:
    """A chat completion chunk with no choices (clients skip it, as llama-server's usage chunk), whose
    "event" Open WebUI shows as the message's status: kept apart from the message, never sent to a model."""
    return sse({"id": "vram-orchestrator-gate", "object": "chat.completion.chunk", "created": int(time.time()),
                "model": model, "choices": [],
                "event": {"type": "status", "data": {"description": description, "done": done}}})


def error_chunk(message: str, code: int) -> bytes:
    """An error after the gate already answered 200: in the stream, as OpenAI-style streams carry one."""
    return sse({"error": {"message": message, "type": "vram_orchestrator", "code": code}}) + b"data: [DONE]\n\n"


def error_message(body: bytes, fallback: str) -> str:
    """The message of a JSON error answer ({"error": {"message": ...}} or {"error": "..."})."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, UnicodeDecodeError, AttributeError):
        return body.decode("utf-8", "replace").strip()[:500] or fallback
    if isinstance(error, dict):
        return str(error.get("message") or fallback)
    return str(error or fallback)


def error_response(status: int, reason: str, message: str) -> bytes:
    """A JSON error the way OpenAI-style clients show it."""
    body = json.dumps({"error": {"message": message, "type": "vram_orchestrator", "code": status}}).encode()
    head = Head(f"HTTP/1.1 {status} {reason}", [("Content-Type", "application/json"),
                                                 ("Content-Length", str(len(body))), ("Connection", "close")])
    return head.encode() + body
