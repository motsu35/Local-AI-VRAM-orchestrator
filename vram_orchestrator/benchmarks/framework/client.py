"""A benchmark's requests: a streamed chat request (OpenAI's API, which llama.cpp and PolyStrata both serve), and
what can be measured of its answer."""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

REQUEST_TIMEOUT = 7200.0


@dataclass
class Answer:
    """One request, as it went."""

    sent: float
    first: float | None = None  # when its first token came
    last: float | None = None
    prompt_tokens: int = 0
    tokens: int = 0
    finish: str = ""
    error: str = ""
    text: str = ""  # what it answered, without its thinking
    calls: list[dict] = field(default_factory=list)  # the tools it called: {"name", "arguments" (JSON text)}
    read_speed: float | None = None  # tokens of the prompt read per second, as the server says
    drafted: int = 0  # tokens guessed ahead, and how many of them were right
    accepted: int = 0

    @property
    def speed(self) -> float | None:
        if self.first is None or self.last is None or self.last <= self.first or self.tokens < 2:
            return None
        return (self.tokens - 1) / (self.last - self.first)

    @property
    def wait(self) -> float | None:
        """Until the first token."""
        return None if self.first is None else self.first - self.sent

    @property
    def reading(self) -> float | None:
        """Prompt tokens per second: the server's figure, else from the wait for the first token."""
        return self.read_speed or (self.prompt_tokens / self.wait if self.wait and self.prompt_tokens else None)

    def take(self, event: dict) -> None:
        """One event of the stream."""
        if event.get("error"):
            self.error = _message(event["error"])
        if usage := event.get("usage"):
            self.prompt_tokens = int(usage.get("prompt_tokens") or 0)
            self.tokens = int(usage.get("completion_tokens") or 0)
        if timings := event.get("timings"):  # llama.cpp's names; PolyStrata gives the same
            self.read_speed = timings.get("prompt_per_second")
            self.drafted = int(timings.get("draft_n") or 0)
            self.accepted = int(timings.get("draft_n_accepted") or 0)
        for choice in event.get("choices") or ():
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                self.last = time.monotonic()
                self.first = self.first or self.last
            self.text += delta.get("content") or ""
            for part in delta.get("tool_calls") or ():
                self._call(part)
            self.finish = choice.get("finish_reason") or self.finish

    def _call(self, part: dict) -> None:
        """A piece of a tool call: they come in order, each with its number."""
        i, f = part.get("index") or 0, part.get("function") or {}
        while len(self.calls) <= i:
            self.calls.append({"name": "", "arguments": ""})
        self.calls[i]["name"] += f.get("name") or ""
        self.calls[i]["arguments"] += f.get("arguments") or ""


def _message(error) -> str:
    return str(error.get("message") or error) if isinstance(error, dict) else str(error)


def ask(base: str, body: dict) -> Answer:
    """One streamed chat request. A failure is a result."""
    a = Answer(time.monotonic())
    body = {"stream": True, "stream_options": {"include_usage": True}, **body}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:") and line[5:].strip() != "[DONE]":
                    a.take(json.loads(line[5:]))
    except urllib.error.HTTPError as e:
        raw = e.read()[:2000].decode("utf-8", "replace")
        try:
            a.error = _message(json.loads(raw).get("error"))
        except (ValueError, AttributeError):
            a.error = f"HTTP {e.code}: {raw[:200]}"
    except (OSError, http.client.HTTPException, ValueError) as e:
        a.error = f"lost the server: {e}"
    return a


def why(error: str) -> str:
    """An engine's error, short enough for a table."""
    first = re.split(r"[;\n]", error.strip())[0].strip()
    return first if len(first) <= 90 else first[:89] + "…"
