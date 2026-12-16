"""Generation speed and request history, read from each tool's console output.

The tools print their own progress, so nothing here talks to them:
- llama.cpp: `print_timing` lines. The periodic `n_gen = …, tg = … t/s` lines give the live
  speed (builds that print them), and the `eval time` / `total time` summary ends a request.
- PolyStrata: `[strata] thinking|answering|…: N of … tokens, X tok/s, S s` while generating,
  `[strata] reading the prompt: A of B tokens, S s so far` while reading the prompt, and
  `[strata] done: N tokens in S s (X tok/s)` at the end.
- ComfyUI, InvokeAI, Forge: tqdm bars (`9/20 [00:03<00:04, 2.61it/s]`) give steps/s and the
  ETA. ComfyUI's `Prompt executed in …` and InvokeAI's `TOTAL GRAPH EXECUTION TIME` end a
  request; otherwise it ends when the service stops being busy.

Context use (tokens in the context window / its size) comes from llama.cpp's /slots (through
the adapter's poll) and from PolyStrata's output: the prompt size, the tokens generated so far,
and `the model is now … (context N tokens)`.

Speeds are units per second internally; `format_speed` turns them into text.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from .config import ServiceKind

HISTORY = 50
# A live reading older than this (with no new progress line) is dropped.
LIVE_STALE = 15.0

TOK = "tok"
STEP = "step"

LLM_KINDS = (ServiceKind.LLAMACPP, ServiceKind.POLYSTRATA)
DIFFUSION_KINDS = (ServiceKind.COMFYUI, ServiceKind.INVOKEAI, ServiceKind.FORGE)


# ----- formatting -----------------------------------------------------------------------


def _num(x: float) -> str:
    if x >= 100:
        return f"{x:.0f}"
    return f"{x:.3g}"


def format_speed(rate: float | None, unit: str, per_unit: bool = False) -> str:
    """'3 steps/s', '0.15 steps/s', or with per_unit '3.2 sec/step'. '' when unknown."""
    if not rate or rate <= 0:
        return ""
    plural = "steps" if unit == STEP else "tok"
    if per_unit:
        return f"{_num(1 / rate)} sec/{unit}"
    return f"{_num(rate)} {plural}/s"


def format_duration(seconds: float | None) -> str:
    """0:13, 2:14, 1:02:03."""
    if seconds is None or seconds < 0:
        return ""
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def format_tokens(n: int) -> str:
    """850, 1.5k, 12k, 131k."""
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"
    return f"{n / 1000:.0f}k"


def format_context(used: int | None, size: int | None) -> str:
    """'ctx: 12k/131k', 'ctx: 12k' without the window size, '' when unknown."""
    if used is None:
        return ""
    return f"ctx: {format_tokens(used)}" + (f"/{format_tokens(size)}" if size else "")


def format_live(live: dict, per_unit: bool = False) -> str:
    """'3 steps/s - eta: 0:13', '45 tok/s - ctx: 12k/131k'. '' when there is nothing to show."""
    parts = []
    speed = format_speed(live.get("rate"), live.get("unit", STEP), per_unit)
    if speed:
        parts.append(f"reading prompt: {speed}" if live.get("phase") == "prompt" else speed)
        if live.get("eta") is not None:
            parts.append(f"eta: {format_duration(live['eta'])}")
    if ctx := format_context(live.get("ctx"), live.get("n_ctx")):
        parts.append(ctx)
    return " - ".join(parts)


# ----- parsing ------------------------------------------------------------------------


@dataclass
class Progress:
    rate: float | None
    unit: str
    eta: float | None = None
    done: int | None = None
    total: int | None = None
    elapsed: float | None = None
    phase: str = ""  # "prompt" while an LLM reads the prompt


@dataclass
class Done:
    seconds: float | None
    count: int | None = None
    rate: float | None = None


def _clock(text: str) -> float | None:
    """'01:02' or '1:02:03' -> seconds."""
    try:
        parts = [float(p) for p in text.split(":")]
    except ValueError:
        return None
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


_TQDM = re.compile(r"(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.]+|\?)\s*(it/s|s/it)")


def parse_tqdm(line: str) -> Progress | None:
    m = _TQDM.search(line)
    if not m:
        return None
    done, total = int(m[1]), int(m[2])
    rate = None
    if m[5] != "?":
        value = float(m[5])
        if value > 0:
            rate = value if m[6] == "it/s" else 1 / value
    eta = _clock(m[4]) if "?" not in m[4] else None
    return Progress(rate, STEP, eta=eta, done=done, total=total, elapsed=_clock(m[3]))


class Parser:
    unit = STEP
    # Context use read from the output, for parsers that can tell (None: unknown).
    ctx: int | None = None
    n_ctx: int | None = None

    def feed(self, line: str) -> Progress | Done | None:
        return None


class TqdmParser(Parser):
    """ComfyUI, InvokeAI, Forge."""

    _DONE = (
        re.compile(r"Prompt executed in ([\d.]+) seconds"),  # ComfyUI
        re.compile(r"Prompt executed in ([\d:.]+)"),  # ComfyUI, newer: h:mm:ss
        re.compile(r"TOTAL GRAPH EXECUTION TIME:\s*([\d.]+)\s*s"),  # InvokeAI
    )

    def feed(self, line: str) -> Progress | Done | None:
        if p := parse_tqdm(line):
            return p
        for pattern in self._DONE:
            if m := pattern.search(line):
                return Done(_clock(m[1]))
        return None


class LlamaParser(Parser):
    unit = TOK
    _PROGRESS = re.compile(r"n_gen\s*=\s*(\d+),\s*tg\s*=\s*([\d.]+) t/s(?:,\s*tg_3s\s*=\s*([\d.]+) t/s)?")
    _EVAL = re.compile(r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")
    _TOTAL = re.compile(r"total time\s*=\s*([\d.]+) ms")

    def __init__(self):
        self._eval: tuple[int, float] | None = None

    def feed(self, line: str) -> Progress | Done | None:
        if "print_timing" not in line:
            return None
        if m := self._PROGRESS.search(line):
            rate = float(m[3] or m[2])
            return Progress(rate, TOK, done=int(m[1]))
        if m := self._EVAL.search(line):
            self._eval = (int(m[2]), float(m[3]))
            return None
        if m := self._TOTAL.search(line):
            count, rate = self._eval or (None, None)
            self._eval = None
            return Done(float(m[1]) / 1000, count, rate)
        return None


class StrataParser(Parser):
    unit = TOK
    _DONE = re.compile(r"\[strata\] done: (\d+) tokens in ([\d.]+) s \(([\d.]+) tok/s\)")
    _GEN = re.compile(r"\[strata\] [^\n]*?([\d,]+) of [^\n]*?tokens, ([\d.]+) tok/s")
    _PROMPT = re.compile(r"\[strata\] reading the prompt: ([\d,]+) of ([\d,]+) tokens, (\d+) s so far")
    # A prompt read from the cache in one go: "reading the prompt: 1,249 tokens, 0 s so far".
    _PROMPT_SIZE = re.compile(r"\[strata\] reading the prompt: ([\d,]+) tokens,")
    # "ready: … context 262144 tokens …" at start, "the model is now X (context 131072 tokens)" on a switch.
    _WINDOW = re.compile(r"context ([\d,]+) tokens")

    def __init__(self):
        self.ctx = None
        self.n_ctx = None
        self._prompt = 0

    def feed(self, line: str) -> Progress | Done | None:
        if m := self._WINDOW.search(line):
            self.n_ctx = _int(m[1])
            if "the model is now" in line:
                self.ctx, self._prompt = None, 0
        if "[strata]" not in line:
            return None
        if m := self._DONE.search(line):
            self.ctx = self._prompt + int(m[1])
            return Done(float(m[2]), int(m[1]), float(m[3]))
        if m := self._PROMPT.search(line):
            done, total, secs = _int(m[1]), _int(m[2]), float(m[3])
            self._prompt = total
            self.ctx = done
            rate = done / secs if secs > 0 else None
            eta = (total - done) / rate if rate else None
            return Progress(rate, TOK, eta=eta, done=done, total=total, elapsed=secs, phase="prompt")
        if m := self._PROMPT_SIZE.search(line):
            self._prompt = self.ctx = _int(m[1])
            return None
        if m := self._GEN.search(line):
            generated = _int(m[1])
            self.ctx = self._prompt + generated
            return Progress(float(m[2]), TOK, done=generated)
        return None


def _int(text: str) -> int:
    return int(text.replace(",", ""))


def make_parser(kind: str) -> Parser:
    if kind == ServiceKind.LLAMACPP:
        return LlamaParser()
    if kind == ServiceKind.POLYSTRATA:
        return StrataParser()
    if kind in DIFFUSION_KINDS:
        return TqdmParser()
    return Parser()


# ----- tracking -----------------------------------------------------------------------


@dataclass
class Call:
    finished: float  # wall clock (time.time())
    service: str  # service id
    name: str  # service name
    model: str
    rate: float | None
    unit: str
    count: int | None
    seconds: float | None
    ctx: int | None = None  # tokens in the context window when the request ended
    n_ctx: int | None = None


@dataclass
class _Open:
    started: float  # monotonic
    unit: str
    # The longest progress bar of the request decides its speed (the sampler, not the VAE).
    best_elapsed: float = -1.0
    best_rate: float | None = None
    count: int | None = None


@dataclass
class _Service:
    kind: str
    name: str
    parser: Parser
    live: Progress | None = None
    live_at: float = 0.0
    open: _Open | None = None
    busy: bool = False
    busy_since: float | None = None
    last_closed: float | None = None
    model: str = ""
    # Largest load requested during the current busy period: the model a request used.
    requested: tuple[str, int] | None = None
    # Context use reported by the adapter's poll (llama.cpp /slots; PolyStrata's window size).
    polled_ctx: int | None = None
    polled_n_ctx: int | None = None

    def context(self) -> tuple[int | None, int | None]:
        used = self.parser.ctx if self.parser.ctx is not None else self.polled_ctx
        return used, self.parser.n_ctx or self.polled_n_ctx


@dataclass
class PerfMonitor:
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    # Called with each finished request, on the thread that noticed it, after it is in the history.
    on_call: Callable[[Call], None] = lambda call: None
    _services: dict[str, _Service] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _ended: list[Call] = field(default_factory=list)  # to hand to on_call once the lock is released

    def configure(self, services: dict[str, tuple[str, str]]) -> None:
        """services: id -> (kind, name). Keeps the state of services that did not change kind."""
        with self._lock:
            for sid in list(self._services):
                if sid not in services or self._services[sid].kind != services[sid][0]:
                    del self._services[sid]
            for sid, (kind, name) in services.items():
                if sid in self._services:
                    self._services[sid].name = name
                else:
                    self._services[sid] = _Service(kind, name, make_parser(kind))

    # ----- inputs -----------------------------------------------------------------------

    def feed(self, sid: str, line: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            s = self._services.get(sid)
            if s is None:
                return
            event = s.parser.feed(line)
            if isinstance(event, Progress):
                self._progress(sid, s, event, now)
            elif isinstance(event, Done):
                self._close(sid, s, now, event)
        self._report()

    def observe(
        self,
        sid: str,
        busy: bool,
        model: str = "",
        now: float | None = None,
        ctx: int | None = None,
        n_ctx: int | None = None,
    ) -> None:
        """From the orchestrator's poll: whether the service is working, its model's name, and
        the context in use / the window size where the adapter can tell."""
        now = time.monotonic() if now is None else now
        with self._lock:
            s = self._services.get(sid)
            if s is None:
                return
            if model and model != s.model:
                s.polled_ctx = None  # another model: the old context is gone
            if model:
                s.model = model
            if ctx is not None:
                s.polled_ctx = ctx
            if n_ctx is not None:
                s.polled_n_ctx = n_ctx
            if busy and not s.busy:
                s.busy_since = now
                s.requested = None
            if not busy and s.busy:
                s.busy_since = None
                s.live = None
                # Diffusion tools without an end-of-request line: the request ends when idle.
                if s.open is not None and s.kind in DIFFUSION_KINDS:
                    self._close(sid, s, now, None)
                elif s.kind in LLM_KINDS:
                    s.open = None  # no summary line came; nothing reliable to record
            s.busy = busy
            if s.live is not None and now - s.live_at > LIVE_STALE:
                s.live = None
        self._report()

    def _report(self) -> None:
        with self._lock:
            ended, self._ended = self._ended, []
        for call in ended:
            self.on_call(call)

    def note_request(self, sid: str, model: str, nbytes: int) -> None:
        """A plugin asked to load `model`; the largest load of a request names its model."""
        with self._lock:
            s = self._services.get(sid)
            if s is None or not model:
                return
            if s.requested is None or nbytes >= s.requested[1]:
                s.requested = (model, nbytes)

    def requested_model(self, sid: str) -> str:
        with self._lock:
            s = self._services.get(sid)
            return s.requested[0] if s and s.requested else ""

    def context(self, sid: str) -> tuple[int | None, int | None]:
        """(tokens in the context window, window size) last seen; None where unknown."""
        with self._lock:
            s = self._services.get(sid)
            return s.context() if s else (None, None)

    def current_model(self, sid: str) -> str:
        """The model's name as the adapter reported it, else the label of the last load."""
        with self._lock:
            s = self._services.get(sid)
            if s is None:
                return ""
            return s.model or (s.requested[0] if s.requested else "")

    # ----- bookkeeping ------------------------------------------------------------------

    def _progress(self, sid: str, s: _Service, p: Progress, now: float) -> None:
        s.live, s.live_at = p, now
        if p.phase == "prompt" and s.kind in LLM_KINDS and s.open is None:
            s.open = _Open(now - (p.elapsed or 0), p.unit)
            return
        if s.open is None:
            started = now - (p.elapsed or 0)
            # Back to back requests: the next one began when the last one ended.
            if s.busy and s.last_closed is not None and s.busy_since is not None and s.last_closed >= s.busy_since:
                started = s.last_closed
            elif s.busy and s.busy_since is not None:
                started = min(started, s.busy_since)
            s.open = _Open(started, p.unit)
        o = s.open
        if p.phase == "prompt":
            return
        if s.kind in LLM_KINDS:
            o.best_rate = p.rate or o.best_rate
            o.count = p.done if p.done is not None else o.count
        elif p.elapsed is not None and p.elapsed >= o.best_elapsed and p.rate:
            o.best_elapsed, o.best_rate = p.elapsed, p.rate
            o.count = p.total or p.done

    def _close(self, sid: str, s: _Service, now: float, done: Done | None) -> None:
        o = s.open
        s.live = None
        if o is None and done is None:
            return
        seconds = done.seconds if done and done.seconds is not None else now - o.started
        rate = (done.rate if done else None) or (o.best_rate if o else None)
        count = (done.count if done else None) or (o.count if o else None)
        unit = o.unit if o else s.parser.unit
        model = s.model or (s.requested[0] if s.requested else "")
        ctx, n_ctx = s.context() if s.kind in LLM_KINDS else (None, None)
        call = Call(time.time(), sid, s.name, model, rate, unit, count, seconds, ctx, n_ctx)
        self.history.appendleft(call)
        self._ended.append(call)
        s.open = None
        s.live = None
        s.last_closed = now

    # ----- output -----------------------------------------------------------------------

    def live(self, now: float | None = None) -> dict[str, dict]:
        """Service id -> current speed reading, for services producing output right now."""
        now = time.monotonic() if now is None else now
        out = {}
        with self._lock:
            for sid, s in self._services.items():
                p = s.live if s.live is not None and now - s.live_at <= LIVE_STALE else None
                ctx, n_ctx = s.context() if s.kind in LLM_KINDS else (None, None)
                # An LLM that is working shows its context even before a speed is known.
                if p is None and not (s.busy and ctx is not None):
                    continue
                eta = None if p is None or p.eta is None else max(0.0, p.eta - (now - s.live_at))
                out[sid] = {
                    "rate": p.rate if p else None,
                    "unit": p.unit if p else s.parser.unit,
                    "eta": eta,
                    "done": p.done if p else None,
                    "total": p.total if p else None,
                    "phase": p.phase if p else "",
                    "model": s.model or (s.requested[0] if s.requested else ""),
                    "ctx": ctx,
                    "n_ctx": n_ctx,
                }
        return out

    def calls(self) -> list[dict]:
        with self._lock:
            return [asdict(c) for c in self.history]
