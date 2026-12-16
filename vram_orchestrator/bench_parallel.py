"""Benchmark: one PolyStrata model with several requests at once. How fast each answer and all of them
together are written, and how much context each of them can fill.

Every step starts a server of its own from a copy of the model's profile in the run's folder (its log
and expert profile are copies too, so nothing of the installation is written), and stops only that one.

- Speed: at each level a warm-up round, then N requests sent together, each another short prompt with a
  reply of fixed length, thinking off. A request's speed is (tokens - 1) / (last token's time - first
  token's). The total is all tokens / (the last token of any - the first of any): the real combined rate,
  the wait of requests beyond the engine's slots included.
- Context: N requests with a long prompt each (different text, so nothing is shared) and a 32-token reply.
  The length doubles until a round fails or the largest asked for has passed, then the gap between the
  last that passed and the first that failed is halved while it is wide. What counts is the tokens the
  engine says each request held. The window given is larger than the prompts, so it is never what ends it.
"""

from __future__ import annotations

import http.client
import json
import random
import re
import shutil
import socket
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import polystrata_install
from . import strata_presets as S
from .background import background
from .bench_suite import BenchError, Column, Kind, Run, Setting, Table, Tool, ram_available
from .config import APP_DIR, ServiceKind, arg_value
from .estimate_strata import is_poly
from .perf import format_tokens

START_TIMEOUT = 600.0
REQUEST_TIMEOUT = 7200.0
SETTLE = 2.0  # s: the card's memory comes back a moment after the engine is gone
WARMUP_TOKENS = 128
CONTEXT_REPLY = 32
CHARS_PER_TOKEN = 3.3  # of the documentation the long prompts are made of; what counts is what the engine reports
SLOTS_POLY, SLOTS_NATIVE = 16, 8  # the most requests each engine works on at once; more wait in the server's queue
LEAST_PROBE = 4096
# The engine pins its memory: a context too large for the RAM takes the whole PC down with it. A round is
# ended, as one that does not fit, when less than this is left.
RAM_FLOOR = 2 * 1024**3
# Profile keys that would have the server stop or wait on its own while it is measured.
NOT_FOR_THIS = ("port", "parallel", "idle_unload_s", "before_load", "min_free_vram_mib")

TOPICS = ("a lighthouse keeper", "the history of bridges", "a city on Mars", "how bees navigate", "a chess tournament",
          "deep sea vents", "the first printing press", "a train across Siberia", "volcanoes in Iceland", "a robot gardener",
          "the life of a river", "ancient Roman roads", "a night market in Taipei", "glaciers", "a jazz musician",
          "the invention of glass", "an arctic expedition", "coral reefs", "a medieval blacksmith", "solar sails",
          "a desert caravan", "how compilers work", "a mountain monastery", "the Silk Road", "migrating whales",
          "a clockmaker's shop", "rainforest canopies", "an old observatory", "a submarine crew", "tea plantations",
          "the northern lights", "a library at midnight")

SPEED_COLUMNS = [
    Column("At once", "Requests sent together."),
    Column("Slots", "How many of them the engine works on at once; the others wait their turn."),
    Column("Each tok/s", "The average speed of one request's answer."),
    Column("Slowest tok/s", "The speed of the slowest request's answer."),
    Column("Total tok/s", "All the answers together: tokens written per second, from the first to the last."),
    Column("First token s", "The longest a request waited for its first token."),
    Column("Failed", "Requests that were not answered."),
]
CONTEXT_COLUMNS = [
    Column("At once", "Requests that fill their context at the same time."),
    Column("Context each", "The most tokens every one of them held at once, prompt and reply."),
    Column("Together", "The same for all of them."),
    Column("Each tok/s", "The average speed of an answer with the context that full."),
    Column("Stopped by", "Why more did not work.", text=True),
]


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

    @property
    def speed(self) -> float | None:
        if self.first is None or self.last is None or self.last <= self.first or self.tokens < 2:
            return None
        return (self.tokens - 1) / (self.last - self.first)


def ask(base: str, body: dict) -> Answer:
    """One streamed chat request. A failure is a result."""
    a = Answer(time.monotonic())
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    a.error = _message(event["error"])
                if usage := event.get("usage"):
                    a.prompt_tokens, a.tokens = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        a.last = time.monotonic()
                        a.first = a.first or a.last
                    a.finish = choice.get("finish_reason") or a.finish
    except urllib.error.HTTPError as e:
        raw = e.read()[:2000].decode("utf-8", "replace")
        try:
            a.error = _message(json.loads(raw).get("error"))
        except (ValueError, AttributeError):
            a.error = f"HTTP {e.code}: {raw[:200]}"
    except (OSError, http.client.HTTPException, ValueError) as e:
        a.error = f"lost the server: {e}"
    return a


def _message(error) -> str:
    return str(error.get("message") or error) if isinstance(error, dict) else str(error)


def ask_together(base: str, bodies: list[dict]) -> list[Answer]:
    answers: list[Answer | None] = [None] * len(bodies)

    def one(i: int) -> None:
        answers[i] = ask(base, bodies[i])

    for t in [background(one, i, name=f"bench-request-{i}") for i in range(len(bodies))]:
        t.join()
    return [a if a is not None else Answer(0.0, error="it was never sent") for a in answers]


def chat(prompt: str, tokens: int, temperature: float) -> dict:
    return {"model": "strata", "messages": [{"role": "user", "content": prompt}], "stream": True,
            "stream_options": {"include_usage": True}, "max_tokens": tokens, "temperature": temperature,
            "reasoning_effort": "none"}


# ----- the server -------------------------------------------------------------------------------------------


class Server:
    """PolyStrata's server for one step, from a copy of the profile."""

    def __init__(self, run: Run, install: polystrata_install.Install, profile: Path, tag: str, context: int, slots: int):
        self.run = run
        port = run.settings["port"]
        self.base = f"http://127.0.0.1:{port}"
        self.output = run.folder / f"server-{tag}.log"
        cfg = copy_profile(profile, run.folder, tag, context)
        argv = [install.python, str(install.root / "serve" / "server.py"), "--engine", "strata",
                "--config", str(cfg), "--port", str(port), "--host", "127.0.0.1", "--no-api-key", "--max-queue", "64"]
        if slots > 1:
            argv += ["--parallel", str(slots)]
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise BenchError(f"Port {port} is in use. Choose another in the settings.")
        self.proc: subprocess.Popen = run.start(argv, self.output, cwd=install.root)
        try:
            self._ready()
        except BaseException:
            self.close()
            raise

    def _ready(self) -> None:
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                said = [ln for ln in self.output.read_text(errors="replace").splitlines() if ln.strip()][-1:]
                raise BenchError(f"the server ended before it was ready: {said[0].strip() if said else 'it said nothing'}")
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=5) as r:
                    if json.loads(r.read()).get("loaded"):
                        return
            except (OSError, ValueError, AttributeError):
                pass
            self.run.wait(0.3)
        raise BenchError(f"the server was not ready after {START_TIMEOUT / 60:.0f} minutes")

    def close(self) -> None:
        self.run.end(self.proc, 120.0)
        if not self.run.stopping:
            time.sleep(SETTLE)


def copy_profile(profile: Path, folder: Path, tag: str, context: int) -> Path:
    cfg = S.read(profile)
    if cfg is None:
        raise BenchError(f"{profile} cannot be read")
    args = [str(a) for a in cfg["args"]]
    S.put({"args": args}, "--max-context", [True, str(context)])
    if learned := arg_value(args, "--expert-profile"):  # the engine writes to it when it stops
        own = folder / f"expert-profile{Path(learned).suffix}"
        if not own.exists() and Path(learned).is_file():
            shutil.copyfile(learned, own)
        S.put({"args": args}, "--expert-profile", [True, str(own)])
    if arg_value(args, "--expert-profile-save"):
        S.put({"args": args}, "--expert-profile-save", [True, str(folder / "expert-profile-saved.bin")])
    cfg["args"] = args
    cfg["log"] = str(folder / f"engine-{tag}.log")
    for key in NOT_FOR_THIS:
        cfg.pop(key, None)
    path = folder / f"profile-{tag}.json"
    path.write_text(S.dumps(cfg), encoding="utf-8")
    return path


# ----- the benchmark ------------------------------------------------------------------------------------------


def parse_levels(text: str) -> list[int]:
    try:
        levels = [int(x) for x in re.split(r"[,\s]+", text.strip()) if x]
    except ValueError:
        levels = []
    if not levels or any(not 1 <= n <= 64 for n in levels):
        raise BenchError(f"Requests at once: {text!r} is not a list of numbers from 1 to 64, such as 1,2,4,8.")
    return sorted(set(levels))


def why(error: str) -> str:
    """An engine's error, short enough for a table."""
    first = re.split(r"[;\n]", error.strip())[0].strip()
    return first if len(first) <= 90 else first[:89] + "…"


class ParallelRequests(Tool):
    id = "parallel"
    title = "Parallel requests"
    about = ("How a PolyStrata model does with several requests at once: the speed of each and of all together, and the "
             "largest context each of them can fill. It tells how many agents or users one model can serve, and where "
             "more of them only makes each slower.")

    def settings(self, config) -> list[Setting]:
        profiles = self._profiles(config)
        polystrata_install.find(self._service(config))
        names = sorted(profiles, key=str.lower)
        return [
            Setting("model", "Model", Kind.CHOICE, names[0] if names else "", "The PolyStrata profile to measure, with "
                    "its own settings.", choices=names, main=True),
            Setting("levels", "Requests at once", Kind.TEXT, "1,2,4,8,16,32", "Each number is a step of its own, with a "
                    f"server of its own. strata-poly works on {SLOTS_POLY} at once at most; more wait in its queue."),
            Setting("speed", "Measure the speed", Kind.BOOL, True, "About a minute per step, and the time the model takes to "
                    "load."),
            Setting("context", "Measure the largest context", Kind.BOOL, True, "Takes long: every length tried is read "
                    "from the start, on a fresh server. Up to hours for all the steps with a large context."),
            Setting("tokens", "Reply length", Kind.INT, 512, "Tokens each request writes in the speed test.", 32, 8192),
            Setting("window", "Context for the speed test", Kind.INT, 32768, "The engine's --max-context for it, for each "
                    "request.", 2048, 1_048_576),
            Setting("first", "First context tried", Kind.INT, 16384, "Tokens per request; doubled until it fails.", 1024,
                    1_048_576),
            Setting("largest", "Largest context tried", Kind.INT, 262144, "It stops here even if more would fit. A large "
                    "one takes a lot of RAM besides the model's.", 1024, 1_048_576),
            Setting("port", "Port", Kind.INT, 8097, "Where the benchmark's own servers listen, on this machine only.",
                    1024, 65535),
        ]

    @staticmethod
    def _service(config):
        return next((s for s in config.services if s.kind == ServiceKind.POLYSTRATA), None)

    def _profiles(self, config) -> dict[str, Path]:
        return {name: paths[0] for name, paths in S.profiles(S.profiles_dir(self._service(config))).items()}

    def run(self, run: Run) -> None:
        profile = self._profiles(run.config)[run.settings["model"]]
        install = polystrata_install.find(self._service(run.config))
        levels = parse_levels(run.settings["levels"])
        most = SLOTS_POLY if is_poly(S.read(profile) or {}) else SLOTS_NATIVE
        parts = [p for p, wanted in ((self._speed, run.settings["speed"]), (self._context, run.settings["context"])) if wanted]
        if not parts:
            raise BenchError("Choose what to measure in the settings: the speed, the largest context, or both.")
        for i, part in enumerate(parts):
            # The context test takes most of the time when both run.
            start, end = (0.0, 1.0) if len(parts) == 1 else ((0.0, 0.25), (0.25, 1.0))[i]
            part(run, install, profile, levels, most, lambda f, a=start, b=end: a + (b - a) * f)

    def _speed(self, run, install, profile, levels, most, progress) -> None:
        table = Table("Speed", SPEED_COLUMNS)
        run.table(table)
        for i, n in enumerate(levels):
            slots = min(n, most)
            run.say(f"Speed, {n} at once: loading the model", progress(i / len(levels)))
            try:
                server = Server(run, install, profile, f"speed-{n}", run.settings["window"], slots)
            except BenchError as e:
                run.check()
                run.line(f"  {e}")
                table.rows.append([str(n), str(slots), "–", "–", "–", "–", why(str(e))])
                continue
            try:
                run.say(f"Speed, {n} at once: warming up")
                self._round(server, n, WARMUP_TOKENS, 1000 + n)
                run.say(f"Speed, {n} at once: measuring", progress((i + 0.6) / len(levels)))
                answers = self._round(server, n, run.settings["tokens"], n)
            finally:
                server.close()
            run.check()
            table.rows.append(speed_row(n, slots, answers))
            run.line(f"  {dict(zip([c.name for c in SPEED_COLUMNS], table.rows[-1]))}")
            for error in {a.error for a in answers if a.error}:
                run.line(f"  {error}")
        if all(row[2] == "–" for row in table.rows):
            raise BenchError(f"No step worked: {table.rows[0][-1]}")

    @staticmethod
    def _round(server: Server, n: int, tokens: int, seed: int) -> list[Answer]:
        rnd = random.Random(seed)
        topics = rnd.sample(TOPICS, min(n, len(TOPICS))) + rnd.choices(TOPICS, k=max(0, n - len(TOPICS)))
        return ask_together(server.base, [
            chat(f"Write a long, detailed essay about {t}. Keep writing until you are stopped. (#{seed}-{i})", tokens, 0.7)
            for i, t in enumerate(topics)])

    def _context(self, run, install, profile, levels, most, progress) -> None:
        table = Table("Largest context", CONTEXT_COLUMNS)
        run.table(table)
        text = long_text(install.checkout)
        steps = sorted({min(n, most) for n in levels})  # more requests than slots: those that wait hold none
        for i, n in enumerate(steps):
            table.rows.append(self._largest(run, install, profile, n, text, lambda f, i=i: progress((i + f) / len(steps))))
        if len(steps) < len(levels):
            table.note = f"Beyond {most} requests at once the others wait in the queue, and hold no context."

    def _largest(self, run, install, profile, n: int, text: str, progress) -> list[str]:
        passed = failed = None
        best, speed, reason = 0, None, ""
        size, tried = run.settings["first"], 0
        while True:
            tried += 1
            run.say(f"Context, {n} at once: {size:,} tokens each", progress(min(0.95, tried / 8)))
            tokens, at, error = self._probe(run, install, profile, n, size, text)
            run.line(f"  {f'{tokens:,} tokens each, {at or 0:.1f} tok/s' if not error else error}")
            if not error:
                passed = size
                if tokens > best:
                    best, speed = tokens, at
            else:
                failed, reason = size, why(error)
            if failed is None:
                if size >= run.settings["largest"]:
                    reason = "the largest asked for"
                    break
                size = min(size * 2, run.settings["largest"])
            elif passed is None:
                if size <= LEAST_PROBE:
                    break
                size = max(LEAST_PROBE, size // 2)
            else:
                middle = (passed + failed) // 2 // 1024 * 1024
                if middle <= passed or failed - passed <= max(8192, passed // 8):
                    break
                size = middle
        if not best:
            return [str(n), "–", "–", "–", reason]
        return [str(n), f"{best:,}", format_tokens(best * n), f"{speed:.1f}" if speed else "–", reason]

    @staticmethod
    def _probe(run, install, profile, n: int, size: int, text: str) -> tuple[int, float | None, str]:
        """(the tokens every request held, the average speed, "" or why it did not work)"""
        try:
            server = Server(run, install, profile, f"context-{n}-{size}", 2 * size + 2048, n)
        except BenchError as e:
            run.check()
            return 0, None, str(e)
        guard = RamGuard(run, server)
        try:
            prompts = long_prompts(n, size, text)
            answers = ask_together(server.base, [chat(p, CONTEXT_REPLY, 0.0) for p in prompts])
        finally:
            guard.stop()
            server.close()
        run.check()
        if guard.tripped:
            return 0, None, "the PC ran out of RAM"
        error = next((a.error for a in answers if a.error), "") or next(
            ("an answer was cut off" for a in answers
             if a.finish not in ("stop", "length") or not a.prompt_tokens or not a.tokens), "")
        if "exceeds the context window" in error:
            raise BenchError("A prompt came out longer than the window made for it, so this says nothing about the model. "
                             "Its tokenizer needs more tokens for the text than expected.")
        if error:
            return 0, None, error
        speeds = [a.speed for a in answers if a.speed]
        return (min(a.prompt_tokens + a.tokens for a in answers), statistics.mean(speeds) if speeds else None, "")


def speed_row(n: int, slots: int, answers: list[Answer]) -> list[str]:
    speeds = [a.speed for a in answers if a.speed]
    firsts = [a.first for a in answers if a.first is not None]
    lasts = [a.last for a in answers if a.last is not None]
    failed = sum(bool(a.error) for a in answers)
    if not speeds:
        return [str(n), str(slots), "–", "–", "–", "–", str(failed)]
    wall = max(lasts) - min(firsts)
    total = sum(a.tokens for a in answers) / wall if wall > 0 else 0.0
    return [str(n), str(slots), f"{statistics.mean(speeds):.1f}", f"{min(speeds):.1f}", f"{total:.1f}",
            f"{max(firsts) - min(a.sent for a in answers):.1f}", str(failed)]


class RamGuard:
    """Ends a server when the PC is about to run out of RAM (RAM_FLOOR)."""

    def __init__(self, run: Run, server: Server):
        self.tripped = False
        self._done = threading.Event()
        self._thread = background(self._watch, run, server, name="bench-ram")

    def _watch(self, run: Run, server: Server) -> None:
        while not self._done.wait(0.5):
            if ram_available() < RAM_FLOOR:
                self.tripped = True
                run.line("  less than 2 GB of RAM is left: ending this step")
                run.end(server.proc, 5.0)
                return

    def stop(self) -> None:
        self._done.set()
        self._thread.join()


def long_text(checkout: Path) -> str:
    """Real text for the long prompts: PolyStrata's documentation, or this program's."""
    for folder in (checkout / "docs", APP_DIR / "docs"):
        text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(folder.glob("*.md")))
        if len(text) > 20_000:
            return text
    raise BenchError("there is no text to make long prompts of (docs/*.md)")


def long_prompts(n: int, tokens: int, text: str) -> list[str]:
    """`n` prompts of about `tokens` tokens, each starting somewhere else in the text."""
    size = int(tokens * CHARS_PER_TOKEN)
    enough = text * (2 + size // len(text))
    starts = [i * len(text) // n for i in range(n)]
    return [f"[document {i}]\n{enough[at:at + size]}\n\nIn one sentence, what is this text about?"
            for i, at in enumerate(starts)]
