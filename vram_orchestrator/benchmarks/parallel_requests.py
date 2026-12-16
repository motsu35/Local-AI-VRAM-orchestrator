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

import random
import re
import statistics

from ..perf import format_tokens
from .framework.client import Answer, why
from .framework.servers import (
    Server,
    Step,
    StrataSource,
    long_prompts,
    long_text,
    port_setting,
)
from .framework.suite import BenchError, Run, Tool
from .framework.types import Best, Column, Kind, Setting, Table

WARMUP_TOKENS = 128
CONTEXT_REPLY = 32
LEAST_PROBE = 4096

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
    Column("Each tok/s", "The average speed of one request's answer.", best=Best.HIGH),
    Column("Slowest tok/s", "The speed of the slowest request's answer."),
    Column("Total tok/s", "All the answers together: tokens written per second, from the first to the last.",
           best=Best.HIGH, main=True),
    Column("First token s", "The longest a request waited for its first token.", best=Best.LOW),
    Column("Failed", "Requests that were not answered."),
]
CONTEXT_COLUMNS = [
    Column("At once", "Requests that fill their context at the same time."),
    Column("Context each", "The most tokens every one of them held at once, prompt and reply.",
           best=Best.HIGH),
    Column("Together", "The same for all of them.", best=Best.HIGH, main=True),
    Column("Each tok/s", "The average speed of an answer with the context that full.", best=Best.HIGH),
    Column("Stopped by", "Why more did not work.", text=True),
]


# ----- the benchmark ------------------------------------------------------------------------------------------


def parse_levels(text: str) -> list[int]:
    try:
        levels = [int(x) for x in re.split(r"[,\s]+", text.strip()) if x]
    except ValueError:
        levels = []
    if not levels or any(not 1 <= n <= 64 for n in levels):
        raise BenchError(f"Requests at once: {text!r} is not a list of numbers from 1 to 64, such as 1,2,4,8.")
    return sorted(set(levels))


class ParallelRequests(Tool):
    id = "parallel"
    order = 30
    title = "Parallel requests"
    about = ("How a PolyStrata model does with several requests at once: the speed of each and of all together, and the "
             "largest context each of them can fill. It tells how many agents or users one model can serve, and where "
             "more of them only makes each slower.")

    def settings(self, config) -> list[Setting]:
        names = StrataSource(config).names()
        return [
            Setting("model", "Model", Kind.CHOICE, names[0] if names else "", "The PolyStrata profile to measure, with "
                    "its own settings.", choices=names, main=True, groups={str(StrataSource.engine): names}),
            Setting("levels", "Requests at once", Kind.TEXT, "1,2,4,8,16,32", "Each number is a step of its own, with a "
                    f"server of its own. strata-poly works on {StrataSource.SLOTS_POLY} at once at most; more wait in its queue."),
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
                    "one takes a lot of RAM besides the model's, and hours.", 1024, 16_777_216, from_model="context", manual=262144),
            port_setting(),
        ]

    def facts(self, config, model: str) -> dict[str, int]:
        return StrataSource(config).facts(model)

    def run(self, run: Run) -> None:
        self.source, self.model = StrataSource(run.config), run.settings["model"]
        levels = parse_levels(run.settings["levels"])
        most = self.source.most_slots(self.model)
        parts = [p for p, wanted in ((self._speed, run.settings["speed"]), (self._context, run.settings["context"])) if wanted]
        if not parts:
            raise BenchError("Choose what to measure in the settings: the speed, the largest context, or both.")
        for i, part in enumerate(parts):
            # The context test takes most of the time when both run.
            start, end = (0.0, 1.0) if len(parts) == 1 else ((0.0, 0.25), (0.25, 1.0))[i]
            part(run, levels, most, lambda f, a=start, b=end: a + (b - a) * f)

    def _speed(self, run, levels, most, progress) -> None:
        table = Table("Speed", SPEED_COLUMNS)
        run.table(table)
        for i, n in enumerate(levels):
            slots = min(n, most)
            run.say(f"Speed, {n} at once: loading the model", progress(i / len(levels)))
            try:
                with self.source.serve(run, self.model, Step(f"speed-{n}", run.settings["window"], slots)) as server:
                    run.say(f"Speed, {n} at once: warming up")
                    self._round(server, n, WARMUP_TOKENS, 1000 + n)
                    run.say(f"Speed, {n} at once: measuring", progress((i + 0.6) / len(levels)))
                    answers = self._round(server, n, run.settings["tokens"], n)
            except BenchError as e:
                run.line(f"  {e}")
                table.rows.append([str(n), str(slots), "–", "–", "–", "–", why(str(e))])
                continue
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
        return server.ask(*[
            server.chat(f"Write a long, detailed essay about {t}. Keep writing until you are stopped. (#{seed}-{i})", tokens, 0.7, full=True)
            for i, t in enumerate(topics)])

    def _context(self, run, levels, most, progress) -> None:
        table = Table("Largest context", CONTEXT_COLUMNS)
        run.table(table)
        text = long_text(self.source.install.checkout)
        steps = sorted({min(n, most) for n in levels})  # more requests than slots: those that wait hold none
        for i, n in enumerate(steps):
            table.rows.append(self._largest(run, n, text, lambda f, i=i: progress((i + f) / len(steps))))
        if len(steps) < len(levels):
            table.note = f"Beyond {most} requests at once the others wait in the queue, and hold no context."

    def _largest(self, run, n: int, text: str, progress) -> list[str]:
        passed = failed = None
        best, speed, reason = 0, None, ""
        size, tried = run.settings["first"], 0
        while True:
            tried += 1
            run.say(f"Context, {n} at once: {size:,} tokens each", progress(min(0.95, tried / 8)))
            tokens, at, error = self._probe(run, n, size, text)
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

    def _probe(self, run, n: int, size: int, text: str) -> tuple[int, float | None, str]:
        """(the tokens every request held, the average speed, "" or why it did not work)"""
        try:
            with self.source.serve(run, self.model, Step(f"context-{n}-{size}", 2 * size + 2048, n)) as server:
                answers = server.ask(*[server.chat(p, CONTEXT_REPLY) for p in long_prompts(n, size, text)])
        except BenchError as e:
            return 0, None, str(e)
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
