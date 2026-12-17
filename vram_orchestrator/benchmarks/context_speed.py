"""Benchmark: one model with longer and longer prompts, one request at a time, thinking off.

It is loaded once (framework/servers.py), with room for the longest, and each prompt is another part of the text, so
nothing of it is in a cache. How many characters make a token is learned from each prompt for the next, so the
lengths come out close to those asked for.
"""

from __future__ import annotations

from .framework.client import Answer, why
from .framework.measure import MARGIN, figure, parse_lengths, room_for, warm_up
from .framework.servers import (
    NO_RAM,
    Step,
    facts_of,
    long_prompts,
    long_text,
    model_setting,
    models,
    port_setting,
)
from .framework.suite import BenchError, Run, Tool
from .framework.types import Best, Column, Kind, Setting, Table


class ContextSpeed(Tool):
    id = "context"
    order = 20
    title = "Speed by context"
    about = ("How a model slows down as its context fills: how fast it reads a prompt, how long you wait for the first "
             "word, and how fast it answers, at each length. It tells how long a conversation or how many files one can "
             "give it before it gets too slow.")
    COLUMNS = [
        Column("Prompt tokens", "As the tool counted them."),
        Column("Reading tok/s", "How fast it reads the prompt.", best=Best.HIGH),
        Column("First token s", "The wait for the first word.", best=Best.LOW),
        Column("Answer tok/s", "How fast it writes with the context that full.", best=Best.HIGH, main=True),
        Column("Of the fastest", "The answer's speed against the fastest length's."),
        Column("Problem", "Why a length could not be measured.", text=True),
    ]

    def settings(self, config) -> list[Setting]:
        return [
            model_setting(config),
            Setting("lengths", "Prompt lengths", Kind.TEXT, "2k, 8k, 32k, 128k", "In tokens. Each is read from the start."),
            Setting("largest", "Longest prompt", Kind.INT, None, "Longer ones are left out: a model is of no use beyond the "
                    "context it was trained for.", 1024, 16_777_216, from_model="context", manual=131072),
            Setting("tokens", "Reply length", Kind.INT, 256, "Tokens each answer has.", 32, 8192),
            port_setting(),
        ]

    def facts(self, config, model: str) -> dict[str, int]:
        return facts_of(config, model)

    def run(self, run: Run) -> None:
        m, reply, most = models(run.config)[run.settings["model"]], run.settings["tokens"], run.settings["largest"]
        asked = parse_lengths(run.settings["lengths"], "Prompt lengths", 256, 4_194_304)
        # One that just fits must leave room for the reply, and for being a little longer than meant.
        lengths = sorted({min(n, int(0.96 * (most - reply - MARGIN))) for n in asked if n <= most})
        if not lengths or lengths[-1] <= 0:
            raise BenchError(f"Every length is over the longest prompt, {most:,} tokens.")
        if left := [n for n in asked if n > most]:
            run.note(f"Left out, over the longest prompt ({most:,}): {', '.join(f'{n:,}' for n in left)}.")
        context, text = room_for(lengths[-1], reply), long_text()
        run.note(f"Loaded with a context of {context:,} tokens, for all of the lengths.")
        table = Table("Speed by context", self.COLUMNS)
        run.table(table)
        run.say("Loading the model", 0.0)
        with m.source.serve(run, m.name, Step("context", context)) as server:
            per_token = warm_up(server)
            answers: list[Answer] = []
            # By the text to read: the longest takes most of the time.
            done, total = 0, sum(lengths)
            for i, n in enumerate(lengths):
                run.say(f"{n:,} tokens", 0.05 + 0.95 * done / total)
                prompt = long_prompts(len(lengths), n, text, per_token)[i] + " Then explain it in detail."
                answer, = server.ask(server.chat(prompt, reply, full=True))
                answers.append(answer)
                if answer.error:
                    run.line(f"  {answer.error}")
                elif answer.prompt_tokens:
                    per_token = len(prompt) / answer.prompt_tokens  # known better with each
                self._fill(table, lengths, answers)
                done += n
                if answer.error == NO_RAM or server.proc.poll() is not None:
                    break  # the server is gone
        if all(a.speed is None for a in answers):
            raise BenchError(f"No length could be measured: {table.rows[0][-1]}")

    @staticmethod
    def _fill(table: Table, lengths: list[int], answers: list[Answer]) -> None:
        fastest = max((a.speed for a in answers if a.speed), default=None)
        table.rows = [
            [f"{a.prompt_tokens or n:,}", figure(a.reading, 0), figure(a.wait), figure(a.speed),
             f"{100 * a.speed / fastest:.0f}%" if a.speed and fastest else "–", why(a.error)]
            for n, a in zip(lengths, answers)]
