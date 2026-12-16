"""Benchmarks of how fast models read and write, one request at a time, thinking off:

- ModelComparison: every model, with the same short and the same long prompt.
- ContextSpeed: one model, with longer and longer prompts.

Both load a model on a server of its own (bench_servers.py), write a warm-up answer, and then measure. Every
prompt is another part of the text, so nothing of it is in a cache.
"""

from __future__ import annotations

import re

from .bench_client import Answer, why
from .bench_servers import (
    CHARS_PER_TOKEN,
    NO_RAM,
    Server,
    Step,
    chosen_models,
    facts_of,
    long_prompts,
    long_text,
    model_setting,
    models,
    models_settings,
    port_setting,
)
from .bench_suite import BenchError, Run, Tool
from .bench_types import Best, Column, Kind, Setting, Table

GB = 1024**3
WARMUP_TOKENS = 128
MARGIN = 1024  # tokens of the context beside the prompt and the reply: the chat template, and the estimate's error
CHAT = "Explain how a transistor works, and then how a processor is built from them. Be thorough."


def warm_up(server: Server) -> float:
    """Have it read and write a little. Returns how many characters of the long text make a token of its."""
    prompt, = long_prompts(1, 1000, long_text())
    answer, = server.ask(server.chat(prompt, WARMUP_TOKENS, full=True))
    if answer.error:
        raise BenchError(answer.error)
    return len(prompt) / answer.prompt_tokens if answer.prompt_tokens else CHARS_PER_TOKEN


def room_for(prompt: int, reply: int) -> int:
    """The context for a prompt of about this many tokens: how many it is depends on the model's tokenizer."""
    return prompt + prompt // 4 + reply + MARGIN


def figure(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


# ----- every model -----------------------------------------------------------------------------------------------


class ModelComparison(Tool):
    id = "models"
    title = "Model comparison"
    about = ("Your llama.cpp and PolyStrata models side by side: each reads the same short and long prompt and writes an "
             "answer, with its own settings. A few minutes per model, most of it loading.")
    COLUMNS = [
        Column("Model", "The config: a llama.cpp preset or a PolyStrata profile.", text=True),
        Column("Answer tok/s", "How fast it answers a short question: what a chat feels like.", best=Best.HIGH, main=True),
        Column("Long: reading tok/s", "How fast it reads the long prompt.", best=Best.HIGH),
        Column("Long: first token s", "The wait for the first word after the long prompt.", best=Best.LOW),
        Column("Long: answer tok/s", "How fast it answers with the long prompt in its context.", best=Best.HIGH),
        Column("Load s", "From starting the tool until the model is ready.", best=Best.LOW),
        Column("VRAM GB", "What the model's server holds in VRAM after the long prompt."),
        Column("RAM GB", "What it holds in RAM, the parts of the model files it has read included."),
        Column("Problem", "Why a model could not be measured.", text=True),
    ]

    def settings(self, config) -> list[Setting]:
        return [
            *models_settings(config),
            Setting("long", "Long prompt", Kind.INT, 8000, "Tokens, about.", 1000, 200_000),
            Setting("tokens", "Reply length", Kind.INT, 256, "Tokens each answer has.", 32, 8192),
            Setting("window", "Context", Kind.INT, 32768, "The context every model is loaded with, so that they compare: a "
                    "larger one leaves less VRAM for the model. Raised when the long prompt needs more.", 2048, 1_048_576),
            port_setting(),
        ]

    def run(self, run: Run) -> None:
        todo, text = chosen_models(run), long_text()
        long, reply = run.settings["long"], run.settings["tokens"]
        context = max(run.settings["window"], room_for(long, reply))
        table = Table("Models", self.COLUMNS, note=f"Long prompt: about {long:,} tokens. Context: {context:,}.")
        run.table(table)
        for i, m in enumerate(todo):
            at = lambda f, i=i: (i + f) / len(todo)  # noqa: E731
            run.say(f"{m.label} ({i + 1} of {len(todo)}): loading", at(0))
            try:
                with m.source.serve(run, m.name, Step("compare", context)) as server:
                    run.say(f"{m.label} ({i + 1} of {len(todo)}): measuring", at(0.6))
                    warm_up(server)
                    short, = server.ask(server.chat(CHAT, reply, full=True))
                    deep, = server.ask(server.chat(long_prompts(1, long, text)[0] + " Then explain it in detail.", reply,
                                                   full=True))
                    vram, ram = run.memory()
                    error = short.error or deep.error
                    table.rows.append([
                        m.label, figure(short.speed), figure(deep.reading, 0), figure(deep.wait), figure(deep.speed),
                        figure(server.load_seconds, 0), figure(vram / GB if vram else None), figure(ram / GB if ram else None),
                        why(error)])
            except BenchError as e:
                error = str(e)
                table.rows.append([m.label, *["–"] * 7, why(error)])
            if error:
                run.line(f"  {error}")
        if all(row[1] == "–" for row in table.rows):
            raise BenchError(f"No model could be measured. {table.rows[0][0]}: {table.rows[0][-1]}")


# ----- one model, and how full its context is ------------------------------------------------------------------------


def parse_lengths(text: str, what: str, least: int, most: int) -> list[int]:
    """ "2k, 8192" as numbers, in order."""
    out = set()
    for word in re.split(r"[,\s]+", text.strip().lower()):
        m = re.fullmatch(r"(\d+)(k?)", word)
        n = int(m[1]) * (1024 if m[2] else 1) if m else 0
        if not least <= n <= most:
            raise BenchError(f"{what}: {text!r} is not a list of numbers from {least:,} to {most:,}.")
        out.add(n)
    return sorted(out)


class ContextSpeed(Tool):
    id = "context"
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
