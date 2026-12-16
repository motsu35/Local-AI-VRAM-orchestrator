"""Benchmark: every model with the same short and the same long prompt, one request at a time, thinking off.

Each is loaded on a server of its own (framework/servers.py), writes a warm-up answer, and is then measured. Each
prompt is another part of the text, so nothing of it is in a cache.
"""

from __future__ import annotations

from .framework.client import why
from .framework.measure import figure, room_for, warm_up
from .framework.servers import (
    Step,
    chosen_models,
    long_prompts,
    long_text,
    models_setting,
    port_setting,
)
from .framework.suite import BenchError, Run, Tool
from .framework.types import Best, Column, Kind, Setting, Table

GB = 1024**3
CHAT = "Explain how a transistor works, and then how a processor is built from them. Be thorough."


class ModelComparison(Tool):
    id = "models"
    order = 10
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
            models_setting(config),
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
