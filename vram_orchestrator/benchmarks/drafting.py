"""Benchmark: guessing ahead (speculative decoding). A drafter guesses the next few tokens cheaply, and the
model checks them all in one step: right guesses are free, wrong ones cost a little. Which drafter is faster,
and how many tokens it should guess, depends on the model, the card and the text; code is easier to guess than
prose. So each drafter and length gets a server of its own, and writes both.

MTP is a layer in the model itself; DFlash2 is a small model beside it, made for one model family. Whether the
drafter asked for really ran is checked: PolyStrata starts another, or none, when it cannot have it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .framework.client import why
from .framework.measure import figure, parse_lengths, warm_up
from .framework.servers import (
    Draft,
    Drafter,
    Engine,
    Model,
    Server,
    Step,
    model_setting,
    models,
    port_setting,
)
from .framework.suite import BenchError, Run, Tool
from .framework.types import Best, Column, Kind, Setting, Table

PROSE = ("Write a long, vivid short story about a cartographer who discovers that her maps change the land they show. "
         "Give it dialogue, setbacks and an ending.")
CODE = ("Write a complete Python module with a class Inventory: add, remove and find items, total value, save to and load "
        "from JSON, with type hints, docstrings and error handling. Then write unit tests for every method.")
# How PolyStrata names its drafters (/metrics).
NAMES = {Drafter.OFF: "off", Drafter.MTP: "mtp", Drafter.DFLASH2: "dflash2"}


@dataclass
class Result:
    prose: float
    code: float
    drafted: int
    accepted: int

    @property
    def mean(self) -> float:
        """The speed over as many tokens of each."""
        return 2 / (1 / self.prose + 1 / self.code)


class Drafting(Tool):
    id = "drafts"
    order = 40
    title = "Drafting (MTP, DFlash2)"
    about = ("Whether guessing tokens ahead makes a model faster, with which drafter, and how many to guess: no drafting, the "
             "model's own MTP layer and DFlash2, on prose and on code. The model is loaded anew for each.")
    COLUMNS = [
        Column("Drafter", "What guesses ahead.", text=True),
        Column("Guesses", "How many tokens it guesses at a time, at most."),
        Column("Prose tok/s", "The speed of a story.", best=Best.HIGH),
        Column("Code tok/s", "The speed of a Python module and its tests: easier to guess.", best=Best.HIGH),
        Column("Both tok/s", "The speed over as much prose as code.", best=Best.HIGH, main=True),
        Column("Vs. none", "Against no drafting."),
        Column("Right", "The share of the guesses that were right. More is not always faster: short guesses are right more "
                        "often, and save less."),
        Column("Problem", "Why it could not be measured.", text=True),
    ]

    def settings(self, config) -> list[Setting]:
        return [
            model_setting(config),
            Setting("drafters", "Drafters", Kind.PICK, [], "What to compare.", choices=[str(d) for d in Drafter]),
            Setting("mtp", "Guesses with MTP", Kind.TEXT, "2, 4, 6", "Numbers of tokens to try. (strata-poly, PolyStrata's engine "
                    "for most models, has no setting for it: it runs once.)"),
            Setting("dflash2", "Guesses with DFlash2", Kind.TEXT, "4, 6, 8", "Numbers of tokens to try."),
            Setting("file", "DFlash2 drafter", Kind.TEXT, "", "Its file, on the orchestrator's machine: a .gguf for llama.cpp, the "
                    "folder or .safetensors for strata-poly. Empty: the one the config or PolyStrata's setup has."),
            Setting("tokens", "Reply length", Kind.INT, 512, "Tokens each answer has.", 64, 8192),
            Setting("runs", "Runs", Kind.INT, 2, "How often each is measured; the runs are averaged.", 1, 10),
            Setting("window", "Context", Kind.INT, 16384, "The context the model is loaded with.", 2048, 1_048_576),
            port_setting(),
        ]

    def run(self, run: Run) -> None:
        s = run.settings
        m = models(run.config)[s["model"]]
        todo = self._drafts(m, s)
        table = Table("Drafters", self.COLUMNS)
        run.table(table)
        results: list[tuple[Draft, Result | None, str]] = []
        for i, draft in enumerate(todo):
            name = f"{draft.drafter}{f', {draft.length} tokens' if draft.length else ''}"
            at = lambda f, i=i: (i + f) / len(todo)  # noqa: E731
            run.say(f"{name}: loading the model", at(0))
            try:
                step = Step(f"{NAMES[draft.drafter]}-{draft.length or 'own'}", s["window"], draft=draft)
                with m.source.serve(run, m.name, step) as server:
                    run.say(f"{name}: measuring", at(0.5))
                    results.append((draft, self._measure(server, draft, s["tokens"], s["runs"]), ""))
            except BenchError as e:
                run.line(f"  {e}")
                results.append((draft, None, why(str(e))))
            table.rows = self._rows(results)
        if all(r is None for _, r, _ in results):
            raise BenchError(f"Nothing could be measured: {results[0][2]}")

    @staticmethod
    def _drafts(m: Model, s: dict) -> list[Draft]:
        """What to run. strata-poly takes no length."""
        fixed = m.source.engine == Engine.STRATA and m.source.is_poly(m.name)
        out = []
        for drafter in Drafter:
            if drafter in s["drafters"]:  # left out
                continue
            if drafter == Drafter.OFF or fixed:
                lengths = [None]
            else:
                lengths = parse_lengths(s["mtp" if drafter == Drafter.MTP else "dflash2"], f"Guesses with {drafter}", 1, 64)
            file = str(Path(s["file"]).expanduser()) if s["file"] and drafter == Drafter.DFLASH2 else ""
            out += [Draft(drafter, n, file) for n in lengths]
        return out

    def _measure(self, server: Server, draft: Draft, tokens: int, runs: int) -> Result:
        runs_with, note = server.drafting()
        if draft.drafter == Drafter.DFLASH2 and runs_with and note and runs_with != NAMES[draft.drafter]:
            raise BenchError(note)  # "Drafting: MTP (DFlash2 ...)", in PolyStrata's words
        warm_up(server)
        speeds: dict[str, list[float]] = {PROSE: [], CODE: []}
        drafted = accepted = 0
        for _ in range(runs):
            for prompt, found in speeds.items():
                answer, = server.ask(server.chat(prompt, tokens, full=True))
                if answer.error or answer.speed is None:
                    raise BenchError(answer.error or "the answer was too short to time")
                found.append(answer.speed)
                drafted += answer.drafted
                accepted += answer.accepted
        if draft.drafter != Drafter.OFF and not drafted:
            raise BenchError(f"{draft.drafter} did not run: the model has none, or the engine did not start it")
        mean = {p: sum(v) / len(v) for p, v in speeds.items()}
        return Result(mean[PROSE], mean[CODE], drafted, accepted)

    @staticmethod
    def _rows(results: list[tuple[Draft, Result | None, str]]) -> list[list[str]]:
        none = next((r.mean for d, r, _ in results if r is not None and d.drafter == Drafter.OFF), None)
        rows = []
        for d, r, problem in results:
            length = "–" if d.drafter == Drafter.OFF else str(d.length or "its own")
            if r is None:
                rows.append([str(d.drafter), length, *["–"] * 5, problem])
                continue
            rows.append([str(d.drafter), length, figure(r.prose), figure(r.code), figure(r.mean),
                         f"{r.mean / none:.2f}×" if none else "–",
                         f"{100 * r.accepted / r.drafted:.0f}%" if r.drafted else "–", ""])
        return rows
