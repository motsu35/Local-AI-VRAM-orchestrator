"""Benchmark: whether models still answer well. A fixed set of small tasks (tasks.py) that a program can
check: Python functions, which are run against checks (sandbox.py); tool calls with the right tool and
arguments; and questions with one right answer. It is meant to compare the quantisations of a model, and to
find the one that got too small, not to rank models like a real evaluation.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from ..framework.client import Answer, why
from ..framework.measure import figure, warm_up
from ..framework.servers import (
    Step,
    chosen_models,
    models_setting,
    port_setting,
)
from ..framework.suite import BenchError, Run, Tool
from ..framework.types import BenchState, Best, Column, Kind, Setting, Table
from . import tasks as T
from .tasks import Area, Task

CODE_WARNING = (
    "The code tasks run Python code that the models write, on the orchestrator's machine. The sandbox it runs in is a crude one, "
    "written in Python: it is no protection against code that means to get out.\n\n"
    "Do not run abliterated or untrusted models with it.\n\n"
    "To run no code, uncheck “Run code tasks” in the settings: the tool calls and the questions are still checked. A more "
    "secure sandbox will be released soon.")
SANDBOX = Path(__file__).with_name("sandbox.py")


class Quality(Tool):
    id = "quality"
    order = 50
    title = "Quality check"
    about = ("Whether a model, or a smaller quantisation of it, still answers well: small fixed tasks with one right answer each: tool "
             "calls and questions, and, if you turn them on in the settings, Python functions that are run to check them. A few "
             "minutes per model.")
    COLUMNS = [
        Column("Model", "The config: a llama.cpp preset or a PolyStrata profile.", text=True),
        Column("Right", "The share of all tasks that it got right.", best=Best.HIGH, main=True),
        Column("Code", "Python functions that pass every check (with Run code tasks on).", best=Best.HIGH),
        Column("Tool calls", "The right tool with the right arguments, or none when none is needed.", best=Best.HIGH),
        Column("Answers", "Questions: sums, reading code, finding a fact, keeping to a format.", best=Best.HIGH),
        Column("Time s", "For all the tasks, without loading the model.", best=Best.LOW),
        Column("Tokens", "Written for all the tasks, thinking included."),
        Column("Problem", "Why a model could not be checked.", text=True),
    ]
    WRONG = [
        Column("Model", text=True),
        Column("Task", text=True),
        Column("What was wrong", "Rest the mouse on one for the task, what was expected and what the model gave. Its whole "
               "answers are in the run's folder (answers.md).", text=True),
    ]

    markable = "What went wrong"

    def settings(self, config) -> list[Setting]:
        return [
            models_setting(config),
            Setting("code", "Run code tasks", Kind.BOOL, False, "Adds tasks for which the models write Python functions, which are "
                    "run in a crude sandbox to check them. Only for models you trust. Unchecked, no code is run.",
                    warning=CODE_WARNING),
            Setting("thinking", "Let them think", Kind.BOOL, False, "Better answers, and several times as long. A model that "
                    "cannot think is not changed by it."),
            Setting("tokens", "Longest answer", Kind.INT, 2048, "Tokens; an answer cut off here is wrong. With thinking, at least "
                    "8192 is used.", 256, 65536),
            port_setting(),
        ]

    def run(self, run: Run) -> None:
        todo, thinking = chosen_models(run), run.settings["thinking"]
        tokens = max(run.settings["tokens"], 8192) if thinking else run.settings["tokens"]
        tasks = [t for t in T.TASKS if t.area != Area.CODE or run.settings["code"]]
        table = Table("Models", self.COLUMNS, note=f"One task is {100 / len(tasks):.0f}% of the total: a difference of one or "
                                                   "two tasks may be chance.")
        wrong = Table(self.markable, self.WRONG)
        run.table(table)
        run.note(f"Task set {T.VERSION}, temperature 0, thinking {'on' if thinking else 'off'}.")
        if not run.settings["code"]:
            run.note("Without the code tasks: the share that is right does not compare with runs that have them.")
        for i, m in enumerate(todo):
            name = f"{m.label} ({i + 1} of {len(todo)})"
            run.say(f"{name}: loading", i / len(todo))
            try:
                with m.source.serve(run, m.name, Step("quality", tokens + 4096)) as server:
                    warm_up(server)
                    right, seconds, written = dict.fromkeys(Area, 0), 0.0, 0
                    for k, task in enumerate(tasks):
                        run.say(f"{name}: {task.area}, {task.name}", (i + 0.2 + 0.8 * k / len(tasks)) / len(todo))
                        answer, = server.ask(server.chat(task.messages, tokens, thinking=thinking, tools=task.tools))
                        if answer.error.startswith("lost the server"):
                            raise BenchError(answer.error)
                        verdict = judge(run, task, answer)
                        _keep(run, m.label, task, answer, verdict)
                        right[task.area] += verdict is None
                        seconds += (answer.last or answer.sent) - answer.sent
                        written += answer.tokens
                        if verdict is not None:
                            wrong.add([m.label, f"{task.area}: {task.name}", why(verdict.problem)], verdict.explained(task))
                            run.table(wrong)
                of = {a: sum(t.area == a for t in tasks) for a in Area}
                table.rows.append([m.label, f"{100 * sum(right.values()) / len(tasks):.0f}%",
                                   *(f"{right[a]}/{of[a]}" if of[a] else "–" for a in Area), figure(seconds, 0), f"{written:,}", ""])
            except BenchError as e:
                run.line(f"  {e}")
                table.rows.append([m.label, *["–"] * 6, why(str(e))])
        if all(row[1] == "–" for row in table.rows):
            raise BenchError(f"No model could be checked. {table.rows[0][0]}: {table.rows[0][-1]}")

    def recount(self, state: BenchState) -> None:
        tables = {t.title: t for t in state.tables}
        wrong, areas = tables[self.markable], [c.name for c in self.COLUMNS].index(Area.CODE)
        for row in tables["Models"].rows:
            # "7/8" says how many tasks there were; how many are wrong, the rows that still count.
            total = [int(cell.partition("/")[2] or 0) for cell in row[areas:areas + len(Area)]]
            if not sum(total):
                continue  # it could not be checked
            failed = [r[1].partition(": ")[0] for i, r in enumerate(wrong.rows) if r[0] == row[0] and i not in (wrong.marked or ())]
            right = [of - failed.count(area) for of, area in zip(total, Area)]
            row[areas:areas + len(Area)] = [f"{n}/{of}" if of else "–" for n, of in zip(right, total)]
            row[areas - 1] = f"{100 * sum(right) / sum(total):.0f}%"


PART = 700  # characters of a text in an explanation


@dataclass
class Wrong:
    """What was wrong with an answer."""

    problem: str  # in a line
    expected: str
    got: str

    def explained(self, task: Task) -> list[tuple[str, str]]:
        asked = [m["content"] for m in task.messages if m["role"] == "user"][-1]
        return [("The task", shortened(asked)), ("Expected", shortened(self.expected)), ("What the model gave", self.got),
                ("What was wrong", shortened(self.problem))]


def shortened(text: str, end: bool = False) -> str:
    """Its beginning, or its end."""
    text = text.strip()
    if len(text) <= PART:
        return text
    return f"… {text[-PART:]}" if end else f"{text[:PART]} …"


def judge(run: Run, task: Task, answer: Answer) -> Wrong | None:
    """None: the answer is right."""
    expected = task.judge.expected if task.judge is not None else "\n".join(f"{e} → {shown(v)}" for e, v in task.checks)
    said = shortened(answer.text, end=True) or "(nothing)"
    if answer.error:
        return Wrong(answer.error, expected, said)
    if answer.finish == "length":
        return Wrong("cut off: it did not finish within the longest answer", expected, said)
    if task.judge is not None:
        problem = task.judge(answer.text, answer.calls)
        calls = [T.call_text(c["name"], c["arguments"]) for c in answer.calls]
        if calls:
            said = shortened("\n".join(calls))
        elif task.area == Area.TOOLS:
            said = f"No tool call. It said:\n{said}"
        return Wrong(problem, expected, said) if problem else None
    failed = run_code(run, T.code_of(answer.text), task.checks)
    if not failed:
        return None
    first = failed[0]
    more = f" (and {len(failed) - 1} more)" if len(failed) > 1 else ""
    return Wrong(f"{first}{more}", "\n".join(f"{f.check} → {f.expected}" if f.check else f.expected for f in failed),
                 shortened("\n".join(f"{f.check} → {f.got}" if f.check else f.got for f in failed)))


def shown(expected) -> str:
    """What a check must give, as the sandbox writes it."""
    return expected if isinstance(expected, str) and expected.startswith("raises ") else repr(expected)


def _keep(run: Run, model: str, task: Task, answer: Answer, wrong: Wrong | None) -> None:
    with open(run.folder / "answers.md", "a", encoding="utf-8") as f:
        calls = "".join(f"\n\n{T.call_text(c['name'], c['arguments'])}" for c in answer.calls)
        verdict = f"wrong: {wrong.problem}" if wrong is not None else "right"
        expected = f"\n\nExpected:\n\n{wrong.expected}" if wrong is not None else ""
        f.write(f"## {model}: {task.name} ({verdict})\n\n{answer.text}{calls}{expected}\n\n")


@dataclass
class Failed:
    """A check the model's code did not pass."""

    check: str  # "": the code as a whole
    expected: str
    got: str

    def __str__(self) -> str:
        if not self.check:
            return self.got
        got = self.got if self.got.startswith("raises ") else f"gives {self.got}"
        if self.expected.startswith("raises "):
            return f"{self.check} {got}, and should raise {self.expected.removeprefix('raises ')}"
        return f"{self.check} {got}, not {self.expected}"


def run_code(run: Run, code: str, checks: list) -> list[Failed]:
    """Run code a model wrote against checks, in a process that can only compute (sandbox.py). []: it passes."""
    job, said = run.folder / "job.json", run.folder / "job.log"
    job.write_text(json.dumps({"code": code, "checks": checks}), encoding="utf-8")
    ended = True
    try:
        try:
            run.output_of([sys.executable, "-I", "-S", SANDBOX, job], said, env={"PATH": os.defpath}, cwd=run.folder)
        except BenchError:
            ended = False
        out = []
        for line in said.read_text(errors="replace").splitlines() if said.exists() else ():
            try:
                found = json.loads(line)
            except ValueError:  # what Python said when it crashed
                continue
            if isinstance(found, list) and len(found) == 3:
                out.append(Failed(*map(str, found)))
        if not ended:
            out.append(Failed("", "an end within 5 seconds and 512 MB", "it ran too long, took too much memory or crashed"))
        return out
    finally:
        job.unlink(missing_ok=True)
        said.unlink(missing_ok=True)
