"""Benchmark: whether models still answer well. A fixed set of small tasks (tasks.py) that a program can
check: Python functions, which are run against checks (sandbox.py); tool calls with the right tool and
arguments; and questions with one right answer. It is meant to compare the quantisations of a model, and to
find the one that got too small, not to rank models like a real evaluation.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ..framework.client import Answer, why
from ..framework.measure import figure, warm_up
from ..framework.servers import (
    Server,
    Step,
    chosen_models,
    models_setting,
    port_setting,
)
from ..framework.suite import BenchError, Run, Tool
from ..framework.types import Best, Column, Kind, Setting, Table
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
    about = (f"Whether a model, or a smaller quantisation of it, still answers well: small fixed tasks with one right answer each: tool "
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
        Column("What was wrong", "Its whole answers are in the run's folder (answers.md).", text=True),
    ]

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
        wrong = Table("What went wrong", self.WRONG)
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
                        problem = self._judge(run, server, m.label, task, answer)
                        right[task.area] += not problem
                        seconds += (answer.last or answer.sent) - answer.sent
                        written += answer.tokens
                        if problem:
                            wrong.rows.append([m.label, f"{task.area}: {task.name}", why(problem)])
                            run.table(wrong)
                of = {a: sum(t.area == a for t in tasks) for a in Area}
                table.rows.append([m.label, f"{100 * sum(right.values()) / len(tasks):.0f}%",
                                   *(f"{right[a]}/{of[a]}" if of[a] else "–" for a in Area), figure(seconds, 0), f"{written:,}", ""])
            except BenchError as e:
                run.line(f"  {e}")
                table.rows.append([m.label, *["–"] * 6, why(str(e))])
        if all(row[1] == "–" for row in table.rows):
            raise BenchError(f"No model could be checked. {table.rows[0][0]}: {table.rows[0][-1]}")

    def _judge(self, run: Run, server: Server, model: str, task: Task, answer: Answer) -> str:
        """What is wrong with the answer; "": nothing."""
        if answer.error:
            problem = answer.error
        elif answer.finish == "length":
            problem = "cut off: it did not finish within the longest answer"
        elif task.judge is not None:
            problem = task.judge(answer.text, answer.calls)
        else:
            problem = run_code(run, T.code_of(answer.text), task.checks)
        with open(run.folder / "answers.md", "a", encoding="utf-8") as f:
            calls = "".join(f"\n\n{c['name']}({c['arguments']})" for c in answer.calls)
            f.write(f"## {model}: {task.name} ({problem or 'right'})\n\n{answer.text}{calls}\n\n")
        return problem


def run_code(run: Run, code: str, checks: list) -> str:
    """Run code a model wrote against checks, in a process that can only compute (sandbox.py)."""
    job, said = run.folder / "job.json", run.folder / "job.log"
    job.write_text(json.dumps({"code": code, "checks": checks}), encoding="utf-8")
    try:
        out = run.output_of([sys.executable, "-I", "-S", SANDBOX, job], said, env={"PATH": os.defpath}, cwd=run.folder)
        return str(json.loads(out.strip().splitlines()[-1]))
    except BenchError:
        return "it ran too long, took too much memory or crashed"
    except (ValueError, IndexError):
        return "it printed something else than its result"
    finally:
        job.unlink(missing_ok=True)
        said.unlink(missing_ok=True)
