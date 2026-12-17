# Benchmarks

Each file in this folder is one benchmark of **Settings → Performance → Benchmarks**. Put a file of your
own here, restart the orchestrator, and it is in the list, with its settings, its Start button and its
results drawn for you.

| Here | What |
|---|---|
| `model_comparison.py`, `context_speed.py`, `parallel_requests.py`, `drafting.py` | Benchmarks, one file each |
| `quality/`, `weight_formats/` | Benchmarks that need more than one file: a folder each |
| `framework/` | What they share: you use it, and need not change it |
| [`ADDING_A_BENCHMARK.md`](ADDING_A_BENCHMARK.md) | The full instructions, written for an AI coding agent |

What the benchmarks measure, and how all of this works inside, is in
[docs/BENCHMARKS.md](../../docs/BENCHMARKS.md).

## Have your AI agent write it

Point your coding agent at the instructions and say what you want to know, for example:

> Read `vram_orchestrator/benchmarks/ADDING_A_BENCHMARK.md` and add a benchmark that measures how long each
> of my models takes to load, the first time and again right after.

## Or write it yourself

A benchmark says three things: what can be set, what its table looks like, and how to measure. This one, as
`my_first_word.py`, is complete:

```python
"""Benchmark: how long each model takes to say its first word."""

from .framework.client import why
from .framework.servers import Step, chosen_models, models_setting, port_setting
from .framework.suite import BenchError, Run, Tool
from .framework.types import Best, Column, Kind, Setting, Table


class FirstWord(Tool):
    id = "first-word"  # names the folder of its results
    title = "First word"
    about = "How long you wait for the first word of a short answer. About a minute per model."

    def settings(self, config) -> list[Setting]:
        return [
            models_setting(config),  # the list of your models, with check boxes
            Setting("runs", "Runs", Kind.INT, 3, "How often each is asked; the runs are averaged.", low=1, high=20),
            port_setting(),
        ]

    def run(self, run: Run) -> None:
        table = Table("First word", [
            Column("Model", text=True),
            Column("Wait s", "From sending the question to the first word.", best=Best.LOW, main=True),
            Column("Problem", "Why a model could not be measured.", text=True),
        ])
        run.table(table)  # from now on it is on the screen, and fills as rows are added
        models = chosen_models(run)
        for i, m in enumerate(models):
            run.say(f"{m.label}: loading", i / len(models))  # what it does now, and how far it is
            try:
                with m.source.serve(run, m.name, Step("first", context=4096)) as server:
                    waits = []
                    for _ in range(run.settings["runs"]):
                        answer, = server.ask(server.chat("Name a colour.", tokens=16))
                        if answer.wait is None:
                            raise BenchError(answer.error or "it said nothing")
                        waits.append(answer.wait)
                table.rows.append([m.label, f"{sum(waits) / len(waits):.2f}", ""])
            except BenchError as e:  # one model that fails does not stop the others
                table.rows.append([m.label, "–", why(str(e))])
```

What you get without doing anything for it:

- The GPU to itself: your benchmark starts once other models are unloaded, and nothing else loads until it ends.
- Each model on a server of its own, from a copy of its config. Your configs are not changed.
- A Stop button, the kept results with Delete and Copy as Markdown, sorting, and the best figures marked.
- It works the same with a headless orchestrator on another machine: the file goes there.

## Good to know

- **Restart** the orchestrator after adding or changing a file. If yours has a mistake, it is in the list in
  red with the reason; the others are not affected.
- **Updates keep your file.** Start its name with `my_`, so that it never has the name of one that comes with
  an update.
- A benchmark runs as you, with everything you may do: look at one you got from someone else before you add it.
- To share yours, open a pull request. Add a test for it (see the instructions) and a section in
  `docs/BENCHMARKS.md`.
