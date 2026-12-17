# Adding a benchmark to VRAM Orchestrator

Instructions for an AI coding agent asked to add a benchmark to **Settings → Performance → Benchmarks**.
Read this whole file before writing anything.

## 0. Before you start

1. Read `README.md` in this folder: its example is a complete benchmark, and the place to start from.
2. Read the benchmark here that is closest to the one asked for:

   | It measures | Read |
   |---|---|
   | Several models, the same way | `model_comparison.py` |
   | One model, in several ways | `context_speed.py`; with several requests at once: `parallel_requests.py` |
   | One model, started with other settings each time | `drafting.py` |
   | Whether answers are right | `quality/` |
   | Something without a model: a program of its own, compiled or not | `weight_formats/` |

3. Read `framework/types.py` (short). Open the other files of `framework/` for what you use of them.
4. Make sure you can say, and ask the user if you cannot:
   - What question does the result answer, and which figure decides it? That is the main column.
   - What is measured, from when to when, and in which unit?
   - What must be the same for the figures to compare (context, prompt, reply length, a warm-up)?
   - How long does it take? Say so in `about`.
5. Run the tests first (`uv run pytest`), so that you know they pass.

## 1. Make the file

- One module in `vram_orchestrator/benchmarks/`, or a folder with an `__init__.py` when it needs other files
  (a source to compile, a list of questions). It is found by itself: there is nothing to register.
- For the user's own use, name it `my_<name>.py`, so that no update ever brings a file of that name. For a
  pull request, leave the `my_` out.
- It starts with a docstring: what it measures and how, and what is easy to get wrong about it.
- Define one class made from `Tool`:

| It has | What |
|---|---|
| `id` | a-z, 0-9, `-`, `_`. It names the folder of the results, so never change it later. Not `work` |
| `title` | One to three words, for the list |
| `about` | What the result tells the user, and how long it takes. One to three sentences |
| `order` | Optional. Its place in the list (those here have 10 to 60; without it, after them) |
| `settings(config)` | The list of `Setting`. Called often: read nothing large, start nothing |
| `facts(config, model)` | Only with `Setting(from_model=...)`: `return facts_of(config, model)` |
| `run(run)` | Measures. It is on a thread of its own and may take hours |

Import what is heavy inside `run()`, not at the top: the module is loaded when the orchestrator starts. Add no
dependency to `pyproject.toml` unless the user agrees.

## 2. Settings

`Setting(key, label, kind, default, help, low=, high=, choices=, groups=, main=)`. `help` is shown on hover.

| `Kind` | Value in `run.settings[key]` |
|---|---|
| `INT`, `FLOAT` | A number from `low` to `high` |
| `BOOL` | True or False |
| `TEXT` | Text. Check it in `run()` before anything is started (`measure.parse_lengths` reads "2k, 8k") |
| `CHOICE` | One of `choices` |
| `PICK` | The list of those **left out** of `choices`, so that a new one is in by itself |

- Use what is there: `models_setting(config)` (several models), `model_setting(config)` (one) and
  `port_setting()`, which every benchmark that starts a server needs. All are in `framework/servers.py`.
- `main=True` puts a setting beside Start: only what the benchmark is about (the model). The others are folded
  away, so their defaults must suit a first run.
- `from_model="context"` with `manual=32768` gives a number a **From the model** box. Its names are the keys of
  `FACTS` in `framework/servers.py`. The default `None` means the box is checked.
- `warning="..."` on a `BOOL` is for one that is a risk when it is on: the user has to agree to it before each start.
  Whatever lowers security (running code from a model, opening a port to the network, skipping a check) is off by
  default and has one. If you think one should be on, ask the user; do not decide it yourself.
- If it cannot run on this machine at all, raise `RpcError("why, and what to do")` (`vram_orchestrator/control.py`).

## 3. Measuring a model

```python
with m.source.serve(run, m.name, Step("tag", context=8192)) as server:
    warm_up(server)
    answer, = server.ask(server.chat("The question", tokens=256, full=True))
```

- `m` comes from `chosen_models(run)`, or `models(run.config)[run.settings["model"]]` for one.
- **Never talk to the user's running services, and never write to their configs.** `serve()` starts a server of
  your own from a copy of the config, for llama.cpp and PolyStrata alike, and ends it when the `with` does.
- `Step(tag, context, slots, draft)`: `tag` names the files of this start; `slots` is how many requests it
  works on at once. To start a model with another setting, add a field to `Step` and have both sources follow
  it; do not edit a config from your benchmark.
- `server.chat(prompt, tokens, temperature=0.0, thinking=False, full=False, tools=None)` makes a request and
  `server.ask(*requests)` sends them together. `full=True` asks for an answer of the whole length: use it
  whenever you time one.
- An `Answer` has `speed` (tokens per second), `reading` (of the prompt), `wait` (until the first token), `text`,
  `calls`, `tokens`, `prompt_tokens`, `drafted`, `accepted` and `error`. A failed request is an `Answer` with an
  `error`, not an exception. `speed`, `reading` and `wait` can be None.
- Warm up first (`measure.warm_up`). Give every request another prompt (`long_prompts`): the engines keep what
  they have read, and reading it again takes no time.
- `run.memory()` is (VRAM, RAM) in bytes of what you have running.

## 4. Running a program

- `run.output_of(argv, run.folder / "name.log")` runs one to its end and returns what it printed. It raises
  `BenchError` when it fails. `run.start(...)` and `run.end(p)` are for one that keeps running.
- **Start programs only this way.** Stop, a failure and quitting the orchestrator end exactly those. Never use
  `subprocess` yourself, and never stop a process you did not start.
- Pass arguments as a list, never through a shell.
- Write only to `run.folder` (this run's files, which stay) and `run.work` (what later runs can use again, such as
  something compiled). Both are in `state/`, not in git.
- In loops of your own, call `run.check()`, and `run.wait(seconds)` instead of `time.sleep`: they are how Stop
  gets through.
- Do not run code a model wrote, unless through `quality/sandbox.py`. That is a crude sandbox, so let the user turn
  it off with a setting that has a `warning`, as `quality/__init__.py` does.

## 5. Results

- Make the `Table` first, give it to `run.table(table)`, and add rows as you measure. The user sees them come in,
  and keeps them if the rest fails.
- Cells are text. Write figures so that they sort and compare: the number first, then at most a sign (`57.2`,
  `1,024`, `1.04×`, `95%`), and `–` for none. The unit belongs in the column's name.
- `Column(name, help, text=, best=, main=)`: `text=True` for words; `best=Best.HIGH` or `Best.LOW` marks the best
  figure; `main=True` on the one column that decides which row won. Every figure gets a `help` that says what it
  means and whether more is better.
- End the columns with `Column("Problem", "Why ... could not be measured.", text=True)`. It is hidden while it is
  empty.
- `table.add(row, tip=[("Expected", ...), ("Got", ...)])` adds a row whose last cell explains itself when the mouse
  rests on it: for what a short cell cannot say.
- If a table lists failures the user may see differently, name it in the class: `markable = "its title"`. They can then
  count a row as correct, and `recount(state)` works out the other tables again (see `quality/__init__.py`).
- `run.say("What it does now", 0.4)` for the progress (0 to 1), `run.line(...)` for the log, `run.note(...)` for
  what one must know to read the results (what was left out, the context used).

When something goes wrong:

- What concerns one model or one step becomes a row with its problem, and the others go on
  (`except BenchError as e: ... why(str(e))`).
- If nothing at all could be measured, raise `BenchError` with the first reason.
- Do not catch `Exception`, or `Stopped`: Stop would not work.
- Never show a figure you are not sure of. If the tool may have done something else than it was asked (another
  drafter, a shorter answer), check, and say so instead.

## 6. Tests

Tests run without a GPU and without the real tools. `tests/bench_files.py` has a server that answers as both
engines do, and the `both` fixture of `tests/test_bench_tools.py` two services with two models each.

```python
def test_first_word(both, tmp_path):
    suite = suite_for(both.config, tmp_path)
    suite.start("first-word", {"port": free_port(), "runs": 1})
    state = finish(suite)
    assert state.phase == Phase.DONE, state.error
    assert len(state.tables[0].rows) == 4
```

Test that the figures are right for answers you know, that a model that does not start becomes a row, and what
your own parsing does with bad input. For a program, put a stand-in script on `PATH` (the `compiler` fixture in
`tests/test_benchmarks.py`). Then run everything: `uv run pytest`.

Do not start the benchmark for real without asking: it takes the GPU from everything else that uses it.

## 7. Checklist before you finish

- [ ] One file or folder here; nothing in `framework/`, the GUI or `orchestrator.py` changed for this benchmark alone
- [ ] `id`, `title` and `about` set; `about` says how long it takes
- [ ] Only `serve()`, `run.output_of()` and `run.start()` start programs; only `run.folder` and `run.work` are written to
- [ ] Every request has another prompt, and there is a warm-up
- [ ] One column is `main`, and every figure has a help text
- [ ] One model that fails does not end the run
- [ ] No paths, ports, model names or other details of this machine in the code
- [ ] Tests added; `uv run pytest` passes
- [ ] For a pull request: a section in `docs/BENCHMARKS.md`, with a row in its table and how it measures
- [ ] Tell the user to restart the orchestrator, where to find the benchmark, what it shows, and how long it takes
