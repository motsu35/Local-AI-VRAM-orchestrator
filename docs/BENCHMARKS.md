# Benchmarks

**Settings → Performance → Benchmarks**: measurements you start. The first part says what each tells you;
[How it works](#how-it-works) and [How each one measures](#how-each-one-measures) are the technical part. To
add your own, see [the benchmarks' README](../vram_orchestrator/benchmarks/README.md).

![Performance → Benchmarks](images/performance_benchmarks.png)

Choose a benchmark on the left. On the right are its **Settings** (folded away; the defaults are
fine to start with; hover over one for what it does), **Start benchmark**, and the results, which
fill in as they are measured. Hover over a column's title for what it means, and click it to sort by
it. The best figure of each column is bold, and the row that did best overall is green.

| Benchmark | What it tells |
|---|---|
| [Model comparison](#model-comparison) | Which of your models is fastest |
| [Speed by context](#speed-by-context) | How a model slows down as its context fills |
| [Parallel requests](#parallel-requests) | How many requests at once a model can serve |
| [Drafting](#drafting-mtp-and-dflash2) | Whether MTP or DFlash2 makes a model faster, and with how many guesses |
| [Quality check](#quality-check) | Whether a smaller quantisation still answers well |
| [Weight formats](#weight-formats) | Which quantisation is fastest on your GPU, before you download one |

Every benchmark that runs models starts servers of its own on a port of its own, from copies of your
configs, with llama.cpp's and PolyStrata's own settings for each model. Your configs and the services'
servers are not changed.

A setting that the model's file can answer (its trained context, its embedding length) has **From the
model** next to it: checked, it follows the model you choose; unchecked, type a value.

- A benchmark needs the GPU to itself. It waits in the orchestrator's queue like any tool: other
  models unload after their current request. Until it ends, requests that need a model loaded wait.
  Programs the orchestrator does not manage are not stopped; close those that use the GPU.
- One runs at a time, in the orchestrator: closing Settings does not stop it, and with a
  [headless](HEADLESS.md) orchestrator it runs on that machine. **Stop benchmark** ends it and keeps
  what was measured; quitting the orchestrator stops it too.
- Each run is kept, with its settings and what its programs printed, in
  `state/benchmarks/<benchmark>/<date>/`. **Results** shows earlier runs, **Copy as Markdown** copies
  the tables to post elsewhere, and **Delete** deletes the run shown, with its folder. Runs of an
  older version of a benchmark have no best figures marked.

To compare values of one setting of a model instead, see
[Benchmarking values](PRESETS.md#benchmarking-values).

## Model comparison

Each model answers a short question, then reads a long prompt and answers with it in its context:
tokens per second for both, the wait for the first word, how long it took to load, and the VRAM and
RAM it took. **Models** opens a list to check the ones to measure, or all of llama.cpp's or
PolyStrata's at once. Every model is loaded with the same context, so that they compare. One that does not
run gets its reason in the table, and the others go on.

## Speed by context

One model, loaded once, reads longer and longer prompts (**Prompt lengths**, such as
`2k, 8k, 32k, 128k`): how fast it reads, how long you wait for the first word, and how fast it
answers at each length. Lengths over **Longest prompt** (the model's trained context, unless you type
another) are left out.

## Parallel requests

How one PolyStrata model does with several requests at once. For every number under **Requests at
once** it starts a server of its own, from a copy of the model's profile, and measures:

- **Speed**: that many requests sent together, after a warm-up round: the speed of each, of the
  slowest, and of all together, and the longest wait for a first token.
- **Largest context**: the most tokens each of them can hold at the same time. Long prompts double in
  length until they fail, then the gap is halved. This takes long, up to hours for all the steps of a
  model with a large context; turn it off for a quick look. A step that leaves less than 2 GB of RAM
  is ended, and counts as one that did not fit.

strata-poly works on 16 requests at once at most (8 for the other engine); more wait in its queue.

## Drafting (MTP and DFlash2)

A drafter guesses the next tokens, and the model checks them all in one step. This loads the model
once for each drafter and number of guesses, writes prose and code with it, and shows the speed, how
it compares to no drafting, and how many guesses were right.

- **MTP** is part of some models. One without it says so in the table.
- **DFlash2** is a small model beside the main one, made for one model family. llama.cpp takes it as a
  `.gguf` and strata-poly as a folder or `.safetensors`: give its path under **DFlash2 drafter**.
  PolyStrata's other engine uses the one its setup downloads.
- When PolyStrata runs another drafter than the one asked for, the row says why instead of giving
  that drafter's speed.
- strata-poly has no setting for the number of guesses, so each drafter runs once.

## Quality check

14 small tasks, always the same, each with one right answer that a program can check: 7 uses of tools (the
right one, with the right arguments, or none), and 7 questions (sums, reading code, finding a fact, keeping
to a format). **Run code tasks**, off by default, adds 8 Python functions. It is made to compare the quantisations of a model
and to notice the one that got too small; it is not a ranking of models. One task is about 7% (5% with
the code tasks), so a difference of one or two may be chance. **What went wrong** lists the tasks each model failed (rest
the mouse on **What was wrong** for the task, what was expected and what the model gave), and `answers.md` in the run's folder has every answer.

Where you see it differently (the right answer in bold, say), right-click the row and choose **Count as
correct**. The model's figures are worked out again and kept, a note says what was counted by hand, and the
same menu takes it back.

With the code tasks on, the functions are run to check them. They are code a model wrote, so they run in a process of their
own that is meant to only compute: no files, network, programs or modules but a few such as `math` and
`re`, and at most 5 seconds and 512 MB. Code that asks for more counts as wrong.

**This sandbox is a crude one, written in Python.** It stops accidents, not code that means to get out, so
do not run abliterated or untrusted models with the code tasks. They are off until you turn them on, also when
the last run had them, and the benchmark warns before each start with them. Without them no code is run.
Tool calls are never carried out, only compared with the right ones. A more secure sandbox will be released
soon.

## Weight formats

How fast each quantisation (IQ1_S … Q8_0) runs a mixture-of-experts model's experts on your GPU, with
PolyStrata's own kernels and random weights: no model is loaded. A smaller format is not always
faster, so it helps to choose which to download. **Shape of** takes the sizes of one of your models;
choose **None** to type others in the settings. **Formats** opens a list to uncheck the ones, or the sizes,
you would not use.

It is compiled for your card the first time, which takes the CUDA toolkit (`nvcc`), `cmake` and a C++
compiler; if PolyStrata's setup has not built its engine, its kernels are built too (several minutes).
The PolyStrata folder is only read: what is built is in `state/benchmarks/work/`. NVIDIA cards only.

The figures are the GPU time of the experts in VRAM for one token and one layer: not attention, not
experts on the CPU, and not how good a format's answers are.

## How it works

### Where things are

| Path | What |
|---|---|
| `vram_orchestrator/benchmarks/*.py`, and its folders | One benchmark each: a class made from `Tool` |
| `.../benchmarks/framework/discovery.py` | Finds them when the orchestrator starts. One that cannot be loaded is in the list with the reason |
| `.../framework/types.py` | What a benchmark declares and shows: `Setting`, `Column`, `Table`, and `BenchState`, a run. Plain data, sent over the control API and kept as JSON |
| `.../framework/suite.py` | `Tool`; `Run`, what one works with while it runs; `Suite`, which runs them one at a time and keeps their results |
| `.../framework/servers.py` | `Source`, the models of an engine (llama.cpp, PolyStrata), and `Server`, one that was started for a step |
| `.../framework/client.py` | Streamed chat requests, and what is measured of an answer |
| `.../framework/measure.py` | Warming up, and other steps several benchmarks share |
| `vram_orchestrator/bench_tab.py`, `bench_fields.py`, `bench_results.py` | The tab. It knows no particular benchmark: the form and the tables are drawn from what each declares |
| `state/benchmarks/<id>/<date>/` | A run: `result.json`, `result.md`, `log.txt`, and what its programs wrote |
| `state/benchmarks/work/<id>/` | What a benchmark keeps for later runs (compiled programs) |

The tab reads the state of the run about every 0.7 s over the control API (`benchmark_start`,
`benchmark_state`, `benchmark_stop`, ...), so a headless orchestrator's benchmarks work the same.

### The GPU

A run asks the scheduler for the whole card as a service named `benchmarks`, in the queue with the others.
Models that are loaded unload as they would to make room for any request, the wait for follow-up requests
included. Once it is granted, `Scheduler.exclusive` is set: every other request waits, with the reason, until the
run ends, whichever way it does. The memory of its own programs is counted as that service's.

Programs are started in a process group of their own, and only those are ever ended: first with SIGTERM, then with
SIGKILL, then whatever a program that died left behind in its group (an engine whose server crashed).

### Servers and models

Each step starts a server on the benchmark's port, on 127.0.0.1 only:

- **llama.cpp**: the service's own command, without what names its address, its API key and its presets, and with a
  presets file in the run's folder. That has one section: the model's options with the defaults it inherits, and
  the step's (`ctx-size`, `parallel`, the drafter) over them.
- **PolyStrata**: `serve/server.py` with a copy of the profile. The engine's log, and the expert profile it
  writes when it stops, are copies too.

A server is ended when less than 2 GB of RAM is left, and the step counts as one that does not fit: the engines
pin their memory, and a PC that runs out of it takes everything down.

### What is measured of an answer

| Figure | How |
|---|---|
| Answer speed | (tokens − 1) / (time of the last token − time of the first), as seen by the client, so drafts that come several at once count as they are seen |
| Reading speed | The tool's own figure (`timings.prompt_per_second`); without one, the prompt's tokens / the wait for the first token |
| First token | From sending the request to the first token, thinking included |
| Tokens | As the tool counts them (`usage`) |

Thinking is off unless a benchmark says otherwise. llama.cpp is told to write answers of the full length
(`ignore_eos`) and to keep no prompt (`cache_prompt: false`). PolyStrata has no such settings, so every prompt is
another one, and asks for a long answer.

Long prompts are made of PolyStrata's documentation or this program's, each starting somewhere else in the text.
A server first reads 1,000 tokens and writes 128, which is not counted.

## How each one measures

**Model comparison.** The context is the same for every model: the one set, or 1.25 × the long prompt + the
reply + 1,024 if that is more. The long prompt is the same text, not the same number of tokens, as with a file you
would give them. VRAM and RAM are read after the long prompt.

**Speed by context.** One server, with room for the longest prompt. The characters per token are measured with
each prompt and used for the next, so the lengths come out close to those asked for; the table shows the counted
ones. A length at the model's limit is made 4% shorter, to leave room for the reply.

**Parallel requests.** Speed: one warm-up round, then that many requests at temperature 0.7, each another short essay.
The total is all tokens / (the last token of any − the first of any), the wait of requests beyond the engine's
slots included. Context: that many different long prompts with a 32-token reply, with the context set to twice the
prompt + 2,048, so that it is never the setting that ends it. After the first failure the gap is halved until it is
8,192 tokens or an eighth of the best length. Every length has a server of its own.

**Drafting.** Each drafter and number of guesses gets a server of its own, and writes the same prose and the same code
at temperature 0. **Both** is the speed over as many tokens of each (the harmonic mean). llama.cpp is started
with `spec-type` and `spec-draft-n-max`; PolyStrata with `drafting` and `--spec` in the copy of the profile. Its
`/metrics` says which drafter it started, and a drafter that guessed nothing counts as one that did not run.
strata-poly gets `--vram-reserve-mib 1024` with DFlash2, which it does not make room for itself.

**Quality check.** Temperature 0; the context is the longest answer + 4,096. The tasks are in `quality/tasks.py`
with a version number, which is in the notes of a run: results of different versions do not compare. `quality/sandbox.py`
runs the code in a Python of its own (`-I -S`) with limits on CPU time, memory and output. It refuses code that names
attributes leading to the interpreter (`__class__`, `gi_frame`, ...), gives it only harmless built-ins, and, of a few
modules, only the functions they offer, never the module itself.

**Weight formats.** `weight_formats/expert_fmt_bench.cu` calls `strata::kernels::native_mmvq_ids` as strata-poly's
decoding does for experts in VRAM: gate and up in one launch, then down. Random weights are quantised by ggml;
16 different experts are copied into a pool of up to 256, so that they are read from VRAM and not from the cache, and
each call takes a random set. A phase is a CUDA graph of 64 calls; the formats take turns over the rounds, the median
is taken, and the runs, with and without `STRATA_SLOTS_WARP=1` in turns, are averaged. Before that, each format's
results are compared with those of ggml's own weights: one that is more than 5% off is marked as wrong and cannot
win.
