# Performance

**Settings → Performance** has four views: **Requests**, for what is running now and the last
requests; **Timeline**, for what each tool was doing moment by moment, and what held it up;
**Memory**, for where a loaded model's memory goes; and **Benchmarks**, measurements you start. The
[CUDA profiler and GPU counters](PROFILING.md) sit under the timeline.

## Requests

![Performance → Requests](images/performance_requests.png)

What each service is running now (model, VRAM, system RAM, context, speed, ETA) and the last 50
requests (when, which service and model, speed, time, tokens or steps, context).

## Where the speeds come from

The tools' own console output, so this needs no changes to the tools. Only services the
orchestrator started are measured, and the history lasts until the orchestrator quits.

| Tool | Live speed | One request |
|---|---|---|
| llama.cpp | `print_timing` lines (`tg_3s`), if the build prints them | `eval time` / `total time` summary |
| PolyStrata | `[strata] thinking / answering: … tok/s` | `[strata] done: N tokens in S s` |
| ComfyUI | tqdm bar: steps/s and ETA | until `Prompt executed in …` |
| InvokeAI | tqdm bar: steps/s and ETA | until `TOTAL GRAPH EXECUTION TIME` |
| Forge Neo | tqdm bar: steps/s and ETA | until the job ends |

- A request's speed is its generation speed (not prompt reading), or for image tools the speed of
  its longest progress bar (the sampler, not the VAE).
- Context use comes from llama.cpp's `/slots` (also for a llama-server the orchestrator did not
  start) and from PolyStrata's output, or its profile's `--max-context` until the output says.
- The tray shows the speed under a generating tool: `↳ 3 steps/s - eta: 0:13`, or for LLMs
  `↳ 45.2 tok/s - ctx: 12k/131k` (prompt plus tokens so far, out of the context window).
  PolyStrata also shows prompt reading (`reading prompt: 410 tok/s - eta: 0:12`). **Show generation
  speed as seconds per step / token** (General tab) reads `3 sec/step` instead of `0.333 steps/s`.

## Timeline

![Timeline with VRAM as the vertical axis](images/timeline_vram.png)

Ten samples a second for the last five minutes, recorded in the background (about 3% of one CPU
core). Each memory-managed service's phase is a shaded region whose height is its value of the
measure under **Vertical axis**; services stack. The dashed line is the whole-system reading, so
the space above the regions is other programs. A lane per service under the graph shows its phase
even where its value is zero.

| Phase | When |
|---|---|
| Waiting for VRAM | the service asked for memory and is queued |
| Unloading | the orchestrator asked it to free its VRAM |
| Loading from disk | busy or granted a load, and its processes read more than 32 MB/s from disk |
| Weights → VRAM | its VRAM grows faster than 192 MB/s, or a granted load copies over PCIe |
| Loading model | granted memory for a load that has not shown up in VRAM yet |
| Reading prompt / Generating | the tool reports a speed |
| Working | busy, without a speed reading |

Hatching over Reading prompt, Generating or Working: the service also reads from disk (PolyStrata
streaming experts from the SSD), or the GPU receives more than 512 MB/s over PCIe (offloaded
weights streamed in).

| Measure | Per service | Whole system |
|---|---|---|
| GPU compute, GPU memory bandwidth | NVML per-process samples | NVML utilization |
| VRAM | NVML per-process memory | NVML memory in use |
| PCIe host → GPU, GPU → host | shared among active services | NVML PCIe throughput |
| CPU, System RAM, Disk read | psutil, summed over the process tree | psutil (whole disks only) |
| GPU power | shared among active services | NVML power draw |

NVML averages utilization over up to a second, so the 1 s view shows when something happens more
than how much.

The top of the graph is the most the machine can do for that measure, read from the hardware, so
the same height means the same share whichever measure is shown: a PCIe line at half height is half
of what the link can carry.

| Measure | Top of the graph |
|---|---|
| GPU compute, GPU memory bandwidth, CPU compute | 100% (CPU: every core busy) |
| VRAM, System RAM | the card's memory, the PC's memory |
| PCIe host → GPU, GPU → host | the GPU's link at its top generation and width (NVML), each way |
| Disk read | the fastest disk's interface: an NVMe drive's PCIe link, a SATA drive's link speed |
| GPU power | the card's enforced power limit |
| GPU counters | 100%; the clock, the card's highest graphics clock |

A reading above the top (a power spike past the limit, a noisy sample) raises the top to it rather
than being cut off. Where the maximum cannot be read (a virtual disk in a VM, for example), the top
is the highest reading shown instead; hover over the dashed line's colour in the key to see which.
NVML's GPU memory bandwidth is the share of time VRAM was busy, not of its peak bytes per second;
the GPU counters' **VRAM read bandwidth** is the share of peak.

### Bottleneck

While something holds the work up, **Bottleneck: …** appears next to **Vertical axis**, and those
measures are red in its list (one click to show them). Live, it is what held the work up for at
least half of the last second; paused, it is what did for at least a quarter of the busy time
shown, with each one's share. One that ends stays in the label, yellow turning green over
2 s and then fading out over 0.6 s, so a short one can still be read. The hover text names the bottleneck at that moment.

| Bottleneck | When (a service working, unless said) |
|---|---|
| VRAM (size) | a service is waiting for VRAM |
| Disk read | loading from disk, or reading from disk while it works |
| GPU memory bandwidth | NVML memory utilization 75% or more |
| GPU compute | NVML utilization 95% or more, memory bandwidth under 75% |
| PCIe | 60% or more of the link's peak (its top generation × width) |
| CPU compute | the service keeps 85% of the physical cores busy, the GPU is under 80% |
| System RAM | over 95% full |
| GPU power | 97% or more of the power limit |

Where a GPU counter recording covers the moment, its VRAM bandwidth, SM issue, tensor and PCIe
counters (70% or more) decide between compute, memory bandwidth and PCIe instead of NVML, and
the counters themselves turn red under **Vertical axis**.

### Controls

Vertical axis (and the bottleneck) are on the left; time shown, Capture single request and Pause
on the right.

- **Time shown**: 1 s, 15 s, 1 min or 5 min. The wheel zooms; zooming the live graph sets the time
  scale, zooming a paused one keeps the moment under the pointer in place.
- **Ctrl + wheel**, or a horizontal wheel, moves through time (pausing).
- **Pause** / **Continue**: while paused the grid stays still and the labels count on. If the five
  minutes fill up while paused, recording stops rather than drop what you are looking at;
  Continue (or closing Settings) resumes it.
- **Capture single request** waits for the next request (from when a service starts loading or
  working until all have been idle for 0.5 s), widens the view to keep its start on screen, and
  pauses 0.5 s after it ends. Continue returns to your time scale and waits for the next one.
- **Hover**: idle services take one line with their VRAM; active ones show every reading, the one
  on the vertical axis in bold, with details beneath: the model and speed, what a waiting service
  asked for, and the large files a service is reading (`/proc/<pid>/fd`, `fdinfo` and `maps`).
  Hover a colour in the key for what it means; the ⓘ sums up how to read the graph.

## Memory

![Performance → Memory](images/performance_memory.png)

Where a service's loaded model puts its VRAM, RAM and disk, updated every 3 s while the tab shows
(**Refresh** asks at once; **Clear** empties the tab and stops the updates until Refresh).

- **Top**: VRAM, RAM and Disk, each with how much of the whole is in use (the card, the PC; for the
  disk, its read bandwidth now of the most its interface can do), and what takes it: the model's
  weights, KV cache and compute buffers, the vision projector, what the tool holds but does not
  report, and other programs. Every place is listed, empty ones too. Under Disk, by kind of weight:
  the weights only on disk (not read yet: a request that needs them reads them, slowly), and the
  memory-mapped weights in RAM that the system can drop back to disk when RAM runs short (none
  with `--load-mode mlock`). Each part's notes end with the engine flags that change it, with
  their values where they are set (`Flags set: --ctx-size 65536; not set: --parallel, ...`).
- **Bottom left**: each kind of weight and where it is: in VRAM, in RAM, or still only on disk.
- **Bottom right**: the kinds of weights in the model files: token embeddings, per-layer
  embeddings (PLE), attention, dense feed-forward, routed and shared experts, the expert router,
  recurrent (SSM) layers, hyper-connections, built-in draft (MTP) layers, the output head and
  norms, and a row each for a vision projector and a draft model.

Each figure says where it comes from, and none is guessed (`?`: the tool does not say):

| Source | What |
|---|---|
| reported | What the tool says. llama.cpp reports, when it loads a model, per device the bytes of its weights, its context (the KV cache) and its compute buffers. PolyStrata's engine writes in its log how many experts it keeps in VRAM and how much pinned RAM holds the others |
| memory map | Where each weight is, read from the memory map of the llama.cpp process that loaded it: llama.cpp maps the model file and unmaps what it copies to the GPU, so a weight no longer mapped is in VRAM, a mapped one is in RAM where its pages have been read, and still only on disk where they have not |
| model file | Read from the GGUF files: the weights by kind, and the vision projector, which llama.cpp leaves out of its report |
| measured | The service's processes and the whole machine, as the driver and the system count them |
| measured − reported | What the tool holds but does not report: the CUDA context and driver, memory its allocator reserved but does not use, the program and its libraries |

- **llama.cpp** reports a model's memory only when it loads it (on its event stream,
  `GET /models/sse`, which the orchestrator follows with the service's API key). A model that
  loaded before the orchestrator started shows the rest until it is loaded again. With `--no-mmap`
  where each weight is cannot be read. Weights llama.cpp repacks for the CPU are no longer mapped
  either and count as VRAM; the tab says when the two disagree.
- **PolyStrata** reports where its routed experts are, not its other weights, KV cache and
  buffers: those are `?` on the left and in "not accounted for" at the top.
- Other tools show their measured totals only.

## Benchmarks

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

### Model comparison

Each model answers a short question, then reads a long prompt and answers with it in its context:
tokens per second for both, the wait for the first word, how long it took to load, and the VRAM and
RAM it took. **Models** opens a list to check the ones to measure, or all of llama.cpp's or
PolyStrata's at once. Every model is loaded with the same context, so that they compare. One that does not
run gets its reason in the table, and the others go on.

### Speed by context

One model, loaded once, reads longer and longer prompts (**Prompt lengths**, such as
`2k, 8k, 32k, 128k`): how fast it reads, how long you wait for the first word, and how fast it
answers at each length. Lengths over **Longest prompt** (the model's trained context, unless you type
another) are left out.

### Parallel requests

How one PolyStrata model does with several requests at once. For every number under **Requests at
once** it starts a server of its own, from a copy of the model's profile, and measures:

- **Speed**: that many requests sent together, after a warm-up round: the speed of each, of the
  slowest, and of all together, and the longest wait for a first token.
- **Largest context**: the most tokens each of them can hold at the same time. Long prompts double in
  length until they fail, then the gap is halved. This takes long, up to hours for all the steps of a
  model with a large context; turn it off for a quick look. A step that leaves less than 2 GB of RAM
  is ended, and counts as one that did not fit.

strata-poly works on 16 requests at once at most (8 for the other engine); more wait in its queue.

### Drafting (MTP and DFlash2)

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

### Quality check

22 small tasks, always the same, each with one right answer that a program can check: 8 Python
functions, 7 uses of tools (the right one, with the right arguments, or none), and 7 questions (sums,
reading code, finding a fact, keeping to a format). It is made to compare the quantisations of a model
and to notice the one that got too small; it is not a ranking of models. One task is about 5%, so a
difference of one or two may be chance. **What went wrong** lists the tasks each model failed, and
`answers.md` in the run's folder has every answer.

The functions are run to check them. They are code a model wrote, so they run in a process of their
own that can only compute: no files, network, programs or modules but a few such as `math` and `re`,
and at most 5 seconds and 512 MB. Code that asks for more counts as wrong.

### Weight formats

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
