# VRAM Orchestrator

**A taskbar app for Linux that manages your local and self-hosted AI tools, and helps them play
nicely together on one GPU.** Instead of two tools loading models at the same time and crashing
with out-of-memory errors, each one waits in line for VRAM, and idle models are unloaded to make
room for the next.

![Tray menu](docs/images/tray_menu.png)

- **A queue for VRAM**: every model load asks first. Requests are served in order, small ones may
  skip ahead when they fit, and idle services unload so a waiting one can load. A busy tool
  finishes its job first.
- **One menu for the whole stack**: start, stop, unload and see the VRAM of every tool from the
  tray, with per-service idle timeouts and services that start on demand.
- **Works with your tools**: llama.cpp, PolyStrata, ComfyUI, InvokeAI, Forge Neo and Open WebUI,
  through small plugins, plus any other program as a generic service. With the orchestrator off,
  every tool loads as usual.
- **On a desktop or a server**: run it headless on a VM with its own GPU, and control it from your
  desktop's tray over SSH.

It is **not** a tool for downloading models or installing inference engines. It works with the
tools you already have, and helps them work better together.

More in [How it works](docs/HOW_IT_WORKS.md) and [Services and settings](docs/SERVICES.md).

## And much more

### Your model settings, in one place

![Model settings](docs/images/presets_llama.png)

Edit llama.cpp's presets and PolyStrata's profiles in one window: global defaults every model
inherits, and each model's own settings on top. Tab completes setting names and values from the
tools' own help, hovering explains a setting, and a mistyped one (`top_p` for `top-p`) is underlined
in red with a suggestion. Not sure which value is fastest? Right click it, give a few to try, and
the built-in benchmark runs each one, warmed up like a real request, and keeps the fastest.

More in [Model settings](docs/PRESETS.md), with the specifics for [llama.cpp](docs/LLAMA_CPP.md)
and [PolyStrata](docs/POLYSTRATA.md).

### Your models, and how their configs do

![Strata model management](docs/images/models_strata.png)

See which models have a config (and, for Strata, a pack), and make what is missing: packs at a click,
configs from a template sized to your hardware or copied from another model. A performance check says
what a config will do on your card ("every 10,000 tokens push out ~70 experts", "the experts of 3 more
layers fit on the GPU") and puts the fix in the editor for you. Every change to a config is kept with
the average speed it ran at, so you can see what helped and go back. One button puts a messy models
folder in order and updates the configs that point into it.

More in [Model management](docs/MODELS.md).

### Model info

Every model has a **Model info** card that reads its GGUF header: trained context length, chat
template, architecture, quantization, experts, KV cache per token and every metadata key. Handy when
the model card didn't say.

More in [Model settings → Model info](docs/PRESETS.md#model-info).

### See what is using your VRAM

![GPU processes](docs/images/gpu_processes.png)

The GPU process viewer lists everything holding VRAM, the orchestrator's services or not, so you
can see where your models' memory went and get it back. On KDE Plasma, the optional kwin-gpu
integration can move the desktop's compositing to the integrated GPU while your AI tools run,
freeing the VRAM it holds.

More in [GPU memory](docs/GPU.md).

### Performance: live and recent requests

![Performance → Requests](docs/images/performance_requests.png)

See what each tool is running right now (model, VRAM, system RAM, context, speed and ETA), and look
back over the last 50 requests, with their speed, time, tokens or steps and context. The speeds come
from the tools' own output, so nothing in the tools has to change.

More in [Performance](docs/PERFORMANCE.md#requests).

### Performance: the timeline

![Performance → Timeline](docs/images/timeline.png)

If you think performance is being left on the table, the timeline shows what every tool was doing,
moment by moment (loading from disk, moving weights into VRAM, reading the prompt, generating),
against GPU compute, memory bandwidth, VRAM, PCIe, CPU, RAM, disk or power, and names the bottleneck
as it happens. To get really nerdy with it, the optional CUDA profiler records a tool's kernels,
copies and GPU idle gaps with Nsight Systems, and the GPU counters record the card's hardware
counters a thousand times a second.

More in [Performance](docs/PERFORMANCE.md#timeline) and [Profiling](docs/PROFILING.md).

### Performance: memory

![Performance → Memory](docs/images/performance_memory.png)

Where a loaded model's VRAM, RAM and disk go: its weights, KV cache and compute buffers as the
tool reports them, what the driver holds beyond that, how full the card and the PC are, and each
kind of weight (embeddings, per-layer embeddings, attention, feed-forward, experts, vision
projector, draft model) with how much of it is in VRAM, in RAM and still only on disk. More in
[Performance](docs/PERFORMANCE.md#memory).

### Logs

![Logs](docs/images/logs.png)

The log window cuts through the noise: consolidated logs keep what matters (starts and stops,
errors with their tracebacks), repeated lines can be hidden, and **All logs** merges every tool's
log by time, with toggles for the log levels you care about. Or dive deep into a single tool and
read its raw output, the way the service wrote it.

More in [Logs](docs/LOGS.md).

## Getting started

Linux with an NVIDIA GPU, Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

### On a desktop

```bash
uv sync --python 3.13          # install dependencies
plugins/install_plugins.sh     # install the plugins into your tools (asks which and where)
./run_orchestrator.sh          # start the tray app
```

There is no need to edit configs before your first start: the application will copy the example
config automatically, and all the setup can be done inside of the application settings (tray icon →
right click → **Settings…**).

### On a headless server or VM

```bash
uv sync --python 3.13                     # on the server: install dependencies
plugins/install_plugins.sh                # install the plugins into its tools
helpers/install_headless_service.sh       # run it as a systemd user service
./run_orchestrator.sh --remote you@server # on your desktop: a tray icon for it, over SSH
```

The desktop connects with your SSH key (no passwords), and the same settings window then edits the
server's setup. More in [Headless](docs/HEADLESS.md).

Tried it and don't like it? Run the guided uninstaller with `./run_orchestrator.sh --uninstall`, or
`./run_orchestrator.sh --headless --uninstall` on a headless system.

More in [Installing](docs/INSTALL.md).

## Documentation

| Document | What it covers |
|---|---|
| [Installing](docs/INSTALL.md) | Requirements, plugins, configuration files, the default folder layout, uninstalling, development |
| [How it works](docs/HOW_IT_WORKS.md) | The queue, VRAM accounting, plugins, the APIs, files |
| [Services and settings](docs/SERVICES.md) | The tray menu, the Services and General tabs, starting on demand |
| [Model settings](docs/PRESETS.md) | The presets editors, setting checks, benchmarking, Model info |
| [Model management](docs/MODELS.md) | The models you have, organizing their folder, Strata packs, new configs, the performance check, config history |
| [llama.cpp](docs/LLAMA_CPP.md) | Router mode, gating through Open WebUI, its presets |
| [PolyStrata](docs/POLYSTRATA.md) | The launcher, the Open WebUI filter, its profiles |
| [GPU memory](docs/GPU.md) | The GPU process viewer, compositing GPU switching |
| [Performance](docs/PERFORMANCE.md) | Requests, where speeds come from, the timeline, bottlenecks, memory |
| [Benchmarks](docs/BENCHMARKS.md) | Comparing models, context and parallel speed, drafting, quality, weight formats, and how they measure |
| [Profiling](docs/PROFILING.md) | The CUDA profiler and the GPU counter helper |
| [Logs](docs/LOGS.md) | The Logs tab, Show log and the log viewer, log files |
| [Headless](docs/HEADLESS.md) | Running on a VM or server, controlled from your desktop over SSH |

To support another tool, point your AI coding agent at [`ADDING_A_TOOL.md`](ADDING_A_TOOL.md), for
example: *"Read ADDING_A_TOOL.md and add support for SwarmUI. It is installed at `~/ai/SwarmUI` and
its API runs on `http://127.0.0.1:7801`."* A tool that only needs starting and stopping needs no
code at all: add it as a **Generic** service.

Benchmarks of your own are one file each, found by themselves: see
[Adding a benchmark](vram_orchestrator/benchmarks/README.md).
