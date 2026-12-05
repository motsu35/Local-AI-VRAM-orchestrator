# VRAM Orchestrator

A Linux tray app that lets several local AI tools share one NVIDIA GPU. Each tool asks before it
loads a model; the orchestrator queues the requests, unloads idle models to make room, and starts
and stops the whole stack from one menu. It works with llama.cpp, PolyStrata, ComfyUI, InvokeAI,
Forge Neo and Open WebUI, and runs any other command as a generic service.

![Performance timeline](docs/images/timeline.png)

## Features

- **Gated model loads**: no two tools load at once and run the card out of memory.
- **Fair queue**: first come, first served; small requests may skip ahead if they fit right now.
- **Unloading to make room**: idle services unload first, and a busy one finishes its job first.
- **Idle timeouts**: each service unloads its model after its own idle period.
- **Measured VRAM**: usage per service from NVML, not estimates.
- **Service manager**: start, stop, autostart and logs for every tool, with environment and working directory.
- **Start on demand**: a service starts on its first connection and stops again when idle.
- **Model presets editors**: llama.cpp presets and PolyStrata profiles, with Tab completion,
  hover help, unknown settings marked, and value benchmarks that keep the fastest setting.
- **GPU process viewer**: every process holding VRAM, with nice and force kill.
- **Performance view**: live speed, ETA and context per tool, and the last 50 requests.
- **Performance timeline**: what each tool is doing, drawn against GPU, VRAM, PCIe, CPU, RAM or disk.
- **CUDA profiler and GPU counters**: kernels, copies and idle gaps from Nsight Systems, and the GPU's hardware counters.
- **Short logs**: start and stop, errors and gating changes only.
- **Compositing GPU switching (KDE)**: frees the VRAM KWin holds while chosen services run.
- **Headless mode**: run it on a VM or server without a desktop, and show and control it from your
  desktop's tray over SSH (key login only). See [Headless](docs/HEADLESS.md).
- **Fails open**: with the orchestrator off, every tool loads as usual.

## Installation

Requirements: Linux with an NVIDIA GPU and driver, Python 3.12 or 3.13,
[uv](https://docs.astral.sh/uv/), and a desktop with a system tray. Optional: Nsight Systems
(`nsys`, part of the CUDA toolkit) for the profiler, and
[kwin-gpuswitch](docs/SERVICES.md#compositing-gpu) for compositing GPU switching.

```bash
uv sync --python 3.13          # install dependencies
plugins/install_plugins.sh     # install the plugins into your tools (asks which and where)
./run_orchestrator.sh          # start the tray app
```

1. `install_plugins.sh` asks which tools you have (↑/↓ to move, Space to tick, Enter to go on),
   then each one's folder (Tab completes). It links the ComfyUI, InvokeAI and Forge plugins into
   them, and at the end prints the Open WebUI filter: paste it into Admin Panel → Functions →
   Create, save, turn it on and set it to Global. It remembers your answers for the next run.
2. Open **Settings…** from the tray menu and set up your services (command, folder, URL). The
   first start copies `config.example.toml` to `config.toml` (and the presets examples to
   `llama-presets.ini` and `strata-presets.ini`); your own copies stay out of git.
3. PolyStrata: start it through `plugins/polystrata/launch.py` (see [PolyStrata](docs/POLYSTRATA.md)).

4. Optional, for the GPU counters: `sudo helpers/install_gpu_counters_helper.sh` installs the
   helper that reads them as root (see [Profiling](docs/PROFILING.md#gpu-counters)).

Every service listens on 127.0.0.1 unless you change it. `plugins/install_plugins.sh --uninstall`
removes the plugin links again.

On a machine without a desktop (a VM with its own GPU), `helpers/install_headless_service.sh`
runs the orchestrator headless as a systemd user service; on your desktop,
`./run_orchestrator.sh --remote you@vm` adds a tray icon for it. See [Headless](docs/HEADLESS.md).

### Default folder layout

The `config.toml` copied from `config.example.toml` on first start assumes this layout. Its paths
use `${VRAM_ORCH_ROOT}` (the folder two above this project) and `${VRAM_ORCH_APP}` (this project),
which the orchestrator sets from where it sits, so the top folder can have any name and live
anywhere:

```
ai_tools/
├── functionals/
│   └── vram_orchestrator/        this project
├── llama.cpp/                    llama.cpp built from source: build/bin/llama-server
├── _llm_models/                  GGUF models for llama.cpp (its --models-dir)
├── polystrata/                   PolyStrata, with its .venv and strata-*.json profiles
├── _strata_models/               PolyStrata's models and packs (where its profiles point)
└── sm/                           Stability Matrix, in portable mode
    ├── StabilityMatrix.AppImage
    └── Data/
        ├── Packages/
        │   ├── ComfyUI/
        │   ├── InvokeAI/
        │   └── Stable Diffusion WebUI Forge - Neo/
        └── Models/               the shared model folder all three image tools use
```

Open WebUI and Playwright need no folder: they run through `uvx` and `npx` (Open WebUI keeps its
data in `~/.open-webui`).

In this setup, [Stability Matrix](https://github.com/LykosAI/StabilityMatrix) installs and updates
ComfyUI, InvokeAI and Forge Neo, manages their extensions, and downloads models into
`sm/Data/Models`. **Do not launch the tools from Stability Matrix**: start them from the
orchestrator's tray menu. The orchestrator has to start a tool itself to read its console output
(speeds, logs), set its environment for the plugins, profile it and stop it cleanly. A tool started
elsewhere is only picked up by its port, without any of that.

Stability Matrix is not required. If you install and update the tools yourself, put them anywhere
and change the paths in **Settings → Services** (or start from `config.example.toml`).
`plugins/install_plugins.sh` offers the Stability Matrix folders when it finds them; give it
your own folders otherwise.

## Tab by tab

### Tray menu

![Tray menu](docs/images/tray_menu.png)

VRAM in use, any request waiting for memory, and every service with its state and the VRAM it
holds (`· 0.4 GB, no model` when it keeps memory without a model). Each service's submenu has
Start / Stop (Force stop appears if it hangs), Unload model (after the current job), Force unload,
and Force load (pick a model for llama.cpp and PolyStrata; for image tools the next load jumps the
queue). While a tool generates, a grey line under it shows its speed, ETA and context.

### General

![General](docs/images/settings_general.png)

Launch on login, stopping services on quit, compositing GPU switching, speed as seconds per step,
full console logs, the VRAM safety margin, when line-skipping stops, the stop warning, the API
port and the GPU.

### Services

![Services](docs/images/settings_services.png)

Each service's type, command, working folder, environment, URL and idle timeout, whether it starts
with the orchestrator, an on-demand address, and whether it switches the compositing GPU. More in
[Service options](docs/SERVICES.md).

### llama.cpp presets

![llama.cpp presets](docs/images/presets_llama.png)

Edits llama-server's `--models-preset` file: defaults for every model, and overrides for each model
in `--models-dir` (bold = has overrides). Tab completes options from `llama-server --help`, hovering
over a setting explains it, and a setting llama-server does not take is underlined in red. Saving
makes llama-server reload the file. Right click a value → **Benchmark value range…** to try several
values and keep the fastest at generating tokens. More in [llama.cpp](docs/LLAMA_CPP.md).

### Strata presets

![Strata presets](docs/images/presets_strata.png)

The same for PolyStrata's `strata-*.json` profiles: defaults that go into every profile, and each
profile's own engine flags and keys. More in [PolyStrata](docs/POLYSTRATA.md).

On both tabs, the **Model info** tab next to a model's config shows what its GGUF header says,
read-only: an overview (architecture, parameters, trained context, heads, experts, KV cache per
token), the chat template, tensor types with their share of the file, the type of each kind of
tensor and of every tensor per layer, and all metadata keys. Select a row to see its whole value;
a model with an mmproj or draft lets you pick that file instead. Only headers are read.

### GPU processes

![GPU processes](docs/images/gpu_processes.png)

Every process holding VRAM, including ones the orchestrator did not start. **Kill (nice)** sends
SIGTERM, **Kill (force)** SIGKILL; a managed service is stopped through the orchestrator.

### Performance → Requests

![Performance → Requests](docs/images/performance_requests.png)

What each service is running now (model, VRAM, system RAM, context, speed, ETA) and the last 50
requests. Speeds come from the tools' own console output.

### Performance → Timeline

![Timeline hover](docs/images/timeline_hover.png)

The last five minutes, ten samples a second. Each service's phase (waiting for VRAM, loading from
disk, weights → VRAM, reading the prompt, generating…) is a shaded region as tall as its share of
the measure picked under **Vertical axis** (GPU compute, memory bandwidth, VRAM, PCIe, CPU, RAM,
disk, power). When something holds the work up, **Bottleneck: …** names it next to the
vertical axis, which lists it in red. Hover for every reading; the wheel zooms, Ctrl + wheel
scrolls. **Capture single request** pauses on the next whole request. More in [Performance](docs/PERFORMANCE.md).

### Performance → CUDA profiler

![CUDA profiler](docs/images/timeline_profiler.png)

Restart a service under Nsight Systems, then record a request (or tick **Auto record**). The table
lists kernels by GPU time, memory copies, and GPU idle gaps under the kernel they follow; rows and
the dots on the graph's CUDA lane select each other. The **GPU counters** row records the GPU's
hardware counters through a small root helper:

![GPU counters](docs/images/timeline_counters.png)

More in [Profiling](docs/PROFILING.md).

### Logs

Every log in one place: the orchestrator's own and each service's on the left, **All logs** at the
bottom for all of them merged by time. By default each service shows its consolidated log (start
and stop, errors with their tracebacks, gating changes); **Raw logs** shows the tool's whole console
output instead. The checkboxes under the log show or hide each level (debug, info, warning, error,
critical), read from the tool's own words: `INFO`, `[WARNING]`, llama.cpp's `W` / `E`, a traceback
and the lines that belong to it. Warnings are orange, errors red. The view follows the logs while
the tab is open.

**In every table**, double-click a cell to select and copy its text, and right-click for **Copy
value** or **Copy row as JSON**.

## Uninstalling

```bash
./run_orchestrator.sh --uninstall              # on a desktop
./run_orchestrator.sh --headless --uninstall   # on a machine running it headless
```

Quit the orchestrator first (a headless one is stopped for you). The uninstaller removes what the
orchestrator put outside its folder: the headless systemd service, the start-menu and autostart
entries, the GPU counter helper (asks for your password through sudo), its sockets and any
benchmark test profiles. It then shows where each configured service (enabled or not) is still on
disk, and offers to delete the ones you pick (↑/↓, Space, Enter); it never offers a folder that
holds the orchestrator, another service's folder or your home folder. For the tools you keep, it
offers to remove the orchestrator's plugins from them. Last, it tells you to remove the
orchestrator's own folder with `rm -r <folder>`.

## More documentation

- [How it works](docs/HOW_IT_WORKS.md): the queue, VRAM accounting, plugins, HTTP API, logs, files
- [Headless](docs/HEADLESS.md): the orchestrator on a VM or server, controlled from your desktop over SSH
- [llama.cpp](docs/LLAMA_CPP.md) and [PolyStrata](docs/POLYSTRATA.md): setup notes for the LLM servers
- [Service options](docs/SERVICES.md): start on demand, compositing GPU switching
- [Performance](docs/PERFORMANCE.md): where speeds come from, the timeline in detail
- [Profiling](docs/PROFILING.md): CUDA profiler and the GPU counter helper
- [Adding a tool](ADDING_A_TOOL.md): instructions for an AI coding agent

## Development

```bash
uv sync --python 3.13
uv run pytest
QT_QPA_PLATFORM=offscreen uv run python docs/make_screenshots.py   # re-render the screenshots
```

The screenshots use made-up demo data, so nothing from your machine ends up in them.

To support a new tool, point an AI coding agent at [`ADDING_A_TOOL.md`](ADDING_A_TOOL.md), for
example: *"Read ADDING_A_TOOL.md and add support for SwarmUI. It is installed at `~/ai/SwarmUI`
and its API runs on `http://127.0.0.1:7801`."* Tell it which tool, where it is installed, its URL
and start command, and anything you know about how it loads models. A tool that only needs start,
stop or start on demand needs no code: add it as a **Generic** service.
