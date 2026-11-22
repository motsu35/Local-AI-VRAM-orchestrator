# VRAM Orchestrator

A Linux tray app that lets several local AI tools share one NVIDIA GPU. It queues their model
loads, unloads idle models to make room, and starts or stops every tool in the stack, replacing
the separate run scripts.

It supports llama.cpp, PolyStrata, ComfyUI, InvokeAI, Forge Neo and Open WebUI out of the box,
and can run any other command as a generic service.

![Performance timeline](docs/images/timeline.png)

*The Performance timeline: llama.cpp reads a prompt and answers; then ComfyUI waits for VRAM, loads its model from disk, moves it to the GPU and generates (the hatched stretch is offloaded weights streaming over PCIe).*

## Features

- **Gated model loads.** Each tool's plugin asks the orchestrator before moving a model into VRAM
  and waits for the grant, so two tools never load at once and run the card out of memory.
- **Fair queue.** Requests are served first come, first served. A small request may skip the line
  if it fits right now, but nothing skips a request that has been forced or has waited too long.
- **Unloading to make room.** When the next request does not fit, other services are asked to
  unload, idle ones first. A normal unload waits for the current job (prompt, image, video) to
  finish.
- **Idle timeouts.** Each service unloads its model after its own idle period.
- **Measured VRAM.** Each service's VRAM usage is measured through NVML from its process tree.
  Estimates (from GGUF headers, presets and the tools' own figures) only decide when to grant a
  request, and each model's measured size replaces its estimate after its first load.
- **Service manager.** Start, stop, autostart and log every tool from one place, with per-service
  environment variables and working directories.
- **Start on demand.** A service can be socket-activated. The orchestrator listens on its port,
  starts it on the first connection, forwards the traffic, and stops it again when idle. This
  works for any TCP protocol, including HTTP, websockets and MCP.
- **Model presets editor.** GUI editors for llama.cpp's `--models-preset` file and PolyStrata's
  `strata-*.json` profiles, with shared defaults, per-model overrides, and Tab completion built
  from each program's own `--help`.
- **GPU process viewer.** A task-manager-style list of every process holding VRAM, including ones
  the orchestrator did not start, with options to stop them gently or kill them.
- **Performance view.** The model each tool is running, its VRAM and system RAM, the live
  generation speed (tok/s for LLMs, steps/s for diffusion) with an ETA, and the last 50 requests.
  The tray menu shows the speed under a tool while it works.
- **Performance timeline.** A scrolling graph of what each tool is doing (waiting for VRAM,
  loading from disk, moving weights into VRAM, reading the prompt, generating), drawn against
  GPU compute, memory bandwidth, VRAM, PCIe traffic, CPU, RAM, disk reads or GPU power, to find
  what is slowing generation down. A built-in CUDA profiler (Nsight Systems) adds per-kernel GPU
  time, memory copies and GPU idle gaps, linked to the timeline.
- **Short logs.** Each tool's log keeps only start and stop, errors, and whether its model loads
  are gated, not every request it serves.
- **Compositing GPU switching (KDE).** Moves KWin's compositing to the integrated GPU while chosen
  services run, freeing the VRAM it holds on the discrete card, and moves it back afterwards.
- **Fails open.** If the orchestrator is not running, the plugins do nothing and every tool loads
  as usual.
- **Desktop integration.** Start-menu entry and an optional launch-on-login toggle (XDG
  autostart).

## Requirements

- Linux with an NVIDIA GPU and driver (NVML)
- Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/)
- A system tray (the GUI uses PySide6)
- Optional: [kwin-gpuswitch](#compositing-gpu-kwin-gpuswitch) (`kwin-gpu` on `PATH`) for
  compositing GPU switching on KDE Plasma

## Quick start

```bash
uv sync --python 3.13                 # install dependencies (once)
plugins/install_plugins.sh            # symlink plugins into the Stability Matrix packages
./run_orchestrator.sh                 # start the tray app
```

Then open **Settings…** from the tray menu to set up services. `config.toml` holds this
machine's setup; adjust its commands and paths to match yours.

Open WebUI: Admin Panel → Functions → Import `plugins/openwebui/vram_orchestrator_filter.py`,
enable it, and make it Global.

`plugins/install_plugins.sh --uninstall` removes the plugin links again.

## How it works

- Before a tool moves a model into VRAM, its plugin asks the orchestrator
  (`POST /v1/request` on `127.0.0.1:9555`) and waits until the request is granted.
- Requests are served first come, first served. A smaller request may skip the line if it
  fits in free VRAM right now. Once the first request in line is forced, or has waited
  "Stop line-skipping after" seconds (30 by default), nothing may skip ahead of it.
- When the first request in line does not fit, other services are asked to unload, idle
  ones first. A normal unload waits for the current job (prompt, image, video) to finish.
- Each service unloads after its own idle timeout.
- A process keeps some VRAM after unloading everything it can: its CUDA context and library
  workspaces (ComfyUI about 0.4 GB). That memory is only freed when the process exits, so the
  orchestrator counts it as the service's overhead, not a model: it learns it from the lowest
  usage it sees once the process has used the GPU, and from what is left once an unload has
  settled (usage unchanged for 10 s on an idle service, up to 700 MB). To free that memory too,
  set the service to start on demand, so it is stopped when idle (see On-demand services).
- A request larger than the card can ever give it (PolyStrata asks for nearly all of it, since its
  expert cache fills whatever is free) is cut to what could be freed: the card, less the desktop
  and driver, less what other services keep however much they unload (their overhead, or all of
  it when they have no model loaded). The tool then sizes itself to what it gets.
- VRAM per service is measured by NVML from the service's process tree, so estimates
  only decide when to grant a request. Accounting always uses the measured numbers.
- If the orchestrator is not running, the plugins do nothing and the tools load normally.

### Plugins

| Tool | How it is gated |
|---|---|
| ComfyUI | Custom node that wraps `load_models_gpu` |
| Forge Neo | Extension that wraps the same `load_models_gpu` code |
| InvokeAI | Node pack that gates its model cache |
| llama.cpp | Through the Open WebUI filter; llama-server runs in router mode |
| PolyStrata | `plugins/polystrata/launch.py` wraps its server, so every client is gated |
| Open WebUI | Filter function that gates chat requests to llama.cpp and PolyStrata |

### HTTP API

The plugins talk to a small local API (`127.0.0.1:9555` by default):

| Endpoint | Body | Purpose |
|---|---|---|
| `POST /v1/request` | `{service, model, bytes?}` | Ask to load. Returns `granted`, `wait` (with `retry_after` and `position`) or `unmanaged` |
| `POST /v1/loaded` | `{service}` | The granted load finished |
| `POST /v1/activity` | `{service}` | The service did some work (resets its idle timer) |
| `POST /v1/release` | `{service}` | The service is unloading on its own |
| `GET /v1/status` | | Full state, for debugging |

## Files

| Path | What |
|---|---|
| `run_orchestrator.sh` | Launcher (also used by the start-menu entry) |
| `config.toml` | Settings and services. Created on first run; edit via the tray **Settings…** |
| `llama-presets.ini` | llama-server model presets (context size, KV cache type, sampling); edit in Settings → llama.cpp presets |
| `llama-presets.example.ini` | A commented starting point for `llama-presets.ini` |
| `strata-presets.ini` | Defaults for PolyStrata's `strata-*.json` profiles; edit in Settings → Strata presets |
| `state/` | Orchestrator log, per-service logs (`logs/`), raw console output (`logs/raw/`), measured llama.cpp / PolyStrata model sizes (not in git) |
| `plugins/` | ComfyUI / InvokeAI / Forge plugins, PolyStrata launcher, Open WebUI filter, `install_plugins.sh` |
| `vram_orchestrator/` | The tray app: scheduler, GPU monitor, process manager, adapters, API, GUI |
| `helpers/gpu_counters_helper.py` | The only code that runs as root: records whole-GPU hardware counters for the Timeline (started through `pkexec` when you ask) |
| `tests/` | pytest suite |
| `docs/images/`, `docs/make_screenshots.py` | The README's screenshots, and the script that renders them from made-up demo data |
| `ADDING_A_TOOL.md` | Step-by-step guide for an AI agent adding support for a new tool |

## llama.cpp

llama.cpp runs in router mode (`--models-dir _llm_models --models-max 1`). Open WebUI's
connection stays `http://<host>:8081/v1`, and the model dropdown lists every model in the
folder. Each `.gguf` directly in `_llm_models/` is one model, and **each subfolder counts as
exactly one model** (plus an optional `mmproj`). Keep the context size fixed in
`llama-presets.ini` so the memory estimate stays accurate. After a model's first load,
its measured size replaces the estimate.

## PolyStrata

PolyStrata runs as one server for every `strata-*.json` profile in its folder
(`--switch-on-request`), on `:8090`. The `--config` profile is only the one it starts with.
`--lazy` keeps the engine off the GPU until the first request, so nothing loads before the
orchestrator grants it. Open WebUI gets a second OpenAI connection, `http://<host>:8090/v1`.

The orchestrator starts it through `plugins/polystrata/launch.py` instead of `serve/server.py`
(same arguments). The launcher runs PolyStrata's server with its model loads gated: the first
load after `--lazy`, a reload after an idle unload, and every model switch wait for the
orchestrator. This works for every client, not only Open WebUI (Claude Code, scripts, PolyStrata's
own page). If the orchestrator is not running, PolyStrata loads as usual. If a PolyStrata update
removes the functions it wraps, the log says `model loads are NOT gated` and the server runs
ungated.

- Requests may name a model by its id, an alias, or its profile file name
  (`strata-iq3_s.json`). Any other name is passed through without gating.
- The expert cache (`--expert-cache auto`) grows into all the VRAM that is free when the engine
  starts. Every model therefore asks for the whole card (its full size, capped to the card),
  and any other service that later needs memory unloads it. After a model's first load, its
  measured size replaces the estimate (`state/polystrata_measured.json`).
- Leave PolyStrata's own `idle_unload_s`, `before_load` and `min_free_vram_mib` unset; the
  orchestrator decides when to unload.
- **Force unload** ends the engine processes (PolyStrata cannot cancel a running request). The
  server stays up and starts the engine again with the next request.

The Open WebUI filter asks each service in its `service` valve (`llama,polystrata`) and gates
the request through the first service that serves the model. If you gave the connections
prefix IDs, list them all, comma-separated, in `connection_prefix`.

## On-demand services (Playwright)

A service with **Start on demand at** set (`listen` in `config.toml`) is socket-activated.
The orchestrator listens on that address (Playwright: `:3000` websocket, `:8931` MCP). The
first connection starts the service on its internal port (`url`: 13000 / 18931), and
traffic is forwarded both ways. The service is stopped after `idle_timeout` seconds without
traffic (5 min by default). Clients keep using the old ports, so Open WebUI needs no
changes. A cold start takes about a second because npx serves from its cache.

## Compositing GPU (kwin-gpuswitch)

When `kwin-gpu` is on `PATH`, the tray menu shows which GPU KWin composites on, under the
services. Hover over it to switch to the other GPU. Compositing on the integrated GPU frees
the VRAM that KWin holds on the discrete card.

To switch automatically, turn on **Auto switch compositing GPU** (General tab), then tick
**Auto switch to integrated GPU when started** for each service that should trigger it. When
the first of those services starts, compositing moves to the integrated GPU, even if the
service loads no model. It moves back to the discrete GPU once all of them have stopped.
Only those changes trigger a switch, so starting the orchestrator, or a manual switch from the
menu, leaves the current GPU alone until a flagged service starts or stops. Turning the
General option off disables automatic switching without clearing the per-service boxes.
Quitting the orchestrator leaves the compositing GPU as it is, so relaunching needs no
switch. To move compositing back to the discrete GPU when quitting stops those services,
tick **Auto switch to dedicated GPU on VRAM Orchestrator exit**, under the General option.

## Tray menu

Each service has Start / Stop (SIGTERM; Force stop appears only if it hangs), Unload model
(after the current job), Force unload now, and Force load. For llama.cpp and PolyStrata,
Force load picks a model. For the image tools, the next load jumps the queue. Settings has
the launch-on-login toggle (off by default).

![Tray menu](docs/images/tray_menu.png)

*The tray menu: VRAM in use, a request waiting in the queue, each service with its state and VRAM, and ComfyUI's speed while it generates.*

After a running service's name comes the VRAM its processes use: with a model loaded, all of it
(`· 6.2 GB`); without one, what the process keeps anyway, mostly its CUDA context, which only
stopping the process frees (`· 0.4 GB, no model`). Under 50 MB nothing is shown.

While a tool is generating, a grey, indented line under it shows its speed, plus the time left
when the tool reports it:

```
● ComfyUI — Running (ALL:8188) · 6.2 GB
    ↳ 3 steps/s - eta: 0:13
● llama.cpp — Running (ALL:8081) · 9.8 GB
    ↳ 45.2 tok/s - ctx: 12k/131k
```

For LLMs the line also shows the context in use: the prompt plus the tokens generated so far,
out of the model's context window. It appears as soon as a request starts, before the first
speed reading.

PolyStrata also shows the prompt-reading speed and its ETA (`reading prompt: 410 tok/s - eta: 0:12`).
For slow generation, turn on **Show generation speed as seconds per step / token** (General tab)
to read `3 sec/step` instead of `0.333 steps/s`.

## Logs

`state/logs/<service>.log` (tray → **Show log**) keeps only:

- when the service started and stopped (and its exit code), and its "listening on …" lines
- errors, with the whole traceback
- whether its model loads are gated. That is logged once, and again only when it changes: for
  example when the orchestrator was unreachable, or a model loaded without asking (a client
  talking to llama.cpp directly instead of through Open WebUI).

The full console output goes to `state/logs/raw/<service>.out`. That file is emptied each time
the service starts, and once it passes 16 MB. To write every line to the log again, for
debugging, turn on **Write the full console output of services to their logs** (General tab).

## Performance

![Performance → Requests](docs/images/performance_requests.png)

*Performance → Requests: what each service runs now, and the last 50 requests with their speed, time and context.*

The tools' own console output gives the speed, so this works without changes to the tools:

| Tool | Live speed | One request |
|---|---|---|
| llama.cpp | `print_timing` lines (`tg_3s`), if the build prints them | `eval time` / `total time` summary |
| PolyStrata | `[strata] thinking / answering: … tok/s` | `[strata] done: N tokens in S s` |
| ComfyUI | tqdm bar: steps/s and ETA | until `Prompt executed in …` |
| InvokeAI | tqdm bar: steps/s and ETA | until `TOTAL GRAPH EXECUTION TIME` |
| Forge Neo | tqdm bar: steps/s and ETA | until the job ends |

Context use comes from llama.cpp's `/slots` (so it also works for a llama-server the
orchestrator did not start) and from PolyStrata's output: the prompt size, the tokens generated,
and `the model is now … (context N tokens)`, or the profile's `--max-context` until that line
appears.

A request's speed is the generation speed (not prompt reading), or for image tools the speed
of its longest progress bar (the sampler, not the VAE). Only services the orchestrator started
are measured, because it reads their console output. The history lasts until the orchestrator
quits.

### Timeline

![Timeline hover text](docs/images/timeline_hover.png)

*Hovering: every reading of the active service, its model and the file it is reading; idle services take one line.*


Performance → **Timeline** records the last five minutes, ten samples a second, and draws them
as a scrolling graph (1 s, 15 s, 1 min or 5 min shown). Each memory-managed service's phase is a
shaded region whose height is the service's value of the measure chosen as the vertical axis;
several services stack. A dashed line is the whole-system reading, so the space between the
regions and the line is what other programs use. A lane under the graph shows each service's
phase even where its value is zero. **Pause** freezes the graph (recording goes on), and hovering
shows every reading at that moment.

| Phase | When |
|---|---|
| Waiting for VRAM | the service asked for memory and is queued |
| Unloading | the orchestrator asked it to free its VRAM |
| Loading from disk | busy or granted a load, and its processes read more than 32 MB/s from disk |
| Weights → VRAM | its VRAM grows faster than 192 MB/s, or a granted load copies over PCIe |
| Loading model | granted memory for a load that has not shown up in VRAM yet |
| Reading prompt / Generating | the tool reports a speed (see the table above) |
| Working | busy, without a speed reading |

Hatching over Reading prompt, Generating or Working means the service is also reading from disk
(for example PolyStrata streaming experts from the SSD) or the GPU is receiving more than
512 MB/s over PCIe (offloaded weights streamed in for each step or prompt batch).

| Measure | Per service from | Whole system from |
|---|---|---|
| GPU compute, GPU memory bandwidth | NVML per-process samples | NVML utilization |
| VRAM (size) | NVML per-process memory | NVML memory in use |
| PCIe host → GPU, GPU → host | shared among active services | NVML PCIe throughput |
| CPU compute, System RAM (size), Disk read | psutil, summed over the process tree | psutil (whole disks only, so LUKS and partitions do not count reads twice) |
| GPU power | shared among active services | NVML power draw |

![Timeline with VRAM as the vertical axis](docs/images/timeline_vram.png)

*VRAM as the vertical axis: llama.cpp's model, then ComfyUI's growing while its weights move onto the GPU. The dashed line is all VRAM in use.*

NVML averages utilization over up to a second, so the 1 s view shows when something happens
more than how much. Recording takes about 3% of one CPU core and runs in the background, so the
history is there when you open the tab.

The mouse wheel zooms (changes the time shown); zooming the live graph makes that the time
scale, while zooming a paused graph keeps the moment under the pointer in place. A horizontal
wheel, or Ctrl + wheel, moves back and forth through the recorded time (pausing the graph). While
paused, the grid stays still, the time labels count on, and the Pause button reads **Continue**;
continuing returns to the time scale you picked. If the five minutes of history fill up while the
graph is paused, recording stops instead of dropping the oldest samples you may be looking at
("recording stopped" shows in the corner); **Continue** starts it again and lets the old samples
go. Closing Settings also lets recording go on.

Hovering lists the services in their usual order. An idle one is a single line with the VRAM it
holds; one that is doing anything shows each reading on its own line, the one on the vertical
axis in bold, with details indented beneath it: the model and speed, what a waiting service asked for, how fast VRAM grows,
and while a service reads from disk, which large files it has open and how far it has read them
(from `/proc/<pid>/fd` and `fdinfo`; memory-mapped model files are listed from `/proc/<pid>/maps`).
Hovering a colour in the key explains that phase, and the **Whole system** entry says how the
chosen measure is taken.
The ⓘ icon left of **Vertical axis** sums up how to read the graph.

**Capture single request** waits for the next request: from when a memory-managed service starts
loading or working until every one has been idle for 0.5 s (shorter idle moments, such as
between workflow nodes, count as the same request). While it runs, the time shown widens as
needed to keep its start in view; when it ends, the graph pauses 0.5 s later with the whole
request on screen. Continue goes back to your time scale and waits for the next request; click
the button again to turn it off.

### CUDA profiler

![CUDA profiler](docs/images/timeline_profiler.png)

*The CUDA profiler open on a llama.cpp request: kernels by GPU time, and under argmax_f32 the idle gaps that follow it every token (the CPU picking the next token). Red [ ] marks the recorded stretch; the dots on the CUDA lane are its events.*


Under the timeline, the **CUDA profiler** section (click the arrow next to its title to open or
close it; while open, the colour key is hidden and the graph takes half its usual height to make
room for the results) records what a service runs on the GPU, with
[Nsight Systems](https://developer.nvidia.com/nsight-systems) (`nsys`, which comes with the CUDA
toolkit). It needs no extra permissions.

1. Pick the service and press **Restart under profiler**. `nsys` cannot attach to a running
   process, so the service restarts under `nsys launch`, which loads the CUDA tracing hooks but
   records nothing yet. It runs a few percent slower while hooked. Child processes are traced
   too (llama-server's per-model processes, PolyStrata's engine).
2. Press **Record**, run your request, then press **Stop**. Or tick **Auto record**: it starts
   recording when the service starts working on a request and stops once it has been idle for
   half a second (requests are found as **Capture single request** finds them, but only this
   service's). It stays on for the next request, and each recording replaces the last. `nsys`
   takes about half a second to start, so the very start of a request is not recorded. Reading
   the capture takes a few seconds, longer for a long one.
3. The table lists:
   - **Kernels**: one row per kernel, with launches, GPU time, its share of all GPU time, the
     average and longest launch, and how often (and for how long) the GPU went idle right after
     it. Open a kernel's row to see its events: its first launch in the capture, and each GPU idle
     gap of 2 ms or more that followed it. Gaps that keep following the same kernel point at
     CPU-side work at that step (sampling, a CPU layer, waiting for the disk).
   - **Memory copies**: one row per direction (host → GPU and so on), with bytes, time and
     bandwidth; beneath it, its copy bursts of 32 MB or more and the idle gaps that followed a
     copy.
   - **Allocations** of 64 MB or more, and **Other events** (gaps after a memset), when there are
     any.
   - How long the host waited for the GPU in total.

Red `[ ]` marks on the bar under the graph show where the CUDA trace starts and ends (blue ones
do the same for GPU counter recordings). The events are also dots on a **CUDA** lane under the graph. Clicking an event row pauses the
graph on it, zoomed in; clicking a kernel row marks each of its launches on the lane; clicking a
dot selects its row. **Open in Nsight Systems** opens the full capture in `nsys-ui`, and **Clear** empties the table and the
CUDA lane (the files stay). Press
**Restart without profiler** when you are done.

Only the latest capture of each service is kept, in `state/profiles/` (an `.nsys-rep` and its
SQLite export). Profiling covers services the orchestrator starts; one started elsewhere cannot be
restarted under `nsys`. Only one service records at a time.

### GPU counters (root helper)

![GPU counters on the timeline](docs/images/timeline_counters.png)

*Tensor cores active, from a GPU counter recording (blue [ ]): the line is the average per pixel, the band the lowest to highest of the 1000 samples a second.*


The **GPU counters** row in the same section records the GPU's own hardware counters for the whole
card, 1000 times a second: SMs active, SM instruction issue, tensor cores active, warps in flight
(occupancy) and unused warp slots, VRAM read and write bandwidth, PCIe traffic both ways, copy
engines, the graphics/compute engine, and the GPU clock. Once a recording holds them, they show up as extra choices under
**Vertical axis** (drawn as the average per pixel column, in a band from the lowest to the highest
sample) and in the hover text, for the time they were recorded.

The NVIDIA driver lets only root read these counters, so they come from a small helper,
`helpers/gpu_counters_helper.py`, and nothing else in the project runs as root:

- **Start helper…** runs it through `pkexec` (one password prompt). It runs as root until **Stop
  helper**, or until the orchestrator quits.
- It records only when told to: **Record** / **Stop**, or **Auto record**, which starts when any
  service starts working on a request and stops once all have been idle for half a second (the
  way **Capture single request** finds requests). The counters cover the whole GPU, so other
  programs' work shows too.
- What the helper does: it reads `start`, `stop` or `quit` from the pipe the orchestrator started it
  with (no network port or socket), and runs one Nsight Systems session collecting GPU metrics
  only, around `sleep infinity` run as you. It finds the user from pkexec (`PKEXEC_UID`), runs
  only an `nsys` owned and writable only by root, writes recordings into its own private directory
  and hands each one to you as a file you own, stops a recording on its own after 15 minutes,
  and deletes everything when it exits. It is standard-library Python started as
  `/usr/bin/python3 -I`, so no packages from your user account load into it.
- Which instructions inside a kernel take the time (Nsight Compute) is not available this way:
  the driver checks the profiled program's own permission, so it needs the system-wide setting
  `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/` and a reboot.

## Settings tabs

| | |
|---|---|
| ![General](docs/images/settings_general.png) | ![Services](docs/images/settings_services.png) |
| *General* | *Services* |
| ![llama.cpp presets](docs/images/presets_llama.png) | ![Strata presets](docs/images/presets_strata.png) |
| *llama.cpp presets* | *Strata presets* |
| ![GPU processes](docs/images/gpu_processes.png) | ![Performance → Requests](docs/images/performance_requests.png) |
| *GPU processes* | *Performance → Requests* |

In every table, double-click a cell to open its text read-only: move the cursor through text that
does not fit, select it and copy it (Escape, Enter or clicking elsewhere closes it; a table that
refreshes on its own waits while a cell is open). Right-click a cell for **Copy value** and **Copy
row as JSON** (the row as `{column title: text}`).

- **General** and **Services**: global options (launch on login, stopping services on quit,
  compositor switching, speed as seconds per step, full console logs, VRAM safety margin,
  line-skipping limit, stop warning, API port, GPU index) and each service's command, working directory,
  URL, environment, idle timeout, autostart and on-demand address.
- **llama.cpp presets**: the `[*]` defaults, plus every model found in `--models-dir` (by file
  name only; the files are not opened). Select a model to write its overrides; a bold name
  has overrides. **Preview override** shows the defaults the model inherits in gray beneath
  its own settings; saving, typing, or selecting another model hides them again. Saving
  makes a running llama-server re-read the file (`GET /models?reload=1`). A loaded model
  whose settings changed is unloaded. A model whose files are gone is listed as
  "(not installed)"; **Remove model config** deletes its section from the file right away.
- **Strata presets** (shown when a PolyStrata service exists): the same layout for PolyStrata's
  `strata-*.json` profiles. Selecting a model shows the settings already in its profile
  (engine flags such as `--tail-skip = 6`, and keys such as `sampling.temperature = 0.6`;
  paths and setup's own keys are left out, and Preview lists them in gray). Edit the lines and
  save to change the profile; deleting a line removes that setting. `--flag` on its own is a
  flag that takes no value, and `!key` / `!--flag` removes one. The **Defaults** (stored in
  `strata-presets.ini`) go into every profile that does not set that key itself. A profile's own
  value always wins, and deleting a model's line makes it use the default. Saving writes every
  profile (keeping the previous file as `.json.bak`), and the orchestrator writes the defaults
  again whenever it starts PolyStrata. PolyStrata uses a change the next time it switches to
  that model, or after it restarts.
- **Autocomplete** (both presets tabs): press Tab in an editor to list the settings that fit at the
  cursor. Typing filters the list (any part of the name), the arrow keys move through it, and Tab
  or Enter completes the name, adding ` = ` and then listing the allowed values where the program
  documents them. llama.cpp's options come from `llama-server --help`, and each PolyStrata
  profile's engine flags from its engine's `--help`, so the lists follow updates. PolyStrata's
  profile keys come from its documented settings (`serve/runconfig.py`) plus the keys already
  in your profiles. The ⓘ under the Strata model editor lists the keys PolyStrata reads that
  will not complete, as a best-effort guess from its source code.
- **GPU processes**: every process holding VRAM, including ones the orchestrator did not
  start. **Kill (nice)** sends SIGTERM and **Kill (force)** sends SIGKILL, both after a
  confirmation. A process that belongs to a managed service stops that whole service through
  the orchestrator, so the stop is not reported as a crash.
- **Performance** has two subtabs. **Requests**: under **Now**, each service with a model loaded or a job running: the model,
  the VRAM its processes hold, the system RAM they use (offloaded weights, caches and
  memory-mapped model files count here), the context in use for LLMs (`12k/131k`), the current
  speed and the ETA. Under it, the last 50 requests: when each finished, the service, the model,
  the speed, the total time, the number of tokens or steps, and the context at the end of
  the request. **Timeline**: the scrolling graph described under [Timeline](#timeline), and the
  [CUDA profiler](#cuda-profiler) below it.

## Development

```bash
uv sync --python 3.13
uv run pytest
```

The scheduler (`vram_orchestrator/scheduler.py`) is pure logic with no I/O, so most of the
queueing rules are covered by unit tests without a GPU.

After changing the UI, render the screenshots again (no GPU or running services needed; the
data is made up, so nothing from your machine ends up in them):

```bash
QT_QPA_PLATFORM=offscreen uv run python docs/make_screenshots.py
```

## Adding a new tool

A tool that only needs start, stop or start-on-demand needs no code: add it in
**Settings → Services** with the type **Generic**.

For a tool whose model loads should be gated, such as another image generator or LLM server,
the project needs a new service kind, an adapter and a plugin. To have an AI coding agent
(Claude Code, Codex, Cursor and so on) do this, point it at
[`ADDING_A_TOOL.md`](ADDING_A_TOOL.md), which walks it through the steps, rules and tests. For
example:

> Read ADDING_A_TOOL.md and add support for **SwarmUI**. It is installed at
> `~/ai_tools/SwarmUI` and its API runs on `http://127.0.0.1:7801`.

Tell the agent:

- **Which tool** it is, and a link to its repository or docs if it is not well known
- **Where it is installed** and which Python environment or venv it runs in
- **Its URL and port**, and the command you use to start it
- **Anything you already know**, such as the function that loads models, or whether it has an
  API to unload them or cancel a job

The agent should finish by telling you how to add the service in Settings → Services and how
to check that loads are gated (the tool's log shows "gating model loads", and
`curl 127.0.0.1:9555/v1/status` lists the service).
