# VRAM Orchestrator

A Linux tray app that lets several local AI tools share one NVIDIA GPU. It queues their model
loads, unloads idle models to make room, and starts or stops every tool in the stack, replacing
the separate run scripts.

It supports llama.cpp, PolyStrata, ComfyUI, InvokeAI, Forge Neo and Open WebUI out of the box,
and can run any other command as a generic service.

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
| `tests/` | pytest suite |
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

## Settings tabs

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
- **Performance**: under **Now**, each service with a model loaded or a job running: the model,
  the VRAM its processes hold, the system RAM they use (offloaded weights, caches and
  memory-mapped model files count here), the context in use for LLMs (`12k/131k`), the current
  speed and the ETA. Under it, the last 50 requests: when each finished, the service, the model,
  the speed, the total time, the number of tokens or steps, and the context at the end of
  the request.

## Development

```bash
uv sync --python 3.13
uv run pytest
```

The scheduler (`vram_orchestrator/scheduler.py`) is pure logic with no I/O, so most of the
queueing rules are covered by unit tests without a GPU.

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
