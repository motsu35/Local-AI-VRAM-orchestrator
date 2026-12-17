# How it works

## The queue

- Before a tool moves a model into VRAM, its plugin asks the orchestrator
  (`POST /v1/request` on `127.0.0.1:9555`) and waits until the request is granted.
- Requests are served first come, first served. A smaller request may skip the line if it fits
  in free VRAM right now. Once the first request in line is forced, or has waited "Stop
  line-skipping after" seconds (30 by default), nothing may skip ahead of it.
- When the first request in line does not fit, other services are asked to unload, idle ones
  first. A normal unload waits for the current job (prompt, image, video) to finish.
- With **Wait this long for follow-up requests before a model switch** ticked (General tab; off by
  default, 30 s), that unload also waits until the service has gone that long without a request. A
  request in the meantime (an agent's next tool call) calls the unload off and is served with the
  model still loaded; the unload comes again once the service has been quiet that long. So two
  agents take turns at the end of their runs, not at every tool call. **Switch anyway after**
  (ticked, 5 minutes) is the longest the request in line waits for that, from when it asked; then
  the switch follows the service's current job, follow-ups or not. The request in line is told why
  it waits and for how long at most; the tray shows **unloads after its follow-up requests**. A
  forced request (tray **Force load**) does not wait.
- Each service unloads after its own idle timeout. A new request from a service cancels its own
  pending idle unload.
- If the orchestrator is not running, the plugins do nothing and the tools load normally.

## VRAM accounting

- VRAM per service is measured through NVML from the service's process tree. Estimates (GGUF
  headers, presets, the tools' own figures) only decide when to grant a request; after a model's
  first load its measured size replaces the estimate.
- A process keeps some VRAM after unloading everything it can: its CUDA context and library
  workspaces (ComfyUI about 0.4 GB). Only stopping the process frees it, so it counts as the
  service's overhead, not a model. The orchestrator learns it from the lowest usage once the
  process has used the GPU, and from what is left once an unload has settled (unchanged for 10 s
  on an idle service, up to 700 MB). To free it too, set the service to
  [start on demand](SERVICES.md#start-on-demand), so it is stopped when idle.
- A request larger than the card can ever give (PolyStrata asks for nearly all of it, since its
  expert cache fills whatever is free) is cut to what could be freed: the card, less the desktop
  and driver, less what other services keep however much they unload. The tool then sizes itself
  to what it gets.

## Plugins

| Tool | How it is gated |
|---|---|
| ComfyUI | Custom node that wraps `load_models_gpu` |
| Forge Neo | Extension that wraps the same `load_models_gpu` code |
| InvokeAI | Node pack that gates its model cache |
| llama.cpp | Through the orchestrator's [VRAM gate proxy](SERVICES.md#vram-gate-proxy) (any client), or the Open WebUI filter; llama-server runs in router mode |
| PolyStrata | `plugins/polystrata/launch.py` wraps its server, so every client is gated |
| Open WebUI | Filter function that gates chat requests to llama.cpp and PolyStrata |

## HTTP API

The API listens on `127.0.0.1:9555` and only the plugins call it, so it refuses anything that looks
like a web page: requests with an `Origin` header, POST bodies that are not `application/json`, and
(while on loopback) a `Host` header that is not `127.0.0.1` or `localhost`. Bodies are JSON objects
of at most 64 KB.

| Endpoint | Body | Purpose |
|---|---|---|
| `POST /v1/request` | `{service, model, bytes?}` | Ask to load. Returns `granted`, `wait` (with `retry_after` and `position`) or `unmanaged` |
| `POST /v1/loaded` | `{service}` | The granted load finished |
| `POST /v1/activity` | `{service}` | The service did some work (resets its idle timer) |
| `POST /v1/release` | `{service}` | The service is unloading on its own |
| `GET /v1/status` | | Full state, for debugging |

## Control API

The tray and Settings never touch the orchestrator directly: they always go through its control
API, so a desktop and a [headless](HEADLESS.md) orchestrator are shown by the same code.

- On a desktop the API is called in the same process. Every call and answer still passes through
  the JSON encoding, so what works on a desktop works over the network too.
- A headless orchestrator serves it as HTTP on a Unix socket,
  `$XDG_RUNTIME_DIR/vram-orchestrator.sock` (0600; else `/tmp/vram-orchestrator-<uid>/control.sock`
  in a 0700 folder; `VRAM_ORCH_SOCKET` overrides). Reaching it from another machine takes an SSH
  login as its user. One route, `POST /rpc {"method", "args"}`, answers `{"result"}` or
  `{"error"}` with the server's monotonic clock (`now`), so the GUI shows the server's timestamps
  on its own clock.

The GUI polls a `snapshot` four times a second (status, new timeline samples, processes, profiler,
GPU counters) and calls the rest: service actions, config, presets stores, model managers, logs, GGUF headers,
benchmarks. Only the calls marked as such in `control.py` can be made. Values are JSON; dataclasses
travel by name from a fixed list (`control.register`), never pickled. The orchestrator also says
which features it has (compositor switching, GPU counters, Nsight, worker restart), and the GUI
greys out the rest: a headless one has no desktop.

## Files changed outside the orchestrator

The orchestrator watches (with inotify) `config.toml`, each llama.cpp service's presets file and
`--models-dir` (and the model folders in it), and each PolyStrata service's profiles, its
`strata-presets.ini`, its models folder and the folders its models are in. About a second after something there
changes:

- `config.toml`: its settings apply, unless they are what already runs (a save from Settings). A file
  that cannot be read leaves the running settings in place and says so.
- llama.cpp's presets or models: a running llama-server re-reads them (`GET /models?reload=1`), so a
  new model can be requested at once.
- A changed model config is a new version in its [history](MODELS.md#config-history).
- The presets tabs show the change: they reload if nothing is being edited, and otherwise keep the
  edits and say that saving would overwrite what changed.

A [headless](HEADLESS.md) orchestrator does the same on its machine, and the GUI connected to it
follows.

## Logs

Each service's console output goes to `state/logs/raw/<service>.out`; a consolidated log of what
matters (start and stop, errors with tracebacks, gating changes) to `state/logs/<service>.log`.
Both are in the Logs tab: see [Logs](LOGS.md).

## Files

| Path | What |
|---|---|
| `run_orchestrator.sh` | Launcher: the tray app, `--headless`, `--remote USER@HOST`, `--uninstall` |
| `config.toml` | This machine's settings and services, copied from `config.example.toml` on first start; edit via **Settings…** (not in git) |
| `config.example.toml` | The example setup, for the folder layout in the README (paths use `${VRAM_ORCH_ROOT}` / `${VRAM_ORCH_APP}`) |
| `llama-presets.ini` | llama-server model presets, copied from `llama-presets.example.ini` on first start; edit in Settings → llama.cpp presets (not in git) |
| `strata-presets.ini` | Defaults for PolyStrata's profiles, copied from `strata-presets.example.ini` on first start; edit in Settings → Strata presets (not in git) |
| `state/` | Logs, raw console output, measured model sizes, the model configs' [history](MODELS.md#config-history), [benchmark](BENCHMARKS.md) results and builds, profiler captures, copies of a remote orchestrator's logs; readable only by you (not in git) |
| `plugins/` | Tool plugins, the PolyStrata launcher, the Open WebUI filter, `install_plugins.sh` (and its answers, `.install.conf`, not in git) |
| `vram_orchestrator/` | The app: scheduler, GPU monitor, process manager, adapters, APIs, GUI, uninstaller |
| `helpers/` | The GPU counter helper (the only code that runs as root) and its install script (see [Profiling](PROFILING.md#gpu-counters)); the headless systemd unit and its install script (see [Headless](HEADLESS.md)) |
| `tests/` | pytest suite |
| `docs/` | This documentation, its screenshots and `make_screenshots.py` |
| `ADDING_A_TOOL.md` | Guide for an AI agent adding support for a new tool |
| `vram_orchestrator/benchmarks/` | The [benchmarks](BENCHMARKS.md), one file or folder each, with a README and a guide for an AI agent adding one |
