# How it works

## The queue

- Before a tool moves a model into VRAM, its plugin asks the orchestrator
  (`POST /v1/request` on `127.0.0.1:9555`) and waits until the request is granted.
- Requests are served first come, first served. A smaller request may skip the line if it fits
  in free VRAM right now. Once the first request in line is forced, or has waited "Stop
  line-skipping after" seconds (30 by default), nothing may skip ahead of it.
- When the first request in line does not fit, other services are asked to unload, idle ones
  first. A normal unload waits for the current job (prompt, image, video) to finish.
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
| llama.cpp | Through the Open WebUI filter; llama-server runs in router mode |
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

A second API, for a GUI on another machine (see [Headless](HEADLESS.md)): HTTP on a Unix socket,
`$XDG_RUNTIME_DIR/vram-orchestrator.sock` (0600; else `/tmp/vram-orchestrator-<uid>/control.sock`
in a 0700 folder; `VRAM_ORCH_SOCKET` overrides). It is only opened by a headless orchestrator. One
route, `POST /rpc {"method", "args"}`, answers `{"result"}` or `{"error"}` with the server's
monotonic clock (`now`), so the GUI shows the server's timestamps on its own clock. The GUI polls
a `snapshot` four times a second (status, new timeline samples, processes, profiler) and calls
the rest: service actions, config, presets stores, logs, GGUF headers, benchmarks. Values are JSON;
dataclasses travel by name from a fixed list (`control.register`), never pickled. Reaching the
socket from another machine takes an SSH login as its user.

## Logs

`state/logs/<service>.log` (tray → **Show log**) keeps only:

- when the service started and stopped (and its exit code), and its "listening on …" lines
- errors, with the whole traceback
- whether its model loads are gated: logged once, and again only when that changes, for example
  when the orchestrator was unreachable or a model loaded without asking

The full console output goes to `state/logs/raw/<service>.out`, emptied each time the service
starts and once it passes 16 MB. **Write the full console output of services to their logs**
(General tab) writes every line to the log again, for debugging.

## Files

| Path | What |
|---|---|
| `run_orchestrator.sh` | Launcher (also used by the start-menu entry) |
| `config.toml` | This machine's settings and services, copied from `config.example.toml` on first start; edit via **Settings…** (not in git) |
| `config.example.toml` | The example setup, for the folder layout in the README (paths use `${VRAM_ORCH_ROOT}` / `${VRAM_ORCH_APP}`) |
| `llama-presets.ini` | llama-server model presets, copied from `llama-presets.example.ini` on first start; edit in Settings → llama.cpp presets (not in git) |
| `strata-presets.ini` | Defaults for PolyStrata's profiles, copied from `strata-presets.example.ini` on first start; edit in Settings → Strata presets (not in git) |
| `state/` | Logs, raw console output, measured model sizes, profiler captures; readable only by you (not in git) |
| `plugins/` | Tool plugins, the PolyStrata launcher, the Open WebUI filter, `install_plugins.sh` |
| `vram_orchestrator/` | The tray app: scheduler, GPU monitor, process manager, adapters, API, GUI |
| `helpers/` | The GPU counter helper (the only code that runs as root) and its install script (see [Profiling](PROFILING.md#gpu-counters)); the headless systemd unit and its install script (see [Headless](HEADLESS.md)) |
| `tests/` | pytest suite |
| `docs/` | This documentation, its screenshots and `make_screenshots.py` |
| `ADDING_A_TOOL.md` | Guide for an AI agent adding support for a new tool |
