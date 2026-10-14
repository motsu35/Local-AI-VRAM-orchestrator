# VRAM Orchestrator

Tray app that lets llama.cpp, ComfyUI, InvokeAI and Forge Neo share one GPU, and starts or
stops every tool in the stack in place of the separate run scripts.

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

## Files

| Path | What |
|---|---|
| `run_orchestrator.sh` | Launcher (also used by the start-menu entry) |
| `config.toml` | Settings and services. Created on first run; edit via the tray **Settings…** |
| `llama-presets.ini` | llama-server model presets (context size, KV cache type, sampling); edit in Settings → llama.cpp presets |
| `state/` | Orchestrator log, per-service logs, measured llama.cpp model sizes |
| `plugins/` | ComfyUI / InvokeAI / Forge plugins, Open WebUI filter, `install_plugins.sh` |

## Setup

```bash
uv sync --python 3.13                 # once
plugins/install_plugins.sh            # symlink plugins into the Stability Matrix packages
```

Open WebUI: Admin Panel → Functions → Import `plugins/openwebui/vram_orchestrator_filter.py`,
enable it, and make it Global.

llama.cpp runs in router mode (`--models-dir _llm_models --models-max 1`). Open WebUI's
connection stays `http://<host>:8081/v1`, and the model dropdown lists every model in the
folder. Each `.gguf` directly in `_llm_models/` is one model, and **each subfolder counts as
exactly one model** (plus an optional `mmproj`). Keep the context size fixed in
`llama-presets.ini` so the memory estimate stays accurate. After a model's first load,
its measured size replaces the estimate.

## On-demand services (Playwright)

A service with **Start on demand at** set (`listen` in `config.toml`) is socket-activated.
The orchestrator listens on that address (Playwright: `:3000` websocket, `:8931` MCP). The
first connection starts the service on its internal port (`url`: 13000 / 18931), and
traffic is forwarded both ways. The service is stopped after `idle_timeout` seconds without
traffic (5 min by default). Clients keep using the old ports, so Open WebUI needs no
changes. A cold start takes about a second because npx serves from its cache.

## Tray menu

Each service has Start / Stop (SIGTERM; Force stop appears only if it hangs), Unload model
(after the current job), Force unload now, and Force load. For llama.cpp, Force load picks a
model. For the image tools, the next load jumps the queue. Settings has the launch-on-login
toggle (off by default).

## Settings tabs

- **llama.cpp presets**: the `[*]` defaults, plus every model found in `--models-dir` (by file
  name only; the files are not opened). Select a model to write its overrides; a bold name
  has overrides. **Preview override** shows the defaults the model inherits in gray beneath
  its own settings; saving, typing, or selecting another model hides them again. Saving
  makes a running llama-server re-read the file (`GET /models?reload=1`). A loaded model
  whose settings changed is unloaded.
- **GPU processes**: every process holding VRAM, including ones the orchestrator did not
  start. **Kill (nice)** sends SIGTERM and **Kill (force)** sends SIGKILL, both after a
  confirmation. A process that belongs to a managed service stops that whole service through
  the orchestrator, so the stop is not reported as a crash.
