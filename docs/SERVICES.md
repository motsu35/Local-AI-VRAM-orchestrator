# Services and settings

## Tray menu

![Tray menu](images/tray_menu.png)

The tray icon's VRAM gauge fills as the card does (amber while a request waits for memory, green
with a model loaded). Its menu shows VRAM in use, any request waiting for memory, and every service
with its state and the VRAM it holds (`· 0.4 GB, no model` when it keeps memory without a model).
While a tool generates, a grey line under it shows its speed, ETA and context.

Each service's submenu has **Open in browser**, **Start** / **Restart** / **Stop** (**Force stop**
appears if it hangs), **Unload model** (after the current job), **Force unload**, **Force load**
(pick a model for llama.cpp and PolyStrata; for the image tools the next load jumps the queue) and
**Show log** (see [Logs](LOGS.md#show-log)).

## Services tab

![Services](images/settings_services.png)

Each service has:

| Setting | What |
|---|---|
| Name, ID | The ID is what the plugins and the Open WebUI filter use |
| Type | llama.cpp (router mode), PolyStrata, ComfyUI, InvokeAI, Forge / Forge Neo, or Generic (start, stop and logs only) |
| Command, Working directory, Environment | How it starts. `~`, `${VARIABLES}` and `${PATH}`-style values are expanded (see [Installing](INSTALL.md#configuration-files)). While you are not editing them they show expanded, in italics, as the orchestrator will use them (a remote one with its own variables); click into one to edit it as written |
| URL | Where its API answers; the orchestrator polls it. Where the tool listens is set in its Command (`--host`, `--port`); the URL gives the same port |
| Enable VRAM gate proxy, Port | llama.cpp and PolyStrata; see [VRAM gate proxy](#vram-gate-proxy) |
| Start on demand at | See [below](#start-on-demand) |
| Idle timeout | Seconds without work before its model is unloaded (or, on demand, the service stopped) |
| Start together with the orchestrator | Autostart |
| Auto switch to integrated GPU when started | See [Compositing GPU](GPU.md#compositing-gpu) |

↑ / ↓ set the order in the tray menu. Any program can be a **Generic** service; a tool whose model
loads should be gated needs a plugin (see [Adding a tool](../ADDING_A_TOOL.md)).

Under the form, the help area says where the orchestrator listens for the service (its gate proxy,
its on-demand address: listening, not able to, or only once saved) and explains the harder fields.

**Save** applies the settings of every tab and leaves Settings open, saying **Settings saved
successfully** next to it. The button beside it reads **Close**, or **Cancel** while there are
changes that leaving would lose.

### API keys

A service started with an API key gets it on the orchestrator's own calls too (checking what it
is doing, loading and unloading models, re-reading presets, benchmarks). The key is read from the
service's settings the way the tool reads it, so there is nothing to set twice:

| Type | Where the key is found |
|---|---|
| llama.cpp | `--api-key` (the first of a comma-separated list), `--api-key-file`, `$LLAMA_API_KEY`, `$LLAMA_ARG_API_KEY_FILE` |
| PolyStrata | `--api-key`, `$STRATA_API_KEY`, or `api_key` in the profile it starts with (`--config`) |
| Forge | `--api-auth user:password` (sent as HTTP basic auth) |

Environment variables count whether they are set in the service's Environment or inherited by
the orchestrator. The key is only ever sent to that service; it is not logged, and a GUI on another
machine never receives it. ComfyUI and InvokeAI have no API keys of their own.

## General tab

![General](images/settings_general.png)

Start on login, stopping services on quit, [compositing GPU switching](GPU.md#compositing-gpu),
speed as seconds per step, full console logs, the **VRAM safety margin** (kept free on top of every
request), **Stop line-skipping after** and **Wait this long for follow-up requests before a model
switch** (see [the queue](HOW_IT_WORKS.md#the-queue)), when to warn
about a service that does not stop, the plugin API's port, the GPU, and the
[log viewer](LOGS.md#show-log). Below the first line, **Track config changes** keeps the
[versions of your model configs](MODELS.md#config-history) and how fast each ran. Below the second,
**Tray icon** picks how this orchestrator looks in
the tray: a chip (the default), a cloud, a server, a monitor or a ring, each filling up as the GPU's
memory does. Running a local and a [remote](HEADLESS.md) orchestrator, give each its own. At the bottom
edge, **Automatically check for new updates** (off by default): see [Updating](INSTALL.md#updating).

A service that was already running when the orchestrator started (by hand, or by another
program) shows as running, and the tray's **Stop** stops it. Quitting, and the idle stop of a
service started on demand, only ever stop what the orchestrator started itself. A stop signals the
process it saw serving the service, after checking that it still is: never just whatever listens
on the port.

Changes to `config.toml` made outside Settings (by hand, or by another program) apply by
themselves, a second after the file is saved.

## Start on demand

A service with **Start on demand at** set (`listen` in `config.toml`) is socket-activated. The
orchestrator listens on that address (`127.0.0.1:3000`, or just `3000`, for this machine only;
`0.0.0.0:3000` for every machine that can reach it); the first connection starts the service on
its internal port (`url`), and traffic is forwarded both ways. It is stopped after `idle_timeout`
seconds without traffic. Clients keep using the old ports. This works for any TCP protocol,
including HTTP, websockets and MCP.

Example, Playwright: the orchestrator listens on `:3000` (websocket) and `:8931` (MCP) and starts
it on 13000 / 18931. A cold start takes about a second, since npx serves from its cache.

For a memory-managed tool this is also the only way to free the CUDA context it keeps after
unloading (ComfyUI about 0.4 GB), at the cost of its start-up time on the next use.

## VRAM gate proxy

llama.cpp's model loads are gated when the request that causes them asks the orchestrator first.
The Open WebUI filter does that for Open WebUI; the gate proxy does it for any client (PolyStrata
too, in place of [its launcher](POLYSTRATA.md#or-the-gate-proxy)). With
**Enable VRAM gate proxy** on and a port given, the orchestrator listens on that port and passes
every request on to the service's URL. A request that names a model (`"model"` in its JSON body,
as every OpenAI-style call and llama.cpp's own `/models/load` do) first waits until the model may
load, unloading other tools' models to make room; anything else goes straight through, and answers,
streamed ones too, come back as llama-server sends them.

Point your tools at the gate instead of llama-server: in Open WebUI, the connection
`http://127.0.0.1:<gate port>/v1` (API type Chat Completions). They need no plugin. A streamed chat
completion that has to wait is answered at once with why (**Waiting for GPU memory (queue position
1): …**, then **GPU memory ready, loading model**), as chunks with no choices whose `event` Open
WebUI shows as the message's status, as it does the filter's: kept apart from the message, never
sent to a model. Other clients skip such chunks; for them the request just takes longer. With the
gate, Open WebUI needs no filter for llama.cpp. A port alone listens on the URL's host; give
`host:port` for another address, e.g. `0.0.0.0:8082` for your network. With [Start on demand](#start-on-demand) as well, the gate
starts llama-server too. A request waits for as long as its client does; one whose client hangs
up while it waits is dropped, so no model loads for it. Each request is logged in
[Logs → Request logs](LOGS.md#request-logs). The tray shows a gated service's address as
`ALL:8082->8081`: where the gate listens, and the service's own port.

A client that talks to the service's own port is not gated. To gate every client without
reconfiguring them, give the service an internal port and the gate its old one: llama-server
`--host 127.0.0.1 --port 18081`, URL `http://127.0.0.1:18081`, gate `0.0.0.0:8081`. Clients keep
`:8081`, and nothing reaches llama-server past the gate.

ComfyUI, InvokeAI and Forge keep their plugins: their requests (`POST /prompt`, a queued job) name
no model and return before anything loads; the plugin gates the load itself, with its real size.

## Tables

In every table, double-click a cell to select and copy its text, and right-click for **Copy value**
or **Copy row as JSON**.
