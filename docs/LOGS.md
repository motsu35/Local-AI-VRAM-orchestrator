# Logs

![Logs](images/logs.png)

**Settings → Logs** has two views: **Logs**, described here, and **[Network view](#network-view)**.

**Logs** has every log in one place: the orchestrator's own and each service's on the
left, and **All logs** at the bottom, every log merged by time with the service's name in front of
each line. The view follows the logs while the tab is open, reading only what is new (also for a
[headless](HEADLESS.md) orchestrator on another machine).

- **Consolidated logs** (the default) keep what matters from a tool's console output: when it
  started and stopped (and its exit code), its "listening on …" lines, errors with their whole
  traceback, and whether its model loads are gated (logged once, and again only when that changes,
  for example when the orchestrator was unreachable or a model loaded without asking).
- **Raw logs** shows a single tool's whole console output instead, as the tool wrote it.
- **Hide repeated lines** (on by default) shows a line that repeats the one above it (apart from its
  time) once, followed by how many times it came again.
- The **Show** checkboxes under the log show or hide each level: debug, info, warning, error,
  critical. The level comes from the tool's own words (`INFO`, `[WARNING]`, loguru's `WARNI`,
  llama.cpp's `W` / `E`, Python errors and warnings), and a traceback's lines keep its error's level.
  Warnings are orange, errors red.
- **Clear log** (right of the checkboxes) empties the service's log files, the consolidated log and
  the console output both. The files are emptied, never removed: a running tool writes its next
  line into the empty file. With **All logs** it reads **Clear all logs**, empties every service's
  logs and the orchestrator's own, and asks first.

## Network view

![Network view](images/network_view.png)

A live flowchart of every configured service: your tools on the left, the orchestrator's own listeners
in the middle (the [VRAM gate proxy](SERVICES.md#vram-gate-proxy) and the
[start on demand](SERVICES.md#start-on-demand) address), the service on the right. A service behind a
proxy has a second arrow, **directly**: the way past it.

Once a second, while it shows, what listens is read from the machine's sockets, not from the settings.
So an address is shown as it is bound (a service whose URL says `127.0.0.1` may listen on `0.0.0.0`,
open to your network), and it also shows a service started elsewhere, one that is disabled here but
runs, a port another program has taken, and a service that runs but does not listen where its URL says.

| Colour | What |
|---|---|
| Green | listening; an arrow: requests can go this way now, within this machine only (`127.0.0.1`) |
| Purple arrow | requests can go this way now from other machines too: the address is on a network interface |
| Orange | starting, or asleep until the first connection |
| Gray, dashed | not listening |
| Red | needs a look; the block says why |

An arrow is thicker while connections are open. So a service on `127.0.0.1` behind a gate on `0.0.0.0` has a
purple arrow to the gate and a green one from there to the service.

Hover a block for the process behind it and any other ports it listens on. For a
[headless](HEADLESS.md) orchestrator, it is that machine's network.

## Request logs

Below a line under **All logs**, **Request logs** lists the requests that came through the
[VRAM gate proxies](SERVICES.md#vram-gate-proxy), one line each:

```
[2026-12-09 14:02:11] Gate proxy (llama.cpp): From: 127.0.0.1	POST /v1/chat/completions	Qwen3-30B (waited 12 s)
```

the client's address, the API it called, the model it asked for and how long it waited for room
(or **client gave up after …** when it hung up first). By default each kind of request (client and
API) shows once, the first time it comes after the service started: which tools talk to it, and
how. A restart of the service, by the orchestrator or not, shows each kind once more. **Raw logs**
shows every request.

## Show log

**Show log** in a service's tray menu opens Settings on the Logs tab, showing that service's log.
To open logs in another program instead, pick it under **Settings → General → Log viewer**: a text
editor found on this desktop (any application that opens plain text), or **Custom** and the
program's path or command (the log file is added at the end). With a headless orchestrator, the
program gets a copy of the log.

## On disk

| File | What |
|---|---|
| `state/logs/<service>.log` | The consolidated log |
| `state/logs/raw/<service>.out` | The whole console output; emptied each time the service starts and once it passes 16 MB |
| `state/orchestrator.log` | The orchestrator's own log (rotated at 2 MB) |
| `state/logs/requests.log` | Request logs: the first request of each kind since the service started |
| `state/logs/raw/requests.out` | Request logs: every request (started over at 8 MB, the previous one kept as `.1`) |

**Write the full console output of services to their logs** (General tab) writes every line to the
consolidated log as well, for debugging.
