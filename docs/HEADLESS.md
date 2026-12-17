# Headless: an orchestrator on another machine

The orchestrator can run without a GUI, for example on a VM with its own GPU, and be shown and
controlled from the tray app on your desktop. Each machine has its own orchestrator: a desktop
instance manages the desktop's GPU and tools, a headless one the VM's. Requests stay on their
machine: Open WebUI on the VM talks to llama.cpp on the VM, Open WebUI on the desktop to llama.cpp
on the desktop. (A tool on one machine gated by the orchestrator of another is not supported.)

The tray app for the VM is the same one as for the desktop: it always talks to its orchestrator
through the [control API](HOW_IT_WORKS.md#control-api), in the same process on a desktop and over
SSH here.

```
 desktop                                         VM (its own GPU)
 ┌──────────────────────────────┐   ssh -L      ┌───────────────────────────────────┐
 │ run_orchestrator.sh          │══════════════▶│ run_orchestrator.sh --headless    │
 │   --remote you@vm            │  Unix socket  │   (systemd user service)          │
 │ tray + Settings for the VM   │   (key only)  │   control API: $XDG_RUNTIME_DIR/  │
 └──────────────────────────────┘               │     vram-orchestrator.sock (0600) │
                                                │   plugin API: 127.0.0.1:9555      │
                                                │   services: llama.cpp, ComfyUI …  │
                                                └───────────────────────────────────┘
```

## On the VM

Install as on a desktop (`uv sync --python 3.13`, `plugins/install_plugins.sh`, see the README),
then:

```bash
helpers/install_headless_service.sh
```

This writes `~/.config/systemd/user/vram-orchestrator.service` (running
`run_orchestrator.sh --headless` with your shell's `PATH`), enables and starts it, and turns on
lingering so it starts at boot and keeps running when you log out (if that needs root, it prints
`sudo loginctl enable-linger $USER`). `--remove` takes it out again.

- Logs: `journalctl --user -u vram-orchestrator -f` and `state/orchestrator.log`.
- The first start copies `config.example.toml` to `config.toml`; edit it from the desktop (below) or by hand
  (a hand edit applies by itself, a second after it is saved).
- Its services stop when it stops: they run under its systemd service. "Stop all services when
  quitting" does not apply.
- Without systemd: `./run_orchestrator.sh --headless` in a terminal or tmux does the same.
- To uninstall: `./run_orchestrator.sh --headless --uninstall` stops and removes the systemd service
  (see [Installing → Uninstalling](INSTALL.md#uninstalling)).

### The gate on the VM

The plugins on the VM ask the VM's orchestrator before a model loads, at its plugin API
(`127.0.0.1:9555`; the services it starts are told where it is, `VRAM_ORCH_URL`). The Open WebUI
filter is set by hand, in its valves:

- Open WebUI running on the VM itself (started by the orchestrator, or `uvx`/`pip`):
  `http://127.0.0.1:9555`, the default.
- Open WebUI in a container: `127.0.0.1` is the container, not the VM. Set the orchestrator's API
  host (Settings → General, `api_host`) to an address the container reaches (the Docker bridge,
  `172.17.0.1`, or `0.0.0.0`; the API then answers that network, so keep it behind a firewall),
  and the filter's URL to it (`http://host.docker.internal:9555` with
  `--add-host=host.docker.internal:host-gateway`).

Simpler for llama.cpp: turn on its [VRAM gate proxy](SERVICES.md#vram-gate-proxy) on an address
Open WebUI reaches (e.g. `0.0.0.0:8082`, behind a firewall) and point Open WebUI's connection at
it. No filter, and no plugin API to open up.

A request that cannot be gated is said, never silent: the chat shows **VRAM Orchestrator not
reachable at ...** or **could not gate this request: ...** (filter 0.3.0 and later: paste it into
Open WebUI again after updating), and the orchestrator notifies the tray when it cannot ask a tool
which models it serves (down, or refusing it: an API key, see
[Services → API keys](SERVICES.md#api-keys)). When gating works, the service's log says **model
loads are gated** and the Performance timeline shows the unloads it makes room with.

## On the desktop

```bash
./run_orchestrator.sh --remote you@vm
```

A second tray icon appears for the VM, next to the desktop's own (each is its own process; quit
one and the other stays). Its menu starts with **On you@vm**, and **Quit** leaves the VM's
orchestrator and services running. `--remote` takes anything `ssh` does, including a `Host` alias
from `~/.ssh/config`.

The connection is SSH with your key, and nothing else:

- `ssh` runs with `BatchMode=yes` and password / keyboard-interactive login turned off. It never
  asks for a password; the key must be in `~/.ssh` or your ssh-agent. Check with `ssh you@vm true`.
- An unknown host key is refused: log in with plain `ssh` once to accept it.
- The orchestrator's control API is a Unix socket only you can open (0600, in your
  `/run/user/<uid>`); nothing listens on the network. The desktop finds it over SSH, then forwards
  it with `ssh -N -L` to a 0600 socket in its own `/run/user/<uid>/vram-orchestrator-remote/`.
- If the connection drops, the tray says "not connected, retrying…" and reconnects by itself.
- `--remote-socket PATH` gives the socket's path on the VM if it is somewhere else
  (`VRAM_ORCH_SOCKET` there).

### What works remotely

Everything that is about the VM: the tray's service menu (start, stop, restart, unload, force load,
Show log, which opens the Logs tab, or your log viewer with a copy of the log), Settings → General /
Services (saved to the VM's
`config.toml` and applied at once), llama.cpp / Strata presets (with Model info, hover help,
unknown-key marking and benchmarks, all run on the VM), GPU processes, Performance (requests,
timeline, bottleneck, CUDA trace, benchmarks), Logs (read from the VM a piece at a time).

**Open in browser** opens the service's address with the VM's host name in place of 127.0.0.1;
the service must listen on the VM's network address for that to load.

### The worker itself

At the bottom left of Settings, **Reload worker process** restarts the orchestrator on the VM (its
services stop and start again as set; the tray reconnects by itself), and **Stop worker process**
stops it and its services. After a stop, only a reboot of the VM, or
`systemctl --user start vram-orchestrator.service` there, starts it again; Settings asks first.
Without systemd, a reload starts the worker again in its own place, and a stop ends it.

Give the remote orchestrator its own **Tray icon** (Settings → General), a cloud or a server for
example, so its icon is not mistaken for the desktop's.

### Desktop only

These are grayed out, with a tooltip saying why:

- Start VRAM Orchestrator when I log in (the systemd service does that on the VM)
- Stop all services when quitting the orchestrator (always, for a headless one)
- Compositing GPU switching (no desktop to composite)
- GPU counters (the helper asks for root through polkit on a desktop)
- Open in Nsight Systems (the capture is on the VM: open it there with `nsys-ui`)

## Running both on one machine, and tests

`VRAM_ORCH_CONFIG`, `VRAM_ORCH_STATE` and `VRAM_ORCH_SOCKET` point an instance at another
`config.toml` (with the presets files next to it), `state/` folder and control socket. A headless instance and a desktop one on the
same machine would manage the same GPU and fight over it; keep them on separate machines.
