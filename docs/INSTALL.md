# Installing

## Requirements

Linux with an NVIDIA GPU and driver, Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), and a
desktop with a system tray (or none: see [Headless](HEADLESS.md)). Optional: Nsight Systems
(`nsys`, part of the CUDA toolkit) for the [CUDA profiler](PROFILING.md), and
[kwin-gpuswitch](GPU.md#compositing-gpu) for compositing GPU switching on KDE.

## Install

```bash
uv sync --python 3.13          # install dependencies
plugins/install_plugins.sh     # install the plugins into your tools (asks which and where)
./run_orchestrator.sh          # start the tray app
```

1. **Plugins.** `install_plugins.sh` asks which tools you have (↑/↓ to move, Space to tick, Enter to
   go on), then each one's folder (Tab completes; it offers the Stability Matrix folders when it
   finds them, and your last answers on a re-run). It links the ComfyUI, InvokeAI and Forge plugins
   into them and says whether PolyStrata is started through its launcher. Last, it prints the Open
   WebUI filter: paste it into Admin Panel → Functions → Create, save, turn it on and set it to
   Global. If your llama.cpp / PolyStrata service IDs or the API port differ from the filter's
   defaults, it says which of the filter's Valves to change. `--uninstall` removes the links again.
2. **Services.** Open **Settings…** from the tray menu and check your services (command, folder,
   URL); see [Services and settings](SERVICES.md).
3. **PolyStrata** is started through `plugins/polystrata/launch.py` (see [PolyStrata](POLYSTRATA.md)).
4. Optional, for the GPU counters: `sudo helpers/install_gpu_counters_helper.sh` installs the helper
   that reads them as root (see [Profiling](PROFILING.md#gpu-counters)).

Every service listens on 127.0.0.1 unless you change it.

## Configuration files

On first start, each of this machine's files that does not exist yet is copied from its example.
Your copies stay out of git.

| File | From | Edited in |
|---|---|---|
| `config.toml` | `config.example.toml` | Settings → General and Services |
| `llama-presets.ini` | `llama-presets.example.ini` | Settings → llama.cpp presets |
| `strata-presets.ini` | `strata-presets.example.ini` | Settings → Strata presets |

Paths in `config.toml` may use `~`, any environment variable, and two the orchestrator sets from
where it sits: `${VRAM_ORCH_APP}` (this project's folder) and `${VRAM_ORCH_ROOT}` (the folder two
above it). Set either in your environment to point it elsewhere. `VRAM_ORCH_CONFIG`,
`VRAM_ORCH_STATE` and `VRAM_ORCH_SOCKET` move `config.toml` (and the presets files, which sit next
to it), the `state/` folder and the control socket.

### Default folder layout

`config.example.toml` assumes this layout (the top folder can have any name and live anywhere):

```
ai_tools/                         ${VRAM_ORCH_ROOT}
├── functionals/
│   └── vram_orchestrator/        this project (${VRAM_ORCH_APP})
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
data in `~/.open-webui`). Point PolyStrata's `--config` at one of your profiles.

In this setup, [Stability Matrix](https://github.com/LykosAI/StabilityMatrix) installs and updates
ComfyUI, InvokeAI and Forge Neo, manages their extensions, and downloads models into
`sm/Data/Models`. **Do not launch the tools from Stability Matrix**: start them from the
orchestrator's tray menu. The orchestrator has to start a tool itself to read its console output
(speeds, logs), set its environment for the plugins, profile it and stop it cleanly. A tool started
elsewhere is only picked up by its port, without any of that.

Stability Matrix is not required. If you install and update the tools yourself, put them anywhere
and change the paths in **Settings → Services** (or in `config.toml`).

## Updating

With **Settings → General → Automatically check for new updates** ticked (off by default; it then never
looks), the orchestrator compares its folder with the main branch of the repository named below it, when
it starts and every hour. If main has a commit your copy does not, a notification says so once, the tray icon
turns into the blue update icon for a second every ten seconds, and a
yellow banner with **Apply update** appears there. A copy that is ahead of main has nothing to get.

**Apply update** pulls main and restarts the orchestrator; the services it started are shut down, and
those set to start with it start again. If a request is running or a model is loaded, it asks first:

- **Cancel update**
- **Automatically restart when free**: once no request is running or waiting and the idle models have
  unloaded. (A service that never unloads counts as free after five minutes without a request.) Nothing
  is pulled before then, and the banner's button calls it off.
- **Update now (yolo!)**

Your copy is only ever fast-forwarded: with commits of its own that main lacks, or local edits to files
the update changes, it is left as it is and the tab says why. New versions of the dependencies are
installed with uv. If they cannot be, or the new version does not start, the old one is put back and
goes on running.

Applying an update runs what is in that repository, so only name one you trust. For a
[headless](HEADLESS.md) orchestrator, this updates the copy on its machine; update the one on your
desktop as well.

## Uninstalling

```bash
./run_orchestrator.sh --uninstall              # on a desktop
./run_orchestrator.sh --headless --uninstall   # on a machine running it headless
```

Quit the orchestrator first (a headless one is stopped for you). The uninstaller:

1. Removes what the orchestrator put outside its folder: the headless systemd service, the
   start-menu and autostart entries, the GPU counter helper (asks for your password through sudo),
   its sockets and any benchmark test profiles.
2. Shows where each configured service (enabled or not) is still on disk, and offers to delete the
   ones you pick (↑/↓, Space, Enter). It never offers a folder that holds the orchestrator, another
   service's folder or your home folder, nor one outside your home folder.
3. For the tools you keep, offers to remove the orchestrator's plugins from them.
4. Tells you how it went, and to remove the orchestrator's own folder with `rm -r <folder>`.

## Development

```bash
uv sync --python 3.13
uv run pytest
QT_QPA_PLATFORM=offscreen uv run python docs/make_screenshots.py   # re-render the screenshots
```

The screenshots use made-up demo data, so nothing from your machine ends up in them. To support a
new tool, see [Adding a tool](../ADDING_A_TOOL.md); to add a benchmark, see
[the benchmarks' README](../vram_orchestrator/benchmarks/README.md).
