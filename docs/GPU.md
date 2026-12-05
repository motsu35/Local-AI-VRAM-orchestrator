# GPU memory

## GPU processes

![GPU processes](images/gpu_processes.png)

**Settings → GPU processes** lists every process holding VRAM, including ones the orchestrator did
not start: the desktop, a browser, a game, a tool started elsewhere. Each row has the process, the
service it belongs to (if any), its user, whether it uses the GPU for compute or graphics, its VRAM
and its command line. The bar above shows the card's use, and the line below how much of it the
processes hold and how much the driver and others do.

**Kill (nice)** asks a process to exit (SIGTERM), **Kill (force)** ends it (SIGKILL); a managed
service is stopped through the orchestrator instead, and ending a desktop process (KWin, Plasma,
Xwayland) warns that it may log you out.

Where the VRAM goes, and what to do about it:

- **A service holds memory without a model** (`· 0.4 GB, no model` in the tray): its CUDA context.
  Only stopping the process frees it; set the service to
  [start on demand](SERVICES.md#start-on-demand) so it is stopped when idle.
- **The desktop** (KWin, Plasma, browsers with GPU acceleration) holds VRAM on the card it composites
  on. With an integrated GPU, the compositor can move there: see below.
- **Something else** you no longer need: end it here.

## Compositing GPU

On KDE Plasma with kwin-gpuswitch installed (`kwin-gpu` on `PATH`), the tray
menu shows which GPU KWin composites on; hover over it to switch. Compositing on the integrated GPU
frees the VRAM that KWin holds on the discrete card.

To switch automatically, turn on **Auto switch compositing GPU** (General tab), then tick **Auto
switch to integrated GPU when started** for each service that should trigger it (Services tab):

- When the first of those services starts, compositing moves to the integrated GPU, even if the
  service loads no model. It moves back once all of them have stopped.
- Only those changes trigger a switch: starting the orchestrator, or a manual switch, leaves the
  current GPU alone. Turning the General option off disables automatic switching without clearing
  the per-service boxes.
- Quitting leaves the compositing GPU as it is. To move it back to the discrete GPU when quitting
  stops those services, tick **Auto switch to dedicated GPU on VRAM Orchestrator exit**.

This is for a desktop: a [headless](HEADLESS.md) orchestrator shows these options grayed out.
