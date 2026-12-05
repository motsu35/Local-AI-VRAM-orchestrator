# Service options

## Start on demand

A service with **Start on demand at** set (`listen` in `config.toml`) is socket-activated. The
orchestrator listens on that address (`127.0.0.1:3000`, or just `3000`, for this machine only;
`0.0.0.0:3000` for every machine that can reach it); the first connection starts the service on
its internal port (`url`), and traffic is forwarded both ways. It is stopped after `idle_timeout` seconds
without traffic. Clients keep using the old ports. This works for any TCP protocol, including
HTTP, websockets and MCP.

Example, Playwright: the orchestrator listens on `:3000` (websocket) and `:8931` (MCP) and starts
it on 13000 / 18931. A cold start takes about a second, since npx serves from its cache.

For a memory-managed tool this is also the only way to free the CUDA context it keeps after
unloading (ComfyUI about 0.4 GB), at the cost of its start-up time on the next use.

## Compositing GPU

With kwin-gpuswitch installed (`kwin-gpu` on `PATH`), the tray menu shows
which GPU KWin composites on; hover over it to switch. Compositing on the integrated GPU frees the
VRAM that KWin holds on the discrete card.

To switch automatically, turn on **Auto switch compositing GPU** (General tab), then tick **Auto
switch to integrated GPU when started** for each service that should trigger it:

- When the first of those services starts, compositing moves to the integrated GPU, even if the
  service loads no model. It moves back once all of them have stopped.
- Only those changes trigger a switch: starting the orchestrator, or a manual switch, leaves the
  current GPU alone. Turning the General option off disables automatic switching without clearing
  the per-service boxes.
- Quitting leaves the compositing GPU as it is. To move it back to the discrete GPU when quitting
  stops those services, tick **Auto switch to dedicated GPU on VRAM Orchestrator exit**.
