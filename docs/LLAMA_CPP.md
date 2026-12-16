# llama.cpp

llama.cpp runs in router mode (`--models-dir <folder> --models-max 1`). Open WebUI's connection
stays `http://<host>:8081/v1`, and its model dropdown lists every model in the folder.

- Each `.gguf` directly in the models folder is one model, and **each subfolder counts as exactly
  one model** (plus an optional `mmproj`). [Model management](MODELS.md) shows which models the router
  does not see, and can put the folder in order.
- Keep the context size fixed in `llama-presets.ini` so the memory estimate stays accurate. After a
  model's first load, its measured size replaces the estimate (`state/llama_measured.json`).
- Loads are gated for clients of the [VRAM gate proxy](SERVICES.md#vram-gate-proxy) (any client,
  no plugin), and for Open WebUI through its filter. A client talking to llama-server directly is
  not gated; the service log says so once.

## Presets

**Settings → llama.cpp presets** edits llama-server's `--models-preset` file (`llama-presets.ini`):
the `[*]` section holds the defaults, and a section named after a model its own settings. How the
editors, checking, benchmarking and Model info work is in [Model settings](PRESETS.md); for
llama.cpp:

- Keys are llama-server's options without the dashes (`ctx-size = 65536`). Every name its preset
  loader takes counts as valid: long and short option names, negations (`no-…`), `LLAMA_ARG_*`
  names and the preset-only keys (`load-on-startup`, `stop-timeout`, `dedup-cache-models`).
- Models are found in `--models-dir` by file name only (nothing is opened), plus what the running
  router can load from disk: a section that names its file with `model = …`, and cached downloads.
  The router lists every preset section, even one whose file was deleted; such a section shows as
  "(not installed)".
- Saving makes a running llama-server re-read the file (`GET /models?reload=1`); a loaded model
  whose settings changed is unloaded, and the next request loads it with the new ones.
- A benchmark adds a temporary `[<model>~bench]` section to the file while it runs; one left by a
  crash is dropped on the next save.
