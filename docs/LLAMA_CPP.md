# llama.cpp

llama.cpp runs in router mode (`--models-dir <folder> --models-max 1`). Open WebUI's connection
stays `http://<host>:8081/v1`, and its model dropdown lists every model in the folder.

- Each `.gguf` directly in the models folder is one model, and **each subfolder counts as exactly
  one model** (plus an optional `mmproj`).
- Keep the context size fixed in `llama-presets.ini` so the memory estimate stays accurate. After a
  model's first load, its measured size replaces the estimate (`state/llama_measured.json`).
- Loads are gated through the Open WebUI filter. A client talking to llama-server directly is not
  gated; the service log says so once.

## Presets tab

- The `[*]` defaults apply to every model; selecting a model edits its own overrides, and a bold
  name has overrides. Models are found in `--models-dir` by file name only (nothing is opened).
- **Preview override** shows the defaults the model inherits in gray beneath its own settings.
- Saving makes a running llama-server re-read the file (`GET /models?reload=1`); a loaded model
  whose settings changed is unloaded.
- A model whose files are gone shows as "(not installed)"; **Remove model config** deletes its
  section.
- **Tab** lists the options that fit at the cursor, from `llama-server --help`; typing filters,
  Tab or Enter completes the name, adds ` = ` and lists the allowed values where documented.
