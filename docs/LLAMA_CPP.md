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
- **Preview override** is a toggle: while on, the defaults the model inherits show in gray beneath
  its own settings, read-only (select all and copy work). Click it again, or pick another model or
  tab, to go back to editing.
- **Save presets** writes the defaults and every model's overrides, not only the selected one;
  the line under the editors confirms it in green for a few seconds. A running llama-server then
  re-reads the file (`GET /models?reload=1`); a loaded model whose settings changed is unloaded.
- A model whose files are gone shows as "(not installed)"; **Remove model config** deletes its
  section. The running router lists every preset section, so a section counts as installed only
  when its model is in `--models-dir`, its `--model` file exists, or it is a cached download.
- **Tab** lists the options that fit at the cursor, from `llama-server --help`; typing filters,
  Tab or Enter completes the name, adds ` = ` and lists the allowed values where documented.
