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
- **Hover** over a setting name for what it does. A name llama-server does not take (`top_p` for
  `top-p`) is red with a red squiggle, and its tooltip names the setting it was probably meant to
  be. Every name the preset loader takes counts: long and short option names, negations
  (`no-…`), `LLAMA_ARG_*` names and the preset-only keys. Without a readable `--help` nothing is
  marked.
- **Benchmark value range…** (right click a setting): type values separated by commas. See
  [Benchmarking values](#benchmarking-values).

## Benchmarking values

Right click a line in a model's settings → **Benchmark value range…**, and type the values to try
(`0.5,0.6,0.75,0.85`). The range takes the place of the value, shaded; more lines can get ranges
(every combination is tested). Until the benchmark runs, saving writes the value each line had;
**Remove benchmark range** puts it back.

**Start benchmark** runs one test per combination, through the running llama-server and the
orchestrator's queue for VRAM, as a real request would:

1. A temporary section, `[<model>~bench]`, goes into the presets file: the defaults and the
   model's settings as the editors show them (saved or not), the values of this test, and the
   model's files. llama-server re-reads the file, and the section's model is loaded once the
   orchestrator grants its VRAM (other services may be unloaded).
2. One warm-up request (256 tokens) pays for the load: weights read from disk, cold caches.
3. Requests of 384 tokens follow until two in a row are within 3% of each other (2 to 6 of them),
   so caches and speculative decoding's statistics are warm. The speed is llama-server's own
   generation speed (`timings.predicted_per_second`); prompt processing does not count. Every
   request sends the same prompt and seed.

The button shows the progress (**Stop benchmark - 37% (1/4 tests done)**) and stops it. At the end
the section is removed, and the fastest combination replaces the ranges in the editor (not saved
yet); the line under the editors says which, and its tooltip lists every result. A test whose
model does not load counts as failed and the rest go on. Saving is off while a benchmark runs,
and closing Settings stops it.
