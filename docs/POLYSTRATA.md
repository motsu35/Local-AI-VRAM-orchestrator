# PolyStrata

PolyStrata runs as one server for every `strata-*.json` profile in its folder
(`--switch-on-request`), on `:8090`. The `--config` profile is only the one it starts with.
`--lazy` keeps the engine off the GPU until the first request, so nothing loads before the
orchestrator grants it. Open WebUI gets a second OpenAI connection, `http://<host>:8090/v1`.

## The launcher

The orchestrator starts it through `plugins/polystrata/launch.py` instead of `serve/server.py`,
with the same arguments. The launcher runs PolyStrata's server with its model loads gated: the
first load after `--lazy`, a reload after an idle unload, and every model switch wait for the
orchestrator. This works for every client (Open WebUI, Claude Code, scripts, PolyStrata's own
page). If the orchestrator is not running, PolyStrata loads as usual. If a PolyStrata update
removes the functions it wraps, the log says `model loads are NOT gated` and the server runs
ungated.

- Requests may name a model by its id, an alias, or its profile file name (`strata-iq3_s.json`).
  Any other name is passed through without gating.
- The expert cache (`--expert-cache auto`) grows into all the VRAM free when the engine starts, so
  every model asks for the whole card and is cut to what can be freed (see
  [VRAM accounting](HOW_IT_WORKS.md#vram-accounting)). Measured sizes go to
  `state/polystrata_measured.json`.
- Leave PolyStrata's own `idle_unload_s`, `before_load` and `min_free_vram_mib` unset; the
  orchestrator decides when to unload.
- **Force unload** ends the engine processes (PolyStrata cannot cancel a running request). The
  server stays up and starts the engine again with the next request.

## Open WebUI filter

The filter asks each service in its `service` valve (`llama,polystrata`) and gates the request
through the first one that serves the model. If you gave the connections prefix IDs, list them
all, comma-separated, in `connection_prefix`.

## Presets tab

- Selecting a model shows the settings in its profile: engine flags (`--tail-skip = 6`) and keys
  (`sampling.temperature = 0.6`). Paths and setup's own keys are left out; Preview lists them in
  gray.
- Edit the lines and save to change the profile; deleting a line removes that setting. `--flag` on
  its own takes no value, and `!key` / `!--flag` removes one.
- The **Defaults** (stored in `strata-presets.ini`) go into every profile that does not set that key
  itself; a profile's own value always wins. The orchestrator writes them again whenever it starts
  PolyStrata.
- Saving writes every profile (the previous one is kept as `.json.bak`). PolyStrata uses a change
  the next time it switches to that model, or after it restarts.
- **Tab** completes engine flags from the engine's `--help` and profile keys from PolyStrata's
  documented settings plus the keys in your profiles. The ⓘ lists keys PolyStrata reads that will
  not complete (a best guess from its source).
- **Hover** over a setting for what it does. An engine flag that profile's engine does not have,
  or a key PolyStrata neither documents, writes in setup, nor (as far as a scan of its source can
  tell) reads, is red with a red squiggle, with the name it was probably meant to be. Blocks
  PolyStrata documents key by key (`sampling.*`) only take those keys; others (`vision.*`,
  `env.*`) are not checked inside.
- **Benchmark value range…** (right click a setting) works as on the llama.cpp tab (see
  [Benchmarking values](LLAMA_CPP.md#benchmarking-values)). PolyStrata reads a profile when it
  switches to a model, so each test writes a copy of the profile, `strata-<name>~bench-a.json` or
  `-b` (alternating, so every test is a switch), with the defaults, the profile's settings and the
  values tested. Its launcher asks the orchestrator for VRAM before each switch. The warm-up and
  the runs until the speed settles also fill the expert cache, so a test measures it warm. At the
  end the copies are deleted and PolyStrata switches back to the model it had loaded, or is
  restarted (unloaded) if none was.
