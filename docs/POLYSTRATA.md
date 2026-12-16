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

## Or the gate proxy

The [VRAM gate proxy](SERVICES.md#vram-gate-proxy) gates PolyStrata from outside instead: start
`serve/server.py` itself, and tick **Enable VRAM gate proxy** in its service settings. Every chat
request names its model, and so do model switches (`POST /api/models/load`, `/v1/load`, which
PolyStrata's own page uses), so they wait for the grant like llama.cpp's. It does not depend on
PolyStrata's internals as the launcher does, and Open WebUI shows why a request waits. Only clients
of the gate's port are gated: give PolyStrata an internal port (`--host 127.0.0.1 --port 18090`, URL
`http://127.0.0.1:18090`) and the gate `0.0.0.0:8090`, so its clients keep `:8090`. A request that
names no model (after an idle unload, the current model loads again) is not gated. The launcher and
the gate together work too: the second asks for a load already granted and goes straight on.

## Open WebUI filter

The filter asks each service in its `service` valve (`llama,polystrata`) and gates the request
through the first one that serves the model. If you gave the connections prefix IDs, list them
all, comma-separated, in `connection_prefix`.

## Presets

**Settings → Strata presets** edits the profiles. How the editors, checking, benchmarking and Model
info work is in [Model settings](PRESETS.md); for PolyStrata:

- New profiles, packs and a tidy models folder: see [model management](MODELS.md).
- Selecting a model shows the settings in its profile: engine flags (`--tail-skip = 6`) and keys
  (`sampling.temperature = 0.6`, dotted for nested ones). Paths and setup's own keys are left out;
  Preview lists them in gray. `--flag` on its own takes no value, and `!key` / `!--flag` removes one.
  Deleting a line removes that setting.
- The **Defaults** (stored in `strata-presets.ini`) go into every profile that does not set that key
  itself. The orchestrator writes them again whenever it starts PolyStrata.
- Saving writes every profile (the previous one is kept as `.json.bak`). PolyStrata reads a profile
  when it starts and when it switches to that model; unloading and reloading the model it has keeps
  what it read (the engine restarts with the same command). So when a save changes the profile of
  the model PolyStrata has now, loaded or not, the orchestrator restarts PolyStrata once it is idle
  (a running request finishes first), and the next request starts the model with the new settings.
  Other profiles need nothing: they are read when PolyStrata switches to them.
- Tab completes engine flags from each profile's engine (`--help`) and profile keys from
  PolyStrata's documented settings plus the keys in your profiles; the ⓘ lists keys PolyStrata
  reads that will not complete (a best guess from its source).
- A flag the profile's engine does not have, or a key PolyStrata neither documents, writes in setup,
  nor (as far as a scan of its source can tell) reads, is marked as unknown. Blocks PolyStrata
  documents key by key (`sampling.*`) only take those keys; others (`vision.*`, `env.*`) are not
  checked inside.
- A benchmark writes temporary copies of the profile beside it (`strata-<name>~bench-a.json` /
  `-b`), and PolyStrata switches between them; they are deleted at the end (and any left by a
  crash, the next time the tab opens).
