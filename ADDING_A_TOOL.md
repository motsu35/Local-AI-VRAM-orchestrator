# Adding a new tool to VRAM Orchestrator

Instructions for an AI coding agent asked to add support for a new GPU tool, such as an image or
video generator, an LLM server or a TTS server. Read this whole file before changing anything.

## 0. Before you start

1. Read `docs/HOW_IT_WORKS.md` and these files:
   - `vram_orchestrator/config.py`: `ServiceKind`, `ROUTER_KINDS`, `ServiceConfig`
   - `vram_orchestrator/adapters.py`: `Adapter`, `RouterAdapter`, `ADAPTERS`
   - `vram_orchestrator/orchestrator.py`: `Orchestrator.request()`
   - `vram_orchestrator/scheduler.py`: the docstring at the top (the queueing rules)
   - `plugins/common/vram_orch_client.py`: the client every plugin uses
   - The existing plugin closest to the new tool (see the table in step 1)
2. Study the **new tool's** source or API docs and answer these questions. Ask the user for
   anything you cannot find out yourself, and do not guess at endpoints.
   - Where does it move a model onto the GPU? Name the exact function or method.
   - Does it have an HTTP endpoint that reports whether it is busy (a running job or queue)?
   - Does it have an endpoint, or an internal function, that unloads models or frees VRAM?
   - Can it cancel a running job?
   - Does it serve several models by name, like an OpenAI-compatible LLM server?
   - Which Python environment does it run in, and can it load plugins or extensions?
3. Run the existing tests first (`uv run pytest`) so you know they pass before you start.

## 1. Pick the integration shape

| Tool behaves like | Copy from | Notes |
|---|---|---|
| Diffusion UI built on ComfyUI's `model_management` | `plugins/comfyui/` and `vram_orch_comfy_hook.py` | Reuse `vram_orch_comfy_hook.install()` |
| Python app with a model cache and a plugin or extension system | `plugins/invokeai/`, `plugins/forge/` | Monkey-patch the load function |
| Python server without a plugin system | `plugins/polystrata/launch.py` | A launcher that imports the server, wraps its load functions, then calls its `main()` |
| OpenAI-compatible server that loads models by name | `LlamaAdapter`, `PolyStrataAdapter` | Subclass `RouterAdapter`; gating goes through the Open WebUI filter or a launcher |
| Something that never loads models itself (a web UI, a proxy) | none | Use `kind = "generic"`; no code changes are needed |

If the tool needs only start, stop and on-demand activation, stop here: the user can add it as
a `generic` service in Settings → Services. Do not add a kind just for that.

## 2. Add the service kind

In `vram_orchestrator/config.py`:

- Add the kind to `ServiceKind`, before `GENERIC` (the value, lower case and without spaces, is
  what `config.toml` stores). Compare kinds with its members (`ServiceKind.COMFYUI`), not strings.
- If the tool serves several models by name, also add the id to `ROUTER_KINDS`. That gives it a
  model picker under Force load in the tray menu.
- Only add an entry to `config.example.toml` if the user asks for one. A fresh install copies
  it to `config.toml`; its paths use `${VRAM_ORCH_ROOT}` / `${VRAM_ORCH_APP}`.

In `vram_orchestrator/settings_dialog.py`, add a human-readable label to `KIND_LABELS`.
`tests/test_kinds.py` fails until every kind has a label and an adapter.

## 3. Write the adapter

The adapter is how the orchestrator talks to the running tool. Add a subclass in
`vram_orchestrator/adapters.py` and register it in `ADAPTERS`.

```python
class MyToolAdapter(Adapter):
    defers_unload = False  # True only if the tool itself waits for the current job before unloading

    def poll(self) -> PollResult:
        st = http_json("GET", self.url("/api/status"))
        return PollResult(True, busy=bool(st.get("running")), detail=st)

    def unload(self, force: bool) -> None:
        if force:
            http_json("POST", self.url("/api/cancel"), {})
        http_json("POST", self.url("/api/unload"), {})
```

Rules:

- **`poll()`** must return quickly (the default `http_json` timeout is 3 s) and raise
  `AdapterError` on failure. Use `http_json`, which already converts errors to `AdapterError`. Set
  `busy=True` while a job runs or is loading. The scheduler never sends a graceful unload to a
  busy service (unless `defers_unload` is set), and a busy service never counts as idle.
- **`unload(force)`**: with `force=False`, free the models without interrupting work. The
  scheduler only calls it once the service is idle, unless `defers_unload` is set. With
  `force=True`, cancel the running job first, then free the models. Never kill the server
  process to unload; the orchestrator handles stopping it.
- If the tool has no HTTP endpoints for status or unloading, add them through its plugin, as
  `plugins/forge/vram-orchestrator/scripts/vram_orchestrator.py` does with
  `/vram-orchestrator/status` and `/vram-orchestrator/unload`. Namespace them under
  `/vram-orchestrator/`.
- Do not track VRAM yourself. The orchestrator measures each service's usage through NVML from
  its process tree.

For a **router-style** tool (models loaded by name), subclass `RouterAdapter` instead and
implement `_refresh()`, `_status()`, `_key()`, `estimate()`, `load()`, `poll()` and `unload()`.
Give it its own `MEASURED_PATH = STATE_DIR / "<kind>_measured.json"`. Override `resolve()` if
requests can name a model by alias. Use `gguf.estimate()` for GGUF files. Follow `LlamaAdapter`
closely.

Optionally override `model_name(requested, result)` so the Performance tab shows a readable
model name. `requested` is the plugin's label for the largest load of the current job (see
`InvokeAdapter`, which turns a model key into its name, and `ForgeAdapter`, which reads it from
the plugin's status route).

## 3b. Speed parsing (optional)

`vram_orchestrator/perf.py` reads generation speed from the tool's console output. If the tool
prints tqdm bars (`9/20 [00:03<00:04, 2.61it/s]`), add the kind to `DIFFUSION_KINDS` and it works
as is. Add a pattern to `TqdmParser._DONE` if the tool prints a line when a request ends. For an
LLM server, write a parser like `StrataParser` that returns `Progress` while generating and
`Done` at the end, register it in `make_parser`, and add the kind to `LLM_KINDS`. Test it with
real lines from the tool's output in `tests/test_perf.py`. If the tool prints a line on startup
or for errors that `toollog.LogFilter` does not keep, extend its patterns (and
`tests/test_toollog.py`).

## 4. Write the plugin (the gate)

The plugin runs **inside the tool's own Python environment** and asks before every load.

- Put it in `plugins/<kind>/`.
- Import only the standard library and the tool's own modules, plus
  `plugins/common/vram_orch_client.py`. Add `plugins/common` to `sys.path` as the existing
  plugins do. Do not import anything from `vram_orchestrator/`, because the tool's venv does not
  have PySide6, psutil or NVML.
- Read the service id with `vram_orch_client.service_id("<kind>")`. The orchestrator sets
  `VRAM_ORCH_SERVICE` for processes it starts.
- Wrap the load function:

```python
_original = Loader.load_to_gpu

if not getattr(_original, "_vram_orchestrator", False):   # never wrap twice

    @functools.wraps(_original)
    def load_to_gpu(self, model, *args, **kwargs):
        need = <bytes still to move onto the GPU, plus working memory>
        if need > 0:
            vram_orch_client.acquire(SERVICE, <model label>, need, check_abort=<optional>)
        result = _original(self, model, *args, **kwargs)
        if need > 0:
            vram_orch_client.loaded(SERVICE)
        return result

    load_to_gpu._vram_orchestrator = True
    Loader.load_to_gpu = load_to_gpu
```

Requirements:

- **Fail open.** If the estimate throws, log it and load without gating. If the orchestrator
  is unreachable, `acquire()` already returns. A bug in the plugin must never stop the tool from
  loading models.
- Ask for the bytes **still needed**, not the model's full size, if part of it is already on
  the GPU. Slightly overestimating is fine, but underestimating is not.
- Call `loaded()` after every granted load, so the queue moves on.
- Pass `check_abort` if the tool has a cancel button, so cancelling a job that is waiting for
  memory works.
- Call `activity()` after jobs if the tool's busy state cannot be polled, and `release()` if
  the tool unloads on its own.
- Log through the `"vram_orchestrator"` logger with the `[vram-orchestrator]` prefix, and log
  once at install time ("gating model loads as service …"). Never log per request: the service
  logs keep only start / stop, errors and gating-state changes. `vram_orch_client.acquire()`
  already logs the gating state when it changes.

If the plugin is symlinked into the tool, add the tool to `plugins/install_plugins.sh`: its entry
in `TOOLS`, `LABEL`, `NOTE`, `ASK` and `DEFAULT`, its plugin in `SOURCE` / `LINK_NAME`, and where
the link goes in `target_dir` and what marks its folder in `check`. If it is a launcher, as with
PolyStrata, document the command to use instead.

## 5. Tests

Add `tests/test_<kind>.py`. Tests must run without a GPU and without the real tool:

- Start a fake HTTP server on a free port that mimics the tool's endpoints (see `FakePolyStrata`
  in `tests/test_polystrata.py`), then check `poll()` busy and idle and `unload(False)` and
  `unload(True)`, and for router kinds `models()`, `resolve()`, `estimate()` and `load()`.
- If the plugin's wrapping logic can be tested with stub modules, test that it calls `acquire`
  and then `loaded`, does not wrap twice, and fails open when the estimate raises.
- Run the whole suite: `uv run pytest`.

## 6. Documentation

- `README.md`: add the tool to the list of supported tools at the top. Keep the README a short
  overview; details go in `docs/`.
- `docs/INSTALL.md`: any install step (and the plugin installer's question, if it has one).
- `docs/HOW_IT_WORKS.md`: add a row to the **Plugins** table.
- `docs/PERFORMANCE.md`: add a row to the speeds table if you wrote a speed parser.
- If the tool has quirks (special launch flags, settings to leave unset, what Force unload
  does), add a short `docs/<TOOL>.md` like `docs/POLYSTRATA.md` and add it to the README's
  documentation table.

## 7. Checklist before you finish

- [ ] Kind added to `KINDS` (and `ROUTER_KINDS` if it applies) and `KIND_LABELS`
- [ ] Adapter added to `ADAPTERS`; `poll()` raises `AdapterError` on failure
- [ ] Plugin uses only the standard library and `vram_orch_client`, fails open, never wraps twice
- [ ] `loaded()` is called after every granted load
- [ ] `install_plugins.sh` updated if the plugin is symlinked
- [ ] Tests added; `uv run pytest` passes
- [ ] README and docs updated
- [ ] No changes to `config.toml`, `state/` or other machine-specific files unless the user asked
- [ ] Tell the user how to add the service in Settings → Services (kind, command, URL, idle
      timeout) and how to check it works: the tool's log should show "model loads are gated", and
      `curl 127.0.0.1:9555/v1/status` should list the service.

## Things not to do

- Do not change `scheduler.py` to fit one tool. If the queueing rules seem wrong for it, explain
  why to the user and ask first.
- Do not add dependencies to the tool's plugin, or to `pyproject.toml`, unless the user agrees.
- Do not hard-code paths, ports or service ids in plugins; use `VRAM_ORCH_URL` and
  `VRAM_ORCH_SERVICE`.
- Do not gate loads by polling free VRAM inside the plugin. Always go through `acquire()`.
