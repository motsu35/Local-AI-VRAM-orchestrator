# Model management

![Strata model management](images/models_strata.png)

**Settings → Strata presets → Strata model management** and **Settings → llama.cpp presets →
llama.cpp model management** show the models you have, the configs that load them, and how each
config does on your hardware. A *config* is a PolyStrata profile (`strata-<name>.json`), or a section
of llama-server's presets file. Both tabs work the same way; packs are Strata's alone.

**Models folder** is where the models are. Left empty, it is worked out from your configs (the folder
your profiles' models are in; llama-server's `--models-dir`). What you type is looked in at once, and
kept when you save the settings.

## The list

Each model has its configs indented under it. The dots say (hover for the details):

| Dot | Config | Pack (Strata) |
|---|---|---|
| ✓ green | at least one config points at the model, and the files they name exist | the pack is complete |
| ! amber | one of its configs needs a look; for llama.cpp also: no config of its own, it runs on the defaults | |
| ✕ red | Strata: no profile points at it, so PolyStrata does not offer it. llama.cpp: the router does not find it | there is no pack, or it is not complete |

Click a header to sort the models by it: **Model** A to Z, **Config** and **Size** from the most,
**Pack** those without one first. A second click turns it round, a third goes back to the usual order.

Configs whose model is not in the folder are listed at the end, and disabled ones are gray.

**Find in management view** in the Presets tab, and **Show config in model management** in the
right-click menu of a request under **Performance → Requests** (running or finished), lead here.

### A config's menu

Right click a config:

| Action | What it does |
|---|---|
| Edit config | Opens it in the Presets tab |
| Copy config… | Another config for the same model, starting from this one |
| Rename config… | Its name in its tool; requests have to use the new one. For Strata the profile's file is renamed too, except the one the PolyStrata service starts with. A llama.cpp section that had its model's name gets a `model = …` line, so it still finds it. The history comes along |
| Disable config | Takes it out of use without losing anything: its tool and the Presets tab do not see it until you enable it again. A Strata profile's file becomes `strata-<name>.json.disabled`; a llama.cpp section becomes a block of comments at the end of the presets file. Its paths still follow when the folder is organized |
| Delete config… | Deletes it and its history; the model's files stay |

A loaded config has to be unloaded first. llama-server lists every model in its folder, so one whose
config is disabled, renamed or deleted is still offered, on the defaults.

```ini
; ----- BEGIN DISABLED CONFIG BLOCK ----- (Qwen3-30B-A3B-Q4_K_M, disabled 2026-12-16)
; ctx-size = 65536
; ; a comment of its own
; temp = 0.7
; ----- END DISABLED CONFIG BLOCK -----
```

## Organize model folder

Puts every model where it belongs:

| Tool | Layout |
|---|---|
| Strata | `<folder>/<model>/<QUANT>/<weights>`, with what the quantisations share in `<model>/`: the vision projector, drafts, and the packs (`<model>/strata/packs/<QUANT>/`) |
| llama.cpp | `<folder>/<model>/<weights, vision projector, draft>`. llama-server looks one folder deep and takes each folder as one model named after it, so a folder per quantisation inside would hide the models from it. A file moves into a folder of its own name, so the model keeps its name, and its presets |

For Strata, a model's folder that has the quantisation in its name loses it: `Qwen4-35B-UD-Q4_K_M/UD-Q4_K_M/`
becomes `Qwen4-35B/UD-Q4_K_M/`, with everything else in the folder, so that the quantisations of one model come
together. When two of them bring a vision projector of the same name, the second one's stays with its weights.

You first see every file that would move, from where to where, and every config that names one, and
choose the models to move. Then:

- Files are only renamed, on the drive they are on: never copied, overwritten or deleted. A model
  moves whole or not at all. One that is loaded, reached through a link, on another drive, or whose
  place is taken stays, and the list says why.
- The configs get the new paths, and so do their older versions in the history.
- If any step fails, everything is put back as it was. If the folder changed since you looked at the
  plan, nothing is moved.
- Models in Strata's own format (`.strata`) stay where they are: their parts belong side by side.

## Packs

Strata needs a *pack* beside a model's GGUF: its tokenizer, and for Qwen3.8-Flash-Next (the `strata`
engine) also an index of its experts and the small dense tensors in the engine's form. **Generate
pack** builds one with PolyStrata's own tools (its `tools/strata_tokenizer.py` or `tools/iq_pack.py`,
after `tools/strata_inspect.py` says it can run the model). **Regenerate pack** builds it again, say
after PolyStrata changed its format: the new pack takes the old one's place only once it is complete,
and the expert profile the engine learned is kept.

## New configs

A model can have several configs, such as a short context with more experts in VRAM and a long one
with fewer. **New config…** (or **Copy config…** in a config's menu) makes one:

- **From a template**, sized to your card, RAM and cores, with only the flags the engine has.
- **As a copy** of any config, of this model or another: the settings stay, and every path that
  belonged to the other model (weights, pack, tokenizer, vision projector, draft) becomes this one's.
  PolyStrata's two engines take different settings, so a config is not copied from one to the other.

## Performance check

Selecting a config estimates what it will do, from the model's header, the config and your hardware
(what the orchestrator's services use now counts as free, as they would be unloaded for it):

- Strata: how many experts fit in VRAM, empty and with the context full; how much context fits before
  experts leave VRAM; the experts in RAM, and those that would be read from the SSD.
- llama.cpp: the VRAM it needs against what is free, the KV cache, and the weights left to the CPU.
- What would make it better, with the lines to set: experts' layers to move on or off the GPU,
  `--vram-pool`, `--kv-resident`, a smaller KV format, unused VRAM, CPU threads against your cores, a
  context beyond what the model was trained for, files that are missing, …

**Add to config** puts the lines in the config's editor (the Presets tab), unsaved, to look at and
save there. Where PolyStrata's log shows the last load with the same settings, its figures replace
the estimate and the tab says so. Only flags the engine's `--help` lists are suggested.

## Config history

Under the performance check: every version the config has been through, what changed, when, and the
average generation speed of the requests that ran with it.

- A change counts however it was made: here, by hand, or by the tool. A changed default is a new
  version of every llama.cpp config that inherits it. A change that only touches comments is not one.
- **Restore this version** puts an older one back, as the newest version; none is lost. For llama.cpp,
  defaults that have changed since go into the section, so the model runs as it did.
- Right click a version to **compare** it with the config as it is now, or to **delete** it.
- **Clear config history** forgets the older versions and the averages of that config.

**Settings → General → Track config changes** turns this off and on, with how many versions are kept
per config (50) and how much context a request must have used to count for the averages (10K tokens:
a short request is fast with any config). **Clear all config history** there clears every config's.
The speeds are those of **Performance → Requests**, so only services the orchestrator started are
measured. The histories are in `state/config_history/`.
