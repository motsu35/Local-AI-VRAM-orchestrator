# Model settings

![llama.cpp presets](images/presets_llama.png)

**Settings → llama.cpp presets** edits llama-server's `--models-preset` file, and **Settings →
Strata presets** PolyStrata's `strata-*.json` profiles. Both work the same way; what differs is in
[llama.cpp](LLAMA_CPP.md#presets) and [PolyStrata](POLYSTRATA.md#presets). Beside the editor, each has
[model management](MODELS.md): the models you have, new configs, a performance check and the configs'
history.

## Defaults and each model's own settings

- **Defaults** (the top editor) apply to every model that does not set the key itself; a model's
  own value always wins. Selecting a model edits its own settings; a bold name has some.
- **Preview full config** is a toggle: while on, what the model really runs with shows, read-only
  (select all and copy work): its own settings, and in gray the defaults it inherits. For llama.cpp,
  which has several names for most settings, it also lists those that are set but do nothing: a default
  the model replaces under another name (`c`, `ctx-size`), or an option a section sets twice (the name
  that sorts last wins there, not the last line). Click it again, or pick another model or tab, to go
  back to editing.
- **Find in management view** shows the same config in [model management](MODELS.md).
- **Save presets** writes the defaults and every model's settings, not only the selected one; the
  line under the editors confirms it in green for a few seconds.
- A model whose files are gone shows as "(not installed)"; **Remove model config** deletes its
  settings. Disabled configs are not shown (see [model management](MODELS.md#a-configs-menu)).
- Models added or removed, and the presets or profiles changed outside the tab (by hand, or by the
  tool's own page), show up by themselves within a second or two. If you are editing at the time,
  your edits stay and the line under the editors says that saving overwrites what changed.

## Completion, help and checking

- **Tab** lists the settings that fit at the cursor, from the tool's own `--help` (and, for
  PolyStrata, its documented profile keys); typing filters, Tab or Enter completes the name, adds
  ` = ` and lists the allowed values where documented.
- **Hover** over a setting name for what it does.
- A setting the tool does not take (`top_p` for `top-p`, a mistyped engine flag) is **red with a
  red squiggle**, and its tooltip names the setting it was probably meant to be. Without a readable
  `--help` nothing is marked.

## Benchmarking values

Right click a line in a model's settings → **Benchmark value range…**, and type the values to try
(`0.5,0.6,0.75,0.85`). The range takes the place of the value, shaded; more lines can get ranges
(every combination is tested, up to 64). Until the benchmark runs, saving writes the value each line
had; **Remove benchmark range** puts it back.

**Start benchmark** runs one test per combination, through the running tool and the orchestrator's
queue for VRAM, as a real request would (other services may be unloaded to make room):

1. The model is loaded with the defaults and its settings as the editors show them (saved or not),
   with this test's values. llama.cpp gets a temporary `[<model>~bench]` preset section; PolyStrata
   a temporary copy of the profile (`strata-<name>~bench-a.json` / `-b`, alternating so that every
   test is a model switch, which reads the profile).
2. One warm-up request (256 tokens) pays for the load: weights read from disk, cold caches.
3. Requests of 384 tokens follow until two in a row are within 3% of each other (2 to 6 of them), so
   caches, a MoE expert cache and speculative decoding's statistics are warm. The speed is the
   tool's own generation speed (`timings.predicted_per_second`), else the tokens streamed per
   second; prompt processing does not count. Every request sends the same prompt and seed.

The button shows the progress (**Stop benchmark - 37% (1/4 tests done)**) and stops it. At the end
the temporary section or profiles are removed (PolyStrata switches back to the model it had, or is
restarted unloaded), and the fastest combination replaces the ranges in the editor, not saved yet.
The line under the editors says which, and its tooltip lists every result. A test whose model does
not load counts as failed and the rest go on. Saving is off while a benchmark runs, and closing
Settings stops it.

## Model info

The **Model info** tab beside a model's settings shows what its GGUF header says, read-only, which
helps when a model card leaves something out (its trained context length, its chat template):

- an overview: architecture, quantization and bits per weight, parameters, trained context length,
  layers, heads, experts, KV cache per token, tokenizer and vocabulary, and the sampling settings
  the file recommends, if it carries any
- the chat template, whole
- tensor types with their share of the file, the type of each kind of tensor, and of every tensor per
  layer
- every metadata key

Select a row to see its whole value; a model with an mmproj or draft file lets you pick that file
instead. Only headers are read, so it is quick even for large models.
