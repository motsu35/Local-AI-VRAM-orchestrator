"""The model managers over the control API's codec: the list, packs, new configs and estimates."""

import json
import time
from types import SimpleNamespace

import pytest

from tests.fakes import view_stores
from tests.model_files import CARD, GiB, MiB, PolyStrata, llama_config, mmproj, model, write_gguf
from vram_orchestrator import presets as P
from vram_orchestrator.model_manager import ModelManager
from vram_orchestrator.presets_store import StoreError
from vram_orchestrator.strata_packs import PackJob


@pytest.fixture(autouse=True)
def machine(monkeypatch):
    """The same hardware wherever the tests run, and no pack job left from another test."""
    monkeypatch.setattr(ModelManager, "machine", lambda self: CARD)
    monkeypatch.setattr(PackJob, "current", None)


@pytest.fixture
def poly(tmp_path):
    return PolyStrata(tmp_path)


def manager(cfg, kind="strata"):
    return view_stores(SimpleNamespace(config=cfg, adapters={}, procs={})).manager(kind)


def settings(estimate) -> list[str]:
    return [f.fix for f in estimate.findings if f.fix]


# ----- the list -----------------------------------------------------------------------------------------


def test_each_model_says_whether_it_has_a_config_and_a_pack(poly):
    ready = model(poly.models / "ready" / "Q8_0" / "ready-Q8_0.gguf", experts=GiB)
    pack = poly.pack(poly.models / "ready" / "strata" / "packs" / "Q8_0")
    poly.profile("ready", ready, pack)
    poly.profile("ready-long", ready, pack, vision=poly.models / "ready" / "mmproj-GONE.gguf")
    model(poly.models / "new" / "Q8_0" / "new-Q8_0.gguf")
    poly.profile("deleted", poly.models / "deleted" / "x.gguf", pack)
    m = manager(poly.config("ready"))
    view = m.overview("")  # no folder set: the one the profiles' models are in
    assert view.folder == str(poly.models)
    new, row = view.models
    assert (new.config.status, new.pack.status) == ("bad", "bad") and "no profile" in new.config.text
    assert [c.name for c in row.configs] == ["ready", "ready-long"] and row.pack.status == "ok"
    assert row.config.status == "warn" and "mmproj-GONE.gguf" in row.config.text
    assert [(c.name, c.check.status) for c in view.others] == [("deleted", "bad")]
    assert "not a folder" in m.overview("/nowhere").problem


@pytest.mark.parametrize("files, folder", [
    (["a-Q8_0.gguf"], "models"),  # loose in the folder: not the folder above it, whatever else is there
    (["a-Q8_0.gguf", "b/Q8_0/b-Q8_0.gguf"], "models"),
    (["a/Q8_0/a-Q8_0.gguf"], "models"),
    (["a/a-Q8_0.gguf", "b/b-Q8_0.gguf"], "models"),
    (["a/a-Q8_0.gguf"], "models/a"),  # cannot be told from a loose one
])
def test_the_folder_is_guessed_from_the_profiles_never_too_high(poly, files, folder):
    for i, name in enumerate(files):
        poly.profile(f"p{i}", model(poly.models / name), poly.root / "pack")
    assert manager(poly.config("p0")).overview("").folder == str(poly.root.parent / folder)


def test_a_llama_model_without_a_section_runs_on_the_defaults(tmp_path):
    models, ini = tmp_path / "m", tmp_path / "p.ini"
    a = model(models / "a-Q4_0.gguf", "llama")
    model(models / "b" / "b-Q4_0.gguf", "llama")
    model(models / "deep" / "Q4_0" / "deep-Q4_0.gguf", "llama")  # the router looks one folder deep
    ini.write_text(f"version = 1\n\n[a-Q4_0]\nctx-size = 1\n\n[a-long]\nmodel = {a}\nctx-size = 2\n\n[gone]\nctx-size = 3\n")
    view = manager(llama_config(models, ini), "llama").overview("")
    assert [(m.name, [c.name for c in m.configs], m.config.status, m.pack) for m in view.models] == [
        ("a", ["a-long", "a-Q4_0"], "ok", None), ("b", [], "warn", None), ("deep", [], "bad", None)]
    assert [c.name for c in view.others] == ["gone"]


# ----- packs ----------------------------------------------------------------------------------------------


def build(m, poly, weights):
    m.pack_start(str(poly.models), str(weights))
    deadline = time.monotonic() + 20
    while not (state := m.pack_state())["finished"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return state


def test_a_pack_is_built_where_the_organizer_wants_it(poly):
    weights = model(poly.models / "n" / "Q8_0" / "n-Q8_0.gguf")
    m = manager(poly.config("x"))
    (poly.root / "strata-x.json").write_text("{}")
    assert not build(m, poly, weights)["error"]
    assert (poly.models / "n" / "strata" / "packs" / "Q8_0" / "tokenizer" / "vocab.json").is_file()
    assert m.overview(str(poly.models)).models[0].pack.status == "ok"
    m.pack_forget()
    assert m.pack_state() is None


def test_a_new_build_replaces_only_what_was_built(poly):
    weights = model(poly.models / "ordinary" / "Q8_0" / "ordinary-Q8_0.gguf", "qwen4exp", experts=GiB)
    pack = poly.pack(poly.models / "ordinary" / "strata" / "packs" / "Q8_0", native=True)
    (pack / "expert-profile.txt").write_text("learned")
    (pack / "my-notes.txt").write_text("keep")
    poly.profile("o", weights, pack, native=True)
    # qwen4exp with 2048-wide layers runs on strata-poly; this one is the wider model, with a whole pack.
    write_gguf(weights, {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2560, "general.file_type": 7},
               [("blk.0.ffn_up_exps.weight", 32 * MiB)])
    state = build(manager(poly.config("o")), poly, weights)
    assert not state["error"] and "--compat-bf16" in state["note"]  # tried without, then with it
    assert (pack / "dense.bin").read_text() == "new"
    assert (pack / "expert-profile.txt").read_text() == "learned" and (pack / "my-notes.txt").read_text() == "keep"
    assert [p.name for p in pack.parent.iterdir()] == ["Q8_0"]  # nothing left beside it


def test_a_failed_build_leaves_the_old_pack(poly):
    weights = model(poly.models / "refused" / "Q8_0" / "refused-Q8_0.gguf")
    pack = poly.pack(poly.models / "refused" / "strata" / "packs" / "Q8_0")
    poly.profile("r", weights, pack)
    state = build(manager(poly.config("r")), poly, weights)
    assert state["error"] == "PolyStrata cannot run this model: not a model it runs"
    assert (pack / "tokenizer" / "vocab.json").read_text() == "{}" and len(list(pack.parent.iterdir())) == 1


def test_stopping_a_build_ends_its_tool(poly):
    weights = model(poly.models / "n" / "Q8_0" / "n-Q8_0.gguf")
    (poly.root / "strata-x.json").write_text("{}")
    (poly.root / "tools" / "strata_tokenizer.py").write_text("import time\nprint('working', flush=True)\ntime.sleep(60)\n")
    m = manager(poly.config("x"))
    m.pack_start(str(poly.models), str(weights))
    while m.pack_state()["line"] != "working":
        time.sleep(0.02)
    with pytest.raises(StoreError, match="is being built"):
        m.pack_start(str(poly.models), str(weights))
    with pytest.raises(StoreError, match="is being built; organize the folder once it has finished"):
        m.organize(str(poly.models), "", [])
    started = time.monotonic()
    m.pack_stop()
    while not m.pack_state()["finished"]:
        time.sleep(0.02)
    assert time.monotonic() - started < 10 and m.pack_state()["error"] == "stopped"


# ----- new configs ---------------------------------------------------------------------------------------


def test_a_strata_config_from_each_template(poly):
    weights = model(poly.models / "Big Model" / "Q8_0" / "big-Q8_0.gguf", experts=20 * GiB)
    vision = mmproj(poly.models / "Big Model" / "mmproj-BF16.gguf")
    other = model(poly.models / "other" / "Q8_0" / "other-Q8_0.gguf", experts=GiB)
    poly.profile("other", other, poly.pack(poly.models / "other" / "strata" / "packs" / "Q8_0"))
    m = manager(poly.config("other"))
    options = m.new_config_options(str(poly.models), str(weights))
    assert [t.id for t in options.templates] == ["balanced", "long-context", "max-experts"]
    assert [t.name for t in options.templates] == ["big-model-q8_0", "big-model-q8_0-long-context", "big-model-q8_0-max-experts"]
    for t in options.templates:
        m.new_config(str(poly.models), str(weights), t.name, t.id, "")
    row = next(r for r in m.overview(str(poly.models)).models if r.name == "Big Model")
    assert [c.name for c in row.configs] == sorted(t.name for t in options.templates)
    cfg = json.loads((poly.root / "strata-big-model-q8_0.json").read_text())
    pack = poly.models / "Big Model" / "strata" / "packs" / "Q8_0"
    assert cfg["args"] == ["--model", str(weights), "--max-context", "65536", "--expert-profile",
                           str(pack / "expert-profile.txt"), "--kv", "q8_0", "--kv-resident", "32768", "--vram-pool",
                           "--threads", "12", "--lock-experts"]
    assert cfg["tokenizer"] == str(pack / "tokenizer") and cfg["vision"]["mmproj"] == str(vision)
    with pytest.raises(StoreError, match="already"):
        m.new_config(str(poly.models), str(weights), "BIG-model-q8_0", "balanced", "")
    with pytest.raises(StoreError, match="letters, digits"):
        m.new_config(str(poly.models), str(weights), "x y", "balanced", "")


def test_copying_a_strata_config_takes_the_new_model_s_files(poly):
    a = model(poly.models / "a" / "Q8_0" / "a-Q8_0.gguf", experts=GiB)
    a_pack = poly.pack(poly.models / "a" / "strata" / "packs" / "Q8_0")
    poly.profile("a", a, a_pack, vision=mmproj(poly.models / "a" / "mmproj.gguf"), args=("--max-context", "777"))
    b = model(poly.models / "b" / "Q4_0" / "b-Q4_0.gguf", experts=GiB)
    m = manager(poly.config("a"))
    assert m.new_config_options(str(poly.models), str(b)).configs == ["a"]
    m.new_config(str(poly.models), str(b), "b-like-a", "", "a")
    text = (poly.root / "strata-b-like-a.json").read_text()
    assert str(poly.models / "a") not in text  # no path of a's is left
    cfg = json.loads(text)
    assert cfg["args"][cfg["args"].index("--max-context") + 1] == "777" and "vision" not in cfg
    wide = poly.models / "w" / "Q8_0" / "w-Q8_0.gguf"
    write_gguf(wide, {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2560},
               [("blk.0.ffn_up_exps.weight", 32 * MiB)])
    with pytest.raises(StoreError, match="other engine"):
        m.new_config(str(poly.models), str(wide), "w", "", "a")


def test_llama_configs_for_one_model(tmp_path):
    models, ini = tmp_path / "m", tmp_path / "p.ini"
    weights = model(models / "moe" / "moe-Q4_0.gguf", "llama", layers=8, experts=24 * GiB, dense=2 * GiB)
    vision = mmproj(models / "moe" / "mmproj.gguf")
    ini.write_text("version = 1\n\n[*]\ntop-k = 20\n")
    m = manager(llama_config(models, ini), "llama")
    options = m.new_config_options("", str(weights))
    assert [(t.id, t.name) for t in options.templates] == [
        ("gpu", "moe"), ("cpu-experts", "moe-cpu-experts"), ("long-context", "moe-long-context")]
    m.new_config("", str(weights), "moe", "cpu-experts", "")  # the router's own name for it: no path needed
    m.new_config("", str(weights), "moe-copy", "", "moe")
    sections = P.Presets.load(ini).sections
    own, copy = P.options(sections["moe"]), P.options(sections["moe-copy"])
    assert "model" not in own and int(own["n-cpu-moe"]) > 0 and own["ctx-size"] == "65536"
    assert copy == {"model": str(weights), "mmproj": str(vision), **own}
    assert not [f for f in m.details("moe").estimate.findings if f.level == "bad"]  # what it made fits


# ----- estimates -------------------------------------------------------------------------------------------


def test_strata_estimate_names_what_holds_it_back(poly):
    weights = model(poly.models / "m" / "Q8_0" / "m-Q8_0.gguf", layers=40, experts=30 * GiB, dense=2 * GiB)
    pack = poly.pack(poly.models / "m" / "strata" / "packs" / "Q8_0")
    poly.profile("plain", weights, pack, args=("--max-context", "131072"))
    poly.profile("tuned", weights, pack, args=(
        "--max-context", "131072", "--kv", "q8_0", "--kv-resident", "32768", "--vram-pool", "--threads", "12",
        "--lock-experts", "--cold-lut"))
    m = manager(poly.config("plain"))
    assert settings(m.details("plain").estimate) == [
        "--vram-pool", "--kv-resident = 32768", "--kv = q8_0", "--lock-experts", "--threads = 12", "--cold-lut"]
    assert settings(m.details("tuned").estimate) == []


def test_strata_estimate_of_a_model_that_fits_says_how_much_context_is_left(poly):
    weights = model(poly.models / "s" / "Q8_0" / "s-Q8_0.gguf", layers=40, experts=2 * GiB, dense=GiB, context=262144)
    poly.profile("s", weights, poly.pack(poly.models / "s" / "strata" / "packs" / "Q8_0"), args=("--max-context", "8192"))
    est = manager(poly.config("s")).details("s").estimate
    assert next(f.value for f in est.figures if f.label == "Context before experts leave VRAM") == "all of it"
    assert "room for a longer context" in est.findings[0].text and est.findings[0].fix.startswith("--max-context = ")


def test_strata_estimate_warns_of_experts_read_from_the_ssd(poly):
    weights = model(poly.models / "h" / "Q8_0" / "h-Q8_0.gguf", layers=40, experts=90 * GiB, dense=2 * GiB)
    poly.profile("h", weights, poly.pack(poly.models / "h" / "strata" / "packs" / "Q8_0"))
    est = manager(poly.config("h")).details("h").estimate
    assert any(f.level == "bad" and "read from the SSD" in f.text for f in est.findings)


def test_the_last_load_counts_when_it_ran_with_the_same_settings(poly):
    weights = model(poly.models / "m" / "Q8_0" / "m-Q8_0.gguf", layers=40, experts=30 * GiB, dense=2 * GiB)
    path = poly.profile("m", weights, poly.pack(poly.models / "m" / "strata" / "packs" / "Q8_0"))
    cfg = json.loads(path.read_text())
    log = path.with_suffix(".log")

    def figure():
        est = manager(poly.config("m")).details("m").estimate
        return next(f for f in est.figures if f.label == "Experts in VRAM")

    start = f"[strata] 2026-01-01 00:00:00 engine started: {cfg['exe']} --serve {' '.join(cfg['args'])}\n"
    loaded = "strata-poly: loaded in 9.0 s; 250 of 2560 routed experts in VRAM (3.0 GiB), 12 CPU threads\n"
    log.write_text(start + loaded)
    assert figure().note == "measured on its last load: 250 of 2,560 experts" and figure().value.startswith("≈10% (3.0 GB")
    log.write_text(start.replace("32768", "4096") + loaded)  # other settings then: they say nothing about these
    assert "measured" not in figure().note


@pytest.mark.parametrize("body, fix", [
    ("n-gpu-layers = all\nctx-size = 32768\nctk = q8_0\nctv = q8_0", "n-cpu-moe"),  # too large: experts to the CPU
    ("ngl = all\nc = 32768\nncmoe = 32\nctk = q8_0\nctv = q8_0", "n-cpu-moe"),  # all on the CPU: room for more
])
def test_llama_estimate_finds_how_many_experts_fit(tmp_path, body, fix):
    models, ini = tmp_path / "m", tmp_path / "p.ini"
    model(models / "moe.gguf", "llama", layers=32, experts=16 * GiB, dense=2 * GiB)
    ini.write_text(f"version = 1\n\n[moe]\n{body}\n")
    m = manager(llama_config(models, ini), "llama")
    (line,) = [f for f in settings(m.details("moe").estimate) if f.startswith(fix)]
    ini.write_text(f"version = 1\n\n[moe]\n{body.replace('ncmoe = 32', '')}\n{line}\n")
    after = m.details("moe").estimate
    assert not any(f.startswith(fix) for f in settings(after)) and not [f for f in after.findings if f.level == "bad"]


def test_llama_estimate_of_a_dense_model_that_is_too_large(tmp_path):
    models, ini = tmp_path / "m", tmp_path / "p.ini"
    model(models / "d.gguf", "llama", layers=40, dense=20 * GiB)
    ini.write_text("version = 1\n\n[d]\nngl = all\nctx-size = 8192\nctk = q8_0\nctv = q8_0\n")
    est = manager(llama_config(models, ini), "llama").details("d").estimate
    bad = next(f for f in est.findings if f.level == "bad")
    assert "of its 40 layers would fit" in bad.text and bad.fix.startswith("n-gpu-layers = ")
