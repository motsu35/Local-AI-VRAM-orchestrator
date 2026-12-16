"""Organizing a models folder: what is planned, what is moved, and that nothing is lost when it cannot be."""

import json
import os
from types import SimpleNamespace

import pytest

from tests.fakes import view_stores
from tests.model_files import PolyStrata, llama_config, mmproj, model, tree
from vram_orchestrator import model_folder, organize
from vram_orchestrator.presets_store import StoreError


def managers(cfg, **server):
    return view_stores(SimpleNamespace(config=cfg, adapters={}, procs={}, **server)).manager


@pytest.fixture
def poly(tmp_path):
    return PolyStrata(tmp_path)


# ----- finding models -----------------------------------------------------------------------------------


@pytest.mark.parametrize("name, quant, rest", [
    ("Some-Model-12B-v1.0-Q4_K_M", "Q4_K_M", "Some-Model-12B-v1.0"),
    ("Other-24B.i1-IQ3_XS", "IQ3_XS", "Other-24B"),
    ("qwen1_5-0_5b-chat-q8_0", "Q8_0", "qwen1_5-0_5b-chat"),
    ("Flash-Next-UD-IQ4_XS", "UD-IQ4_XS", "Flash-Next"),
    ("Hy4-Flash-SQ-64", "SQ-64", "Hy4-Flash"),
    ("plain-model", "", "plain-model"),
])
def test_quantisation_is_read_from_names(name, quant, rest):
    assert model_folder.quant_in(name) == quant and model_folder.without_quant(name) == rest


def test_scan_tells_models_from_what_goes_with_them(tmp_path):
    model(tmp_path / "a" / "Q4_K_M" / "a-Q4_K_M-00001-of-00002.gguf")
    model(tmp_path / "a" / "Q4_K_M" / "a-Q4_K_M-00002-of-00002.gguf")
    mmproj(tmp_path / "a" / "mmproj-BF16.gguf")
    model(tmp_path / "a" / "strata" / "rt" / "not-a-model.gguf")
    model(tmp_path / "b" / "b-Q8_0-00001-of-00003.gguf")  # the rest was never downloaded
    model(tmp_path / ".cache" / "x" / "hidden-Q8_0.gguf")
    mmproj(tmp_path / "mmproj-loose.gguf")
    (tmp_path / "c-Q4_0.gguf").write_bytes(b"not a gguf")
    found = model_folder.scan(tmp_path)
    by_name = {m.name: m for m in found.models}
    assert set(by_name) == {"a", "b", "c"}
    assert len(by_name["a"].shards) == 2 and by_name["a"].quant == "Q4_K_M" and not by_name["a"].problem
    assert [p.name for p in by_name["a"].vision] == ["mmproj-BF16.gguf"]
    assert by_name["b"].problem == "2 of its 3 files missing"
    assert "header cannot be read" in by_name["c"].problem
    assert [p.name for p in found.loose] == ["mmproj-loose.gguf"]


# ----- Strata ---------------------------------------------------------------------------------------------


@pytest.fixture
def messy(poly):
    """A model loose in the folder, one directly in its folder with its pack elsewhere, one in order."""
    loose = model(poly.models / "Loose-7B-UD-Q4_K_M.gguf")
    (poly.models / "Loose-7B-UD-Q4_K_M.gguf.done").write_text("")
    mmproj(poly.models / "mmproj-loose.gguf")
    poly.pack(poly.root / "data" / "packs" / "loose")
    (poly.root / "data" / "packs" / "loose" / "expert-profile.txt").write_text("learned")
    poly.profile("loose", loose, poly.root / "data" / "packs" / "loose", poly.models / "mmproj-loose.gguf")
    flat = model(poly.models / "flat" / "flat-IQ3_S.gguf")
    poly.profile("flat", flat, poly.pack(poly.models / "flat" / "strata" / "packs" / "IQ3_S"))
    good = model(poly.models / "good" / "Q8_0" / "good-Q8_0.gguf")
    poly.profile("good", good, poly.pack(poly.models / "good" / "strata" / "packs" / "Q8_0"))
    return poly


def test_strata_plan_changes_nothing_and_says_which_configs_are_affected(messy):
    before = tree(messy.root.parent)
    plan = managers(messy.config("good"))("strata").organize_plan(str(messy.models))
    assert tree(messy.root.parent) == before
    assert plan.in_place == 1 and [m.name for m in plan.models] == ["flat", "Loose-7B"]
    loose = plan.models[1]
    assert not loose.problem and set(loose.configs) == {"loose"}
    moves = {str(m.src.relative_to(messy.root.parent)): str(m.dst.relative_to(messy.models)) for m in loose.moves}
    assert moves == {
        "models/Loose-7B-UD-Q4_K_M.gguf": "Loose-7B/UD-Q4_K_M/Loose-7B-UD-Q4_K_M.gguf",
        "models/Loose-7B-UD-Q4_K_M.gguf.done": "Loose-7B/UD-Q4_K_M/Loose-7B-UD-Q4_K_M.gguf.done",
        "models/mmproj-loose.gguf": "Loose-7B/mmproj-loose.gguf",  # the same profile names both
        "polystrata/data/packs/loose": "Loose-7B/strata/packs/UD-Q4_K_M",
    }
    assert len(loose.configs["loose"]) == 4  # weights, mmproj, tokenizer, expert profile: each path once


def test_strata_organize_moves_the_files_and_the_configs_follow(messy):
    manager = managers(messy.config("good"))("strata")
    plan = manager.organize_plan(str(messy.models))
    said = manager.organize(str(messy.models), plan.token, [m.key for m in plan.models])
    assert said == "2 models moved, 2 configs updated."
    assert tree(messy.models) == [
        "Loose-7B/UD-Q4_K_M/Loose-7B-UD-Q4_K_M.gguf", "Loose-7B/UD-Q4_K_M/Loose-7B-UD-Q4_K_M.gguf.done",
        "Loose-7B/mmproj-loose.gguf", "Loose-7B/strata/packs/UD-Q4_K_M/expert-profile.txt",
        "Loose-7B/strata/packs/UD-Q4_K_M/tokenizer/vocab.json",
        "flat/IQ3_S/flat-IQ3_S.gguf", "flat/strata/packs/IQ3_S/tokenizer/vocab.json",
        "good/Q8_0/good-Q8_0.gguf", "good/strata/packs/Q8_0/tokenizer/vocab.json",
    ]
    for path in messy.root.glob("strata-*.json"):  # every path in every profile exists (but the learned counts)
        cfg = json.loads(path.read_text())
        named = [v for v in [*cfg["args"], *cfg["args_written"], cfg["tokenizer"], *cfg.get("vision", {}).values()]
                 if isinstance(v, str) and v.startswith("/") and not v.endswith("expert-profile.txt")]
        assert all(os.path.exists(v) for v in named), path.name
    view = manager.overview(str(messy.models))
    assert all(m.config.status == "ok" and m.pack.status == "ok" for m in view.models) and not view.others
    again = manager.organize_plan(str(messy.models))
    assert again.models == [] and again.in_place == 3


def test_only_the_models_chosen_move(messy):
    manager = managers(messy.config("good"))("strata")
    plan = manager.organize_plan(str(messy.models))
    assert manager.organize(str(messy.models), plan.token, [plan.models[0].key]) == "1 model moved, 1 config updated."
    assert (messy.models / "Loose-7B-UD-Q4_K_M.gguf").exists() and (messy.models / "flat" / "IQ3_S").is_dir()


def test_a_plan_that_no_longer_holds_is_refused(messy):
    manager = managers(messy.config("good"))("strata")
    plan = manager.organize_plan(str(messy.models))
    model(messy.models / "flat" / "another-Q4_0.gguf")
    before = tree(messy.models)
    with pytest.raises(StoreError, match="changed since the plan"):
        manager.organize(str(messy.models), plan.token, [m.key for m in plan.models])
    assert tree(messy.models) == before


def test_nothing_is_overwritten_and_a_blocked_model_stays_whole(messy):
    theirs = messy.models / "Loose-7B" / "UD-Q4_K_M" / "Loose-7B-UD-Q4_K_M.gguf.done"
    theirs.parent.mkdir(parents=True)
    theirs.write_text("someone else's")
    manager = managers(messy.config("good"))("strata")
    plan = manager.organize_plan(str(messy.models))
    blocked = next(m for m in plan.models if m.name == "Loose-7B")
    assert "exists already" in blocked.problem
    with pytest.raises(StoreError, match="nothing to move"):
        manager.organize(str(messy.models), plan.token, [blocked.key])
    assert theirs.read_text() == "someone else's"
    assert (messy.models / "Loose-7B-UD-Q4_K_M.gguf").exists() and (messy.models / "mmproj-loose.gguf").exists()


def test_a_loaded_model_is_not_moved(messy, monkeypatch):
    from vram_orchestrator.strata_manager import StrataManager

    monkeypatch.setattr(StrataManager, "_loaded", lambda self: {"flat"})
    plan = managers(messy.config("good"))("strata").organize_plan(str(messy.models))
    assert {m.name: bool(m.problem) for m in plan.models} == {"flat": True, "Loose-7B": False}
    assert "unload it first" in plan.models[0].problem


def test_a_linked_model_is_not_moved(poly, tmp_path):
    real = model(tmp_path / "elsewhere" / "m-Q8_0.gguf")
    (poly.models / "m-Q8_0.gguf").symlink_to(real)
    plan = managers(poly.config("x"))("strata").organize_plan(str(poly.models))
    assert plan.models[0].problem == "reached through a link"


@pytest.mark.parametrize("fails", ["a move", "a config"])
def test_everything_is_put_back_when_it_fails_part_way(messy, monkeypatch, fails):
    from vram_orchestrator import strata_presets as S

    manager = managers(messy.config("good"))("strata")
    plan = manager.organize_plan(str(messy.models))
    before = tree(messy.root.parent)
    texts = {p: p.read_text() for p in messy.root.glob("*.json")}
    real_rename, real_write, calls = os.rename, S.write, []

    def rename(src, dst):
        calls.append(src)
        if fails == "a move" and len(calls) == 4:
            raise OSError("the drive went away")
        real_rename(src, dst)

    def write(path, cfg):
        if fails == "a config" and path.name == "strata-loose.json":
            raise OSError("no room")
        real_write(path, cfg)

    monkeypatch.setattr(organize.os, "rename", rename)
    monkeypatch.setattr(S, "write", write)
    with pytest.raises(StoreError, match="Everything was put back"):
        manager.organize(str(messy.models), plan.token, [m.key for m in plan.models])
    assert [p for p in tree(messy.root.parent) if not p.endswith(".bak")] == before
    assert {p: p.read_text() for p in texts} == texts


def test_a_pack_two_models_share_stays(poly):
    shared = poly.pack(poly.root / "data" / "packs" / "shared")
    for q in ("Q4_0", "Q8_0"):
        poly.profile(f"m-{q.lower()}", model(poly.models / f"m-{q}.gguf"), shared)
    plan = managers(poly.config("m-q4_0"))("strata").organize_plan(str(poly.models))
    assert all(mv.what == "weights" for m in plan.models for mv in m.moves)
    assert any("other models use it too" in n for n in plan.notes)


def test_a_downloader_s_owner_folder_goes(poly):
    model(poly.models / "owner" / "Model-GGUF" / "model-Q4_K_M.gguf")
    manager = managers(poly.config("x"))("strata")
    plan = manager.organize_plan(str(poly.models))
    manager.organize(str(poly.models), plan.token, [plan.models[0].key])
    assert tree(poly.models) == ["Model-GGUF/Q4_K_M/model-Q4_K_M.gguf"] and not (poly.models / "owner").exists()


# ----- a quantisation in the model's folder name ------------------------------------------------------------


@pytest.mark.parametrize("name, quant, rest", [
    ("Qwen4-35B-A3B-UD-q4_k_xl", "q4_k_xl", "Qwen4-35B-A3B-UD"),  # as its quantisation's folder is called
    ("Qwen4-35B-A3B-UD-Q4_K_M", "UD-Q4_K_M", "Qwen4-35B-A3B"),
    ("Next-GGUF-UD-Q4_k_XL", "UD-Q4_K_XL", "Next-GGUF"),
    ("Model-Q4_K_XL", "UD-Q4_K_XL", "Model"),
    ("Qwen4-UD-IQ4_XS-tuned", "UD-IQ4_XS", "Qwen4-tuned"),
    ("Model-Q4_K_M", "Q4_K", "Model-Q4_K_M"),  # another quantisation, which starts alike
    ("Q8_0", "Q8_0", "Q8_0"),
    ("plain", "Q8_0", "plain"),
])
def test_the_quantisation_goes_from_the_folder_s_name(name, quant, rest):
    assert model_folder.drop_quant(name, quant) == rest


def strata_home(poly, home: str, quant: str, profile: str, vision="mmproj.gguf"):
    """A model as it is after a download: everything of one quantisation in a folder named after both."""
    folder = poly.models / home
    for i in (1, 2):
        model(folder / quant / f"m-{quant}-0000{i}-of-00002.gguf")
    pack = poly.pack(folder / "strata" / "packs" / quant)
    (pack / "expert-profile.txt").write_text(home)
    (folder / ".cache").mkdir()
    (folder / ".cache" / "marks").write_text(home)
    return poly.profile(profile, folder / quant / f"m-{quant}-00001-of-00002.gguf", pack, mmproj(folder / vision))


def all_there(poly) -> bool:
    """Every path in every profile exists."""
    return all(os.path.exists(v) for p in poly.root.glob("strata-*.json") for v in _paths(json.loads(p.read_text())))


def _paths(cfg: dict) -> list[str]:
    return [v for v in [*cfg["args"], cfg["tokenizer"], *cfg.get("vision", {}).values()]
            if isinstance(v, str) and v.startswith("/")]


def test_a_folder_named_after_its_quantisation_is_renamed_with_all_that_is_in_it(poly):
    strata_home(poly, "Qwen4-35B-A3B-UD-q4_k_xl", "q4_k_xl", "q")
    manager = managers(poly.config("q"))("strata")
    plan = manager.organize_plan(str(poly.models))
    (entry,) = plan.models
    assert not entry.problem and not plan.notes and set(entry.configs) == {"q"}
    assert manager.organize(str(poly.models), plan.token, [entry.key]) == "1 model moved, 1 config updated."
    assert tree(poly.models) == [f"Qwen4-35B-A3B-UD/{f}" for f in (
        ".cache/marks", "mmproj.gguf", "q4_k_xl/m-q4_k_xl-00001-of-00002.gguf", "q4_k_xl/m-q4_k_xl-00002-of-00002.gguf",
        "strata/packs/q4_k_xl/expert-profile.txt", "strata/packs/q4_k_xl/tokenizer/vocab.json")]
    assert [p.name for p in poly.models.iterdir()] == ["Qwen4-35B-A3B-UD"] and all_there(poly)
    again = manager.organize_plan(str(poly.models))
    assert not again.models and again.in_place == 1


def test_quantisations_of_one_model_come_together(poly):
    """Their vision projectors have one name: the second stays with its weights, and nothing is lost."""
    strata_home(poly, "Qwen4-UD-IQ4_XS", "UD-IQ4_XS", "small")
    strata_home(poly, "Qwen4-UD-Q4_K_M", "UD-Q4_K_M", "large")
    manager = managers(poly.config("small"))("strata")
    plan = manager.organize_plan(str(poly.models))
    assert [m.problem for m in plan.models] == ["", ""]
    assert any(n.startswith("Qwen4-UD-Q4_K_M/.cache stays where it is") for n in plan.notes)
    manager.organize(str(poly.models), plan.token, [m.key for m in plan.models])
    assert [f for f in tree(poly.models) if "packs" not in f and "0000" not in f] == [
        "Qwen4-UD-Q4_K_M/.cache/marks", "Qwen4/.cache/marks", "Qwen4/UD-Q4_K_M/mmproj.gguf", "Qwen4/mmproj.gguf"]
    for quant, was in (("UD-IQ4_XS", "Qwen4-UD-IQ4_XS"), ("UD-Q4_K_M", "Qwen4-UD-Q4_K_M")):
        assert (poly.models / "Qwen4" / "strata" / "packs" / quant / "expert-profile.txt").read_text() == was
    assert all_there(poly)
    view = manager.overview(str(poly.models))
    assert [(m.name, m.quant, m.pack.status, m.config.status) for m in view.models] == [
        ("Qwen4", "UD-IQ4_XS", "ok", "ok"), ("Qwen4", "UD-Q4_K_M", "ok", "ok")]
    again = manager.organize_plan(str(poly.models))
    assert not again.models and again.in_place == 2  # the second projector is where it can be


def test_weights_directly_in_such_a_folder_get_their_own(poly):
    weights = model(poly.models / "Next-UD-Q4_k_XL" / "next-UD-Q4_K_XL.gguf")
    (poly.models / "Next-UD-Q4_k_XL" / "strata" / "rt").mkdir(parents=True)
    (poly.models / "Next-UD-Q4_k_XL" / "strata" / "rt" / "dense.bin").write_text("head")
    poly.profile("n", weights, poly.pack(poly.models / "Next-UD-Q4_k_XL" / "strata" / "packs" / "UD-Q4_K_XL"),
                 args=("--mtp", str(poly.models / "Next-UD-Q4_k_XL" / "strata" / "rt")))
    manager = managers(poly.config("n"))("strata")
    plan = manager.organize_plan(str(poly.models))
    manager.organize(str(poly.models), plan.token, [plan.models[0].key])
    assert tree(poly.models) == ["Next/UD-Q4_K_XL/next-UD-Q4_K_XL.gguf", "Next/strata/packs/UD-Q4_K_XL/tokenizer/vocab.json",
                                 "Next/strata/rt/dense.bin"]
    cfg = json.loads((poly.root / "strata-n.json").read_text())
    assert all(os.path.exists(v) for v in cfg["args"] if v.startswith("/") and "expert-profile" not in v)


def test_a_folder_goes_whole_or_not_at_all(poly, monkeypatch):
    from vram_orchestrator.strata_manager import StrataManager

    strata_home(poly, "Two-UD-Q4_K_M", "UD-Q4_K_M", "a")
    poly.profile("b", model(poly.models / "Two-UD-Q4_K_M" / "Q8_0" / "two-Q8_0.gguf"), poly.root / "pack")
    monkeypatch.setattr(StrataManager, "_loaded", lambda self: {"b"})
    manager = managers(poly.config("a"))("strata")
    (entry,) = manager.organize_plan(str(poly.models)).models
    assert entry.name == "Two-UD-Q4_K_M" and "unload it first" in entry.problem
    monkeypatch.setattr(StrataManager, "_loaded", lambda self: set())
    plan = manager.organize_plan(str(poly.models))
    before, calls, real = tree(poly.models), [], os.rename

    def rename(src, dst):
        calls.append(src)
        if len(calls) == 4:
            raise OSError("the drive went away")
        real(src, dst)

    monkeypatch.setattr(organize.os, "rename", rename)
    with pytest.raises(StoreError, match="Everything was put back"):
        manager.organize(str(poly.models), plan.token, [plan.models[0].key])
    monkeypatch.setattr(organize.os, "rename", real)
    assert tree(poly.models) == before
    manager.organize(str(poly.models), plan.token, [plan.models[0].key])
    assert {p.name for p in (poly.models / "Two").iterdir()} == {".cache", "Q8_0", "UD-Q4_K_M", "mmproj.gguf", "strata"}


# ----- llama.cpp ------------------------------------------------------------------------------------------


def test_llama_layout_keeps_every_model_visible_to_the_router_under_its_name(tmp_path):
    """llama-server looks one folder deep and names a model after its folder: the presets stay valid."""
    from vram_orchestrator import presets as P

    models, ini = tmp_path / "m", tmp_path / "p.ini"
    flat = model(models / "Flat-7B-Q4_K_M.gguf", "llama")
    mmproj(models / "mmproj-flat.gguf")
    model(models / "own" / "file-Q8_0.gguf", "llama")
    model(models / "deep" / "Q6_K" / "deep-Q6_K.gguf", "llama")  # too deep: the router does not see it
    ini.write_text(f"version = 1\n\n[*]\nctx-size = 4096\n\n[Flat-7B-Q4_K_M]\n; mine\nmodel = {flat}\n"
                   f"mmproj = {models}/mmproj-flat.gguf\n\n[own]\nctx-size = 1\n")
    manager = managers(llama_config(models, ini))("llama")
    seen = set(P.model_names(models))
    plan = manager.organize_plan("")  # its own folder: --models-dir
    assert {m.name for m in plan.models} == {"Flat-7B", "deep"}
    manager.organize("", plan.token, [m.key for m in plan.models])
    assert tree(models) == ["Flat-7B-Q4_K_M/Flat-7B-Q4_K_M.gguf", "Flat-7B-Q4_K_M/mmproj-flat.gguf",
                            "deep/deep-Q6_K.gguf", "own/file-Q8_0.gguf"]
    assert set(P.model_names(models)) == seen | {"deep"}
    section = P.Presets.load(ini).sections["Flat-7B-Q4_K_M"]
    assert section == (f"; mine\nmodel = {models}/Flat-7B-Q4_K_M/Flat-7B-Q4_K_M.gguf\n"
                       f"mmproj = {models}/Flat-7B-Q4_K_M/mmproj-flat.gguf")


def test_llama_split_model_renames_its_section(tmp_path):
    from vram_orchestrator import presets as P

    models, ini = tmp_path / "m", tmp_path / "p.ini"
    for i in (1, 2):
        model(models / f"big-Q4_0-0000{i}-of-00002.gguf", "llama")
    ini.write_text("version = 1\n\n[big-Q4_0-00001-of-00002]\nctx-size = 1\n")
    manager = managers(llama_config(models, ini))("llama")
    plan = manager.organize_plan("")
    assert plan.models[0].renames == {"big-Q4_0-00001-of-00002": "big-Q4_0"}
    manager.organize("", plan.token, [plan.models[0].key])
    assert "big-Q4_0" in P.Presets.load(ini).sections and P.model_names(models) == ["big-Q4_0"]
