"""The versions of the configs: what makes one, what its averages count, and putting one back."""

import json
import os
from types import SimpleNamespace

import pytest

from tests.fakes import view_stores
from tests.model_files import PolyStrata, llama_config, model
from vram_orchestrator.config import Config
from vram_orchestrator.config_history import ConfigHistory, ConfigTracker, Snapshot, changes
from vram_orchestrator.perf import PerfMonitor


@pytest.fixture
def history(tmp_path):
    return ConfigHistory(tmp_path / "history")


def snap(**settings):
    return lambda: {"m": Snapshot(json.dumps(settings), {k: str(v) for k, v in settings.items()})}


def test_a_version_is_kept_for_each_change_only(history):
    history.sync("llama", snap(ctx=1), 50, now=100)
    history.sync("llama", snap(ctx=1), 50, now=200)  # nothing changed
    history.sync("llama", snap(ctx=2), 50, now=300)
    versions = history.versions("llama", "m")
    assert [(v.id, v.saved, v.settings) for v in versions] == [(2, 300, {"ctx": "2"}), (1, 100, {"ctx": "1"})]
    assert [(c.key, c.before, c.after) for c in changes(versions[1].settings, versions[0].settings)] == [("ctx", "1", "2")]


def test_a_comment_is_not_a_new_version_but_is_kept(history):
    history.sync("llama", lambda: {"m": Snapshot("a = 1", {"a": "1"})}, 50, now=1)
    history.sync("llama", lambda: {"m": Snapshot("; why\na = 1", {"a": "1"})}, 50, now=2)
    (only,) = history.versions("llama", "m")
    assert only.text == "; why\na = 1" and only.saved == 1


def test_the_oldest_versions_go_beyond_the_limit(history):
    for i in range(6):
        history.sync("llama", snap(ctx=i), 3, now=i)
    assert [v.settings["ctx"] for v in history.versions("llama", "m")] == ["5", "4", "3"]
    history.sync("llama", snap(ctx=5), 2, now=9)  # a smaller limit applies to what is kept already
    assert len(history.versions("llama", "m")) == 2


def test_names_that_read_alike_as_files_are_kept_apart(history):
    configs = {"a/b": Snapshot("1", {"k": "1"}), "a_b": Snapshot("2", {"k": "2"}), "../x": Snapshot("3", {"k": "3"})}
    history.sync("llama", lambda: configs, 50)
    assert [history.versions("llama", n)[0].text for n in configs] == ["1", "2", "3"]
    assert all(p.parent == history.folder / "llama" for p in history.folder.rglob("*.json"))


def test_requests_count_for_the_version_they_started_with(history):
    history.sync("llama", snap(ctx=1), 50, now=100)
    history.sync("llama", snap(ctx=2), 50, now=200)
    history.record("llama", "m", started=190, tokens=100, seconds=10)  # still running when it changed
    history.record("llama", "m", started=210, tokens=100, seconds=1)
    history.record("llama", "m", started=220, tokens=300, seconds=3)
    new, old = history.versions("llama", "m")
    assert (old.requests, old.speed) == (1, 10.0) and (new.requests, new.speed) == (2, 100.0)


def test_deleting_and_clearing_keep_the_config_as_it_is(history):
    for i in range(3):
        history.sync("llama", snap(ctx=i), 50, now=i + 1)
    history.record("llama", "m", started=9, tokens=10, seconds=1)
    history.delete("llama", "m", 2)
    history.delete("llama", "m", 3)  # the newest: what the config is now
    assert [v.id for v in history.versions("llama", "m")] == [3, 1]
    history.clear("llama", "m")
    (only,) = history.versions("llama", "m")
    assert only.settings == {"ctx": "2"} and only.requests == 0


def test_clear_all_touches_only_histories(history):
    history.sync("llama", snap(ctx=1), 50)
    stranger = history.folder / "llama" / "notes.json"
    stranger.write_text('{"mine": 1}')
    assert history.clear_all() == 1 and stranger.exists()


# ----- the tracker, through a running monitor --------------------------------------------------------------


@pytest.fixture
def llama(tmp_path):
    models, ini = tmp_path / "models", tmp_path / "p.ini"
    model(models / "a-Q4_0.gguf", "llama")
    ini.write_text("version = 1\n\n[*]\ntop-k = 20\n\n[a-Q4_0]\n; my notes\nctx-size = 4096\n")
    cfg = llama_config(models, ini)
    orch = SimpleNamespace(config=cfg, adapters={}, procs={})
    orch.tracker = ConfigTracker(orch, ConfigHistory(tmp_path / "history"))
    orch.tracker.sync()
    stores = view_stores(orch)
    return SimpleNamespace(orch=orch, cfg=cfg, ini=ini, manager=stores.manager("llama"), store=stores("llama"),
                           history=orch.tracker.history, models=models)


def finish(orch, ctx, tokens=100, rate=50.0):
    perf = PerfMonitor(on_call=orch.tracker.finished)
    perf.configure({"llama": ("llamacpp", "llama.cpp")})
    perf.observe("llama", True, "a-Q4_0", ctx=ctx, n_ctx=65536)
    perf.feed("llama", f"print_timing: eval time = 1.0 ms / {tokens} tokens ( 1 ms per token, {rate} tokens per second)")
    perf.feed("llama", "print_timing: total time = 10.0 ms / 1 tokens")


def test_short_requests_and_tracking_off_do_not_count(llama):
    general = llama.cfg.general
    finish(llama.orch, ctx=500)
    general.track_performance = False
    finish(llama.orch, ctx=20_000)
    general.track_performance, general.track_configs = True, False
    finish(llama.orch, ctx=20_000)
    assert llama.history.versions("llama", "a-Q4_0")[0].requests == 0
    general.track_configs = True
    finish(llama.orch, ctx=20_000, tokens=100, rate=50)
    finish(llama.orch, ctx=20_000, tokens=300, rate=100)
    (v,) = llama.history.versions("llama", "a-Q4_0")
    assert v.requests == 2 and v.speed == pytest.approx(400 / (2 + 3))


def test_changes_are_tracked_only_while_the_setting_is_on(llama):
    llama.cfg.general.track_configs = False
    llama.ini.write_text(llama.ini.read_text().replace("4096", "8192"))
    llama.orch.tracker.sync()
    assert len(llama.history.versions("llama", "a-Q4_0")) == 1


def test_a_changed_default_is_a_new_version_of_every_config_that_inherits_it(llama):
    data = llama.store.load()
    llama.store.write(data["header"], {**data["sections"], "*": "top-k = 64"})  # noted at once, over the API
    rows = llama.manager.details("a-Q4_0").versions
    assert [(c.key, c.before, c.after) for c in rows[0].changes] == [("top-k", "20", "64")] and rows[1].first


def test_putting_back_a_llama_config_restores_what_it_ran_with(llama):
    from vram_orchestrator import presets as P

    data = llama.store.load()
    llama.store.write(data["header"], {"*": "top-k = 64\nmin-p = 0.1", "a-Q4_0": "ctx-size = 8192"})
    said = llama.manager.restore("a-Q4_0", 1)
    section = P.Presets.load(llama.ini).sections["a-Q4_0"]
    assert section == "; my notes\nctx-size = 4096\ntop-k = 20"  # the default it had then is its own now
    assert "Defaults set since then still apply: min-p" in said
    rows = llama.manager.details("a-Q4_0").versions
    assert [r.id for r in rows] == [3, 2, 1]
    assert [c.key for c in llama.manager.compare("a-Q4_0", 1)] == ["min-p"]


def test_putting_back_keeps_what_it_replaces_even_while_changes_are_not_tracked(llama):
    llama.cfg.general.track_configs = False
    llama.ini.write_text(llama.ini.read_text().replace("4096", "8192"))
    (row,) = llama.manager.details("a-Q4_0").versions
    assert not row.current  # the config has moved on since that version
    llama.manager.restore("a-Q4_0", 1)
    assert [v.settings["ctx-size"] for v in llama.history.versions("llama", "a-Q4_0")] == ["8192", "4096"]
    assert "ctx-size = 4096" in llama.ini.read_text()


def test_putting_back_a_strata_profile(tmp_path):
    poly = PolyStrata(tmp_path)
    weights = model(poly.models / "m" / "Q8_0" / "m-Q8_0.gguf", experts=2**20)
    path = poly.profile("m", weights, poly.pack(poly.models / "m" / "strata" / "packs" / "Q8_0"))
    orch = SimpleNamespace(config=poly.config("m"), adapters={}, procs={})
    orch.tracker = ConfigTracker(orch, ConfigHistory(tmp_path / "history"))
    orch.tracker.sync()
    manager, first = view_stores(orch).manager("strata"), path.read_text()
    cfg = json.loads(first)
    cfg["args"] += ["--kv", "q8_0"]
    path.write_text(json.dumps(cfg))
    orch.tracker.sync()
    assert [(c.key, c.after) for c in manager.details("m").versions[0].changes] == [("--kv", "q8_0")]
    manager.restore("m", 1)
    assert json.loads(path.read_text()) == json.loads(first)


def test_organizing_is_no_change_and_old_versions_follow(tmp_path):
    """The paths change in every version: an older one still names files that exist when it is put back."""
    poly = PolyStrata(tmp_path)
    path = poly.profile("m", model(poly.models / "m-Q8_0.gguf"), poly.pack(tmp_path / "packs" / "m"))
    orch = SimpleNamespace(config=poly.config("m"), adapters={}, procs={})
    orch.tracker = ConfigTracker(orch, ConfigHistory(tmp_path / "history"))
    orch.tracker.sync()
    path.write_text(path.read_text().replace("32768", "65536"))
    orch.tracker.sync()
    manager = view_stores(orch).manager("strata")
    plan = manager.organize_plan(str(poly.models))
    manager.organize(str(poly.models), plan.token, [plan.models[0].key])
    orch.tracker.sync()
    assert [r.id for r in manager.details("m").versions] == [2, 1]
    manager.restore("m", 1)
    cfg = json.loads(path.read_text())
    assert "32768" in cfg["args"] and os.path.exists(cfg["args"][1]) and os.path.isdir(cfg["tokenizer"])


def test_settings_from_before_the_feature_load_with_the_defaults():
    g = Config().general
    assert (g.track_configs, g.track_configs_max, g.track_performance, g.track_performance_min_context) == (
        True, 50, True, 10_000)


def test_a_running_orchestrator_notes_outside_edits_and_finished_requests(tmp_path, monkeypatch):
    """The whole chain: inotify, the tracker, and the tool's own output through the performance monitor."""
    import time

    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path / "logs")
    models, ini = tmp_path / "models", tmp_path / "p.ini"
    model(models / "a-Q4_0.gguf", "llama")
    ini.write_text("version = 1\n\n[a-Q4_0]\nctx-size = 4096\n")
    cfg = llama_config(models, ini)
    cfg.general.api_port = 0
    o = Orchestrator(cfg, headless=True)
    o.tracker.history.folder = tmp_path / "history"
    o.start()
    try:
        versions = lambda: o.tracker.history.versions("llama", "a-Q4_0")  # noqa: E731
        assert len(versions()) == 1
        ini.write_text(ini.read_text().replace("4096", "8192"))  # by hand
        deadline = time.monotonic() + 10
        while len(versions()) < 2 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert versions()[0].settings == {"ctx-size": "8192"}
        o.perf.observe("llama", True, "a-Q4_0", ctx=20_000)
        o.perf.feed("llama", "print_timing: eval time = 1.0 ms / 100 tokens ( 1 ms per token, 50.0 tokens per second)")
        o.perf.feed("llama", "print_timing: total time = 1.0 ms / 1 tokens")
        assert (versions()[0].requests, versions()[0].speed) == (1, 50.0)
    finally:
        o.shutdown()
