"""Updates of the orchestrator itself, with git repositories made for each test."""

import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6

from tests.fakes import fake_view
from vram_orchestrator import updater as U
from vram_orchestrator.config import DEFAULT_UPDATE_URL, Config, GlobalConfig
from vram_orchestrator.updater import Checkout, Phase, Updater, UpdateError, UpdateStatus, When


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(folder: Path, **files: str) -> str:
    for name, text in files.items():
        path = folder / name.replace("__", "/", 1).replace("_py", ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "x")
    return git(folder, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path):
    """`main`: what is published; `copy`: where the app runs from, at its first commit."""
    main, copy = tmp_path / "main", tmp_path / "copy"
    main.mkdir()
    git(main, "init", "-q", "-b", "main")
    package = {f"vram_orchestrator__{m}_py": "" for m in ("orchestrator", "tray")}
    commit(main, **package, app="1", other="1")
    for dunder in ("__init__", "__main__"):
        (main / "vram_orchestrator" / f"{dunder}.py").write_text("")
    commit(main)
    git(tmp_path, "clone", "-q", str(main), str(copy))
    return SimpleNamespace(main=main, copy=copy)


def service(**over) -> dict:
    return {"id": "s", "name": "llama.cpp", "busy": False, "loaded": False, "idle_timeout": 300, "idle_for": 1.0, **over}


@pytest.fixture
def updater(repos):
    """An Updater for the copy, driven by hand (no thread); .said: its notifications, .restarts."""
    orch = SimpleNamespace(config=Config(GlobalConfig(check_updates=True, update_url=str(repos.main))), services=[], said=[])
    orch.status = lambda: {"services": orch.services, "queue": []}
    orch.notify = lambda level, message: orch.said.append((level, message))
    u = Updater(orch, Checkout(repos.copy))
    u.restarts = []
    u.restart = lambda: u.restarts.append(1)
    return u


# ----- looking ------------------------------------------------------------------------------------------


def test_off_by_default_and_then_it_never_looks(updater, monkeypatch):
    assert GlobalConfig().check_updates is False and GlobalConfig().update_url == DEFAULT_UPDATE_URL
    updater.orch.config.general.check_updates = False
    monkeypatch.setattr(updater.checkout, "_run", lambda *a, **k: pytest.fail("looked"))
    updater._tick(0.0)
    assert updater.status == UpdateStatus()


def test_it_looks_at_once_then_every_hour_and_says_so_once(updater, repos):
    looks = []
    check = updater.check
    updater.check = lambda: looks.append(1) or check()
    updater._tick(0.0)
    assert len(looks) == 1 and not updater.status.available and updater.status.current == updater.status.latest
    new = commit(repos.main, app="2")
    updater._tick(3599.0)
    assert len(looks) == 1
    updater._tick(3600.0)
    assert updater.status.available and updater.status.latest == new
    commit(repos.main, app="3")
    updater._tick(7200.0)
    assert len(looks) == 3 and len(updater.orch.said) == 1 and "new update is available" in updater.orch.said[0][1]


def test_turning_it_on_or_another_address_looks_at_once(updater, repos, tmp_path):
    updater.orch.config.general.check_updates = False
    updater._tick(0.0)
    updater.orch.config.general.check_updates = True
    updater._tick(1.0)
    assert updater.status.checked
    updater.orch.config.general.update_url = str(tmp_path / "nowhere")
    updater._tick(2.0)
    assert "Could not check for updates" in updater.status.error and not updater.orch.said


def test_a_copy_that_is_ahead_has_nothing_to_get(updater, repos):
    """Its commit is another one than main's, but main has nothing it does not."""
    commit(repos.copy, mine="1")
    updater._tick(0.0)
    assert updater.status.current != updater.status.latest and not updater.status.available


def test_losing_the_network_keeps_what_was_found(updater, repos):
    commit(repos.main, app="2")
    updater._tick(0.0)
    repos.main.rename(repos.main.with_name("gone"))
    updater._tick(3600.0)
    assert updater.status.available and updater.status.error


def test_a_folder_inside_another_checkout_is_not_one(repos):
    inside = repos.copy / "vram_orchestrator"
    with pytest.raises(UpdateError, match="not a git checkout"):
        Checkout(inside).head()


@pytest.mark.parametrize("url", ["ext::sh -c 'touch {0}'", "--upload-pack=touch {0}", "http://127.0.0.1:1/x.git"])
def test_only_safe_transports(repos, tmp_path, url):
    with pytest.raises(UpdateError):
        Checkout(repos.copy).latest(url.format(tmp_path / "ran"))
    assert not (tmp_path / "ran").exists()


# ----- applying -----------------------------------------------------------------------------------------


def found(updater, repos, **files) -> str:
    new = commit(repos.main, **(files or {"app": "2"}))
    updater._tick(0.0)
    assert updater.status.available
    return new


def test_applying_moves_the_copy_on_and_restarts(updater, repos):
    (repos.copy / "other").write_text("my edit")  # not touched by the update: it stays
    new = found(updater, repos)
    updater.apply(When.FREE)
    updater._tick(1.0)
    assert git(repos.copy, "rev-parse", "HEAD") == new and updater.restarts == [1]
    assert (repos.copy / "app").read_text() == "2" and (repos.copy / "other").read_text() == "my edit"


def test_waiting_until_nothing_is_in_use(updater, repos):
    found(updater, repos)
    old = git(repos.copy, "rev-parse", "HEAD")
    updater.orch.services = [service(busy=True, loaded=True)]
    updater.apply(When.FREE)
    updater._tick(1.0)
    updater.orch.services = [service(loaded=True)]  # idle, but its model is still in memory
    updater._tick(2.0)
    assert updater.status.phase == Phase.WAITING and not updater.restarts
    assert git(repos.copy, "rev-parse", "HEAD") == old  # not even fetched into the copy before its time
    updater.cancel()
    updater.orch.services = [service()]
    updater._tick(3.0)
    assert updater.status.phase == Phase.IDLE and not updater.restarts
    updater.apply(When.FREE)
    updater._tick(4.0)
    assert updater.restarts == [1]


def test_update_now_waits_for_nothing(updater, repos):
    found(updater, repos)
    updater.orch.services = [service(busy=True)]
    updater.apply(When.NOW)
    updater._tick(1.0)
    assert updater.restarts == [1]


def test_a_model_that_never_unloads_does_not_keep_it_waiting():
    status = lambda **s: {"services": [service(loaded=True, idle_timeout=0, **s)], "queue": []}  # noqa: E731
    assert not U.is_free(status(idle_for=10.0)) and U.is_free(status(idle_for=301.0))
    assert not U.is_free(status(idle_for=301.0, busy=True))
    assert U.in_use(status(idle_for=301.0)) == ["llama.cpp: a model is loaded"]  # the user is still asked


@pytest.mark.parametrize("case", ["diverged", "edited", "broken", "dependencies"])
def test_what_cannot_be_applied_leaves_the_copy_as_it_was(updater, repos, monkeypatch, case):
    files, said = {"app": "2"}, ""
    if case == "diverged":
        commit(repos.copy, mine="1")
        said = "commits the update does not have"
    elif case == "edited":
        (repos.copy / "app").write_text("my edit")
        said = "overwritten"
    elif case == "broken":
        files, said = {"vram_orchestrator__tray_py": "import nothing_of_this_name"}, "does not start"
    else:
        files, said = {"uv.lock": "new"}, "could not be installed"
        uv = repos.copy.parent / "uv"
        uv.write_text("#!/bin/sh\necho no such version >&2\nexit 1\n")
        uv.chmod(0o755)
        monkeypatch.setattr(U.shutil, "which", lambda name: str(uv))
    monkeypatch.setattr(U, "_has_gui", lambda: True)
    before = git(repos.copy, "rev-parse", "HEAD")
    found(updater, repos, **files)
    app = (repos.copy / "app").read_text()
    updater.apply(When.NOW)
    updater._tick(1.0)
    assert said in updater.status.error and updater.status.phase == Phase.IDLE and not updater.restarts
    assert git(repos.copy, "rev-parse", "HEAD") == before and (repos.copy / "app").read_text() == app
    assert updater.orch.said[-1][0] == "error" and updater.status.available  # to try again


def test_the_thread_follows_the_settings(updater, repos):
    updater.orch.config.general.check_updates = False
    updater.start()
    try:
        commit(repos.main, app="2")
        time.sleep(0.1)
        assert not updater.status.checked
        updater.orch.config.general.check_updates = True
        updater.settings_changed()
        deadline = time.monotonic() + 10
        while not updater.status.available and time.monotonic() < deadline:
            time.sleep(0.02)
        updater.apply(When.FREE)
        while not updater.restarts and time.monotonic() < deadline:
            time.sleep(0.02)
        assert updater.restarts == [1]
    finally:
        updater.stop()


# ----- Settings → General ---------------------------------------------------------------------------------


@pytest.fixture
def tab(qapp):
    """make(**view) -> a General tab for an orchestrator with these attributes."""
    from vram_orchestrator.general_tab import GeneralTab

    made = []

    def make(unsaved=False, **view):
        view.setdefault("update", UpdateStatus("a" * 40, "b" * 40, True, 1.0))
        made.append(GeneralTab(GlobalConfig(), True, True, lambda f: True, fake_view(**view), lambda: unsaved))
        return made[-1]

    yield make
    for t in made:
        shiboken6.delete(t)


def test_the_section_keeps_to_the_bottom_edge(tab, qapp):
    t = tab()
    t.show()
    for height in (1200, 900, 420):  # the last is lower than the options: they scroll
        t.resize(900, height)
        qapp.processEvents()
        section = t.updates.geometry()
        assert t.height() == height and height - section.bottom() <= 15 and section.height() >= t.updates.heightForWidth(section.width())


def test_the_address_is_for_when_it_looks(tab):
    u = tab(update=UpdateStatus()).updates
    assert not u.check.isChecked() and not u.url.isEnabled() and u.url.text() == DEFAULT_UPDATE_URL
    assert u.banner.isHidden()
    u.check.setChecked(True)
    assert u.url.isEnabled()
    u.url.setText(" https://example.com/mine.git ")
    g = GlobalConfig()
    u.into(g)
    assert (g.check_updates, g.update_url) == (True, "https://example.com/mine.git")
    u.url.setText("")
    u.into(g)
    assert g.update_url == DEFAULT_UPDATE_URL


def test_the_banner_is_yellow_and_offers_the_update(tab):
    u = tab().updates
    assert not u.banner.isHidden() and "A new update is available" in u.banner_text.text()
    assert "#f7d774" in u.banner.styleSheet() and u.button.text() == "Apply update"


def press(section, qapp, monkeypatch, choose: str | None) -> list:
    """Click the button; in the question, if one comes, press `choose`. The question's buttons."""
    from PySide6.QtWidgets import QMessageBox

    shown = []

    def answer(box):
        shown.append([b.text() for b in box.buttons()] + [box.informativeText()])
        next(b for b in box.buttons() if b.text() == choose).click()

    monkeypatch.setattr(QMessageBox, "exec", answer)
    section.button.click()
    deadline = time.monotonic() + 5
    while section.calls.busy() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    return shown


@pytest.mark.parametrize("choose, when", [("Cancel update", []), ("Automatically restart when free", ["free"]),
                                          ("Update now (yolo!)", ["now"])])
def test_the_question_when_something_is_in_use(tab, qapp, monkeypatch, choose, when):
    applied = []
    u = tab(update_in_use=lambda: ["llama.cpp: a model is loaded"], update_apply=applied.append).updates
    (shown,) = press(u, qapp, monkeypatch, choose)
    assert set(shown[:3]) == {"Cancel update", "Automatically restart when free", "Update now (yolo!)"}
    assert "llama.cpp: a model is loaded" in shown[3] and applied == when


def test_no_question_when_nothing_is_in_the_way(tab, qapp, monkeypatch):
    applied = []
    assert press(tab(update_in_use=lambda: [], update_apply=applied.append).updates, qapp, monkeypatch, None) == []
    assert applied == ["free"]
    (shown,) = press(tab(unsaved=True, update_in_use=lambda: []).updates, qapp, monkeypatch, "Cancel update")
    assert "not saved" in shown[3]


def test_a_waiting_update_can_be_called_off(tab, qapp, monkeypatch):
    cancelled = []
    u = tab(update=UpdateStatus("a", "b", True, 1.0, Phase.WAITING), update_cancel=lambda: cancelled.append(1)).updates
    assert u.button.text() == "Cancel update"
    press(u, qapp, monkeypatch, None)
    assert cancelled == [1]
