"""The Logs tab: levels and times of lines, reading logs a piece at a time, and the tab itself."""

import os
from types import SimpleNamespace

import pytest

from vram_orchestrator import logs


@pytest.mark.parametrize("line, level", [
    ("2026-12-04 20:07:48,953 INFO vram_orchestrator.api: API listening", "info"),
    ("2026-12-04 20:07:48,953 WARNING vram_orchestrator: slow", "warning"),
    ("[2026-12-04 19:30:45] 0.00.779.628 I srv  server_on_li: listening on http://0.0.0.0:8081", "info"),
    ("[2026-12-04 19:30:45] 0.00.744.520 W srv  server_setup: security: no API key", "warning"),
    ("0.01.000.000 E srv  load: failed to load model", "error"),
    ("0.00.000.100 D ggml: loading", "debug"),
    ("\x1b[1m\x1b[33m[WARNING]\x1b[0m [ComfyUI-Manager] disabled", "warning"),
    ("WARNI [open_webui.env] no key", "warning"),
    ("INFO:     Started server process [2208362]", "info"),
    ("ERROR:    Exception in ASGI application", "error"),
    ("time=1 level=error msg=boom", "error"),
    ("CRITICAL: out of disk", "critical"),
    ("torch.OutOfMemoryError: CUDA out of memory", "error"),
    ("UserWarning: TypedStorage is deprecated", "warning"),
    ("[2026-12-04 20:16:01] ===== exited unexpectedly (code 143)", "error"),
    ("[2026-12-04 20:16:01] [vram-orchestrator] a model loaded without asking; that load was NOT gated", "warning"),
    ("Model loaded in 3.2 s", "info"),
])
def test_level_of(line, level):
    assert logs.level_of(line) == level


def test_continuation_lines_keep_the_level_above():
    lines = ["Traceback (most recent call last):", '  File "x.py", line 1, in <module>', "> File \"y.py\"",
             "During handling of the above exception, another exception occurred:", "",
             "ValueError: bad", "next normal line"]
    levels, previous = [], "info"
    for line in lines:
        previous = logs.level_of(line, previous)
        levels.append(previous)
    assert levels == ["error"] * 6 + ["info"]


def test_time_of():
    assert logs.time_of("[2026-12-04 19:30:45] x") == "2026-12-04 19:30:45"
    assert logs.time_of("2026-10-11 03:33:14,328 INFO a: b") == "2026-10-11 03:33:14"
    assert logs.time_of("===== 2026-11-16 12:26:00 starting: x") == "2026-11-16 12:26:00"
    assert logs.time_of("no stamp") is None


def test_split_lines_cleans_and_splits_progress_bars():
    assert logs.split_lines("a\r 10%\r 20%\nb\x1b[32m!\x1b[0m\n", raw=True) == ["a", " 10%", " 20%", "b!", ""]
    assert logs.split_lines("a\rb\n", raw=False) == ["a\rb", ""]


def test_read_chunk_reads_complete_lines_and_follows(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("first line\nsecond line\nthird, unfinished")
    r = logs.read_chunk(path, None)
    assert r == {"text": "first line\nsecond line\n", "offset": 23, "reset": True}
    with open(path, "a") as f:
        f.write(" now done\nfourth\n")
    r = logs.read_chunk(path, r["offset"])
    assert r["text"] == "third, unfinished now done\nfourth\n" and not r["reset"]
    assert logs.read_chunk(path, r["offset"])["text"] == ""


def test_read_chunk_starts_inside_the_file_at_a_line(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("".join(f"line {i}\n" for i in range(1000)))
    r = logs.read_chunk(path, None, initial=50)
    assert r["text"].startswith("line ") and r["text"].endswith("line 999\n") and len(r["text"]) <= 50


def test_read_chunk_starts_over_after_emptying_or_a_flood(tmp_path):
    path = tmp_path / "x.log"
    path.write_text("a\nb\n")
    r = logs.read_chunk(path, None)
    path.write_text("c\n")  # emptied and written again (a service restarted)
    assert logs.read_chunk(path, r["offset"]) == {"text": "c\n", "offset": 2, "reset": True}
    path.write_text("x\n" * 100)
    assert logs.read_chunk(path, 2, initial=10, most=20)["reset"]
    assert logs.read_chunk(tmp_path / "missing.log", None)["text"] == ""


@pytest.fixture
def fake(tmp_path):
    (tmp_path / "logs" / "raw").mkdir(parents=True)
    procs = {}
    for sid, name in (("llama", "llama.cpp"), ("comfy", "ComfyUI")):
        procs[sid] = SimpleNamespace(cfg=SimpleNamespace(name=name), log_path=tmp_path / "logs" / f"{sid}.log",
                                     log=SimpleNamespace(raw_path=tmp_path / "logs" / "raw" / f"{sid}.out"))
    orch = SimpleNamespace(procs=procs, request_log=SimpleNamespace(path=tmp_path / "logs" / "requests.log",
                                                                    raw_path=tmp_path / "logs" / "raw" / "requests.out"))
    orch.log_sources = lambda: logs.sources(orch)
    orch.read_logs = lambda reqs: logs.read_logs(orch, reqs, tmp_path)
    orch.clear_logs = lambda sids: logs.clear_logs(orch, sids, tmp_path)
    (tmp_path / "orchestrator.log").write_text("2026-12-04 10:00:00,000 INFO vram_orchestrator: started\n")
    (tmp_path / "logs" / "llama.log").write_text(
        "[2026-12-04 10:00:01] ===== starting: llama-server\n"
        "[2026-12-04 10:00:03] 0.00.1 E srv  load: failed\n"
    )
    (tmp_path / "logs" / "comfy.log").write_text("[2026-12-04 10:00:02] To see the GUI go to: http://127.0.0.1:8188\n")
    (tmp_path / "logs" / "raw" / "comfy.out").write_text("Total VRAM 12288 MB\n 50%|#####\r100%|##########\n")
    return orch, tmp_path


def select(tab, name):
    for i in range(tab.sources.count()):
        if tab.sources.item(i).text() == name:
            tab.sources.setCurrentRow(i)
            return
    raise AssertionError(name)


def test_tab_lists_each_log_with_all_logs_then_a_line_and_the_request_logs(qapp, fake):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFrame

    from vram_orchestrator.logs_tab import RAW_TIP, LogsTab

    tab = LogsTab(fake[0])
    assert [tab.sources.item(i).text() for i in range(tab.sources.count())] == [
        "VRAM Orchestrator", "llama.cpp", "ComfyUI", "All logs", "", "Request logs"]
    line = tab.sources.item(4)
    assert line.flags() == Qt.NoItemFlags and isinstance(tab.sources.itemWidget(line), QFrame)
    assert tab.raw.text() == "Raw logs" and tab.raw.toolTip() == RAW_TIP
    assert [b.text() for b in tab.levels.values()] == ["Debug", "Info", "Warning", "Error", "Critical"]


def test_tab_shows_follows_filters_and_merges(qapp, fake):
    from vram_orchestrator.logs_tab import LogsTab

    orch, root = fake
    tab = LogsTab(orch)
    select(tab, "llama.cpp")
    assert tab.text.toPlainText().splitlines() == [
        "[2026-12-04 10:00:01] ===== starting: llama-server", "[2026-12-04 10:00:03] 0.00.1 E srv  load: failed"]
    with open(root / "logs" / "llama.log", "a") as f:
        f.write("[2026-12-04 10:00:04] 0.00.2 I srv  listening on http://0.0.0.0:8081\n")
    tab.refresh()
    assert tab.text.toPlainText().endswith("listening on http://0.0.0.0:8081")

    tab.levels["info"].setChecked(False)  # errors only (and the rest that is not info)
    assert tab.text.toPlainText() == "[2026-12-04 10:00:03] 0.00.1 E srv  load: failed"
    tab.levels["info"].setChecked(True)

    select(tab, "All logs")
    lines = tab.text.toPlainText().splitlines()
    assert [line.split(" │ ")[0].strip() for line in lines] == [
        "VRAM Orchestrator", "llama.cpp", "ComfyUI", "llama.cpp", "llama.cpp"]  # by time

    tab.raw.setChecked(True)
    select(tab, "ComfyUI")
    assert tab.text.toPlainText().splitlines() == ["Total VRAM 12288 MB", " 50%|#####", "100%|##########"]

    (root / "logs" / "raw" / "comfy.out").write_text("restarted\n")  # emptied when the service starts again
    tab.refresh()
    assert tab.text.toPlainText() == "restarted"


def test_clear_one_log_without_asking(qapp, fake, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail(f"warning: {a[2]}"))  # never block

    from vram_orchestrator.logs_tab import LogsTab

    orch, root = fake
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.Yes)
    tab = LogsTab(orch)
    select(tab, "llama.cpp")
    assert tab.clear.text() == "Clear log" and tab.text.toPlainText()
    tab.clear.click()
    assert not asked and tab.text.toPlainText() == ""
    assert (root / "logs" / "llama.log").read_text() == ""
    assert (root / "logs" / "comfy.log").read_text()  # the others are left alone
    with open(root / "logs" / "llama.log", "a") as f:  # the tool goes on writing
        f.write("[2026-12-04 11:00:00] after the clear\n")
    tab.refresh()
    assert tab.text.toPlainText() == "[2026-12-04 11:00:00] after the clear"

    select(tab, "ComfyUI")  # the consolidated log and the console output, whichever is shown
    tab.clear.click()
    assert (root / "logs" / "raw" / "comfy.out").read_text() == "" and (root / "logs" / "comfy.log").read_text() == ""
    assert (root / "logs" / "raw" / "comfy.out").exists() and (root / "logs" / "comfy.log").exists()


def test_clear_all_logs_asks_first(qapp, fake, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: pytest.fail(f"warning: {a[2]}"))  # never block

    from vram_orchestrator.logs_tab import LogsTab

    orch, root = fake
    answer = [QMessageBox.No]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or answer[0])
    tab = LogsTab(orch)
    select(tab, "All logs")
    assert tab.clear.text() == "Clear all logs"
    tab.clear.click()
    assert asked == ["Clear all logs"] and (root / "logs" / "llama.log").read_text()
    answer[0] = QMessageBox.Yes
    tab.clear.click()
    for path in (root / "orchestrator.log", root / "logs" / "llama.log", root / "logs" / "comfy.log",
                 root / "logs" / "raw" / "comfy.out"):
        assert path.exists() and path.read_text() == "", path  # emptied, never removed
    assert not (root / "logs" / "raw" / "llama.out").exists()  # one that did not exist is not made
    assert tab.text.toPlainText() == ""
    select(tab, "llama.cpp")
    assert tab.clear.text() == "Clear log"


def test_clearing_keeps_the_file_a_running_tool_writes_to(tmp_path):
    """A running tool holds its log open for appending: the file is emptied in place (same inode),
    and the tool's next line lands at its start."""
    log = tmp_path / "logs" / "t.log"
    raw = tmp_path / "logs" / "raw" / "t.out"
    raw.parent.mkdir(parents=True)
    log.write_text("old consolidated\n")
    orch = SimpleNamespace(procs={"t": SimpleNamespace(cfg=SimpleNamespace(name="T"), log_path=log,
                                                       log=SimpleNamespace(raw_path=raw))})
    with open(raw, "ab", buffering=0) as tool:  # as processes.py opens it for the tool (O_APPEND)
        tool.write(b"line 1\nline 2\n")
        inode = raw.stat().st_ino
        assert logs.clear_logs(orch, ["t"], tmp_path) == []
        assert raw.exists() and raw.stat().st_ino == inode and raw.read_bytes() == b""
        assert log.exists() and log.read_text() == ""
        tool.write(b"line 3\n")
    assert raw.read_bytes() == b"line 3\n"  # no hole of zeros where the old lines were


def test_clearing_reports_what_it_could_not_empty(tmp_path):
    log = tmp_path / "ro.log"
    log.write_text("x\n")
    log.chmod(0o444)
    orch = SimpleNamespace(procs={"t": SimpleNamespace(cfg=SimpleNamespace(name="T"), log_path=log,
                                                       log=SimpleNamespace(raw_path=tmp_path / "none.out"))})
    try:
        errors = logs.clear_logs(orch, ["t"], tmp_path)
    finally:
        log.chmod(0o644)
    if os.geteuid() != 0:
        assert len(errors) == 1 and str(log) in errors[0] and log.read_text() == "x\n"


def test_request_logs_first_of_each_kind_or_every_request(qapp, fake):
    from vram_orchestrator.logs_tab import LogsTab

    orch, root = fake
    (root / "logs" / "requests.log").write_text(
        "[2026-12-04 10:00:05] Gate proxy (llama.cpp): From: 127.0.0.1\tPOST /v1/chat/completions\tQwen (waited 3 s)\n")
    (root / "logs" / "raw" / "requests.out").write_text(
        "[2026-12-04 10:00:05] Gate proxy (llama.cpp): From: 127.0.0.1\tPOST /v1/chat/completions\tQwen (waited 3 s)\n"
        "[2026-12-04 10:00:09] Gate proxy (llama.cpp): From: 127.0.0.1\tPOST /v1/chat/completions\tQwen (waited 0 s)\n")
    tab = LogsTab(orch)
    select(tab, "Request logs")
    assert tab.text.toPlainText().count("Gate proxy") == 1
    tab.raw.setChecked(True)
    assert tab.text.toPlainText().count("Gate proxy") == 2
    select(tab, "All logs")
    assert "Gate proxy" not in tab.text.toPlainText()  # the tools' logs only
