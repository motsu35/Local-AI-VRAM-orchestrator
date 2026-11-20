"""Short service logs (vram_orchestrator.toollog) and the plugin client's gating messages."""

import importlib
import logging
import sys
import time
from pathlib import Path

from vram_orchestrator.toollog import LogFilter, ServiceLog

ROOT = Path(__file__).resolve().parent.parent


def kept(lines):
    f = LogFilter()
    return [line for line in lines if f.keep(line)]


def test_keeps_startup_errors_and_gating_only():
    lines = [
        "14.42.886.973 I srv  proxy_reques: proxying request to model Qwen on port 60271",
        "0.00.645.667 I srv  llama_server: listening on http://0.0.0.0:8081",
        '2026-11-18 15:27:37.577 | INFO     | uvicorn - 127.0.0.1:44758 - "GET /api/v1/chats/pinned HTTP/1.1" 200',
        "[strata] thinking: 1464 of budget 97362 (max 129815) tokens, 6.8 tok/s, 230 s",
        "1.23.456.789 E srv  load_model: failed to load model",
        "[INFO] To see the GUI go to: http://127.0.0.1:8188",
        " 45%|████▌     | 9/20 [00:03<00:04,  2.61it/s]",
        "[vram-orchestrator] gating model loads as service 'comfyui' via http://127.0.0.1:9555",
        "[vram-orchestrator] waiting for GPU memory (queue position 1): waiting for llama.cpp to unload",
        "[strata] stopped",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    ]
    assert kept(lines) == [
        "0.00.645.667 I srv  llama_server: listening on http://0.0.0.0:8081",
        "1.23.456.789 E srv  load_model: failed to load model",
        "[INFO] To see the GUI go to: http://127.0.0.1:8188",
        "[vram-orchestrator] gating model loads as service 'comfyui' via http://127.0.0.1:9555",
        "[strata] stopped",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
    ]


def test_keeps_whole_traceback():
    lines = [
        "got prompt",
        "Traceback (most recent call last):",
        '  File "main.py", line 3, in <module>',
        "    run()",
        "ValueError: bad value",
        "Prompt executed in 1.00 seconds",
    ]
    assert kept(lines) == lines[1:5]


def test_tail_writes_short_log_and_feeds_every_line(tmp_path):
    seen = []
    log = ServiceLog(tmp_path / "svc.log", tmp_path / "raw" / "svc.out", seen.append)
    raw = log.open_raw()
    log.attach(from_start=True)
    raw.write(b"loading\n 10%|#  | 1/10 [00:01<00:09,  1.00it/s]\r 20%|## | 2/10 [00:02<00:08,  1.00it/s]\r")
    raw.write(b"\x1b[31mRuntimeError: boom\x1b[0m\npartial")
    deadline = time.monotonic() + 5
    while len(seen) < 4 and time.monotonic() < deadline:
        time.sleep(0.05)
    log.detach(wait=True)
    raw.close()
    assert seen == [
        "loading",
        " 10%|#  | 1/10 [00:01<00:09,  1.00it/s]",
        " 20%|## | 2/10 [00:02<00:08,  1.00it/s]",
        "RuntimeError: boom",
        "partial",  # flushed when the tail stops
    ]
    text = (tmp_path / "svc.log").read_text()
    assert "RuntimeError: boom" in text
    assert "loading" not in text and "it/s" not in text


def test_full_mode_writes_everything(tmp_path):
    log = ServiceLog(tmp_path / "svc.log", tmp_path / "raw" / "svc.out")
    log.full = True
    raw = log.open_raw()
    log.attach(from_start=True)
    raw.write(b"one\ntwo\n")
    raw.close()
    log.detach(wait=True)
    text = (tmp_path / "svc.log").read_text()
    assert "one" in text and "two" in text


def test_client_logs_gating_state_only_when_it_changes(monkeypatch, caplog):
    sys.path.insert(0, str(ROOT / "plugins" / "common"))
    try:
        client = importlib.reload(importlib.import_module("vram_orch_client"))
    finally:
        sys.path.pop(0)
    answers = iter(
        [{"status": "granted"}, {"status": "wait", "retry_after": 0}, {"status": "granted"}, None, None, {"status": "granted"}]
    )
    monkeypatch.setattr(client, "_post", lambda *a, **k: next(answers))
    caplog.set_level(logging.DEBUG, logger="vram_orchestrator")
    for _ in range(5):
        client.acquire("comfyui", "SDXL", 1)
    messages = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert len(messages) == 3
    assert "gated by the orchestrator" in messages[0]
    assert "unreachable" in messages[1] and "NOT gated" in messages[1]
    assert "gated by the orchestrator" in messages[2]
