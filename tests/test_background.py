"""Threads start one way (background.py): named, and their failures logged and reported."""

import ast
import logging
import threading
from pathlib import Path

from vram_orchestrator.background import background

PACKAGE = Path(__file__).resolve().parent.parent / "vram_orchestrator"


def test_runs_named_and_reports_a_failure(caplog):
    seen, errors = [], []
    background(seen.append, 1, name="ok").join(2)
    assert seen == [1]

    def broken():
        assert threading.current_thread().name == "broken-task"
        raise RuntimeError("no luck")

    with caplog.at_level(logging.ERROR):
        background(broken, name="broken-task", on_error=errors.append).join(2)
    assert [str(e) for e in errors] == ["no luck"]
    assert "Background task broken-task failed" in caplog.text and "RuntimeError: no luck" in caplog.text


def test_no_module_starts_a_thread_of_its_own():
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "background.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "Thread" \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "threading":
                found.append(f"{path.name}:{node.lineno}")
    assert not found, f"use background.background() instead: {found}"
