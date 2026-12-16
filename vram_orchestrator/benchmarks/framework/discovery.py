"""Finds the benchmarks: every module and folder beside framework/ that has a Tool. Adding a file adds a benchmark.

One that cannot be loaded, or says too little about itself, is in the list with the reason (Broken): it must not
take the orchestrator or the other benchmarks with it, and who wrote it needs to see why it is not there.
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
import re
from types import ModuleType

from ...control import RpcError
from .. import __name__ as PACKAGE
from .. import __path__ as FOLDER
from .suite import WORK, Tool
from .types import Setting

log = logging.getLogger(__name__)

NOT_ONE = "framework"


class Broken(Tool):
    """Stands in the list for a benchmark that cannot be used."""

    about = "This benchmark could not be loaded."
    order = 1_000_000

    def __init__(self, module: str, problem: str):
        self.id = f"{module}.py"  # (no benchmark's own id has a dot)
        self.title = module
        self.problem = problem

    def settings(self, config) -> list[Setting]:
        raise RpcError(self.problem)


def load_tools() -> list[Tool]:
    """One of every benchmark, in the order they are listed in."""
    found: dict[str, Tool] = {}
    broken: list[Tool] = []
    for info in sorted(pkgutil.iter_modules(FOLDER), key=lambda i: i.name):
        if info.name == NOT_ONE or info.name.startswith("_"):
            continue
        try:
            classes = _tools_of(importlib.import_module(f"{PACKAGE}.{info.name}"))
            if not classes:
                raise ValueError("it has no benchmark: a class made from Tool")
            for cls in classes:
                tool = cls()
                _check(tool, found)
                found[tool.id] = tool
        except (Exception, SystemExit) as e:  # noqa: BLE001 - whatever is in the file
            log.exception("The benchmark %s could not be loaded", info.name)
            broken.append(Broken(info.name, f"{info.name} could not be loaded: {type(e).__name__}: {e}"))
    return sorted([*found.values(), *broken], key=lambda t: (t.order, t.title.lower()))


def _tools_of(module: ModuleType) -> list[type[Tool]]:
    """The benchmarks a module defines, not those it imports."""
    ours = lambda cls: cls.__module__ == module.__name__ or cls.__module__.startswith(f"{module.__name__}.")  # noqa: E731
    return [v for name, v in vars(module).items()
            if isinstance(v, type) and issubclass(v, Tool) and ours(v) and not name.startswith("_")]


def _check(tool: Tool, found: dict[str, Tool]) -> None:
    for what in ("id", "title", "about"):
        if not isinstance(getattr(tool, what, None), str) or not getattr(tool, what):
            raise ValueError(f"{type(tool).__name__} has no {what}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", tool.id) or tool.id == WORK:
        raise ValueError(f"its id {tool.id!r} cannot name a folder: use a-z, 0-9, - and _ (and not {WORK!r})")
    if tool.id in found:
        raise ValueError(f"its id {tool.id!r} is {found[tool.id].title}'s")
