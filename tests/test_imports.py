"""Every `from .module import name` in the package names something that exists. Imports inside
functions only fail when the function runs, which a test may never reach (as the control API's
process_info did once)."""

import ast
import importlib
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "vram_orchestrator"


def test_relative_imports_resolve():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    missing = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.ImportFrom) and node.level == 1):
                continue
            module = "vram_orchestrator" + (f".{node.module}" if node.module else "")
            mod = importlib.import_module(module)
            for alias in node.names:
                if not hasattr(mod, alias.name):
                    try:
                        importlib.import_module(f"{module}.{alias.name}")
                    except ImportError:
                        missing.append(f"{path.name}:{node.lineno}: {module} has no {alias.name}")
    assert not missing, "\n".join(missing)
