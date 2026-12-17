"""Runs a function a model wrote, and checks what it returns (__init__.py).

    python -I -S sandbox.py job.json      {"code": ..., "checks": [[expression, expected], ...]}

It prints a line of JSON for every check that fails, [expression, expected, got], as it goes (the code may never
end), and [] at the end. Code that cannot be loaded fails one check without an expression. This file is run as a program
of its own and imports nothing of the orchestrator.

The code comes from a model, so it gets no way to anything but computing: no file, network, process or module
but a few that only compute (and of those only what they list as theirs), no names or attributes that lead
from an object to the interpreter, and limits on time, memory and output. What needs more than that fails its
check, which is the safe way round.

This is a crude sandbox all the same: Python was not made to be fenced in from within, and there is no barrier of
the system's around the process. It stops accidents, not code that means to get out; the user is told so before
each start (CODE_WARNING), and can leave the code tasks out.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import json
import resource
import sys
import types

CPU_SECONDS = 5
MEMORY = 512 * 1024**2
OUTPUT = 1024**2

# Modules the code may import, and what of them.
MODULES = {
    "math": None, "itertools": None, "heapq": None, "bisect": None, "string": ("ascii_letters", "ascii_lowercase",
    "ascii_uppercase", "digits", "hexdigits", "punctuation", "whitespace"),
    "collections": ("Counter", "OrderedDict", "defaultdict", "deque", "namedtuple"),
    "collections.abc": ("Callable", "Hashable", "Iterable", "Iterator", "Mapping", "MutableMapping", "Sequence"),
    "dataclasses": ("dataclass", "field"),
    "functools": ("cache", "cmp_to_key", "lru_cache", "reduce"),
    "re": ("compile", "escape", "findall", "finditer", "fullmatch", "match", "search", "split", "sub", "I", "IGNORECASE", "M",
           "MULTILINE", "S", "DOTALL", "X", "VERBOSE"),
    "typing": ("Any", "Callable", "Dict", "Generic", "Iterable", "Iterator", "List", "Optional", "Sequence", "Set", "Tuple",
               "TypeVar", "Union"),
    "__future__": ("annotations",),
}
BUILTINS = (
    "abs all any bin bool bytes callable chr complex dict divmod enumerate filter float frozenset hash hex id int "
    "isinstance issubclass iter len list map max min next object oct ord pow property range repr reversed round set "
    "slice sorted staticmethod classmethod str sum super tuple zip True False None NotImplemented Ellipsis "
    "__build_class__").split()
# Attributes that lead from a generator, a traceback or a class to frames, globals and other classes.
FORBIDDEN = {"mro", "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code",
             "tb_frame", "tb_next", "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "func_globals"}


class Refused(Exception):
    pass


def look(tree: ast.AST) -> None:
    """Refuse code that names what it must not reach."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN or node.attr.startswith("__") and node.attr != "__init__"):
            raise Refused(f"it uses .{node.attr}")
        # `case object(__class__=x)` reads an attribute too.
        if isinstance(node, ast.MatchClass) and any(a in FORBIDDEN or a.startswith("__") for a in node.kwd_attrs):
            raise Refused("it matches a hidden attribute")
        if isinstance(node, ast.Name) and node.id.startswith("__") and node.id != "__name__":
            raise Refused(f"it uses {node.id}")


def importer(name, _globals=None, _locals=None, _fromlist=(), level=0):
    if level or name not in MODULES:
        raise ImportError(f"{name} is not available here")
    module, only = importlib.import_module(name), MODULES[name]
    # Never the module itself: it would lead to every module it uses.
    names = only or [n for n in dir(module) if not n.startswith("_") and not isinstance(getattr(module, n), types.ModuleType)]
    return types.SimpleNamespace(**{n: getattr(module, n) for n in names})


def plain(value):
    """As JSON has it: a tuple equals the list of the same values."""
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return value


def check(code: str, checks: list, say) -> None:
    """say(expression, expected, got) for every check that fails."""
    names = {n: getattr(builtins, n) for n in BUILTINS}
    names |= {n: v for n, v in vars(builtins).items() if isinstance(v, type) and issubclass(v, Exception)}
    names |= {"__import__": importer, "print": lambda *a, **k: None, "type": lambda value: type(value)}
    scope = {"__builtins__": names, "__name__": "answer"}
    try:
        tree = ast.parse(code)
        look(tree)
        exec(compile(tree, "answer", "exec"), scope)  # noqa: S102 - see the top of this file
    except Refused as e:
        say("", "code that can be run", f"not run: {e}")
        return
    except BaseException as e:  # noqa: BLE001 - whatever it does is a failed check
        say("", "code that can be run", f"{type(e).__name__}: {e}")
        return
    for expression, expected in checks:
        try:
            got = plain(eval(expression, scope))  # noqa: S307 - the benchmark's own expression
            if got == expected:
                continue
            shown = f"{got!r:.300}"
        except BaseException as e:  # noqa: BLE001
            if expected == f"raises {type(e).__name__}":
                continue
            shown = f"raises {type(e).__name__}"
        wanted = expected if isinstance(expected, str) and expected.startswith("raises ") else repr(expected)
        say(expression, wanted, shown)


def limit() -> None:
    for what, most in ((resource.RLIMIT_CPU, CPU_SECONDS), (resource.RLIMIT_AS, MEMORY), (resource.RLIMIT_FSIZE, OUTPUT),
                       (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(what, (most, most))


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        job = json.load(f)
    for module in MODULES:  # before the limits; and what they import is loaded without the code's builtins
        importlib.import_module(module)
    sys.modules["answer"] = types.ModuleType("answer")  # dataclasses looks up the module of a class
    limit()
    check(job["code"], job["checks"], lambda *failed: print(json.dumps(failed), flush=True))
    print("[]")
