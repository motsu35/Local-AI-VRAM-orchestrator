"""What the preset editors can complete: option names (and allowed values) read from each
program's --help, and PolyStrata's profile keys.

- llama.cpp: `llama-server --help` of the configured binary. Preset keys are the long option
  names without the dashes.
- PolyStrata engine flags: `--help` of the profile's engine (strata-poly and strata differ).
- PolyStrata profile keys: the documented ones (serve/runconfig.py's EDITABLE table, read
  without running it) plus every key already in the user's profiles. PolyStrata reads more
  keys than it documents; `undocumented_keys` guesses at them from its source for the
  editor's info note. Those are not completed.

Everything here fails soft: a help text or file that cannot be read gives no completions.
"""

from __future__ import annotations

import ast
import difflib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

HELP_TIMEOUT = 5


@dataclass(frozen=True)
class Entry:
    name: str  # what is inserted
    description: str = ""
    suffix: str = " = "  # appended after the name (nothing for a flag without a value)
    values: tuple[str, ...] = ()  # allowed values, completed after "="


@dataclass
class _Option:
    names: list[str]
    hint: str
    description: list[str] = field(default_factory=list)
    values: list[str] = field(default_factory=list)
    env: str = ""


# ----- --help ---------------------------------------------------------------------------

# An option line: up to 4 spaces, names (-c,    --ctx-size), an optional argument hint after one
# space, then two or more spaces and the description (absent when the names column overflows).
_OPTION = re.compile(r"^ {0,4}-[^\s]")
_ALLOWED = re.compile(r"allowed values:\s*(.+)$", re.I)
_ENV = re.compile(r"^\(env:\s*([A-Z0-9_]+)\)")


def _split_option(line: str) -> tuple[list[str], str, str]:
    """'-c,    --ctx-size N      size of ...' -> (['-c', '--ctx-size'], 'N', 'size of ...')"""
    names, rest = [], line
    while True:
        m = re.match(r"\s*(-{1,2}[A-Za-z0-9][\w.-]*)(,?)", rest)
        if not m:
            break
        names.append(m.group(1))
        rest = rest[m.end() :]
        if not m.group(2):
            break
    hint, desc = "", rest.strip()
    if m := re.match(r" (\S.*?)(?: {2,}(\S.*))?$", rest):  # one space: an argument hint first
        hint, desc = m.group(1), m.group(2) or ""
    return names, hint, desc


def _hint_values(hint: str) -> list[str]:
    """Values an argument hint spells out: [on|off|auto], <0|1>, direct|mmap|ram, a,b,c."""
    h = hint.strip("[]<>{}() ")
    for sep in ("|", ","):
        parts = [p.strip() for p in h.split(sep)]
        if len(parts) > 1 and all(re.fullmatch(r"[\w.+-]+", p) for p in parts):
            return parts
    return []


def parse_help(text: str) -> list[_Option]:
    options: list[_Option] = []
    current: _Option | None = None
    for line in text.splitlines():
        if _OPTION.match(line):
            names, hint, desc = _split_option(line)
            if names:
                current = _Option(names, hint, [desc] if desc else [], _hint_values(hint))
                options.append(current)
                continue
        if current is None or not line.strip():
            current = None if not line.strip() else current
            continue
        if not line.startswith("     "):  # not a continuation (deeper indent): a heading or usage
            current = None
            continue
        text_ = line.strip()
        if allowed := _ALLOWED.search(text_):
            current.values = [v.strip() for v in re.split(r"[,|]", allowed.group(1)) if v.strip()]
        elif env := _ENV.match(text_):
            current.env = env.group(1)
        elif not text_.startswith("(env:"):
            current.description.append(text_)
    return options


@lru_cache(maxsize=16)
def _help_text(binary: str, mtime: float) -> str:
    try:
        r = subprocess.run(
            [binary, "--help"], capture_output=True, text=True, timeout=HELP_TIMEOUT, stdin=subprocess.DEVNULL
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout + "\n" + r.stderr


def help_text(binary: str | os.PathLike | None) -> str:
    if not binary:
        return ""
    if os.sep not in str(binary):
        binary = shutil.which(str(binary)) or binary  # a bare command name: look it up on PATH
    try:
        return _help_text(str(binary), os.path.getmtime(binary))
    except OSError:
        return ""


def _description(opt: _Option) -> str:
    desc = " ".join(opt.description)
    return f"{opt.hint}  {desc}".strip() if opt.hint else desc


def llama_entries(binary) -> list[Entry]:
    """Preset keys for llama-server: each long option name without its dashes."""
    out: dict[str, Entry] = {}
    for opt in parse_help(help_text(binary)):
        desc = _description(opt)
        for n in opt.names:
            if n.startswith("--") and n[2:] not in out:
                out[n[2:]] = Entry(n[2:], desc, " = ", tuple(opt.values))
    return list(out.values())


# Keys llama-server's preset loader takes that are not command-line options (common/arg.cpp,
# common_params_add_preset_options), and the one key it skips.
LLAMA_PRESET_ONLY = (
    Entry("load-on-startup", "NAME  in server router mode, autoload this model on startup"),
    Entry("stop-timeout", "SECONDS  in server router mode, force-kill model instance after this many seconds of "
          "graceful shutdown"),
    Entry("dedup-cache-models", "0|1  in server router mode, hide a cached model from the model list when this "
          "preset resolves to the same model file", values=("0", "1")),
    Entry("version", "the preset file format's version (reserved)"),
)


def llama_keys(binary) -> dict[str, Entry]:
    """Every key llama-server's preset loader accepts (common/preset.cpp): each option name,
    long or short, without its dashes (negations such as no-mmap included), each option's
    LLAMA_ARG_* environment name, and the preset-only keys. Each maps to the option's entry
    (named by its long name). Empty when the help cannot be read: then nothing can be judged."""
    out: dict[str, Entry] = {}
    options = parse_help(help_text(binary))
    if not options:
        return out
    for opt in options:
        long_names = [n[2:] for n in opt.names if n.startswith("--")]
        entry = Entry(long_names[0] if long_names else opt.names[0].lstrip("-"), _description(opt), " = ",
                      tuple(opt.values))
        keys = [n.lstrip("-") for n in opt.names]
        if opt.env:
            keys.append(opt.env)
            if any(n.startswith("--no-") for n in opt.names):
                keys.append(opt.env.replace("LLAMA_ARG_", "LLAMA_ARG_NO_", 1))
        for k in keys:
            out.setdefault(k, entry)
    for e in LLAMA_PRESET_ONLY:
        out.setdefault(e.name, e)
    return out


def engine_flags(binary) -> dict[str, Entry]:
    """Every flag of a PolyStrata engine (short ones too), with its dashes -> its entry."""
    out: dict[str, Entry] = {}
    for opt in parse_help(help_text(binary)):
        long_names = [n for n in opt.names if n.startswith("--")]
        entry = Entry(long_names[0] if long_names else opt.names[0], _description(opt),
                      " = " if opt.hint else "", tuple(opt.values))
        for n in opt.names:
            out.setdefault(n, entry)
    return out


def suggest(key: str, known) -> str | None:
    """The known key `key` was probably meant to be: the same with - and _ swapped or another
    case, else the closest spelling."""
    known = list(known)
    if key in known:
        return None
    norm = {k.replace("_", "-").lower(): k for k in known}
    if (k := norm.get(key.replace("_", "-").lower())) is not None and k != key:
        return k
    close = difflib.get_close_matches(key.replace("_", "-").lower(), list(norm), n=1, cutoff=0.8)
    return norm[close[0]] if close else None


def engine_entries(binary) -> list[Entry]:
    """Engine flags of a PolyStrata engine (strata-poly, strata), with their dashes."""
    out: dict[str, Entry] = {}
    for opt in parse_help(help_text(binary)):
        desc = _description(opt)
        for n in opt.names:
            if n.startswith("--") and n not in out:
                out[n] = Entry(n, desc, " = " if opt.hint else "", tuple(opt.values))
    return list(out.values())


# ----- PolyStrata profile keys ----------------------------------------------------------


def polystrata_root(*candidates: Path | None) -> Path | None:
    """The PolyStrata checkout: the first candidate (or a parent) holding serve/runconfig.py."""
    for c in candidates:
        if c is None:
            continue
        for d in (c, *list(c.parents)[:2]):
            if (d / "serve" / "runconfig.py").is_file():
                return d
    return None


@lru_cache(maxsize=4)
def _documented(path: str, mtime: float) -> tuple[Entry, ...]:
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return ()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "EDITABLE" for t in node.targets):
            try:
                table = ast.literal_eval(node.value)
            except ValueError:
                return ()
            out = []
            for row in table:
                if not (isinstance(row, tuple) and len(row) >= 3 and isinstance(row[0], str)):
                    continue
                key, kind, help_ = row[0], row[1], str(row[2])
                if isinstance(kind, tuple) and kind and kind[0] == "arg":
                    continue  # an engine flag; the engine's --help has it
                values = tuple(kind[1]) if isinstance(kind, tuple) and kind[0] == "enum" else ()
                if kind == "bool":
                    values = ("true", "false")
                out.append(Entry(key, help_, " = ", values))
            return tuple(out)
    return ()


def documented_keys(root: Path | None) -> list[Entry]:
    if root is None:
        return []
    path = root / "serve" / "runconfig.py"
    try:
        return list(_documented(str(path), path.stat().st_mtime))
    except OSError:
        return []


@lru_cache(maxsize=4)
def _setup_keys(path: str, mtime: float) -> frozenset[str]:
    """SETUP_KEYS in PolyStrata's setup.py: the profile keys setup writes itself (port, gpu, ...)."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return frozenset()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SETUP_KEYS" for t in node.targets):
            value = node.value
            if isinstance(value, ast.Call) and value.args:  # frozenset({...})
                value = value.args[0]
            try:
                keys = ast.literal_eval(value)
            except ValueError:
                return frozenset()
            return frozenset(k for k in keys if isinstance(k, str))
    return frozenset()


def setup_keys(root: Path | None) -> frozenset[str]:
    if root is None:
        return frozenset()
    path = root / "setup.py"
    try:
        return _setup_keys(str(path), path.stat().st_mtime)
    except OSError:
        return frozenset()


def keys_in_use(settings: list[dict[str, str]]) -> list[Entry]:
    """Profile keys (not engine flags) found in the user's profiles' own settings."""
    names = sorted({k for s in settings for k in s if not k.startswith("--")})
    return [Entry(k, "found in your profiles") for k in names]


_KEY_READS = (
    re.compile(r"\b(?:cfg|config|run_cfg|settings)\.get\(\s*[\"']([a-z_][a-z0-9_]*)[\"']"),
    re.compile(r"\b(?:cfg|config|run_cfg|settings)\[\s*[\"']([a-z_][a-z0-9_]*)[\"']\s*\]"),
)


@lru_cache(maxsize=4)
def _keys_read(serve_dir: str, stamp: tuple) -> frozenset[str]:
    found = set()
    for path in Path(serve_dir).glob("*.py"):
        if path.name.startswith("test_"):
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for pattern in _KEY_READS:
            found.update(pattern.findall(source))
    return frozenset(found)


def undocumented_keys(root: Path | None, covered: set[str], skip: set[str] = frozenset()) -> list[str]:
    """Best-effort guess at the profile keys PolyStrata reads that will not complete: every
    `cfg.get("key")` / `cfg["key"]` in its server code, minus the keys that do complete
    (`covered`, compared by their first part) and `skip`. Some of them belong to nested blocks
    ("vision", "images", ...) rather than the top level."""
    if root is None:
        return []
    serve = root / "serve"
    try:
        stamp = tuple(sorted((p.name, p.stat().st_mtime) for p in serve.glob("*.py")))
    except OSError:
        return []
    tops = {c.split(".", 1)[0] for c in covered}
    return sorted(k for k in _keys_read(str(serve), stamp) if k not in tops and k not in skip)
