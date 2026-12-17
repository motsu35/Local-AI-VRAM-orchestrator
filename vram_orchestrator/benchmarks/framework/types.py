"""What a benchmark (suite.Tool) declares and shows: its settings, its tables, its runs. Plain data,
which the control API carries, the GUI draws (bench_tab.py), and state/benchmarks keeps. A field added here
needs a plain default: the results of older versions do not have it."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from ...control import RpcError

MODEL = "model"  # the key of the setting that names the model, where a tool has one


class Kind(StrEnum):
    CHOICE = "choice"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    TEXT = "text"
    PICK = "pick"  # any of `choices`; its value is the list of those left out, so that a new one is in


@dataclass
class Setting:
    key: str
    label: str
    kind: Kind
    default: object
    help: str = ""
    low: float = 0
    high: float = 1_000_000
    choices: list[str] = field(default_factory=list)
    main: bool = False  # always in sight, beside the Start button: what the benchmark is about
    groups: dict[str, list[str]] | None = None  # CHOICE, PICK: the choices, under a title each ("": none)
    # A number the model's file says (Tool.facts): the value None stands for it, and `manual` is what the
    # field starts with for who would rather type one.
    from_model: str = ""
    manual: object = None
    # BOOL: the risk of having it on, which the user has to agree to before each start. Off by default, always.
    warning: str = ""
    follows: bool = False  # it is the model's whenever that says it, and typed only otherwise


class Best(StrEnum):
    HIGH = "high"
    LOW = "low"


@dataclass
class Column:
    name: str
    help: str = ""
    text: bool = False  # words, not a figure
    best: str = ""  # Best: which of its figures is the good one, to be marked ("": neither)
    main: bool = False  # ... and it decides which row is the best


@dataclass
class Table:
    title: str
    columns: list[Column]
    rows: list[list[str]] = field(default_factory=list)
    note: str = ""
    unranked: list[int] | None = None  # rows that cannot be the best (their results are wrong)
    # (row, column) -> what is shown when the mouse rests on that cell, as (title, text) parts.
    tips: dict[tuple[int, int], list[tuple[str, str]]] | None = None
    marked: list[int] | None = None  # rows the user counts as correct (ToolInfo.markable)

    def add(self, row: list[str], tip: list[tuple[str, str]] | None = None) -> None:
        """Add a row; `tip` explains its last cell."""
        if tip:
            self.tips = {**(self.tips or {}), (len(self.rows), len(row) - 1): tip}
        self.rows.append(row)

    def cells(self, i: int) -> list[str]:
        """A row as it is shown."""
        row = self.rows[i]
        return [*row[:-1], f"✓ counted as correct ({row[-1]})"] if i in (self.marked or ()) else row


@dataclass
class ToolInfo:
    id: str
    title: str
    about: str
    settings: list[Setting]
    problem: str = ""  # why it cannot run here
    markable: str = ""  # the title of the table whose rows the user can count as correct after all


class Phase(StrEnum):
    WAITING = "waiting"  # for the GPU
    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass
class BenchState:
    """A run, now or as it ended."""

    tool: str
    run: str  # its folder's name
    settings: dict
    started: float  # wall clock
    phase: Phase = Phase.WAITING
    subject: str = ""  # what it is about: its main settings, in words
    step: str = ""
    progress: float = 0.0  # 0..1
    tables: list[Table] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0
    folder: str = ""
    log: list[str] = field(default_factory=list)
    from_model: dict[str, int] | None = None  # the settings left to the model, and what it said

    @property
    def running(self) -> bool:
        return self.phase in (Phase.WAITING, Phase.RUNNING)


@dataclass
class RunInfo:
    """A run that is kept, for the list of them."""

    run: str
    started: float
    phase: Phase
    subject: str
    seconds: float = 0.0


# ----- choices in words ------------------------------------------------------------------------------------------


def short_name(choice: str, title: str) -> str:
    """A choice as it reads under its group's title: "a (llama.cpp)" is "a" there."""
    return choice.removesuffix(f" ({title})") if title else choice


def picked(s: Setting, left_out: list[str]) -> str:
    """What is chosen of a PICK, in a line."""
    names = [short_name(c, title) for title, choices in (s.groups or {"": s.choices}).items() for c in choices
             if c not in left_out]
    if len(names) == len(s.choices):
        return f"All {len(names)}"
    text = f"{len(names)} of {len(s.choices)}" + (": " if names else "") + ", ".join(names[:4]) + (", …" if len(names) > 4 else "")
    return text if len(text) <= 90 else text[:89] + "…"


def subject(settings: list[Setting], values: dict) -> str:
    return ", ".join(picked(s, values[s.key]) if s.kind == Kind.PICK else str(values[s.key]) for s in settings if s.main)


# ----- settings ------------------------------------------------------------------------------------------------


def checked(settings: list[Setting], given: dict) -> dict:
    """The values to run with: those given, of the right kind and in range, over the defaults. One left to
    the model stays None (resolved() asks it)."""
    return {s.key: _checked(s, given.get(s.key, s.default)) for s in settings}


def _checked(s: Setting, value):
    if value is None and s.from_model:
        return None
    try:
        if s.kind == Kind.BOOL:
            return bool(value)
        if s.kind in (Kind.INT, Kind.FLOAT):
            value = int(value) if s.kind == Kind.INT else float(value)
            if not s.low <= value <= s.high:
                raise ValueError
            return value
        if s.kind == Kind.PICK:
            out = [c for c in s.choices if isinstance(value, list) and c in value]  # (one that is gone needs no mention)
            if s.choices and len(out) == len(s.choices):
                raise RpcError(f"{s.label}: choose at least one.")
            return out
        value = str(value).strip()
        if s.kind == Kind.CHOICE and value not in s.choices:
            raise ValueError
        return value
    except (TypeError, ValueError):
        limits = f" ({s.low:g} to {s.high:g})" if s.kind in (Kind.INT, Kind.FLOAT) else ""
        raise RpcError(f"{s.label}: {value!r} is not possible{limits}.") from None


def resolved(settings: list[Setting], values: dict, facts: dict[str, int]) -> dict[str, int]:
    """What the model says for the settings that are left to it."""
    out = {}
    for s in settings:
        said = facts.get(s.from_model) if s.from_model else None
        if s.from_model and (values[s.key] is None or (s.follows and said is not None)):
            if said is None:
                raise RpcError(f"{s.label}: the model's file does not say it. Enter a value in the settings.")
            out[s.key] = _checked(s, said)
    return out


# ----- tables ----------------------------------------------------------------------------------------------------


def number(cell: str) -> float | None:
    """The figure a cell starts with ("287,963", "288k", "1.04×", "17.0 (-50%)", "5/8"); None: it has none."""
    m = re.match(r"\s*(-?\d[\d,]*(?:\.\d+)?)\s*([kM]\b)?", cell)
    if m is None:
        return None
    return float(m[1].replace(",", "")) * {"k": 1e3, "M": 1e6}.get(m[2], 1.0)


def best_rows(table: Table) -> dict[int, set[int]]:
    """Column -> the rows with its best figure. Nothing is best of one, or of equals."""
    out = {}
    for col, c in enumerate(table.columns):
        if not c.best:
            continue
        figures = {i: n for i, row in enumerate(table.rows)
                   if i not in (table.unranked or ()) and (n := number(row[col])) is not None}
        if len(set(figures.values())) > 1:
            top = (max if c.best == Best.HIGH else min)(figures.values())
            out[col] = {i for i, n in figures.items() if n == top}
    return out


def markdown(state: BenchState) -> str:
    """The results as text to keep or to post, the best figures in bold."""
    cell = lambda text: str(text).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    parts = []
    for t in state.tables:
        best = best_rows(t)
        rows = ["| " + " | ".join(cell(c.name) for c in t.columns) + " |",
                "|" + "|".join("---" if c.text else "---:" for c in t.columns) + "|",
                *("| " + " | ".join(f"**{cell(x)}**" if i in best.get(col, ()) else cell(x) for col, x in enumerate(t.cells(i))) + " |"
                  for i in range(len(t.rows)))]
        parts.append(f"**{t.title}**\n\n" + "\n".join(rows) + (f"\n\n{t.note}" if t.note else ""))
    if state.notes:
        parts.append("\n".join(f"- {n}" for n in state.notes))
    if state.error:
        parts.append(f"Failed: {state.error}")
    said = state.from_model or {}
    parts.append("Settings: " + ", ".join(
        f"{k} = {said[k]} (from the model)" if k in said else
        f"{k}: without {', '.join(v)}" if isinstance(v, list) and v else f"{k}: all" if isinstance(v, list) else f"{k} = {v}"
        for k, v in state.settings.items()))
    return "\n\n".join(parts) + "\n"
