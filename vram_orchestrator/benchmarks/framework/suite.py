"""Performance → Benchmarks: benchmarks that run by themselves and fill tables.

A Tool says what it can be set to (types.Setting) and measures in run(), which gets a Run to work with:
it says where it is, fills Tables as results come in, and starts its programs. The Suite runs one at a
time, on a thread in the orchestrator, and keeps each run in state/benchmarks/<tool>/<when>/: its tables
(result.json), its settings and what its programs printed. The GUI draws whatever the tools declare
(bench_tab.py), so a new benchmark is a new Tool and nothing else.

A benchmark measures nothing with other models on the card, so it waits in the orchestrator's queue for
all of it, like any tool, and then has it alone: what asks for VRAM meanwhile waits until it is done
(Scheduler.exclusive). Only programs a run started itself are ever stopped, each in a process group of
its own.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import psutil

from ... import control
from ...background import background
from ...benchmark import Job
from ...config import STATE_DIR
from ...control import RpcError
from ...events import EventLevel
from ...processes import tree
from .types import (
    MODEL,
    BenchState,
    Phase,
    RunInfo,
    Setting,
    Table,
    ToolInfo,
    checked,
    markdown,
    resolved,
    subject,
)

log = logging.getLogger(__name__)

RESULTS_DIR = STATE_DIR / "benchmarks"
SERVICE = "benchmarks"  # its name in the scheduler, beside the services' ids
RESULT = "result.json"
BY_HAND = "Counted as correct by hand: "  # starts the note about Table.marked
WORK = "work"  # beside the tools' results: what they keep for later runs
LOG_LINES = 400
STOP_WAIT = 30.0  # s a program gets to end by itself once asked


class BenchError(Exception):
    """Why a benchmark could not go on, for the user."""


class Stopped(Exception):
    """The user stopped it."""


# ----- a benchmark --------------------------------------------------------------------------------------------


class Tool:
    """A benchmark. What it must have: id, title, about, settings() and run(). discovery.py finds it."""

    id: str  # names its results' folder, so it stays as it is once there are any
    title: str  # in the list
    about: str  # what it tells and how long it takes, above its settings
    order: int = 100  # its place in the list; of equals, by title
    # The title of its table of failures, where the user may disagree: they can count a row as correct.
    markable: str = ""

    def settings(self, config) -> list[Setting]:
        """What can be set. RpcError: it cannot run here, and why. Asked for often, so it has to be quick."""
        raise NotImplementedError

    def facts(self, config, model: str) -> dict[str, int]:
        """What the model's file says (Setting.from_model), as far as it does."""
        return {}

    def run(self, run: Run) -> None:
        """Measure, and put the results into tables (run.table). BenchError: it cannot go on, and why."""
        raise NotImplementedError

    def recount(self, state: BenchState) -> None:
        """The user changed which rows of the `markable` table count as correct (Table.marked): work out the
        figures of the other tables again, from what is in `state` alone."""

    def info(self, config) -> ToolInfo:
        try:
            return ToolInfo(self.id, self.title, self.about, self.settings(config), markable=self.markable)
        except RpcError as e:
            return ToolInfo(self.id, self.title, self.about, [], str(e))
        except Exception as e:  # noqa: BLE001 - the others are still to be listed
            log.exception("Benchmark %s: its settings failed", self.id)
            return ToolInfo(self.id, self.title, self.about, [], f"Its settings failed: {type(e).__name__}: {e}")


# ----- one run ----------------------------------------------------------------------------------------------


class Run:
    """What a tool works with while it runs."""

    def __init__(self, config, state: BenchState, folder: Path, work: Path,
                 memory: Callable[[set[int]], tuple[int, int]] = lambda pids: (0, 0)):
        self.config = config  # the orchestrator's Config
        self.state = state
        self.settings = {**state.settings, **(state.from_model or {})}
        self.folder = folder  # for this run's files; they stay
        self.work = work  # for what later runs of the tool can use again (builds)
        self._memory = memory
        self.lines: deque[str] = deque(maxlen=LOG_LINES)
        self._stop = threading.Event()
        self._programs: list[subprocess.Popen] = []
        self._lock = threading.Lock()

    # --- saying where it is

    def say(self, step: str, progress: float | None = None) -> None:
        self.state.step = step
        if progress is not None:
            self.state.progress = max(self.state.progress, min(1.0, progress))
        self.line(f"[{time.strftime('%H:%M:%S')}] {step}")

    def line(self, text: str) -> None:
        self.lines.append(text)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def table(self, table: Table) -> None:
        """Show a table, in place of the one with its title."""
        kept = [t for t in self.state.tables if t.title != table.title]
        at = next((i for i, t in enumerate(self.state.tables) if t.title == table.title), len(kept))
        self.state.tables = [*kept[:at], table, *kept[at:]]

    def note(self, text: str) -> None:
        self.state.notes = [*self.state.notes, text]

    # --- stopping

    def stop(self) -> None:
        self._stop.set()
        self.end_programs()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        if self._stop.is_set():
            raise Stopped

    def wait(self, seconds: float) -> None:
        self._stop.wait(seconds)
        self.check()

    # --- its programs

    def start(self, argv: list[str], output: Path, env: dict | None = None, cwd: Path | None = None) -> subprocess.Popen:
        """Start a program in a process group of its own, its output in `output`."""
        self.check()
        self.line("$ " + " ".join(map(str, argv)))
        try:
            with open(output, "ab") as out:
                p = subprocess.Popen([str(a) for a in argv], stdin=subprocess.DEVNULL, stdout=out,
                                     stderr=subprocess.STDOUT, env=env, cwd=cwd, start_new_session=True)
        except OSError as e:
            raise BenchError(f"{argv[0]} could not be started: {e}") from None
        with self._lock:
            self._programs.append(p)
        if self._stop.is_set():  # stopped just now: it was not in the list yet
            self.end(p)
        return p

    def output_of(self, argv: list[str], output: Path, env: dict | None = None, cwd: Path | None = None) -> str:
        """Run a program to its end and return what it printed. BenchError when it fails."""
        output.unlink(missing_ok=True)
        p = self.start(argv, output, env, cwd)
        while p.poll() is None:
            self.wait(0.1)
        self._forget(p)
        self.check()
        text = output.read_text(errors="replace")
        if p.returncode != 0:
            tail = "\n".join([ln for ln in text.splitlines() if ln.strip()][-6:])
            raise BenchError(f"{Path(str(argv[0])).name} failed (exit code {p.returncode}):\n{tail}\n(all of it: {output})")
        return text

    def end(self, p: subprocess.Popen, wait: float = STOP_WAIT) -> None:
        """End a program this run started, and what that started (a server that died leaves its engine
        on the GPU)."""
        if p.poll() is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    p.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    log.warning("Benchmark: %s did not end within %.0f s", p.args[0], wait)
        for pid in _left_behind(p):
            log.warning("Benchmark: ending pid %d, which %s left behind", pid, p.args[0])
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._forget(p)

    def _forget(self, p: subprocess.Popen) -> None:
        with self._lock:
            if p in self._programs:
                self._programs.remove(p)

    def end_programs(self) -> None:
        with self._lock:
            programs = list(self._programs)
        for p in programs:
            self.end(p)

    def pids(self) -> set[int]:
        with self._lock:
            return {pid for p in self._programs if p.poll() is None for pid in tree(p.pid)}

    def memory(self) -> tuple[int, int]:
        """(VRAM, RAM) its programs hold now."""
        return self._memory(self.pids())


def _left_behind(p: subprocess.Popen) -> list[int]:
    """What is left of the process group of a program that ended. A group's number is not given to a new
    process while the group has members, so these are the program's own; a process with that very pid is
    a new one, with a group of its own, and nothing of it is touched."""
    if p.poll() is None or psutil.pid_exists(p.pid):
        return []
    found = []
    for pid in psutil.pids():
        try:
            if os.getpgid(pid) == p.pid:
                found.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return found


# ----- running them -------------------------------------------------------------------------------------------


class Suite:
    # The run in hand, whichever Suite started it (as PackJob.current, benchmark.Job.active): what
    # else works with models asks whether there is one.
    current: Run | None = None

    def __init__(self, orch, tools: list[Tool] | None = None, results: Path | None = None):
        """`orch`: the Orchestrator (its .config, .notify, .memory_of, and take_card / give_card)."""
        if tools is None:
            from .discovery import load_tools

            tools = load_tools()
        control.register_defaults()  # the results' files are written in the control API's JSON
        self.orch = orch
        self.tools = {t.id: t for t in tools}
        self.results = RESULTS_DIR if results is None else results
        self._last: Run | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def infos(self) -> list[ToolInfo]:
        return [t.info(self.orch.config) for t in self.tools.values()]

    def _tool(self, tool: str) -> Tool:
        if tool not in self.tools:
            raise RpcError(f"There is no benchmark {tool!r}.")
        return self.tools[tool]

    def facts(self, tool: str, model: str) -> dict[str, int]:
        return self._tool(tool).facts(self.orch.config, model)

    def start(self, tool: str, settings: dict) -> None:
        t = self._tool(tool)
        spec = t.settings(self.orch.config)
        values = checked(spec, settings)
        said = resolved(spec, values, self.facts(tool, values[MODEL]) if MODEL in values else {})
        with self._lock:
            if (other := Suite.current) is not None:
                raise RpcError(f"{self.tools[other.state.tool].title} is running; one benchmark at a time.")
            if Job.active:  # the presets editors' (benchmark.py)
                raise RpcError("A benchmark of a model's settings is running (in its presets tab). Let it finish first.")
            started = time.time()
            while (folder := self.results / tool / (name := _name(started))).exists():
                started += 1  # two within a second
            folder.mkdir(parents=True)
            work = self.results / WORK / tool
            work.mkdir(parents=True, exist_ok=True)
            state = BenchState(tool, name, values, started, folder=str(folder), from_model=said,
                               subject=subject(spec, values))
            run = Suite.current = self._last = Run(self.orch.config, state, folder, work, self.orch.memory_of)
        self._thread = background(self._run, t, run, name="benchmark-suite")

    def _run(self, tool: Tool, run: Run) -> None:
        state, began, error = run.state, time.monotonic(), ""
        try:
            run.say("Waiting for the GPU")
            self.orch.take_card(run)
            state.phase = Phase.RUNNING
            tool.run(run)
            run.check()
            phase = Phase.DONE
        except Stopped:
            phase = Phase.STOPPED
        except Exception as e:  # noqa: BLE001 - the tab must learn how it ended
            if run.stopping:  # what it did when its programs ended under it
                phase = Phase.STOPPED
            else:
                if not isinstance(e, (BenchError, RpcError)):
                    log.exception("Benchmark %s failed", tool.id)
                phase = Phase.FAILED
                error = str(e) if isinstance(e, (BenchError, RpcError)) else f"{type(e).__name__}: {e}"
        run.end_programs()
        took = time.monotonic() - began
        ended = replace(state, phase=phase, step="", error=error, seconds=took,
                        progress=1.0 if phase == Phase.DONE else state.progress)
        try:
            run.line(f"[{time.strftime('%H:%M:%S')}] {phase} after {took:.0f} s {error}".rstrip())
            ended.log = list(run.lines)
            _write(run.folder, ended)
        except OSError as e:
            log.warning("The benchmark's results could not be kept: %s", e)
        finally:
            self.orch.give_card()
            Suite.current = None
            run.state = ended  # last: who sees that it ended finds its files, and may start another
        if phase == Phase.DONE:
            self.orch.notify(EventLevel.SUCCESS, f"Benchmark finished: {tool.title}")
        elif phase == Phase.FAILED:
            self.orch.notify(EventLevel.ERROR, f"Benchmark failed: {tool.title}: {(error or '?').splitlines()[0]}")

    def stop(self) -> None:
        """Ask the run in hand to stop; its programs end in the background."""
        if (run := Suite.current) is not None and run is self._last:
            run.state.step = "Stopping"
            background(run.stop, name="benchmark-stop")

    def shutdown(self) -> None:
        """The orchestrator quits: end the run, and wait until its programs are gone."""
        if (run := Suite.current) is not None and run is self._last:
            run.stop()
            self._thread.join(STOP_WAIT)

    def state(self) -> BenchState | None:
        """The run in hand, or the last one since the orchestrator started."""
        if (run := self._last) is None:
            return None
        if run.state.running:
            run.state.seconds = time.time() - run.state.started
            run.state.log = list(run.lines)
        return run.state

    # --- earlier runs

    def runs(self, tool: str) -> list[RunInfo]:
        """The runs of a tool that are kept, newest first."""
        self._tool(tool)
        out = []
        for path in sorted((self.results / tool).glob(f"*/{RESULT}"), reverse=True):
            if (s := _read(path)) is not None:
                # (Runs of older versions have no subject: the model was it.)
                out.append(RunInfo(s.run, s.started, s.phase, s.subject or str(s.settings.get(MODEL, "")), s.seconds))
        return out

    def result(self, tool: str, run: str) -> BenchState:
        if (s := _read(self._folder(tool, run) / RESULT)) is None:
            raise RpcError(f"There is no result {run!r}.")
        return s

    def delete(self, tool: str, run: str) -> None:
        """Delete a run that is kept: its folder, with its log."""
        folder = self._folder(tool, run)
        with self._lock:
            if Suite.current is not None and Suite.current.folder == folder:
                raise RpcError("This run has not ended yet.")
            # Only what a run made: a folder of ours with a result in it, not what a link leads to.
            if folder.is_symlink() or not (folder / RESULT).is_file():
                raise RpcError(f"There is no result {run!r}.")
            try:
                shutil.rmtree(folder)
            except OSError as e:
                raise RpcError(f"{folder} could not be deleted: {e}") from None
            if self._last is not None and self._last.folder == folder:
                self._last = None

    def mark(self, tool: str, run: str, row: int, correct: bool) -> BenchState:
        """Count a row of the tool's table of failures as correct, or not any more. Returns the results as they
        are then; they are kept so."""
        t, folder = self._tool(tool), self._folder(tool, run)
        with self._lock:
            if Suite.current is not None and Suite.current.folder == folder:
                raise RpcError("This run has not ended yet.")
            state = self.result(tool, run)
            table = next((x for x in state.tables if t.markable and x.title == t.markable), None)
            if table is None or not 0 <= row < len(table.rows):
                raise RpcError("There is no such row to count as correct.")
            marked = set(table.marked or ()) - {row} | ({row} if correct else set())
            table.marked = sorted(marked) or None
            t.recount(state)
            state.notes = [n for n in state.notes if not n.startswith(BY_HAND)]
            if marked:
                state.notes.append(BY_HAND + "; ".join(", ".join(table.rows[i][:-1]) for i in table.marked) + ".")
            try:
                _write(folder, state)
            except OSError as e:
                raise RpcError(f"The change could not be kept: {e}") from None
            if self._last is not None and self._last.folder == folder:
                self._last.state = state
        return state

    def _folder(self, tool: str, run: str) -> Path:
        self._tool(tool)
        if not re.fullmatch(r"\d{8}-\d{6}", run):
            raise RpcError(f"There is no result {run!r}.")
        return self.results / tool / run


def _name(started: float) -> str:
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(started))


def in_hand() -> bool:
    """Some benchmark runs: one of these, or one of a model's settings (benchmark.py)."""
    return bool(Job.active) or Suite.current is not None


def _write(folder: Path, state: BenchState) -> None:
    """Keep a run's results. The old ones stay whole until the new ones are."""
    for name, data in ((RESULT, control.dumps(state)), ("result.md", markdown(state).encode())):
        new = folder / f"{name}.new"
        new.write_bytes(data)
        new.replace(folder / name)


def _read(path: Path) -> BenchState | None:
    try:
        state = control.loads(path.read_bytes())
    except (OSError, ValueError, TypeError) as e:
        log.warning("%s cannot be read: %s", path, e)
        return None
    return state if isinstance(state, BenchState) else None


def ram_available() -> int:
    return psutil.virtual_memory().available
