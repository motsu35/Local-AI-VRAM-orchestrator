"""Strata's packs: what PolyStrata's engines need beside a model's GGUF files, and building one with
PolyStrata's own tools.

- strata-poly reads the GGUF itself; its pack is the tokenizer (tokenizer/) and, once it has run,
  expert-profile.txt, where it counts which experts are used.
- strata (Qwen3.8-Flash-Next) also needs the experts' index and the small dense tensors in its own form
  (native_experts.txt, index.txt, dense.bin: tools/iq_pack.py).

A pack is built in a folder of its own beside the old one and takes its place only when it is complete.
What the tools did not write (the learned expert profile, anything put there by hand) moves over; only the
old build's own files are deleted.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

from . import gguf
from .background import background

log = logging.getLogger(__name__)

TOKENIZER = "tokenizer"
EXPERT_PROFILE = "expert-profile.txt"
# What the tools write: replaced by a new build, never carried over into it.
BUILT = {TOKENIZER, "native_experts.txt", "index.txt", "dense.bin", "extra.bin", "experts.bin", "experts.bin.src.json",
         "conversions.json", "compat-bf16.json", "hadamard.txt"}
NATIVE_FILES = ("native_experts.txt", "index.txt", "dense.bin")
COMPAT = "--compat-bf16"
BUILDING, OLD = "~building", "~old"  # the folders beside a pack that only this module makes


class PackError(Exception):
    pass


def needs_native(arch: str, meta: dict) -> bool:
    """The model runs on the strata engine, which needs the whole pack. Qwen4-35B-A3B has the same
    architecture name as Qwen3.8-Flash-Next, with narrower layers, and runs on strata-poly (as
    PolyStrata's tools/strata_inspect.py tells them apart)."""
    return arch == "qwen4exp" and meta.get("qwen4exp.embedding_length") != 2048


def problem(pack: Path | None, native: bool) -> str:
    """Why the pack cannot be used ("": it is complete)."""
    if pack is None or not pack.is_dir():
        return "there is no pack"
    missing = [n for n in (f"{TOKENIZER}/vocab.json", *(NATIVE_FILES if native else ())) if not (pack / n).is_file()]
    return f"the pack is not complete: {', '.join(missing)} missing" if missing else ""


class PackJob:
    """Builds one pack on a thread; state() is polled (by the tab, over the control API). One at a time:
    `current` outlives the manager that started it, as settings are saved while it runs."""

    current: PackJob | None = None

    def __init__(self, key: str, name: str, model: Path, target: Path, native: bool, python: str, root: Path,
                 done: Callable[[], None] = lambda: None):
        """`key`: the model's file (which row it is for); `root`: the PolyStrata checkout; `done`: called
        after a build that worked."""
        self.key, self.name = key, name
        self.model, self.target, self.native = model, target, native
        self.python, self.tools = python, root / "tools"
        self.on_done = done
        self.finished = False
        self.error = ""
        self.note = ""
        self.lines: deque[str] = deque(maxlen=200)
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None

    @classmethod
    def start(cls, job: PackJob) -> None:
        if cls.current is not None and not cls.current.finished:
            raise PackError(f"a pack for {cls.current.name} is being built")
        cls.current = job
        background(job._run, name="strata-pack")

    def stop(self) -> None:
        self._stop.set()
        if (proc := self._proc) is not None and proc.poll() is None:
            proc.terminate()

    def state(self) -> dict:
        return {"key": self.key, "name": self.name, "finished": self.finished, "error": self.error, "note": self.note,
                "line": self.lines[-1] if self.lines else "", "stopped": self._stop.is_set()}

    # ----- on the thread ----------------------------------------------------------------------

    def _run(self) -> None:
        building = self.target.with_name(self.target.name + BUILDING)
        try:
            self._check()
            shutil.rmtree(building, ignore_errors=True)  # ours: left by a build that was cut off
            building.mkdir(parents=True)
            self._build(building)
            if why := problem(building, self.native):
                raise PackError(why)
            replace(building, self.target)
            log.info("Strata pack for %s: %s", self.name, self.target)
            self.on_done()
        except (PackError, OSError) as e:
            self.error = "stopped" if self._stop.is_set() else str(e)
            log.warning("Strata pack for %s: %s\n%s", self.name, self.error, "\n".join(self.lines))
        except Exception as e:  # noqa: BLE001 - the tab must learn that it ended
            log.exception("Strata pack for %s failed", self.name)
            self.error = f"{type(e).__name__}: {e}"
        finally:
            shutil.rmtree(building, ignore_errors=True)
            self.finished = True

    def _check(self) -> None:
        """PolyStrata's own verdict on the model, so that a model it cannot run is not prepared for it."""
        code = self._tool("strata_inspect.py", str(self.model))
        if code == 2:
            said = next((ln.removeprefix("Strata: ") for ln in reversed(self.lines) if ln.startswith("Strata: ")), "")
            raise PackError(f"PolyStrata cannot run this model: {said or 'its tools do not know it'}")

    def _build(self, out: Path) -> None:
        if not self.native:
            if self._tool("strata_tokenizer.py", "--gguf", str(self.model), "--out", str(out)) != 0:
                raise PackError(f"the tokenizer could not be read from the model: {self._last()}")
            return
        args = ["--gguf", str(self.model), "--out", str(out)]
        if (self.target / "experts.bin").exists():
            args.append("--experts-bin")  # the pack had its experts in a file of its own: so has the new one
        code = self._tool("iq_pack.py", *args)
        if code != 0 and any(COMPAT in ln for ln in self.lines):
            # Ordinary quantisations store some small tensors in a form the engine does not read.
            code = self._tool("iq_pack.py", *args, COMPAT)
            self.note = "some small tensors were rounded to BF16, the form the engine reads (--compat-bf16)"
        if code != 0:
            raise PackError(f"the pack could not be built: {self._last()}")

    def _last(self) -> str:
        return self.lines[-1] if self.lines else "it said nothing; see the orchestrator's log"

    def _tool(self, script: str, *args: str) -> int:
        """Run one of PolyStrata's tools with its Python; its exit code."""
        if self._stop.is_set():
            raise PackError("stopped")
        self.lines.clear()
        argv = [self.python, str(self.tools / script), *args]
        log.info("Strata pack: %s", " ".join(argv))
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "STRATA_EXIT_WITH_PARENT": "1"}
        self._proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, errors="replace", env=env)
        for line in self._proc.stdout:
            if line.strip():
                self.lines.append(line.strip())
        code = self._proc.wait()
        if self._stop.is_set():
            raise PackError("stopped")
        return code


def replace(new: Path, target: Path) -> None:
    """Put the finished build `new` in `target`'s place, with what the old pack held besides its build."""
    old = target.with_name(target.name + OLD)
    if old.exists():
        raise PackError(f"{old} is in the way: the pack before the last one; check it and delete it")
    if not target.exists():
        new.rename(target)
        return
    target.rename(old)
    try:
        new.rename(target)
    except OSError:
        old.rename(target)
        raise
    for entry in list(old.iterdir()):
        if entry.name in BUILT:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        else:
            entry.rename(target / entry.name)
    old.rmdir()


def header(path: Path) -> gguf.Header | None:
    """The model's header, or None for a file that has none to read (Strata's own format)."""
    try:
        return gguf.header(path) if path.suffix == ".gguf" else None
    except (OSError, gguf.GGUFError, ValueError) as e:
        log.warning("Cannot read the header of %s: %s", path, e)
        return None
