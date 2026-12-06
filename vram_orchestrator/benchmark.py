"""Benchmark setting values: run a model once with each combination of the values given, and
find the one that generates tokens fastest.

A test is one combination. It runs the way the model runs for real, through the same server
and the orchestrator's queue for VRAM:

- llama.cpp: a temporary section, "<model>~bench", is added to the presets file the router
  reads (the model's settings as the editor shows them, with the values being tested). The
  router is told to re-read the file, which unloads a bench model whose settings changed, and
  the bench model is loaded once the orchestrator grants its VRAM. The section is removed at
  the end.
- PolyStrata: a temporary copy of the model's profile, strata-<name>~bench-a.json (or -b), is
  written beside it, rendered with the defaults and the values being tested. PolyStrata reads
  a profile when it switches to a model, so the tests alternate between the two copies; its
  launcher asks the orchestrator for VRAM before each switch. At the end the copies are
  deleted and PolyStrata goes back to the model it had (restarted, if none was loaded).

Each test: one warm-up request of WARMUP_TOKENS (a fresh load pays for reading weights, cold
caches, kernels being built), then requests of RUN_TOKENS until two in a row are within
STABLE of each other (at least MIN_RUNS, at most MAX_RUNS): a MoE expert cache, the OS file
cache and speculative decoding's statistics are warm by then. The speed is the generation
speed the server reports (llama.cpp's `timings`), or else the tokens streamed per second after
the first one, so the prompt's processing never counts. Every request sends the same prompt and
seed, so each test generates comparable text.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import presets as P
from . import strata_presets as S
from .background import background
from .presets import line_key, value_span

log = logging.getLogger(__name__)

BENCH_TAG = S.BENCH_TAG
WARMUP_TOKENS = 256
RUN_TOKENS = 384
MIN_RUNS, MAX_RUNS = 2, 6
STABLE = 0.03  # two runs this close (relative) mean the speed has settled
MIN_TOKENS = 64  # a run that stops sooner says too little about the speed
SEED = 1234
READ_TIMEOUT = 600.0  # s without a byte from the server (a load, a long prompt) before giving up
LOAD_TIMEOUT = 1800.0
GATE_TIMEOUT = 1800.0  # waiting in the orchestrator's queue for VRAM
START_TIMEOUT = 180.0
MAX_TESTS = 64

# A natural request that asks for a long answer: generation runs on real text (which drafting and
# expert routing depend on), at a realistic depth.
PROMPT = (
    "I maintain a small web service written in Python that receives sensor readings from about two "
    "hundred devices, stores them in PostgreSQL, and serves a dashboard. Lately the API has become slow "
    "during peak hours: requests that normally take 40 ms sometimes take over two seconds, the database "
    "CPU sits near 90 percent, and the connection pool occasionally runs out. The devices post a reading "
    "every ten seconds, each reading is a JSON document with a timestamp, a device id and a dozen "
    "numeric fields, and the dashboard queries the last 24 hours per device, grouped into five minute "
    "buckets. We run on a single virtual machine with 8 cores and 32 GB of RAM, behind nginx, with "
    "gunicorn running 4 sync workers.\n\n"
    "Please write a thorough, well organised guide to diagnosing and fixing this. Explain how to find "
    "where the time goes (database, application, network), which PostgreSQL settings and indexes to "
    "look at, how to restructure the schema or use partitioning or a time-series extension, how to "
    "batch the writes, how to cache or pre-aggregate the dashboard queries, how to size the connection "
    "pool and workers, and how to load test the result. Give concrete examples, SQL and Python code "
    "where they help, and discuss the trade-offs of each option in detail."
)


class Stopped(Exception):
    """The user stopped the benchmark."""


class BenchError(Exception):
    """A test (or the whole benchmark) could not run."""


# ----- values -----------------------------------------------------------------------------


def parse_values(text: str) -> list[str]:
    """"0.0, 0.2,0.3" -> ["0.0", "0.2", "0.3"]: comma-separated, each once, blanks dropped."""
    return list(dict.fromkeys(v.strip() for v in text.split(",") if v.strip()))


def combinations(ranges: dict[str, list[str]]) -> list[dict[str, str]]:
    """Every combination of the values of each key (the first key changes slowest)."""
    keys = list(ranges)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(ranges[k] for k in keys))]


def value_of(body: str, key: str) -> str | None:
    """The value of `key`'s line in a section body (the last one, as the programs read it)."""
    found = None
    for line in body.splitlines():
        if line_key(line) == key and (span := value_span(line)):
            found = line[span[0] : span[1]]
    return found


def with_values(body: str, values: dict[str, str]) -> str:
    """The body with each key's value replaced (keeping the line's layout); a key without a
    line gets one at the end."""
    lines = body.splitlines()
    done = set()
    for i, line in enumerate(lines):
        key = line_key(line)
        if key not in values:
            continue
        span = value_span(line)
        if span is not None:
            lines[i] = line[: span[0]] + values[key] + line[span[1] :]
        else:  # "!key" or "key =" with nothing after it
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f"{indent}{key} = {values[key]}"
        done.add(key)
    lines += [f"{k} = {v}" for k, v in values.items() if k not in done]
    return "\n".join(lines)


def describe(values: dict[str, str]) -> str:
    return ", ".join(f"{k} = {v}" for k, v in values.items())


# ----- measuring ----------------------------------------------------------------------------


def _wait(stop: threading.Event, seconds: float) -> None:
    if stop.wait(seconds):
        raise Stopped()


def chat_speed(url: str, model: str, max_tokens: int, stop: threading.Event, opener=urllib.request.urlopen,
               headers: dict[str, str] | None = None) -> float:
    """Generate up to `max_tokens` with the benchmark prompt; tokens per second of generation."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "stream": True,
        "seed": SEED,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    first = last = None
    chunks = 0
    timings = usage = None
    try:
        with opener(req, timeout=READ_TIMEOUT) as resp:
            for raw in resp:
                if stop.is_set():
                    raise Stopped()
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    event = json.loads(data)
                except ValueError:
                    continue
                if event.get("error"):
                    raise BenchError(f"the server answered: {event['error']}")
                timings = event.get("timings") or timings
                usage = event.get("usage") or usage
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                        now = time.monotonic()
                        first = first or now
                        last = now
                        chunks += 1
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise BenchError(f"the server refused the request ({e.code}): {detail}") from None
    except (urllib.error.URLError, OSError) as e:
        raise BenchError(f"lost the server: {e}") from None
    if timings and timings.get("predicted_per_second") and (timings.get("predicted_n") or 0) >= MIN_TOKENS:
        return float(timings["predicted_per_second"])
    tokens = int((usage or {}).get("completion_tokens") or chunks)
    if tokens < MIN_TOKENS or first is None or last is None or last <= first:
        raise BenchError(f"the model stopped after {tokens} tokens; too few to time")
    # Tokens after the first, over the time from the first to the last: generation only.
    return (tokens - 1) / (last - first)


def settled_speed(measure: Callable[[], float], on_run: Callable[[int], None] = lambda n: None) -> tuple[float, list[float]]:
    """Measure until two runs in a row agree within STABLE (MIN_RUNS..MAX_RUNS runs): their mean."""
    runs: list[float] = []
    while len(runs) < MAX_RUNS:
        runs.append(measure())
        on_run(len(runs))
        if len(runs) >= MIN_RUNS:
            a, b = runs[-2], runs[-1]
            if abs(a - b) <= STABLE * max(a, b):
                break
    return (runs[-1] + runs[-2]) / 2 if len(runs) > 1 else runs[-1], runs


# ----- running ----------------------------------------------------------------------------


@dataclass
class Result:
    values: dict[str, str]
    speed: float | None = None  # tokens/s
    runs: list[float] = field(default_factory=list)
    error: str | None = None


class Backend:
    """How a tool runs a test. All of it runs on the benchmark's thread."""

    stop: threading.Event

    def begin(self) -> None:
        """Before the first test."""

    def prepare(self, values: dict[str, str]) -> None:
        """Have the model loaded with these values (raises BenchError if it does not load)."""
        raise NotImplementedError

    def generate(self, max_tokens: int) -> float:
        raise NotImplementedError

    def end(self) -> None:
        """After the last test, stopped or not: undo every temporary change."""


class Job:
    """Runs the tests on a thread. Its state() is polled (by the tab, or over the control API):
    nothing here touches Qt, so it runs in a headless orchestrator as well."""

    active: set[Job] = set()  # running ones (their temporary files must not be cleaned up)

    def __init__(self, model: str, backend: Backend, combos: list[dict[str, str]]):
        self.model = model
        self.backend = backend
        self.combos = combos
        self.stop = threading.Event()
        backend.stop = self.stop
        self.results: list[Result] = []
        self.done, self.frac = 0, 0.0
        self.finished = False
        self.stopped = False
        self.error = ""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        Job.active.add(self)
        self._thread = background(self._run, name="benchmark")

    def request_stop(self) -> None:
        self.stop.set()

    @property
    def stopping(self) -> bool:
        return self.stop.is_set()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def state(self) -> dict:
        return {
            "model": self.model, "done": self.done, "total": len(self.combos), "frac": self.frac,
            "stopping": self.stopping, "finished": self.finished, "stopped": self.stopped,
            "error": self.error, "results": list(self.results),
        }

    def _progress(self, done: int, frac: float) -> None:
        self.done, self.frac = done, frac

    def _run(self) -> None:
        steps = 2 + MIN_RUNS  # load, warm-up, the runs it takes at least

        def generate(n: int) -> float:
            if self.stop.is_set():
                raise Stopped()
            return self.backend.generate(n)

        try:
            self.backend.begin()
            for i, values in enumerate(self.combos):
                if self.stop.is_set():
                    raise Stopped()
                result = Result(dict(values))
                self._progress(i, 0.0)
                try:
                    log.info("Benchmark %s: %s", self.model, describe(values))
                    self.backend.prepare(values)
                    self._progress(i, 1 / steps)
                    generate(WARMUP_TOKENS)
                    self._progress(i, 2 / steps)
                    result.speed, result.runs = settled_speed(
                        lambda: generate(RUN_TOKENS),
                        lambda n: self._progress(i, min(0.95, (2 + n) / steps)),
                    )
                    log.info("Benchmark %s: %s -> %.2f tokens/s (runs %s)", self.model, describe(values),
                             result.speed, ", ".join(f"{r:.2f}" for r in result.runs))
                except BenchError as e:
                    result.error = str(e)
                    log.warning("Benchmark %s: %s failed: %s", self.model, describe(values), e)
                self.results.append(result)
                self._progress(i + 1, 0.0)
        except Stopped:
            self.stopped = True
        except BenchError as e:
            self.error = str(e)
        except Exception as e:  # noqa: BLE001 - never leave the tool half changed without a word
            log.exception("Benchmark failed")
            self.error = f"{type(e).__name__}: {e}"
        finally:
            try:
                self.backend.end()
            except Exception as e:  # noqa: BLE001
                log.exception("Benchmark clean-up failed")
                self.error = self.error or f"could not undo the benchmark's changes: {e}"
            self.finished = True
            Job.active.discard(self)

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)


def best(results: list[Result]) -> Result | None:
    done = [r for r in results if r.speed is not None]
    return max(done, key=lambda r: r.speed) if done else None


# ----- the tools ----------------------------------------------------------------------------


def _http(svc, method: str, url: str, body: dict | None = None, timeout: float = 30.0):
    """A call to the benchmarked service (with its API key)."""
    from .adapters import AdapterError, service_json

    try:
        return service_json(svc, method, url, body, timeout=timeout)
    except AdapterError as e:
        raise BenchError(str(e)) from None


def _in_background(fn: Callable, stop: threading.Event, timeout: float):
    """Run a long blocking call (a model switch) so that Stop does not wait for it."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            box["error"] = e

    t = background(run, name="benchmark-call")
    deadline = time.monotonic() + timeout
    while t.is_alive():
        if time.monotonic() > deadline:
            raise BenchError(f"no answer after {timeout:.0f} s")
        _wait(stop, 0.2)
    if "error" in box:
        raise box["error"]
    return box.get("value")


class _ServiceBackend(Backend):
    def __init__(self, orch, svc):
        self.orch = orch
        self.svc = svc
        self.url = (svc.url or "").rstrip("/")
        self.stop = threading.Event()

    def _ensure_running(self) -> None:
        from .processes import port_open

        if not self.url:
            raise BenchError(f"{self.svc.name} has no URL in its service settings")
        if port_open(self.svc.port()):
            return
        procs = self.orch.procs
        if self.svc.id not in procs:
            raise BenchError(f"{self.svc.name} is not running")
        log.info("Benchmark: starting %s", self.svc.name)
        self.orch.start_service(self.svc.id)
        deadline = time.monotonic() + START_TIMEOUT
        while not port_open(self.svc.port()):
            if time.monotonic() > deadline:
                raise BenchError(f"{self.svc.name} did not start within {START_TIMEOUT:.0f} s")
            _wait(self.stop, 0.5)

    def generate(self, max_tokens: int) -> float:
        from .adapters import auth_headers

        speed = chat_speed(self.url, self.model_name, max_tokens, self.stop, headers=auth_headers(self.svc))
        self.orch.activity(self.svc.id)  # working: its idle timer starts again
        return speed


# Preset keys that name a model's files, as the router passes them (--models-dir finds a folder's
# projector and draft itself; a section of another name has to say).
_FILE_ARGS = (("model", ("--model", "-m")), ("mmproj", ("--mmproj", "-mm")),
              ("model-draft", ("--model-draft", "-md", "--spec-draft-model")))
# Every name each of those keys has, so a section that sets one is not given another.
_FILE_KEYS = {"model": {"model", "m"}, "mmproj": {"mmproj", "mm"}, "model-draft": {"model-draft", "md", "spec-draft-model"}}

# One benchmark at a time may rewrite the presets file, and not while the tab saves it.
PRESETS_LOCK = threading.Lock()


class LlamaBackend(_ServiceBackend):
    """llama-server in router mode: a temporary preset section, loaded through the orchestrator."""

    def __init__(self, orch, svc, preset_path: Path, model: str, defaults: str, own: str):
        super().__init__(orch, svc)
        self.preset_path = preset_path
        self.model = model
        self.model_name = model + BENCH_TAG
        self.defaults = defaults
        self.own = own
        self.files: dict[str, str] = {}

    def begin(self) -> None:
        self._ensure_running()
        models = _http(self.svc, "GET", self.url + "/models")
        entries = {m.get("id"): m for m in (models or {}).get("data", [])}
        entry = entries.get(self.model)
        if entry is None:
            raise BenchError(f"llama-server does not list {self.model}; save the presets and try again")
        args = [str(a) for a in entry.get("status", {}).get("args", [])]
        own_keys = set(P.options(self.own))
        for key, flags in _FILE_ARGS:
            if own_keys & _FILE_KEYS[key]:
                continue
            for i, a in enumerate(args[:-1]):
                if a in flags:
                    self.files[key] = args[i + 1]
        if "model" not in self.files and not own_keys & _FILE_KEYS["model"]:
            raise BenchError(f"llama-server has not said which file {self.model} is (no --model)")

    def section(self, values: dict[str, str]) -> str:
        """The bench model's section: the defaults as the editor shows them (the file's [*] may be
        older), the model's own settings over them, the values tested, and its files."""
        merged = {**P.options(self.defaults), **P.options(with_values(self.own, values))}
        merged.pop("load-on-startup", None)
        lines = [f"{k} = {v}" for k, v in merged.items()]
        lines += [f"{k} = {v}" for k, v in self.files.items()]
        return "\n".join(lines)

    def _write(self, section: str | None) -> None:
        with PRESETS_LOCK:
            presets = P.Presets.load(self.preset_path)
            for name in [n for n in presets.sections if n.endswith(BENCH_TAG)]:
                del presets.sections[name]
            if section is not None:
                presets.sections[self.model_name] = section
            presets.save(self.preset_path)
        _http(self.svc, "GET", self.url + "/models?reload=1", timeout=300)  # unloads a bench model that changed

    def _status(self) -> dict:
        models = _http(self.svc, "GET", self.url + "/models")
        for m in (models or {}).get("data", []):
            if m.get("id") == self.model_name:
                return m.get("status", {})
        return {}

    def prepare(self, values: dict[str, str]) -> None:
        self._write(self.section(values))
        # Wait for VRAM like any client: the orchestrator unloads others to make room.
        deadline = time.monotonic() + GATE_TIMEOUT
        while True:
            decision = self.orch.request(self.svc.id, self.model_name, None)
            if decision.status != "wait":
                break
            if time.monotonic() > deadline:
                raise BenchError("waited too long for VRAM")
            _wait(self.stop, float(getattr(decision, "retry_after", 1.0) or 1.0))
        if self._status().get("value") != "loaded":
            _http(self.svc, "POST", self.url + "/models/load", {"model": self.model_name})
        deadline = time.monotonic() + LOAD_TIMEOUT
        seen_loading = False
        while True:
            st = self._status()
            value = st.get("value")
            if value == "loaded":
                return
            if st.get("failed"):
                raise BenchError(f"llama-server could not load it (exit code {st.get('exit_code')}); see its log")
            seen_loading = seen_loading or value == "loading"
            if seen_loading and value == "unloaded":
                raise BenchError("llama-server stopped loading it; see its log")
            if time.monotonic() > deadline:
                raise BenchError("the model did not load in time")
            _wait(self.stop, 0.5)

    def end(self) -> None:
        self._write(None)


class StrataBackend(_ServiceBackend):
    """PolyStrata: temporary profile copies it switches between (each switch reads the profile)."""

    def __init__(self, orch, svc, profile: Path, model: str, defaults: str, own: str):
        super().__init__(orch, svc)
        self.profile = profile
        self.model = model
        self.defaults = defaults
        self.own = own
        self.slot = "b"
        self.model_name = ""
        self.before: tuple[str | None, bool] = (None, False)  # (model PolyStrata had, loaded)

    def _path(self, slot: str) -> Path:
        return self.profile.with_name(f"{self.profile.stem}{BENCH_TAG}-{slot}.json")

    def _models(self) -> list[dict]:
        data = _http(self.svc, "GET", self.url + "/api/models", timeout=30)
        return data.get("models", []) if isinstance(data, dict) else []

    def begin(self) -> None:
        self._ensure_running()
        current = next((m for m in self._models() if m.get("current")), None)
        if current is not None:
            self.before = (current.get("id"), current.get("status") == "loaded")

    def profile_for(self, values: dict[str, str], name: str) -> dict:
        cfg = S.rendered(self.profile, self.defaults, with_values(self.own, values))
        if cfg is None:
            raise BenchError(f"cannot read {self.profile}")
        cfg["model_name"] = name
        cfg.pop("aliases", None)  # the real profile answers to those
        cfg.pop("display_name", None)
        return cfg

    def prepare(self, values: dict[str, str]) -> None:
        self.slot = "a" if self.slot == "b" else "b"  # another profile: the switch reads it afresh
        self.model_name = f"{self.model}{BENCH_TAG}-{self.slot}"
        path = self._path(self.slot)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.profile_for(values, self.model_name), indent=1, ensure_ascii=False) + "\n")
        tmp.replace(path)
        # The switch asks the orchestrator for VRAM (plugins/polystrata/launch.py) and returns
        # once the model has started.
        _in_background(lambda: _http(self.svc, "POST", self.url + "/api/models/load", {"model": self.model_name},
                                     timeout=LOAD_TIMEOUT), self.stop, LOAD_TIMEOUT + 60)
        current = next((m for m in self._models() if m.get("current")), {})
        if current.get("id") != self.model_name:
            raise BenchError(f"PolyStrata did not switch to the test profile ({current.get('problem') or 'see its log'})")

    def end(self) -> None:
        if not self.model_name:  # no test profile was ever loaded: nothing to switch back from
            self._remove()
            return
        model, loaded = self.before
        switch_back = bool(model and loaded and BENCH_TAG not in model)
        try:
            if switch_back:  # the model it had, loaded again (through the orchestrator's queue)
                _http(self.svc, "POST", self.url + "/api/models/load", {"model": model}, timeout=LOAD_TIMEOUT)
            else:
                _http(self.svc, "POST", self.url + "/api/models/unload", {}, timeout=120)
        finally:
            self._remove()
        if not switch_back:
            # PolyStrata still points at a deleted test profile: a fresh start goes back to the
            # profile it starts with, unloaded (--lazy).
            if self.svc.id in self.orch.procs:
                self.orch.restart_service(self.svc.id)
            else:
                log.warning("Benchmark: restart %s yourself; it still points at a deleted test profile",
                            self.svc.name)

    def _remove(self) -> None:
        for slot in ("a", "b"):
            for p in (self._path(slot), self._path(slot).with_name(self._path(slot).name + ".tmp")):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
                except OSError as e:
                    log.warning("Benchmark: could not delete %s: %s", p, e)


def stale_files(directory: Path | None) -> list[Path]:
    """Bench profile copies a crashed benchmark left behind."""
    if directory is None:
        return []
    return sorted(p for p in directory.glob(f"strata-*{BENCH_TAG}-*.json*") if p.is_file())


def remove_stale(directory: Path | None) -> None:
    for p in stale_files(directory):
        try:
            os.unlink(p)
        except OSError:
            pass
