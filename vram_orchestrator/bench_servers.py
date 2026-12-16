"""The models a benchmark can measure, and the servers it measures them with: one of its own for each step,
on a port of its own, from a copy of the model's config in the run's folder. Nothing of the installation is
written, and the services' own servers are left alone.

Source: an engine's models (its configs) and how to serve one. Server: one that runs, until close(). The two
engines take the same requests and report the same timings, so what measures (Server.ask) is one path.
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from . import gguf, polystrata_install
from . import presets as P
from . import strata_presets as S
from .background import background
from .bench_client import Answer, ask
from .bench_suite import BenchError, Run, ram_available
from .bench_types import Kind, Setting
from .config import APP_DIR, ServiceConfig, ServiceKind, arg_value
from .control import RpcError
from .estimate_llama import effective, long_name
from .estimate_strata import is_poly
from .presets_store import LlamaStore

START_TIMEOUT = 600.0
SETTLE = 2.0  # s: the card's memory comes back a moment after the engine is gone
CHARS_PER_TOKEN = 3.3  # of the documentation the long prompts are made of; what counts is what the engine reports
# The engines pin their memory: a context too large for the RAM takes the whole PC down with it. A server is
# ended, as one that does not fit, when less than this is left.
RAM_FLOOR = 2 * 1024**3
NO_RAM = "the PC ran out of RAM"


# ----- how a step wants its model ---------------------------------------------------------------------------------


class Drafter(StrEnum):
    OFF = "No drafting"
    MTP = "MTP"
    DFLASH2 = "DFlash2"


@dataclass
class Draft:
    drafter: Drafter
    length: int | None = None  # tokens guessed ahead; None: as the config has it
    file: str = ""  # DFlash2's own model


@dataclass
class Step:
    tag: str  # names its files
    context: int  # tokens each request may hold
    slots: int = 1  # requests at once
    draft: Draft | None = None  # None: as the config has it


# ----- servers ---------------------------------------------------------------------------------------------------


class Server(ABC):
    """A server that runs. Use it in a `with`: it ends with it."""

    def __init__(self, run: Run, argv: list[str], output: Path, model: str, env: dict | None = None, cwd: Path | None = None):
        port = run.settings["port"]
        self.run, self.output, self.model = run, output, model
        self.base = f"http://127.0.0.1:{port}"
        self.out_of_ram = False
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise BenchError(f"Port {port} is in use. Choose another in the settings.")
        began = time.monotonic()
        self.proc: subprocess.Popen = run.start(argv, output, env, cwd)
        self._closed = threading.Event()
        self._guard = background(self._watch_ram, name="bench-ram")
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            run.check()
            if self.out_of_ram:
                raise BenchError(NO_RAM) from None
            raise
        self.load_seconds = time.monotonic() - began

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @abstractmethod
    def ready(self) -> bool:
        """The model is loaded. BenchError: it will not be."""

    def drafting(self) -> tuple[str, str]:
        """(the drafter in use, why it is not the one asked for); "": the server does not say."""
        return "", ""

    def extra(self, thinking: bool, full: bool) -> dict:
        """What this engine takes in a request to think or not, and to write its `full` length."""
        return {}

    # --- measuring

    def chat(self, prompt: str | list[dict], tokens: int, temperature: float = 0.0, thinking: bool = False,
             full: bool = False, tools: list[dict] | None = None) -> dict:
        """A request: `prompt` is the user's message, or the whole conversation."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return {"model": self.model, "messages": messages, "max_tokens": tokens, "temperature": temperature,
                **self.extra(thinking, full), **({"tools": tools} if tools else {})}

    def ask(self, *bodies: dict) -> list[Answer]:
        """Send requests together and wait for all. Stopped when the run was stopped meanwhile."""
        answers: list[Answer | None] = [None] * len(bodies)

        def one(i: int) -> None:
            answers[i] = ask(self.base, bodies[i])

        for t in [background(one, i, name=f"bench-request-{i}") for i in range(len(bodies))]:
            t.join()
        self.run.check()
        out = [a if a is not None else Answer(0.0, error="it was never sent") for a in answers]
        if self.out_of_ram:
            for a in out:
                a.error = NO_RAM
        return out

    def get(self, path: str, body: dict | None = None, timeout: float = 10.0):
        """The server's JSON answer (a POST with `body`); None when it does not answer."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except (OSError, http.client.HTTPException, ValueError):
            return None

    # --- starting and ending

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + START_TIMEOUT
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise BenchError(f"the server ended before it was ready: {self.last_words()}")
            if self.ready():
                return
            self.run.wait(0.3)
        raise BenchError(f"the server was not ready after {START_TIMEOUT / 60:.0f} minutes")

    def last_words(self) -> str:
        said = [ln for ln in self.output.read_text(errors="replace").splitlines() if ln.strip()][-1:]
        return said[0].strip() if said else "it said nothing"

    def _watch_ram(self) -> None:
        while not self._closed.wait(0.5):
            if ram_available() < RAM_FLOOR:
                self.out_of_ram = True
                self.run.line("  less than 2 GB of RAM is left: ending this server")
                self.run.end(self.proc, 5.0)
                return

    def close(self) -> None:
        self._closed.set()
        self._guard.join()
        self.run.end(self.proc, 120.0)
        if not self.run.stopping:
            time.sleep(SETTLE)


class StrataServer(Server):
    def ready(self) -> bool:
        said = self.get("/health", timeout=5)
        return isinstance(said, dict) and bool(said.get("loaded"))

    def drafting(self) -> tuple[str, str]:
        said = self.get("/metrics")
        engine = said.get("engine") if isinstance(said, dict) else None
        if not isinstance(engine, dict):
            return "", ""
        return str(engine.get("drafting") or ""), str(engine.get("drafting_note") or "")

    def extra(self, thinking: bool, full: bool) -> dict:
        return {} if thinking else {"reasoning_effort": "none"}


class LlamaServer(Server):
    """llama-server in router mode, as its service runs it, with the one model."""

    _asked = False

    def ready(self) -> bool:
        said = self.get("/models")
        if not isinstance(said, dict):
            return False
        status = next((m.get("status") or {} for m in said.get("data") or () if m.get("id") == self.model), None)
        if status is None:
            raise BenchError(f"llama-server does not list {self.model}")
        if status.get("value") == "loaded":
            return True
        if status.get("failed"):
            raise BenchError(f"llama-server could not load it (exit code {status.get('exit_code')}); see {self.output}")
        if not self._asked:
            self._asked = self.get("/models/load", {"model": self.model}, timeout=30) is not None
        return False

    def extra(self, thinking: bool, full: bool) -> dict:
        return {"cache_prompt": False, "chat_template_kwargs": {"enable_thinking": thinking},
                **({"ignore_eos": True} if full else {})}


# ----- the models of an engine --------------------------------------------------------------------------------------


class Engine(StrEnum):
    LLAMA = "llama.cpp"
    STRATA = "PolyStrata"


class Source(ABC):
    engine: Engine
    KIND: ServiceKind

    def __init__(self, config):
        """RpcError: this engine has nothing to measure here, and why."""
        self.svc: ServiceConfig | None = next((s for s in config.services if s.kind == self.KIND), None)
        if self.svc is None:
            raise RpcError(f"There is no {self.engine} service (Settings → Services).")

    @abstractmethod
    def names(self) -> list[str]: ...

    @abstractmethod
    def files(self, name: str) -> list[Path]:
        """The model's files, the model itself first."""

    @abstractmethod
    def serve(self, run: Run, name: str, step: Step) -> Server:
        """Start a server for it. BenchError: it does not run so."""

    def facts(self, name: str) -> dict[str, int]:
        """What its file says of its shape (Setting.from_model)."""
        for path in self.files(name):
            try:
                meta = gguf.metadata(path)
            except (OSError, gguf.GGUFError, ValueError):
                continue
            arch = meta.get("general.architecture", "")
            said = {fact: meta.get(f"{arch}.{key}") for fact, key in FACTS.items()}
            if said["context"]:
                return {k: v for k, v in said.items() if isinstance(v, int)}
        return {}

    @staticmethod
    def folder(run: Run, name: str) -> Path:
        """For a model's files in the run's folder."""
        folder = run.folder / re.sub(r"[^\w.+-]+", "_", name).strip(".")
        folder.mkdir(exist_ok=True)
        return folder


FACTS = {"context": "context_length", "hidden": "embedding_length", "ff": "expert_feed_forward_length",
         "experts": "expert_used_count"}


class StrataSource(Source):
    engine = Engine.STRATA
    KIND = ServiceKind.POLYSTRATA
    SLOTS_POLY, SLOTS_NATIVE = 16, 8  # the most requests each engine works on at once; more wait in the server's queue

    def __init__(self, config):
        super().__init__(config)
        self.install = polystrata_install.find(self.svc)
        self._profiles = {n: paths[0] for n, paths in S.profiles(self.install.profiles).items()}

    def names(self) -> list[str]:
        return sorted((n for n, p in self._profiles.items() if S.installed(p)), key=str.lower)

    def files(self, name: str) -> list[Path]:
        return S.gguf_files(self._profiles[name])

    def is_poly(self, name: str) -> bool:
        return is_poly(S.read(self._profiles[name]) or {})

    def most_slots(self, name: str) -> int:
        return self.SLOTS_POLY if self.is_poly(name) else self.SLOTS_NATIVE

    def serve(self, run: Run, name: str, step: Step) -> Server:
        folder = self.folder(run, name)
        cfg = copy_profile(self._profiles[name], folder, step)
        argv = [self.install.python, str(self.install.root / "serve" / "server.py"), "--engine", "strata", "--config", str(cfg),
                "--port", str(run.settings["port"]), "--host", "127.0.0.1", "--no-api-key", "--max-queue", "64"]
        if step.slots > 1:
            argv += ["--parallel", str(step.slots)]
        return StrataServer(run, argv, folder / f"server-{step.tag}.log", "strata", cwd=self.install.root)


# Profile keys that would have the server stop or wait on its own while it is measured.
NOT_FOR_THIS = ("port", "parallel", "idle_unload_s", "before_load", "min_free_vram_mib")
# strata-poly sizes its buffers without knowing of a DFlash2 drafter beside it, and then has no room for a prompt's.
DFLASH2_RESERVE_MIB = 1024


def copy_profile(profile: Path, folder: Path, step: Step) -> Path:
    """A copy to run a step with; what the engine writes goes to copies too."""
    cfg = S.read(profile)
    if cfg is None:
        raise BenchError(f"{profile} cannot be read")
    S.put(cfg, "--max-context", [True, str(step.context)])
    if learned := arg_value(cfg["args"], "--expert-profile"):  # the engine writes to it when it stops
        own = folder / f"expert-profile{Path(learned).suffix}"
        if not own.exists() and Path(learned).is_file():
            shutil.copyfile(learned, own)
        S.put(cfg, "--expert-profile", [True, str(own)])
    if arg_value(cfg["args"], "--expert-profile-save"):
        S.put(cfg, "--expert-profile-save", [True, str(folder / "expert-profile-saved.bin")])
    if step.draft is not None:
        _draft_profile(cfg, step.draft)
    cfg["log"] = str(folder / f"engine-{step.tag}.log")
    for key in NOT_FOR_THIS:
        cfg.pop(key, None)
    path = folder / f"profile-{step.tag}.json"
    path.write_text(S.dumps(cfg), encoding="utf-8")
    return path


def _draft_profile(cfg: dict, draft: Draft) -> None:
    """PolyStrata puts the chosen drafter's flags in itself ("drafting"); what is set by hand ("user_args")
    stays as it is, and so do the draft's length and file here."""
    cfg["drafting"] = {Drafter.OFF: "off", Drafter.MTP: "mtp", Drafter.DFLASH2: "dflash2"}[draft.drafter]
    cfg["mtp"] = draft.drafter != Drafter.OFF
    by_hand = {"args": [str(a) for a in cfg.get("user_args") or []]}
    if draft.length is not None and not is_poly(cfg):
        for where in (cfg, by_hand):
            S.put(where, "--spec", [True, str(draft.length)])
    if draft.drafter == Drafter.DFLASH2:
        if draft.file:
            for where in (cfg, by_hand):
                S.put(where, "--draft-model", [True, draft.file])
        # Without one strata-poly goes on with the model's MTP, and does not say so. (A .gguf there is an MTP's.)
        if is_poly(cfg) and (arg_value(cfg["args"], "--draft-model", "--dflash2") or ".gguf").endswith(".gguf"):
            raise BenchError("strata-poly needs DFlash2's own model: give its folder under DFlash2 drafter")
        if is_poly(cfg) and int(arg_value(cfg["args"], "--vram-reserve-mib") or 0) < DFLASH2_RESERVE_MIB:
            S.put(cfg, "--vram-reserve-mib", [True, str(DFLASH2_RESERVE_MIB)])
    if by_hand["args"]:
        cfg["user_args"] = by_hand["args"]


class LlamaSource(Source):
    engine = Engine.LLAMA
    KIND = ServiceKind.LLAMACPP
    # Of the service's command: what is the benchmark's own to say, with a value and without.
    OWN_FLAGS = ("--models-preset", "--models-max", "--host", "--port", "--api-key", "--api-key-file", "--log-file",
                 "--ssl-key-file", "--ssl-cert-file", "--slot-save-path", "--api-prefix", "--path")
    OWN_SWITCHES = ("--models-autoload", "--no-models-autoload")
    OWN_ENV = ("LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE", "LLAMA_ARG_HOST", "LLAMA_ARG_PORT", "LLAMA_ARG_MODELS_PRESET",
               "LLAMA_ARG_MODELS_MAX", "LLAMA_ARG_MODELS_AUTOLOAD", "LLAMA_ARG_API_PREFIX")

    def __init__(self, config):
        super().__init__(config)
        self.store = LlamaStore(config)
        if not self.svc.argv():
            raise RpcError("The llama.cpp service has no command.")

    def names(self) -> list[str]:
        return sorted(self.store.installed(), key=str.lower)

    def _sections(self) -> dict[str, str]:
        return self.store.load()["sections"]

    def files(self, name: str) -> list[Path]:
        return [Path(p) for p in self.store.model_files(name, self._sections().get(name, ""))]

    def options(self, name: str, step: Step) -> dict[str, str]:
        """The model's settings, the defaults it inherits among them, with the step's."""
        opts = effective(self._sections(), name)
        opts.pop("load-on-startup", None)
        opts |= {"ctx-size": str(step.context * step.slots), "parallel": str(step.slots)}
        return opts | self._draft(opts, step.draft) if step.draft is not None else opts

    @staticmethod
    def _draft(opts: dict[str, str], draft: Draft) -> dict[str, str]:
        kind = {Drafter.OFF: "none", Drafter.MTP: "draft-mtp", Drafter.DFLASH2: "draft-dflash2"}[draft.drafter]
        if draft.file and draft.drafter == Drafter.DFLASH2:
            opts["model-draft"] = draft.file
        elif kind not in opts.get("spec-type", ""):
            opts.pop("model-draft", None)  # another drafter's, or a plain draft model
        return {"spec-type": kind, **({"spec-draft-n-max": str(draft.length)} if draft.length is not None else {})}

    def serve(self, run: Run, name: str, step: Step) -> Server:
        folder = self.folder(run, name)
        opts = self.options(name, step)
        preset = folder / f"presets-{step.tag}.ini"
        P.Presets("version = 1\n", {name: "\n".join(f"{k} = {v}" for k, v in opts.items())}).save(preset)
        # What the service's command sets wins over the presets, so what the step sets leaves it.
        argv = without(self.svc.argv(), lambda flag: flag in self.OWN_FLAGS or long_name(flag.lstrip("-")) in
                       {"ctx-size", "parallel", *(("spec-type", "spec-draft-n-max", "model-draft") if step.draft else ())},
                       self.OWN_SWITCHES)
        argv += ["--models-preset", str(preset), "--models-max", "1", "--no-models-autoload", "--host", "127.0.0.1",
                 "--port", str(run.settings["port"])]
        env = {k: v for k, v in self.svc.resolved_env().items() if k not in self.OWN_ENV}
        cwd = self.svc.workdir()
        return LlamaServer(run, argv, folder / f"server-{step.tag}.log", name, env, Path(cwd) if cwd else None)


def without(argv: list[str], takes_value: Callable[[str], bool], switches: tuple[str, ...]) -> list[str]:
    """A command without these flags (`--flag value`, `--flag=value`) and switches."""
    out, skip = argv[:1], False
    for a in argv[1:]:
        if skip:
            skip = False
        elif a in switches:
            pass
        elif a.startswith("-") and takes_value(a.partition("=")[0]):
            skip = "=" not in a
        else:
            out.append(a)
    return out


SOURCES: dict[Engine, type[Source]] = {Engine.LLAMA: LlamaSource, Engine.STRATA: StrataSource}


@dataclass(frozen=True)
class Model:
    """One config of one engine."""

    name: str
    source: Source

    @property
    def label(self) -> str:
        return f"{self.name} ({self.source.engine})"


def sources(config) -> tuple[list[Source], str]:
    """The engines that have something to measure; why there is none."""
    found, problems = [], []
    for cls in SOURCES.values():
        try:
            found.append(cls(config))
        except RpcError as e:
            problems.append(str(e))
    return found, " ".join(problems)


def models(config) -> dict[str, Model]:
    """label -> model, of every engine here. RpcError: there is none, and why."""
    found, problem = sources(config)
    out = {m.label: m for s in found for m in (Model(n, s) for n in s.names())}
    if not out:
        raise RpcError(problem or "There are no models to measure yet.")
    return out


def facts_of(config, label: str) -> dict[str, int]:
    """Source.facts of a model by its label."""
    m = models(config).get(label)
    return m.source.facts(m.name) if m is not None else {}


# ----- settings several benchmarks have ------------------------------------------------------------------------------


def port_setting() -> Setting:
    return Setting("port", "Port", Kind.INT, 8097, "Where the benchmark's own servers listen, on this machine only.",
                   low=1024, high=65535)


def model_setting(config) -> Setting:
    labels = list(models(config))
    return Setting("model", "Model", Kind.CHOICE, labels[0], "The config to measure, with its own settings.",
                   choices=labels, main=True)


ANY_ENGINE = "All"


def models_settings(config) -> list[Setting]:
    """Several models: of one engine or all, and which of those."""
    by_engine: dict[str, list[str]] = {}
    for label, m in models(config).items():
        by_engine.setdefault(m.source.engine, []).append(label)
    return [
        Setting("engine", "Models of", Kind.CHOICE, ANY_ENGINE, "Measure the models of one engine, or all.",
                choices=[ANY_ENGINE, *by_engine], main=True),
        Setting("models", "Models", Kind.PICK, [], "Uncheck the ones you do not want. Those of an engine that is not chosen "
                "above are not measured either way.", choices=[x for labels in by_engine.values() for x in labels], groups=by_engine),
    ]


def chosen_models(run: Run) -> list[Model]:
    engine, left_out = run.settings["engine"], run.settings["models"]
    out = [m for label, m in models(run.config).items()
           if label not in left_out and engine in (ANY_ENGINE, m.source.engine)]
    if not out:
        raise BenchError("No model is chosen: see Models in the settings.")
    return out


# ----- long prompts ---------------------------------------------------------------------------------------------------


def long_text(checkout: Path | None = None) -> str:
    """Real text for the long prompts: PolyStrata's documentation, or this program's."""
    for folder in (*([checkout / "docs"] if checkout else []), APP_DIR / "docs"):
        text = "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in sorted(folder.glob("*.md")))
        if len(text) > 20_000:
            return text
    raise BenchError("there is no text to make long prompts of (docs/*.md)")


def long_prompts(n: int, tokens: int, text: str, per_token: float = CHARS_PER_TOKEN) -> list[str]:
    """`n` prompts of about `tokens` tokens, each starting somewhere else in the text. `per_token`:
    characters per token, as the model's tokenizer has it."""
    size = int(tokens * per_token)
    enough = text * (2 + size // len(text))
    starts = [i * len(text) // n for i in range(n)]
    return [f"[document {i}]\n{enough[at:at + size]}\n\nIn one sentence, what is this text about?"
            for i, at in enumerate(starts)]

