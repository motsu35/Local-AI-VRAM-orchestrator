"""Configuration: global settings plus one entry per managed service, stored as TOML."""

from __future__ import annotations

import os
import re
import shlex
import tomllib
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from pathlib import Path

import tomli_w

APP_DIR = Path(__file__).resolve().parent.parent
# Every file this machine's install keeps, decided here once. Environment overrides, read at import:
# a second instance (tests, or a headless daemon kept apart from a desktop install) can use its own
# config and state. The presets files sit next to config.toml, so they move with it.
CONFIG_PATH = Path(os.environ.get("VRAM_ORCH_CONFIG") or APP_DIR / "config.toml")
STATE_DIR = Path(os.environ.get("VRAM_ORCH_STATE") or APP_DIR / "state")
LOG_DIR = STATE_DIR / "logs"
LLAMA_PRESETS_PATH = CONFIG_PATH.parent / "llama-presets.ini"
STRATA_PRESETS_PATH = CONFIG_PATH.parent / "strata-presets.ini"

# Where updates of the orchestrator itself come from (updater.py), unless the config names another.
DEFAULT_UPDATE_URL = "https://github.com/motsu35/Local-AI-VRAM-orchestrator.git"

# This machine's files, and the examples a fresh install starts from (they are in git; the
# files themselves are not).
EXAMPLES = {
    CONFIG_PATH: APP_DIR / "config.example.toml",
    LLAMA_PRESETS_PATH: APP_DIR / "llama-presets.example.ini",
    STRATA_PRESETS_PATH: APP_DIR / "strata-presets.example.ini",
}

# Paths in config.toml may use these, so a config works wherever the project sits:
#   ${VRAM_ORCH_APP}   this project's folder
#   ${VRAM_ORCH_ROOT}  the folder two above it (ai_tools/ in the README's layout)
# Set either in the environment to point it elsewhere. The services inherit them.
os.environ.setdefault("VRAM_ORCH_APP", str(APP_DIR))
os.environ.setdefault("VRAM_ORCH_ROOT", str(APP_DIR.parent.parent))


def expand(value: str) -> str:
    """~ and $VARIABLES in a path from the config."""
    return os.path.expanduser(os.path.expandvars(value))


def arg_value(args: list[str], *names: str) -> str | None:
    """The value of the first of `names` given in a command's arguments: `--flag value` or
    `--flag=value` (None: not given)."""
    for i, a in enumerate(args):
        if a in names and i + 1 < len(args):
            return args[i + 1]
        flag, eq, value = a.partition("=")
        if eq and flag in names:
            return value
    return None


class Expansion(StrEnum):
    """How a service setting is expanded when the service starts (ServiceConfig)."""

    PATH = "path"  # the whole value: the working directory (workdir)
    COMMAND = "command"  # each word of the command (argv)
    ENV = "env"  # the value of each KEY=value line (resolved_env)


def expand_text(text: str, how: Expansion) -> str:
    """A setting as the orchestrator uses it, keeping its layout, to show in Settings."""
    if how is Expansion.PATH:
        return expand(text)
    if how is Expansion.COMMAND:
        def word(m: re.Match) -> str:
            w = m.group(0)
            quote = w[0] if w[0] in "'\"" else ""  # shlex drops the quote before expanding
            return quote + expand(w[len(quote):])

        return re.sub(r"\S+", word, text)
    lines = []
    for line in text.splitlines():
        key, eq, value = line.partition("=")
        if eq and not line.lstrip().startswith("#"):
            lead = value[: len(value) - len(value.lstrip())]
            line = f"{key}={lead}{expand(value.strip())}"
        lines.append(line)
    return "\n".join(lines)

def parse_listen(listen: str, default_host: str = "127.0.0.1") -> tuple[str, int]:
    """An address the orchestrator listens on: "host:port", or just "port" for `default_host`
    (this machine only, unless said otherwise). 0.0.0.0 opens it to the network."""
    host, _, port = listen.strip().rpartition(":")
    number = int(port)
    if not 0 < number < 65536:
        raise ValueError(f"port {number} out of range")
    return (host.strip("[]") or default_host), number


class ServiceKind(StrEnum):
    """What a service is. Each kind has an adapter that knows how to query and unload that tool
    (adapters.ADAPTERS); config.toml stores the value."""

    LLAMACPP = "llamacpp"
    POLYSTRATA = "polystrata"
    COMFYUI = "comfyui"
    INVOKEAI = "invokeai"
    FORGE = "forge"
    GENERIC = "generic"


KINDS = tuple(ServiceKind)
# Kinds that serve several models by name; the tray offers to load a specific one.
ROUTER_KINDS = (ServiceKind.LLAMACPP, ServiceKind.POLYSTRATA)
# Kinds offered the VRAM gate proxy (ServiceConfig.gate_proxy): those whose requests name their model.
# For PolyStrata it stands in for its launcher (plugins/polystrata/launch.py); both together are fine.
GATE_PROXY_KINDS = ROUTER_KINDS


@dataclass
class ServiceConfig:
    id: str
    name: str
    kind: str = ServiceKind.GENERIC
    command: str = ""
    cwd: str = ""
    env: dict[str, str] = field(default_factory=dict)
    # Base URL of the service's HTTP API; also used for "Open in browser" and to adopt
    # an instance that was started outside the orchestrator.
    url: str = ""
    autostart: bool = False
    # Memory-managed services: seconds idle before models are unloaded.
    # On-demand services: seconds without traffic before the service is stopped. 0 = never.
    idle_timeout: int = 300
    enabled: bool = True
    # On-demand: the orchestrator listens here ("host:port") and starts the service on the
    # first connection, forwarding to the port in `url`. Empty = start/stop manually.
    listen: str = ""
    # Move KWin compositing to the integrated GPU while this service runs (kwin-gpuswitch);
    # back to the discrete GPU once every flagged service has stopped.
    switch_compositor: bool = False
    # VRAM gate proxy (llama.cpp, PolyStrata): the orchestrator listens at gate_listen ("port", on
    # the URL's host, or "host:port") and passes each request on to the URL once the model it names
    # may load, so the tools pointed there need no plugin. gate_listen is kept while it is off.
    gate_proxy: bool = False
    gate_listen: str = ""
    # llama.cpp, PolyStrata: the folder its models are in, for Settings → ... model management. Empty:
    # where its configs say (--models-dir; the folder the profiles' models share).
    models_folder: str = ""

    @property
    def manages_memory(self) -> bool:
        return self.kind != ServiceKind.GENERIC

    @property
    def on_demand(self) -> bool:
        return bool(self.listen)

    @property
    def gated_by_proxy(self) -> bool:
        return self.gate_proxy and self.kind in GATE_PROXY_KINDS and bool(self.gate_listen.strip())

    def listen_address(self) -> tuple[str, int] | None:
        """Where the orchestrator listens to start it on demand (None: not on demand). ValueError
        when the address cannot be read."""
        return parse_listen(self.listen) if self.on_demand else None

    def gate_address(self) -> tuple[str, int] | None:
        """Where its gate proxy listens (None: no gate proxy); a port alone is on the URL's host.
        ValueError when the address cannot be read."""
        return parse_listen(self.gate_listen, self.host()) if self.gated_by_proxy else None

    def argv(self) -> list[str]:
        return [expand(a) for a in shlex.split(self.command)]

    def workdir(self) -> str | None:
        """The working directory, ~ and $VARIABLES expanded (None: not set)."""
        return expand(self.cwd) if self.cwd else None

    def arg(self, *names: str) -> str | None:
        """A flag's value in the command (arg_value), expanded; None when not given or the
        command cannot be split."""
        try:
            return arg_value(self.argv(), *names)
        except ValueError:
            return None

    def resolve_path(self, value: str) -> Path:
        """A path the tool reads: ~ expanded, and relative to the working directory."""
        p = Path(os.path.expanduser(value))
        if not p.is_absolute() and self.cwd:
            p = Path(self.workdir()) / p
        return p

    def path_arg(self, *names: str) -> Path | None:
        """A flag's value in the command, as a path (resolve_path)."""
        value = self.arg(*names)
        return self.resolve_path(value) if value else None

    def resolved_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key, value in self.env.items():
            env[key] = expand(value)
        return env

    def port(self) -> int | None:
        from urllib.parse import urlparse

        try:
            return urlparse(self.url).port
        except ValueError:
            return None

    def host(self) -> str:
        """Where the service answers, from its URL (every check and call goes there)."""
        from urllib.parse import urlparse

        try:
            return urlparse(self.url).hostname or "127.0.0.1"
        except ValueError:
            return "127.0.0.1"


@dataclass
class GlobalConfig:
    api_host: str = "127.0.0.1"
    api_port: int = 9555
    gpu_index: int = 0
    # VRAM kept free on top of every request, for the desktop and allocator slack.
    safety_margin_mb: int = 512
    # Once the request at the head of the queue has waited this long, nothing may skip ahead of it.
    starvation_seconds: int = 30
    # A service whose models must make room for another is left loaded follow_up_seconds after its
    # last request, in case a follow-up comes (an agent's next tool call): fewer model switches.
    follow_up: bool = False
    follow_up_seconds: int = 30
    # ... but the request waiting for the room gets it at the latest this long after it asked.
    follow_up_cap: bool = True
    follow_up_cap_seconds: int = 300

    def scheduler_follow_ups(self) -> tuple[float, float]:
        """(Scheduler.follow_up_seconds, Scheduler.follow_up_cap): 0 for what is off."""
        if not self.follow_up:
            return 0.0, 0.0
        return float(self.follow_up_seconds), float(self.follow_up_cap_seconds) if self.follow_up_cap else 0.0
    poll_interval: float = 2.0
    stop_timeout: int = 30
    stop_services_on_quit: bool = False
    # Master switch for ServiceConfig.switch_compositor.
    auto_switch_compositor: bool = False
    # On quit, after stopping flagged services, move compositing back to the discrete GPU.
    # Off: the compositing GPU is left as it is, so the next launch needs no switch.
    compositor_discrete_on_exit: bool = False
    # Write every line of the services' console output to state/logs/<id>.log, not only
    # start / stop, errors and gating changes.
    full_tool_logs: bool = False
    # Show generation speed as seconds per step / token ("3 sec/step") instead of per second.
    speed_as_seconds: bool = False
    # What the tray's Show log opens: "" the Logs tab in Settings, "custom" log_viewer_command, or
    # an application's .desktop id (apps.text_editors()).
    log_viewer: str = ""
    log_viewer_command: str = ""
    # Keep the versions each llama.cpp / Strata config goes through (config_history.py), at most
    # track_configs_max of each, so an older one can be put back.
    track_configs: bool = True
    track_configs_max: int = 50
    # With each version, the average speed of the requests that ran with it; requests that used fewer
    # tokens of context than this say little about the config, and do not count.
    track_performance: bool = True
    track_performance_min_context: int = 10_000
    # Look for a new version in this git repository's main branch, at the start and every hour.
    check_updates: bool = False
    update_url: str = DEFAULT_UPDATE_URL
    # The tray icon's look (tray.ICON_STYLES); a different one per machine tells their icons apart.
    tray_icon: str = "chip"

    def api_url(self) -> str:
        """Where the plugins (in the services this orchestrator starts) reach its plugin API."""
        host = "127.0.0.1" if self.api_host in ("", "0.0.0.0", "::") else self.api_host
        host = f"[{host}]" if ":" in host else host
        return f"http://{host}:{self.api_port}"


@dataclass
class Config:
    general: GlobalConfig = field(default_factory=GlobalConfig)
    services: list[ServiceConfig] = field(default_factory=list)

    def service(self, service_id: str) -> ServiceConfig | None:
        return next((s for s in self.services if s.id == service_id), None)

    def save(self, path: Path = CONFIG_PATH) -> None:
        data = {
            "general": asdict(self.general),
            "services": [asdict(s) for s in self.services],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(tomli_w.dumps(data))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> Config:
        if not path.exists():
            ensure_files()
        if not path.exists():  # no example either: an empty config
            config = cls()
            config.save(path)
            return config
        data = tomllib.loads(path.read_text())
        general = _from_dict(GlobalConfig, data.get("general", {}))
        services = [_from_dict(ServiceConfig, s) for s in data.get("services", [])]
        return cls(general=general, services=services)


def _from_dict(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def ensure_files() -> list[Path]:
    """Copy the example of each of this machine's files that does not exist yet (first start).
    Returns the files written."""
    import shutil

    written = []
    for path, example in EXAMPLES.items():
        if not path.exists() and example.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(example, path)
            written.append(path)
    return written
