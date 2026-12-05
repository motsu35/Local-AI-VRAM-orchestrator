"""Configuration: global settings plus one entry per managed service, stored as TOML."""

from __future__ import annotations

import os
import shlex
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import tomli_w

APP_DIR = Path(__file__).resolve().parent.parent
# Environment overrides, read once at import: a second instance (tests, or a headless daemon kept
# apart from a desktop install) can use its own config and state.
CONFIG_PATH = Path(os.environ.get("VRAM_ORCH_CONFIG") or APP_DIR / "config.toml")
STATE_DIR = Path(os.environ.get("VRAM_ORCH_STATE") or APP_DIR / "state")
LOG_DIR = STATE_DIR / "logs"
LLAMA_PRESETS_PATH = APP_DIR / "llama-presets.ini"

# Service kinds. Each kind maps to an adapter that knows how to query/unload that tool.
KINDS = ("llamacpp", "polystrata", "comfyui", "invokeai", "forge", "generic")
# Kinds that serve several models by name; the tray offers to load a specific one.
ROUTER_KINDS = ("llamacpp", "polystrata")


@dataclass
class ServiceConfig:
    id: str
    name: str
    kind: str = "generic"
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

    @property
    def manages_memory(self) -> bool:
        return self.kind != "generic"

    @property
    def on_demand(self) -> bool:
        return bool(self.listen)

    def argv(self) -> list[str]:
        return [os.path.expanduser(os.path.expandvars(a)) for a in shlex.split(self.command)]

    def resolved_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key, value in self.env.items():
            env[key] = os.path.expanduser(os.path.expandvars(value))
        return env

    def port(self) -> int | None:
        from urllib.parse import urlparse

        try:
            return urlparse(self.url).port
        except ValueError:
            return None


@dataclass
class GlobalConfig:
    api_host: str = "127.0.0.1"
    api_port: int = 9555
    gpu_index: int = 0
    # VRAM kept free on top of every request, for the desktop and allocator slack.
    safety_margin_mb: int = 512
    # Once the request at the head of the queue has waited this long, nothing may skip ahead of it.
    starvation_seconds: int = 30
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
            config = default_config()
            config.save(path)
            return config
        data = tomllib.loads(path.read_text())
        general = _from_dict(GlobalConfig, data.get("general", {}))
        services = [_from_dict(ServiceConfig, s) for s in data.get("services", [])]
        return cls(general=general, services=services)


def _from_dict(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


# Pinned, so a start never runs a release nobody has looked at. Raise them on purpose.
OPEN_WEBUI_VERSION = "0.6.36"
PLAYWRIGHT_VERSION = "1.64.0"
PLAYWRIGHT_MCP_VERSION = "0.0.83"


def first_profile(folder: Path) -> Path:
    """The first PolyStrata profile in its folder (it serves all of them; this is the one it starts with)."""
    found = sorted(folder.glob("strata-*.json")) if folder.is_dir() else []
    return found[0] if found else folder / "strata-model.json"


def default_config() -> Config:
    """Defaults matching the existing run scripts in ai_tools/."""
    root = APP_DIR.parent.parent  # .../ai_tools
    packages = root / "sm" / "Data" / "Packages"
    comfy = packages / "ComfyUI"
    invoke = packages / "InvokeAI"
    forge = packages / "Stable Diffusion WebUI Forge - Neo"
    functionals = root / "functionals"

    def q(p: Path) -> str:
        return shlex.quote(str(p))

    def venv_env(pkg: Path) -> dict[str, str]:
        return {"VIRTUAL_ENV": str(pkg / "venv"), "PATH": f"{pkg / 'venv' / 'bin'}:${{PATH}}"}

    return Config(
        services=[
            ServiceConfig(
                id="llama",
                name="llama.cpp",
                kind="llamacpp",
                command=(
                    f"{q(root / 'llama.cpp/build/bin/llama-server')}"
                    f" --models-dir {q(root / '_llm_models')}"
                    f" --models-preset {q(LLAMA_PRESETS_PATH)}"
                    " --models-max 1 --host 127.0.0.1 --port 8081"
                ),
                cwd=str(root),
                url="http://127.0.0.1:8081",
                idle_timeout=300,
            ),
            # PolyStrata: one server for every strata-*.json profile in its folder. --lazy keeps the
            # GPU empty until a request is granted; --switch-on-request loads the model it names.
            # Started through plugins/polystrata/launch.py, which gates every model load.
            ServiceConfig(
                id="polystrata",
                name="PolyStrata",
                kind="polystrata",
                command=(
                    f"{q(root / 'polystrata/.venv/bin/python')} {q(APP_DIR / 'plugins/polystrata/launch.py')}"
                    " --engine strata"
                    f" --config {q(first_profile(root / 'polystrata'))}"
                    " --switch-on-request --lazy --host 127.0.0.1 --port 8090"
                ),
                cwd=str(root / "polystrata"),
                url="http://127.0.0.1:8090",
                idle_timeout=300,
            ),
            ServiceConfig(
                id="openwebui",
                name="Open WebUI",
                kind="generic",
                command=f"uvx --python 3.11 open-webui@{OPEN_WEBUI_VERSION} serve",
                cwd=str(root),
                env={"DATA_DIR": "~/.open-webui"},
                url="http://127.0.0.1:8080",
                idle_timeout=0,
            ),
            ServiceConfig(
                id="comfyui",
                name="ComfyUI",
                kind="comfyui",
                command=f"{q(comfy / 'venv/bin/python')} main.py --preview-method auto --use-sage-attention --enable-manager",
                cwd=str(comfy),
                env=venv_env(comfy),
                url="http://127.0.0.1:8188",
                idle_timeout=60,
            ),
            ServiceConfig(
                id="invokeai",
                name="InvokeAI",
                kind="invokeai",
                command=f"{q(invoke / 'venv/bin/invokeai-web')}",
                cwd=str(invoke),
                env={**venv_env(invoke), "INVOKEAI_ROOT": str(invoke / "invokeai-root")},
                url="http://127.0.0.1:9090",
                idle_timeout=300,
            ),
            ServiceConfig(
                id="forge",
                name="Forge Neo",
                kind="forge",
                command=f"{q(forge / 'venv/bin/python')} launch.py --cuda-malloc --skip-python-version-check",
                cwd=str(forge),
                env=venv_env(forge),
                url="http://127.0.0.1:7860",
                idle_timeout=300,
            ),
            # Started on demand: clients connect to `listen`, the service runs on the internal port.
            ServiceConfig(
                id="playwright-server",
                name="Playwright server",
                kind="generic",
                # This machine only. To use it from other machines, set both addresses to 0.0.0.0:
                # anyone who can reach the port can then drive a browser on this machine.
                command=f"npx -y playwright@{PLAYWRIGHT_VERSION} run-server --port 13000 --host 127.0.0.1",
                cwd=str(functionals),
                url="http://127.0.0.1:13000",
                listen="127.0.0.1:3000",
                idle_timeout=300,
            ),
            ServiceConfig(
                id="playwright-mcp",
                name="Playwright MCP",
                kind="generic",
                # This machine only; --allowed-hosts names the address clients use (the proxy's).
                command=(
                    f"npx -y @playwright/mcp@{PLAYWRIGHT_MCP_VERSION} --port 18931 --host 127.0.0.1"
                    " --allowed-hosts localhost:8931,127.0.0.1:8931"
                    " --snapshot-mode full --timeout-navigation 15000 --shared-browser-context"
                ),
                cwd=str(functionals),
                url="http://127.0.0.1:18931",
                listen="127.0.0.1:8931",
                idle_timeout=300,
            ),
        ]
    )
