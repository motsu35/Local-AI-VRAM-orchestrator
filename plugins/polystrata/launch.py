"""PolyStrata launcher: runs serve/server.py with its model loads gated by the VRAM Orchestrator.

Use it in place of serve/server.py, with the same arguments and PolyStrata's own Python:

    cd <PolyStrata> && .venv/bin/python <this file> --engine strata --config strata-x.json ...

It imports PolyStrata's server as a module, wraps the two places where a model goes onto the
GPU, and then runs the server's own main():

- start_model(): every model switch (switch_on_request, the web page, POST /v1/load), and
  the start without --lazy. During a switch it runs after the previous model has stopped,
  so the VRAM that model gave back counts as free.
- Service.ensure_loaded(): the loaded model starting again (the first request after --lazy,
  or after an idle unload).

Each asks the orchestrator for the named model and waits for the grant, so every client is
gated, not only Open WebUI. The orchestrator estimates the size itself (PolyStrata adapter).
At a start without --lazy the server's API is not up yet, so the orchestrator cannot look the
model up and lets it through: start with --lazy. If the orchestrator is not running, or
PolyStrata no longer has these functions, the server runs as if launched directly.

The PolyStrata folder is $POLYSTRATA_ROOT, else the working directory. Either the checkout
itself or its terminal/ folder works (newer PolyStrata keeps serve/ under terminal/).
"""

from __future__ import annotations

import functools
import logging
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import vram_orch_client as client  # noqa: E402

SERVICE = client.service_id("polystrata")
log = logging.getLogger("vram_orchestrator")
# Set once the server's main() returns. A load still waiting for the orchestrator then gives up:
# an engine started during shutdown would outlive the server.
_stopping = threading.Event()


class ShuttingDown(RuntimeError):
    pass


def _check_stopping() -> None:
    if _stopping.is_set():
        raise ShuttingDown("PolyStrata is shutting down; the model is not loaded")


def _acquire(name: str) -> None:
    client.acquire(SERVICE, name, 0, _check_stopping)  # 0 bytes: the orchestrator estimates the model itself
    _check_stopping()  # granted (or orchestrator unreachable) just as the server stopped


def _say(message: str) -> None:
    print(f"[vram-orchestrator] {message}", flush=True)


def _setup_logging() -> None:
    """PolyStrata prints to its window; show the client's messages there too."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False


def _model_name(cfg) -> str:
    """The name the orchestrator knows the model by: its model_name (PolyStrata's id)."""
    return str(cfg.get("model_name") or "") if isinstance(cfg, dict) else ""


def install(server) -> bool:
    """Wrap server.start_model and server.Service.ensure_loaded. False when they are missing."""
    service_cls = getattr(server, "Service", None)
    start_model = getattr(server, "start_model", None)
    ensure_loaded = getattr(service_cls, "ensure_loaded", None)
    missing = [n for n, f in (("start_model", start_model), ("Service.ensure_loaded", ensure_loaded)) if f is None]
    if missing:
        _say(f"PolyStrata has no {', '.join(missing)}; model loads are NOT gated (update plugins/polystrata)")
        return False
    if getattr(start_model, "_vram_orchestrator", False):
        return True

    @functools.wraps(start_model)
    def gated_start_model(cfg, tok, *args, **kwargs):
        lazy = kwargs.get("lazy", args[0] if args else False)
        name = "" if lazy else _model_name(cfg)
        if name:
            _acquire(name)
        result = start_model(cfg, tok, *args, **kwargs)
        if name:
            client.loaded(SERVICE)
        return result

    @functools.wraps(ensure_loaded)
    def gated_ensure_loaded(self, *args, **kwargs):
        name = "" if self.loaded() else str(getattr(self, "model", "") or "")
        if name:
            _acquire(name)
        try:
            return ensure_loaded(self, *args, **kwargs)
        finally:
            if name:
                client.loaded(SERVICE)

    gated_start_model._vram_orchestrator = True
    gated_ensure_loaded._vram_orchestrator = True
    server.start_model = gated_start_model  # main() and Service._switch_to look it up at call time
    service_cls.ensure_loaded = gated_ensure_loaded
    _say(f"gating model loads as service {SERVICE!r} via {client.URL}")
    return True


def main() -> int:
    given = Path(os.environ.get("POLYSTRATA_ROOT") or os.getcwd()).resolve()
    # Newer PolyStrata keeps the server in <checkout>/terminal/serve; older ones in <checkout>/serve.
    root = next((r for r in (given / "terminal", given) if (r / "serve" / "server.py").is_file()), None)
    if root is None:
        _say(f"{given} is not a PolyStrata folder (no terminal/serve/server.py or serve/server.py); "
             "set POLYSTRATA_ROOT or start it there")
        return 2
    sys.path.insert(0, str(root))
    sys.argv = [str(root / "serve" / "server.py"), *sys.argv[1:]]  # argparse and messages as if run directly
    _setup_logging()
    import serve.server as server

    install(server)
    try:
        return server.main()
    finally:
        _stopping.set()


if __name__ == "__main__":
    sys.exit(main())
