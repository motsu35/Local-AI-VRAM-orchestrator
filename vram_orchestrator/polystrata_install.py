"""The PolyStrata checkout behind a PolyStrata service: where its own programs are, and the Python that
runs them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import completion
from . import strata_presets as S
from .config import ServiceConfig
from .control import RpcError


@dataclass(frozen=True)
class Install:
    root: Path  # the folder with serve/, tools/ and its virtualenv
    python: str
    profiles: Path  # the folder of its strata-*.json

    @property
    def checkout(self) -> Path:
        """The checkout's top: `root` itself, or the folder above (newer PolyStrata has terminal/)."""
        return self.root.parent if self.root.name == "terminal" else self.root


def find(svc: ServiceConfig | None) -> Install:
    """RpcError says what is missing."""
    profiles = S.profiles_dir(svc)
    root = completion.polystrata_root(profiles)
    if profiles is None or root is None or not (root / "tools" / "strata_tokenizer.py").is_file():
        raise RpcError("PolyStrata's own programs were not found beside its profiles. Check the --config path in the "
                       "PolyStrata service's command.")
    argv = svc.argv()
    if argv and re.fullmatch(r"python[\d.]*", Path(argv[0]).name):
        return Install(root, argv[0], profiles)  # what its service runs with has its packages
    own = root / ".venv" / "bin" / "python"
    if not own.is_file():
        raise RpcError(f"PolyStrata's Python was not found ({own}).")
    return Install(root, str(own), profiles)
