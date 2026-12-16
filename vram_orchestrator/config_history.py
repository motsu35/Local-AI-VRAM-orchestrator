"""The versions each model config has been through, when each was made, and how fast it ran.

A ConfigHistory keeps one file per config under state/config_history/<kind>/. A Version holds the config
as it can be put back (`text`: a Strata profile's JSON, or a llama.cpp preset section's lines) and as it
can be compared (`settings`: every setting that applied, the defaults it inherited included). The
history is not told what changed: sync() is given the configs as they are now and adds a version for
each one that differs from its newest, so a change made here, by hand or by the tool is caught alike.

ConfigTracker is the orchestrator's side: it calls sync() when a config may have changed, and adds each
finished request (perf.Call) to the version that was in use when the request started.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .config import STATE_DIR
from .perf import TOK, Call

log = logging.getLogger(__name__)

HISTORY_DIR = STATE_DIR / "config_history"


@dataclass
class Snapshot:
    """A config as it is now."""

    text: str
    settings: dict[str, str]
    changed: float | None = None  # when its file was last written, if that says when it changed


@dataclass
class Version:
    id: int  # counts up; not reused within a config
    saved: float  # wall clock
    text: str
    settings: dict[str, str]
    # The requests that ran with it and counted (GlobalConfig.track_performance_min_context).
    requests: int = 0
    tokens: int = 0  # generated
    seconds: float = 0.0  # spent generating them

    @property
    def speed(self) -> float | None:
        """Tokens per second over all its requests: a long answer weighs more than a short one."""
        return self.tokens / self.seconds if self.seconds > 0 else None


@dataclass
class Change:
    """One setting that differs between two versions (None: not set there)."""

    key: str
    before: str | None
    after: str | None


def changes(before: dict[str, str], after: dict[str, str]) -> list[Change]:
    """What differs, in the order the settings stand in the newer one, then what it dropped."""
    out = [Change(k, before.get(k), v) for k, v in after.items() if before.get(k) != v]
    return out + [Change(k, v, None) for k, v in before.items() if k not in after]


class ConfigHistory:
    def __init__(self, folder: Path | None = None):
        self.folder = HISTORY_DIR if folder is None else folder
        self._lock = threading.RLock()

    # ----- files ----------------------------------------------------------------------------

    def _path(self, kind: str, name: str) -> Path:
        """One file per config; the hash keeps names apart that read the same as file names."""
        safe = re.sub(r"[^\w.-]+", "_", name)[:80]
        return self.folder / kind / f"{safe}-{hashlib.sha1(name.encode()).hexdigest()[:10]}.json"

    def _load(self, kind: str, name: str) -> list[Version]:
        path = self._path(kind, name)
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))["versions"]
            known = {f.name for f in fields(Version)}
            return [Version(**{k: v for k, v in row.items() if k in known}) for row in rows]
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.warning("The config history in %s cannot be read: %s", path, e)
            return []

    def _store(self, kind: str, name: str, versions: list[Version]) -> None:
        path = self._path(kind, name)
        if not versions:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        data = {"config": name, "versions": [asdict(v) for v in versions]}
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    # ----- reading ----------------------------------------------------------------------------

    def versions(self, kind: str, name: str) -> list[Version]:
        """Newest first; the first is the config as it was last seen."""
        with self._lock:
            return self._load(kind, name)[::-1]

    def version(self, kind: str, name: str, vid: int) -> Version | None:
        return next((v for v in self.versions(kind, name) if v.id == vid), None)

    # ----- writing ----------------------------------------------------------------------------

    def hold(self) -> threading.RLock:
        """`with history.hold():` for a change to configs and their history that belongs together:
        nothing is noted in between."""
        return self._lock

    def sync(self, kind: str, configs: Callable[[], dict[str, Snapshot]], limit: int, now: float | None = None) -> None:
        """Add a version for each config whose settings differ from its newest one, and keep the newest
        `limit` of each. A change that sets nothing (a comment) goes into the newest version. `configs`
        reads them as they are now (under the lock: see hold)."""
        now = time.time() if now is None else now
        with self._lock:
            for name, snap in configs().items():
                kept = self._load(kind, name)
                newest = kept[-1] if kept else None
                if newest is not None and newest.settings == snap.settings:
                    if newest.text == snap.text and len(kept) <= limit:
                        continue
                    newest.text = snap.text
                else:
                    # The file's own time, unless it cannot be right (older than the version before it).
                    made = snap.changed if snap.changed is not None and snap.changed <= now else now
                    if newest is not None and made <= newest.saved:
                        made = now
                    kept.append(Version((newest.id if newest else 0) + 1, made, snap.text, dict(snap.settings)))
                self._store(kind, name, kept[-max(1, limit):])

    def record(self, kind: str, name: str, started: float, tokens: int, seconds: float) -> None:
        """Add a request to the version that was in use when it started."""
        with self._lock:
            kept = self._load(kind, name)
            if not kept:
                return
            version = next((v for v in reversed(kept) if v.saved <= started), kept[0])
            version.requests += 1
            version.tokens += tokens
            version.seconds += seconds
            self._store(kind, name, kept)

    def delete(self, kind: str, name: str, vid: int) -> None:
        """Forget one version. The newest is the config as it is, and stays."""
        with self._lock:
            kept = self._load(kind, name)
            self._store(kind, name, [v for i, v in enumerate(kept) if v.id != vid or i == len(kept) - 1])

    def clear(self, kind: str, name: str) -> None:
        """Forget every version but the config as it is, and its averages."""
        with self._lock:
            self._store(kind, name, [_afresh(v) for v in self._load(kind, name)[-1:]])

    def clear_all(self) -> int:
        """clear() for every config that has a history; returns how many had. A file that is not a
        history is left alone."""
        cleared = 0
        with self._lock:
            for path in sorted(self.folder.glob("*/*.json")):
                kind = path.parent.name
                try:
                    name = json.loads(path.read_text(encoding="utf-8"))["config"]
                except (OSError, ValueError, KeyError, TypeError):
                    log.warning("%s is not a config history; left alone", path)
                    continue
                if self._path(kind, name) == path:
                    self.clear(kind, name)
                    cleared += 1
        return cleared

    def forget(self, kind: str, name: str) -> None:
        """The config is gone: so is its history."""
        with self._lock:
            self._store(kind, name, [])

    def rename(self, kind: str, old: str, new: str) -> None:
        with self._lock:
            kept = self._load(kind, old)
            if kept and not self._load(kind, new):
                self._store(kind, new, kept)
                self._store(kind, old, [])

    def rewrite(self, kind: str, name: str, text: Callable[[str], str], value: Callable[[str], str]) -> None:
        """Change every version's text and settings in place (files moved: so that an older version
        still names files that exist when it is put back). Not a change to the config."""
        with self._lock:
            kept = self._load(kind, name)
            for v in kept:
                v.text = text(v.text)
                v.settings = {k: value(s) for k, s in v.settings.items()}
            self._store(kind, name, kept)


def _afresh(v: Version) -> Version:
    return Version(v.id, v.saved, v.text, v.settings)


# ----- following the configs --------------------------------------------------------------------------


@dataclass
class ConfigTracker:
    """Keeps the history for an orchestrator, as its settings (GlobalConfig.track_*) say."""

    orch: object  # the Orchestrator: its .config and .service_configs()
    history: ConfigHistory = field(default_factory=ConfigHistory)

    def sync(self) -> None:
        """The configs may have changed: note those that did."""
        from .presets_store import STORES

        general = self.orch.config.general
        if not general.track_configs:
            return
        for kind, store_class in STORES.items():
            if store_class.service(self.orch.config) is None:
                continue
            try:
                self.history.sync(kind, store_class(self.orch.config).snapshots, general.track_configs_max)
            except OSError as e:
                log.warning("Could not note changes to the %s configs: %s", kind, e)

    def finished(self, call: Call) -> None:
        """A request ended (perf.PerfMonitor): add it to its config's averages, if it counts."""
        from .presets_store import STORES

        general = self.orch.config.general
        if not (general.track_configs and general.track_performance):
            return
        if call.unit != TOK or not call.rate or not call.count or not call.model:
            return
        if (call.ctx or 0) < general.track_performance_min_context:
            return
        kind = next((k for k, s in STORES.items()
                     if (svc := s.service(self.orch.config)) is not None and svc.id == call.service), None)
        if kind is None:
            return
        try:
            self.history.record(kind, call.model, call.finished - (call.seconds or 0.0), call.count, call.count / call.rate)
        except OSError as e:
            log.warning("Could not note the speed of %s: %s", call.model, e)
