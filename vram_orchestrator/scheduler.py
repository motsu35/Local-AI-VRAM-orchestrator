"""Decides which service may load into VRAM next.

Pure logic with no I/O: the orchestrator feeds in observations (GPU snapshot, per-service
VRAM usage, busy state) and plugin requests, and executes the actions returned by `tick()`.
Not thread-safe; the caller serializes access.

Rules:
- Requests are served first come, first served.
- A later request may skip the line if it fits in free VRAM right now.
- Once the effective head of the queue is forced or has waited `starvation_seconds`,
  nothing may skip ahead of it.
- When the head does not fit, other services are asked to unload (idle ones first). A
  graceful unload waits for the service's current job to finish, and with `follow_up_seconds` for
  that long without a request from it too: an agent's next tool call keeps its model loaded (the
  unload is called off) instead of switching models between every step. A forced head does not wait,
  nor one that has waited `follow_up_cap` (then the switch follows the current job).
- Services idle longer than their idle_timeout are asked to unload.
- While one service has the GPU to itself (`exclusive`), nothing is granted to the others.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MiB = 1024**2
# Usage above the service's baseline (CUDA context etc.) that counts as "a model is loaded".
LOADED_THRESHOLD = 300 * MiB
# Cap for a process's unreclaimable baseline when it has never been seen unloaded.
DEFAULT_BASELINE = 700 * MiB
REQUEST_EXPIRY = 20.0  # seconds without a poll before a plugin request is dropped
GRANT_EXPIRY = 60.0  # seconds a grant waits to be collected by a poll
RESERVATION_TTL = 120.0  # seconds a grant is reserved before the load shows up in usage
UNLOAD_TIMEOUT = 90.0  # seconds to wait for an unload to show up in usage
# An unload sent to an idle service whose usage has not moved for this long is finished: what is
# left (at most DEFAULT_BASELINE) is the process's own overhead, not a model.
UNLOAD_SETTLE = 10.0
USAGE_STEADY = 32 * MiB  # usage changes smaller than this do not count as moving
RETRY_AFTER = 1.0


@dataclass
class ServiceState:
    id: str
    idle_timeout: int = 0
    # Comfy-style services queue the unload themselves until the current job is done,
    # so a graceful unload can be sent right away instead of waiting for idle.
    defers_unload: bool = False
    running: bool = False
    busy: bool = False
    usage: int = 0
    # Lowest usage seen since the process first used the GPU. Readings of 0 before that do not
    # count: a process that has not set up CUDA yet (ComfyUI starting) would otherwise make its
    # CUDA context look like a loaded model forever. Once it has used the GPU, 0 is real (a
    # llama.cpp model process that exited) and counts.
    floor: int | None = None
    usage_changed_at: float = 0.0  # when usage last moved by USAGE_STEADY or more
    last_active: float = 0.0
    unload: str | None = None  # None, "graceful" or "force"
    unload_reason: str = ""
    unload_sent_at: float | None = None
    # A graceful unload making room for another service that waits for this one's follow-up requests
    # (Scheduler.follow_up_seconds without one) before it is sent; one of them calls it off.
    unload_after_follow_ups: bool = False
    priority_next: bool = False

    @property
    def baseline(self) -> int:
        floor = self.floor if self.floor is not None else self.usage
        return min(floor, DEFAULT_BASELINE)

    @property
    def held(self) -> int:
        """VRAM this service could give back by unloading its models."""
        return max(0, self.usage - self.baseline)

    @property
    def loaded(self) -> bool:
        return self.held > LOADED_THRESHOLD

    @property
    def unload_held(self) -> bool:
        """An unload decided on but not sent: it waits for this service's follow-up requests."""
        return self.unload == "graceful" and self.unload_sent_at is None and self.unload_after_follow_ups


@dataclass
class Request:
    service: str
    model: str
    bytes: int
    created: float
    last_seen: float
    forced: bool = False
    internal: bool = False  # created by the orchestrator itself (tray force load); never expires


@dataclass
class Reservation:
    service: str
    model: str
    bytes: int
    usage_at_grant: int
    expires: float


@dataclass
class Decision:
    status: str  # granted | wait | unmanaged (not this service's) | error (should be gated, cannot be)
    position: int = 0
    retry_after: float = RETRY_AFTER
    message: str = ""


@dataclass
class Unload:
    service: str
    force: bool
    reason: str


@dataclass
class Load:
    service: str
    model: str


@dataclass
class Scheduler:
    safety_margin: int = 512 * MiB
    starvation_seconds: float = 30.0
    # How long a service whose models must make room is left loaded after its last request, in case
    # another follows (an agent's next tool call). 0: unload as soon as its current job is done.
    follow_up_seconds: float = 0.0
    # The longest a request waits for other services' follow-ups (from when it asked). 0: no limit.
    follow_up_cap: float = 0.0
    services: dict[str, ServiceState] = field(default_factory=dict)
    queue: dict[tuple[str, str], Request] = field(default_factory=dict)
    reservations: list[Reservation] = field(default_factory=list)
    grants: dict[tuple[str, str], float] = field(default_factory=dict)
    # This service has the GPU alone (a benchmark): nothing else is granted until it is done.
    exclusive: str | None = None
    gpu_available: bool = False
    total: int = 0
    free: int = 0
    _actions: list = field(default_factory=list)
    _seq: int = 0

    # ----- observations -------------------------------------------------------------

    def set_services(self, configs: dict[str, tuple[int, bool]]) -> None:
        """configs: service id -> (idle_timeout, defers_unload). Keeps runtime state."""
        for sid in list(self.services):
            if sid not in configs:
                del self.services[sid]
        for sid, (idle_timeout, defers) in configs.items():
            state = self.services.setdefault(sid, ServiceState(id=sid))
            state.idle_timeout = idle_timeout
            state.defers_unload = defers

    def observe_gpu(self, available: bool, total: int, free: int) -> None:
        self.gpu_available = available
        self.total = total
        self.free = free

    def observe_service(self, sid: str, running: bool, usage: int, busy: bool, now: float) -> None:
        s = self.services.get(sid)
        if s is None:
            return
        if not running:
            s.running = False
            s.busy = False
            s.usage = 0
            s.floor = None
            s.unload = None
            s.unload_sent_at = None
            self.reservations = [r for r in self.reservations if r.service != sid]
            return
        if not s.running:
            s.last_active = now
            s.usage_changed_at = now
        if abs(usage - s.usage) >= USAGE_STEADY:
            s.usage_changed_at = now
        s.running = True
        s.usage = usage
        if s.floor is None:
            s.floor = usage or None  # still 0: has not used the GPU yet
        else:
            s.floor = min(s.floor, usage)
        if busy or s.busy:  # at work, or just finished: the follow-up wait counts from here
            s.last_active = now
        s.busy = busy

    # ----- plugin / user entry points -----------------------------------------------

    def request(self, sid: str, model: str, nbytes: int, now: float) -> Decision:
        s = self.services.get(sid)
        if s is None:
            return Decision("unmanaged", message=f"unknown service {sid!r}")
        self.asked(sid, now)
        key = (sid, model)
        if self.grants.pop(key, None) is not None:
            return Decision("granted")
        req = self.queue.get(key)
        if req is None:
            req = Request(sid, model, nbytes, created=now, last_seen=now, forced=s.priority_next)
            s.priority_next = False
            self.queue[key] = req
        req.last_seen = now
        req.bytes = nbytes
        self._evaluate(now)
        if self.grants.pop(key, None) is not None:
            return Decision("granted")
        position = self._ordered().index(req) + 1 if req in self.queue.values() else 0
        return Decision("wait", position=position, message=self._wait_reason(req, now))

    def asked(self, sid: str, now: float) -> None:
        """The service asks for a model: it is active, and an unload its activity holds back is
        called off (its idle unload; one waiting for its follow-up requests, which this is)."""
        s = self.services.get(sid)
        if s is None:
            return
        s.last_active = now
        if (s.unload == "graceful" and s.unload_reason == "idle") or s.unload_held:
            s.unload = None
            s.unload_sent_at = None
            s.unload_after_follow_ups = False

    def activity(self, sid: str, now: float) -> None:
        if s := self.services.get(sid):
            s.last_active = now

    def reserved(self, sid: str, model: str) -> bool:
        """The model was granted and its load has not shown up yet: a second request for it (another
        chat, or the gate proxy after a plugin) needs no more room than the first."""
        return any(r.service == sid and r.model == model for r in self.reservations)

    def confirm_loaded(self, sid: str) -> None:
        self.reservations = [r for r in self.reservations if r.service != sid]

    def release(self, sid: str, now: float) -> None:
        """Plugin says it finished and is unloading on its own."""
        self.confirm_loaded(sid)
        for key in [k for k in self.queue if k[0] == sid and not self.queue[k].internal]:
            del self.queue[key]

    def request_unload(self, sid: str, force: bool, reason: str = "manual", after_follow_ups: bool = False) -> None:
        s = self.services.get(sid)
        if s is None or not s.running:
            return
        if s.unload == "force" and not force:
            return
        s.unload = "force" if force else "graceful"
        s.unload_reason = reason
        s.unload_sent_at = None
        s.unload_after_follow_ups = after_follow_ups and not force

    def force_load(self, sid: str, model: str | None, nbytes: int, now: float) -> None:
        """Tray "force load". With a model, the orchestrator loads it itself once granted;
        without one, the service's pending (or next) request jumps the queue."""
        s = self.services.get(sid)
        if s is None:
            return
        if model:
            key = (sid, model)
            req = self.queue.get(key) or Request(sid, model, nbytes, created=now, last_seen=now, internal=True)
            req.forced = True
            self.queue[key] = req
        else:
            pending = [r for r in self.queue.values() if r.service == sid]
            for r in pending:
                r.forced = True
            if not pending:
                s.priority_next = True
        self._evaluate(now)

    # ----- periodic -------------------------------------------------------------------

    def tick(self, now: float) -> list:
        self._expire(now)
        self._settle_reservations()
        for s in self.services.values():
            if (
                s.running
                and s.unload is None
                and s.idle_timeout > 0
                and s.loaded
                and not s.busy
                and now - s.last_active >= s.idle_timeout
            ):
                self.request_unload(s.id, force=False, reason="idle")
        self._evaluate(now)
        self._dispatch_unloads(now)
        actions, self._actions = self._actions, []
        return actions

    # ----- internals ------------------------------------------------------------------

    def _ordered(self) -> list[Request]:
        return sorted(self.queue.values(), key=lambda r: (not r.forced, r.created))

    def _expire(self, now: float) -> None:
        for key, req in list(self.queue.items()):
            if not req.internal and now - req.last_seen > REQUEST_EXPIRY:
                del self.queue[key]
            elif req.service not in self.services or not self.services[req.service].running:
                del self.queue[key]
        for key, at in list(self.grants.items()):
            if now - at > GRANT_EXPIRY:
                del self.grants[key]
        self.reservations = [r for r in self.reservations if r.expires > now]

    def _settle_reservations(self) -> None:
        """Drop reservations whose load is now visible in measured usage."""
        kept = []
        for r in self.reservations:
            s = self.services.get(r.service)
            if s is not None and s.usage - r.usage_at_grant < 0.8 * r.bytes:
                kept.append(r)
        self.reservations = kept

    def _reserved_by_others(self, sid: str) -> int:
        return sum(r.bytes for r in self.reservations if r.service != sid)

    def _max_possible(self, sid: str) -> int:
        """Largest request that could ever fit if every other service unloaded."""
        service_usage = sum(s.usage for s in self.services.values())
        unmanaged = max(0, (self.total - self.free) - service_usage)
        # What unloading cannot give back: a loaded service keeps its overhead; one with nothing
        # loaded has nothing to unload, so all it holds stays (ComfyUI's ~0.3 GB CUDA context).
        # Counting that as freeable made a whole-card request wait forever for memory no unload frees.
        others_kept = sum(
            (s.usage - s.held) if s.loaded else s.usage
            for s in self.services.values()
            if s.id != sid and s.running
        )
        own_baseline = self.services[sid].baseline if sid in self.services else 0
        return max(0, self.total - self.safety_margin - unmanaged - others_kept - own_baseline)

    def _effective_bytes(self, req: Request) -> int:
        # A model larger than the whole card is loaded with offloading; it needs the whole card.
        return min(req.bytes, self._max_possible(req.service))

    def _available_for(self, req: Request) -> int:
        s = self.services[req.service]
        own = s.held if s.unload is None else 0
        return self.free - self.safety_margin - self._reserved_by_others(req.service) + own

    def _fits(self, req: Request) -> bool:
        if not self.gpu_available:
            return True
        return self._effective_bytes(req) <= self._available_for(req)

    def _evaluate(self, now: float) -> None:
        head: Request | None = None
        for req in self._ordered():
            if self.exclusive is not None and req.service != self.exclusive:
                continue
            if head is not None and (head.forced or now - head.created >= self.starvation_seconds):
                break  # nothing skips past a forced or starved head
            if self.services[req.service].unload is None and self._fits(req):
                self._grant(req, now)
            elif head is None:
                # First request that cannot be served is the effective head of the queue.
                head = req
                self._plan_eviction(req, now)

    def _grant(self, req: Request, now: float) -> None:
        del self.queue[(req.service, req.model)]
        s = self.services[req.service]
        s.last_active = now
        nbytes = self._effective_bytes(req)
        if nbytes > 0:
            self.reservations.append(
                Reservation(req.service, req.model, nbytes, usage_at_grant=s.usage, expires=now + RESERVATION_TTL)
            )
        if req.internal:
            self._actions.append(Load(req.service, req.model))
        else:
            self.grants[(req.service, req.model)] = now

    def _waits_for_follow_ups(self, req: Request, now: float) -> bool:
        """Unloads that make room for `req` wait for the follow-up requests of those unloading:
        unless that is off, the user forced `req`, or it has waited the longest it may."""
        return (self.follow_up_seconds > 0 and not req.forced
                and not (self.follow_up_cap > 0 and now - req.created >= self.follow_up_cap))

    def _plan_eviction(self, req: Request, now: float) -> None:
        if not self.gpu_available:
            return
        patient = self._waits_for_follow_ups(req, now)
        if not patient:  # forced, or waited long enough: the unloads held for follow-ups go ahead
            for s in self.services.values():
                s.unload_after_follow_ups = False
        deficit = self._effective_bytes(req) - self._available_for(req)
        # Memory already on its way out counts toward the deficit.
        for s in self.services.values():
            if s.unload is not None and s.id != req.service:
                deficit -= s.held
        if deficit <= 0:
            return
        candidates = [
            s for s in self.services.values() if s.id != req.service and s.unload is None and s.running and s.loaded
        ]
        candidates.sort(key=lambda s: (s.busy, s.last_active))
        for s in candidates:
            if deficit <= 0:
                break
            self.request_unload(s.id, force=False, reason=f"making room for {req.service}", after_follow_ups=patient)
            deficit -= s.held

    def _dispatch_unloads(self, now: float) -> None:
        for s in self.services.values():
            if s.unload is None:
                continue
            if s.unload_sent_at is not None:
                if (
                    s.loaded
                    and not s.busy
                    and s.usage <= DEFAULT_BASELINE
                    and now - s.unload_sent_at >= UNLOAD_SETTLE
                    and now - s.usage_changed_at >= UNLOAD_SETTLE
                ):
                    # The unload is done and this much stayed: the CUDA context and the like
                    # (ComfyUI keeps ~0.4 GB). Learn it, or the idle timeout would unload again forever.
                    s.floor = s.usage
                if not s.loaded or now - s.unload_sent_at > UNLOAD_TIMEOUT:
                    s.unload = None
                    s.unload_sent_at = None
                continue
            if s.unload_held and (s.busy or now - s.last_active < self.follow_up_seconds):
                continue  # a follow-up request may still come (and call the unload off)
            if s.unload == "force" or s.defers_unload or not s.busy:
                self._actions.append(Unload(s.id, force=s.unload == "force", reason=s.unload_reason))
                s.unload_sent_at = now

    def _wait_reason(self, req: Request, now: float) -> str:
        s = self.services[req.service]
        if self.exclusive is not None and req.service != self.exclusive:
            return "a benchmark has the GPU to itself until it is done"
        if s.unload is not None:
            return "waiting for this service's models to unload"
        need = self._effective_bytes(req) / 1024**3
        have = max(0, self._available_for(req)) / 1024**3
        reason = f"needs {need:.1f} GB, {have:.1f} GB available"
        if held := [o.id for o in self.services.values() if o.unload_held]:
            reason += (f"; {', '.join(held)} unload{'s' if len(held) == 1 else ''} once "
                       f"{self.follow_up_seconds:.0f} s pass without a request from "
                       f"{'it' if len(held) == 1 else 'them'}")
            if self.follow_up_cap > 0 and self.queue:
                head = min(r.created for r in self.queue.values())
                left = max(0.0, self.follow_up_cap - (now - head))
                reason += f" (in {left:.0f} s at the latest, then once its current job is done)"
        return reason

    # ----- reporting ------------------------------------------------------------------

    def status(self, now: float) -> dict:
        return {
            "gpu": {"available": self.gpu_available, "total": self.total, "free": self.free},
            "services": {
                s.id: {
                    "running": s.running,
                    "busy": s.busy,
                    "usage": s.usage,
                    "held": s.held,
                    "loaded": s.loaded,
                    "idle_for": round(now - s.last_active, 1) if s.running else None,
                    "idle_timeout": s.idle_timeout,
                    "unload": s.unload,
                    "unload_reason": s.unload_reason if s.unload else "",
                    "unload_held": s.unload_held,  # waiting for follow-up requests, not unloading yet
                    "priority_next": s.priority_next,
                }
                for s in self.services.values()
            },
            "queue": [
                {
                    "service": r.service,
                    "model": r.model,
                    "bytes": r.bytes,
                    "waiting": round(now - r.created, 1),
                    "forced": r.forced,
                }
                for r in self._ordered()
            ],
        }
