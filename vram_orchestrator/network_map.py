"""Settings → Logs → Network view: how a request gets to each configured service.

build(orch) puts together, for every service in the config, the orchestrator's listeners in front of it
(the VRAM gate proxy, the on-demand address) and the service itself. Whether something listens is read
from the machine's listening sockets each time, never assumed from the settings: an address is shown as
it is bound (a service whose URL says 127.0.0.1 may listen on 0.0.0.0, open to the network), and what the
settings promise but no socket backs is shown as such.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import time
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache

from .config import ServiceConfig
from .processes import Listener, ProcState, listeners, process_info
from .proxy import RouteKind, format_address

# A service this long after its start should have opened its port; a model server may load first.
STARTING_TOO_LONG = 120.0
WILDCARDS = ("0.0.0.0", "::")


class Listen(StrEnum):
    YES = "listening"
    NO = "not listening"
    SOON = "waiting"  # it will: starting, or asleep until the first connection
    PROBLEM = "problem"


@dataclass
class NetNode:
    """One block: something that listens, or should."""

    addresses: list[str]  # as bound ("host:port"); while nothing listens, as configured
    state: Listen
    note: str = ""
    open: bool = False  # reachable from other machines
    connections: int = 0  # open now, through a proxy
    process: str = ""  # "llama-server (pid 4202)"
    also: list[str] = field(default_factory=list)  # other addresses the service's processes listen on


@dataclass
class NetService:
    id: str
    name: str
    enabled: bool
    service: NetNode
    gate: NetNode | None = None
    on_demand: NetNode | None = None
    hop_open: bool = False  # the proxies reach the service over a network address, not within this machine


# ----- addresses ----------------------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _ips(host: str) -> frozenset[str]:
    """The IP addresses a host in a URL stands for."""
    try:
        return frozenset({str(ipaddress.ip_address(host.strip("[]")))})
    except ValueError:
        pass
    try:
        return frozenset(info[4][0].split("%")[0] for info in socket.getaddrinfo(host, None))
    except OSError:
        return frozenset()


def _answers(bound: Listener, host: str, port: int) -> bool:
    """A connection to host:port on this machine reaches this socket."""
    return bound.port == port and (bound.ip in WILDCARDS or host in ("", *WILDCARDS) or bound.ip in _ips(host))


def _loopback(host: str) -> bool:
    return host in ("", "localhost", *WILDCARDS) or any(ipaddress.ip_address(ip).is_loopback for ip in _ips(host))


def _here(host: str, own: frozenset[str]) -> bool:
    """The host is this machine."""
    return _loopback(host) or any(ip in own for ip in _ips(host))


def _is_open(bound: list[Listener]) -> bool:
    return any(not ipaddress.ip_address(b.ip).is_loopback for b in bound)


def _texts(bound: list[Listener]) -> list[str]:
    """Each address once: a tool that listens on 0.0.0.0 and on :: is open to everyone either way."""
    plain = {b.port for b in bound if b.ip == "0.0.0.0"}
    kept = [b for b in bound if not (b.ip == "::" and b.port in plain)]
    return list(dict.fromkeys(format_address(b.ip, b.port) for b in sorted(kept, key=lambda b: (b.port, b.ip))))


def _process(bound: list[Listener]) -> str:
    pids = sorted({b.pid for b in bound if b.pid})
    if not pids:  # the system only says whose it is to that user, or to root
        return "a process of another user" if bound else ""
    return ", ".join(f"{process_info(pid)[0]} (pid {pid})" for pid in pids)


# ----- the blocks -----------------------------------------------------------------------------------------


@dataclass
class Running:
    """What the orchestrator knows of a service's processes."""

    state: ProcState = ProcState.STOPPED
    pids: frozenset[int] = frozenset()
    reachable: bool = False  # it accepts connections at its URL
    started_for: float | None = None  # seconds since the orchestrator started it


def service_node(svc: ServiceConfig, sockets: list[Listener], run: Running, own: frozenset[str]) -> NetNode:
    host, port = svc.host(), svc.port()
    mine = [s for s in sockets if s.pid in run.pids]
    if not port:
        note = "no URL is set, so its port is not known" if mine or run.pids else "no URL is set"
        return NetNode(_texts(mine), Listen.YES if mine else Listen.NO, note, _is_open(mine), process=_process(mine))
    wanted = [format_address(host, port)]
    if not _here(host, own):
        return NetNode(wanted, Listen.YES if run.reachable else Listen.NO, "on another machine", open=run.reachable)
    there = [s for s in sockets if _answers(s, host, port)]
    also = _texts([s for s in mine if s not in there])
    if there:
        node = NetNode(_texts(there), Listen.YES, "", _is_open(there), process=_process(there), also=also)
        if not svc.enabled:
            node.note = "disabled, but something listens at its address"
        elif run.pids and run.state != ProcState.EXTERNAL and not any(s.pid in run.pids for s in there):
            node.state, node.note = Listen.PROBLEM, f"its port is taken by {node.process}"
        elif run.state == ProcState.EXTERNAL:
            node.note = "started outside the orchestrator"
        elif run.state == ProcState.STOPPING:
            node.note = "stopping"
        return node
    node = NetNode(wanted, Listen.NO, "", process=_process(mine), also=also)
    if not svc.enabled:
        node.note = "disabled"
    elif run.state == ProcState.STOPPING:
        node.note = "stopping"
    elif run.pids and (run.started_for or 0.0) > STARTING_TOO_LONG:
        node.state, node.note = Listen.PROBLEM, "it runs, but does not listen where its URL says"
    elif run.pids:
        node.state, node.note = Listen.SOON, "starting"
    elif svc.on_demand:
        node.state, node.note = Listen.SOON, "asleep: starts on the first connection"
    else:
        node.note = "stopped"
    return node


def proxy_node(svc: ServiceConfig, address, sockets: list[Listener], live: dict | None, pid: int) -> NetNode | None:
    """One of the orchestrator's own listeners. `address()`: where the settings want it (None: not at
    all); `live`: its entry in ProxyManager.listeners; `pid`: the orchestrator's."""
    try:
        at = address()
    except ValueError:
        return NetNode([], Listen.PROBLEM, "its address is not a port or host:port")
    if at is None:
        return None
    there = [s for s in sockets if _answers(s, *at)]
    bound = [s for s in there if s.pid == pid]
    if live is not None and bound and not live["error"]:
        return NetNode(_texts(bound), Listen.YES, "", _is_open(bound), live["connections"])
    node = NetNode([format_address(*at)], Listen.PROBLEM, "nothing listens there")
    if not svc.enabled:
        node.state, node.note = Listen.NO, "off while the service is disabled"
    elif not svc.port():
        node.note = "the service needs a URL with a port to pass requests on to"
    elif there:
        node.note = f"its address is taken by {_process(there)}"
    elif live is not None and live["error"]:
        node.note = live["error"]
    return node


def build(orch) -> list[NetService]:
    """Every configured service, in the order of the config."""
    sockets = listeners()
    own, pid, now = local_addresses(), os.getpid(), time.monotonic()
    out = []
    for svc in orch.config.services:
        status, proc = orch.proc_status.get(svc.id), orch.procs.get(svc.id)
        run = Running()
        if svc.enabled and status is not None and proc is not None:
            run = Running(status.state, frozenset(status.pids), status.reachable,
                          now - proc.started_at if proc.started_at is not None else None)
        live = orch.proxy.listeners(svc.id)
        out.append(NetService(
            svc.id, svc.name, svc.enabled, service_node(svc, sockets, run, own),
            proxy_node(svc, svc.gate_address, sockets, live.get(RouteKind.GATE), pid),
            proxy_node(svc, svc.listen_address, sockets, live.get(RouteKind.ON_DEMAND), pid),
            not _loopback(svc.host())))
    return out


def local_addresses() -> frozenset[str]:
    import psutil

    return frozenset(a.address.split("%", 1)[0] for addrs in psutil.net_if_addrs().values() for a in addrs
                     if a.family in (socket.AF_INET, socket.AF_INET6))
