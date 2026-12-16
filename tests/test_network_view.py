"""The network view: what listens, read from real sockets, and the diagram of it."""

import socket
import sys
import time

import pytest
import shiboken6

from tests.fakes import fake_view
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig
from vram_orchestrator.network_map import (
    Listen,
    NetNode,
    NetService,
    Running,
    build,
    service_node,
)
from vram_orchestrator.processes import Listener, ProcState

OWN = frozenset({"127.0.0.1", "192.168.1.5"})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def svc(**over) -> ServiceConfig:
    return ServiceConfig(**{"id": "s", "name": "S", "kind": "generic", "url": "http://127.0.0.1:80", **over})


def running(state=ProcState.RUNNING, pid=7, **over) -> Running:
    return Running(state, frozenset({pid}), True, **over)


# ----- one service, for each way its sockets and its settings can stand ---------------------------------------


@pytest.mark.parametrize("sockets, run, over, state, note, addresses", [
    ([], Running(), {}, Listen.NO, "stopped", ["127.0.0.1:80"]),
    ([], Running(), {"listen": "81"}, Listen.SOON, "asleep: starts on the first connection", ["127.0.0.1:80"]),
    ([], Running(), {"enabled": False}, Listen.NO, "disabled", ["127.0.0.1:80"]),
    ([], Running(), {"url": ""}, Listen.NO, "no URL is set", []),
    ([], running(ProcState.STARTING, started_for=5.0), {}, Listen.SOON, "starting", ["127.0.0.1:80"]),
    ([], running(ProcState.STARTING, started_for=500.0), {}, Listen.PROBLEM,
     "it runs, but does not listen where its URL says", ["127.0.0.1:80"]),
    # Bound to everything while its URL says this machine: what is bound is shown, IPv4 and IPv6 as one.
    ([("0.0.0.0", 80, 7), ("::", 80, 7)], running(), {}, Listen.YES, "", ["0.0.0.0:80"]),
    ([("127.0.0.1", 80, 7)], running(ProcState.EXTERNAL), {}, Listen.YES, "started outside the orchestrator",
     ["127.0.0.1:80"]),
    ([("127.0.0.1", 80, None)], Running(), {"enabled": False}, Listen.YES,
     "disabled, but something listens at its address", ["127.0.0.1:80"]),
    ([("127.0.0.1", 80, None)], running(ProcState.STARTING), {}, Listen.PROBLEM,
     "its port is taken by a process of another user", ["127.0.0.1:80"]),
    # Another address of this machine is another socket.
    ([("192.168.1.5", 80, 9)], Running(), {}, Listen.NO, "stopped", ["127.0.0.1:80"]),
])
def test_a_service_s_block(sockets, run, over, state, note, addresses):
    node = service_node(svc(**over), [Listener(*s) for s in sockets], run, OWN)
    assert (node.state, node.note, node.addresses) == (state, note, addresses)


def test_open_to_the_network_and_other_ports():
    node = service_node(svc(), [Listener("0.0.0.0", 80, 7), Listener("127.0.0.1", 5555, 7), Listener("::1", 22, 1)],
                        running(), OWN)
    assert node.open and node.also == ["127.0.0.1:5555"]
    assert not service_node(svc(), [Listener("127.0.0.1", 80, 7)], running(), OWN).open


def test_a_service_on_another_machine_goes_by_whether_it_answers():
    far = svc(url="http://10.9.8.7:80")
    here = [Listener("0.0.0.0", 80, 7)]  # this machine's port 80 says nothing about that one's
    assert service_node(far, here, Running(), OWN).state == Listen.NO
    assert service_node(far, here, Running(reachable=True), OWN).state == Listen.YES


# ----- a real orchestrator ---------------------------------------------------------------------------------


def test_the_map_follows_the_machine(tmp_path, monkeypatch):
    from vram_orchestrator import control, processes
    from vram_orchestrator.client import OrchestratorClient
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    tool, demand, gate, taken, llama = (free_port() for _ in range(5))
    blocker = socket.socket()
    blocker.bind(("127.0.0.1", taken))
    blocker.listen()
    cfg = Config(GlobalConfig(api_port=0), [
        ServiceConfig("tool", "Tool", "generic", f"{sys.executable} -m http.server {tool} --bind 127.0.0.1",
                      url=f"http://127.0.0.1:{tool}", listen=str(demand), idle_timeout=0),
        ServiceConfig("llama", "llama.cpp", "llamacpp", "true", url=f"http://127.0.0.1:{llama}", gate_proxy=True,
                      gate_listen=str(gate)),
        ServiceConfig("clash", "Clash", "generic", "true", url="http://127.0.0.1:1", listen=str(taken)),
        ServiceConfig("off", "Off", "llamacpp", "true", url="http://127.0.0.1:2", gate_proxy=True, gate_listen="3",
                      enabled=False),
    ])
    orch = Orchestrator(cfg, headless=True)
    client = OrchestratorClient.in_process(control.ControlService(orch))

    def look() -> dict[str, NetService]:
        orch.tick()
        return {s.id: s for s in client.network()}  # over the codec, as Settings asks

    try:
        net = look()
        assert list(net) == ["tool", "llama", "clash", "off"]  # the config's order
        assert net["tool"].on_demand.state == Listen.YES and net["tool"].on_demand.addresses == [f"127.0.0.1:{demand}"]
        assert net["tool"].service.state == Listen.SOON and net["tool"].gate is None
        assert net["llama"].gate.state == Listen.YES and net["llama"].on_demand is None
        assert not net["llama"].gate.open and not net["llama"].hop_open
        assert net["clash"].on_demand.state == Listen.PROBLEM and "is taken by" in net["clash"].on_demand.note
        assert net["off"].gate.note == "off while the service is disabled" and net["off"].service.note == "disabled"

        with socket.create_connection(("127.0.0.1", demand)) as c:  # wakes it
            c.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
            assert c.recv(4)
            net = look()
            assert net["tool"].service.state == Listen.YES and net["tool"].on_demand.connections == 1
            assert f"pid {orch.proc_status['tool'].pid}" in net["tool"].service.process
        orch.stop_service("tool")
        deadline = time.monotonic() + 10
        while look()["tool"].service.state != Listen.SOON and time.monotonic() < deadline:
            time.sleep(0.05)
        net = look()["tool"]
        assert net.service.note.startswith("asleep") and net.on_demand.connections == 0
    finally:
        blocker.close()
        orch.shutdown()
        orch.wait_stopped(5)


# ----- the diagram --------------------------------------------------------------------------------------------


def node(state=Listen.YES, address="127.0.0.1:80", **over) -> NetNode:
    return NetNode([address], state, **over)


@pytest.fixture
def diagram(qapp):
    from vram_orchestrator.network_view import NetworkDiagram

    d = NetworkDiagram()
    d.resize(1000, 400)
    d.show()
    yield d
    shiboken6.delete(d)


def test_each_way_to_a_service_is_an_arrow(diagram, qapp):
    diagram.show_services([
        NetService("a", "PolyStrata", True, node(address="0.0.0.0:8091", open=True), gate=node(address="127.0.0.1:8090")),
        NetService("b", "Playwright", True, node(Listen.SOON), on_demand=node(connections=2)),
        NetService("c", "Plain", True, node()),
    ])
    assert [b.title for b in diagram.blocks] == ["PolyStrata", "VRAM gate proxy", "Playwright", "Start on demand", "Plain"]
    assert [(a.live, a.label, a.busy) for a in diagram.arrows] == [
        (True, "", False), (True, "", False), (True, "directly, past the gate", False),
        (True, "", True), (False, "", True), (False, "directly", False),  # it listens; the service sleeps
        (True, "", False)]
    rects = [b.rect for b in diagram.blocks]
    assert not any(a.intersects(b) for i, a in enumerate(rects) for b in rects[i + 1:])
    assert all(diagram.minimumHeight() >= r.bottom() for r in rects)
    for width in (500, 1600):  # narrower than it can be drawn, and wide
        diagram.resize(width, 400)
        qapp.processEvents()
        assert all(0 <= b.rect.left() < b.rect.right() <= max(diagram.width(), 760) for b in diagram.blocks)
    assert not diagram.grab().isNull()


def test_arrows_tell_local_from_network_access(diagram):
    from vram_orchestrator.network_view import IDLE_COLOR
    from vram_orchestrator.network_view import LOCAL_COLOR as LOCAL
    from vram_orchestrator.network_view import NETWORK_COLOR as NETWORK

    def colors(service, gate, **over):
        diagram.show_services([NetService("a", "A", True, service, gate=gate, **over)])
        return [a.color for a in diagram.arrows]  # to the gate, on to the service, past the gate

    shared = node(address="0.0.0.0:80", open=True)
    assert colors(node(), shared) == [NETWORK, LOCAL, LOCAL]
    assert colors(shared, node()) == [LOCAL, LOCAL, NETWORK]  # the gate itself still goes over 127.0.0.1
    assert colors(shared, shared, hop_open=True) == [NETWORK] * 3
    assert colors(node(Listen.NO), shared) == [NETWORK, IDLE_COLOR, IDLE_COLOR]


def test_the_tooltip_has_what_does_not_fit(diagram):
    diagram.show_services([NetService("a", "<A>", True, node(process="python (pid 5)", also=["127.0.0.1:99"]))])
    tip = diagram.tip_at(diagram.blocks[0].rect.center())
    assert "&lt;A&gt;" in tip and "python (pid 5)" in tip and "127.0.0.1:99" in tip
    assert diagram.tip_at(diagram.blocks[0].rect.topLeft() * 0) == ""


def test_the_logs_tab_holds_both_and_show_log_opens_the_logs(qapp):
    from vram_orchestrator.settings_dialog import SettingsDialog

    answers = [[NetService("a", "A", True, node())]]
    sources = [{"id": "\0orchestrator", "name": "Orchestrator"}, {"id": "llama", "name": "llama.cpp"}]

    def network():
        if not answers:
            raise ConnectionError("lost the connection")
        return answers.pop()

    d = SettingsDialog(Config(), fake_view(network=network, log_sources=lambda: sources, read_logs=lambda r: []))
    try:
        page = d.logs_page
        assert [page.tabText(i) for i in range(page.count())] == ["Logs", "Network view"]
        d.show()
        d.tabs.setCurrentWidget(page)
        page.setCurrentWidget(page.network)
        deadline = time.monotonic() + 10
        while "Not up to date" not in page.network.status.text() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert "lost the connection" in page.network.status.text()  # what is drawn is not passed for live
        assert len(page.network.diagram.blocks) == 1 and page.network.timer.isActive()
        d.show_logs("llama")
        assert page.currentWidget() is page.logs and page.logs.sources.currentItem().text() == "llama.cpp"
        assert not page.network.timer.isActive()  # nothing is asked while it does not show
    finally:
        d.reject()
        shiboken6.delete(d)


# ----- the services list ----------------------------------------------------------------------------------------


def test_the_services_list_is_as_wide_as_its_longest_name(qapp):
    from vram_orchestrator.services_tab import MOST_WIDTH, NAME_ROOM, ServicesTab

    cfg = Config(services=[svc(id="a", name="A"), svc(id="b", name="Playwright server")])
    tab = ServicesTab(cfg, lambda how, text: text, lambda feature: True, True)
    try:
        tab.resize(1200, 800)
        tab.show()
        qapp.processEvents()
        text = tab.list.fontMetrics().horizontalAdvance("Playwright server")
        assert text + NAME_ROOM <= tab.side.width() <= text + 2 * NAME_ROOM + 20
        form = tab.f_command.parentWidget()  # has the rest (how much of it the labels take is the font's)
        margins = tab.layout().contentsMargins()
        assert form.width() == tab.width() - tab.side.width() - margins.left() - margins.right() - tab.layout().spacing()
        before = tab.side.width()
        tab.list.setCurrentRow(1)
        tab.f_name.setText("A considerably longer service name")
        assert tab.store_current() and tab.side.width() > before
        tab.f_name.setText("x" * 200)
        assert tab.store_current() and tab.side.width() == MOST_WIDTH
        assert tab.list.item(1).toolTip() == "x" * 200
    finally:
        shiboken6.delete(tab)
