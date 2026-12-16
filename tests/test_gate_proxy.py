"""The VRAM gate proxy: requests that name a model wait for the orchestrator's grant before they
reach the tool, everything else passes straight on, answers (streamed ones too) come back whole.
A stand-in llama-server on a free port, and a stand-in orchestrator answering as Backend does."""

import asyncio
import http.client
import inspect
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vram_orchestrator import http_wire
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig, parse_listen
from vram_orchestrator.proxy import Backend, ProxyManager, Route, RouteKind
from vram_orchestrator.scheduler import Decision


def wait_for(predicate, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Llama(BaseHTTPRequestHandler):
    """Answers /v1/models, echoes POSTs (and when they arrived), streams /stream in chunks."""

    protocol_version = "HTTP/1.1"
    seen: list = []

    def log_message(self, *a):
        pass

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.seen.append(("GET", self.path, None, time.monotonic(), self.headers.get("Connection")))
        self._json({"data": [{"id": "Qwen"}]})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.seen.append(("POST", self.path, body, time.monotonic(), self.headers.get("Connection")))
        payload = json.loads(body or b"{}")
        if payload.get("model") == "missing":
            data = b'{"error": {"code": 404, "message": "model not found", "type": "not_found_error"}}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/stream" or payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for i in range(3):
                data = f"data: {i}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
            return
        self._json({"echo": json.loads(body or b"{}")})


class Orch:
    """Stands in for the orchestrator: answers each request with the next of `answers`."""

    def __init__(self, answers=("granted",)):
        self.answers = list(answers)
        self.requests, self.activity_for, self.events, self.started, self.logged = [], [], [], [], []
        self.running = True

    def ensure_running(self, sid):
        self.started.append(sid)
        return self.running

    def request(self, sid, model, nbytes):
        self.requests.append((sid, model, time.monotonic()))
        status = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return Decision(status, retry_after=0.05, message="making room")

    def activity(self, sid):
        self.activity_for.append(sid)

    def notify(self, level, message):
        self.events.append((level, message))

    def log_request(self, sid, client, method, path, model, waited, gave_up=False):
        self.logged.append((sid, client, method, path, model, waited, gave_up))


@pytest.fixture
def llama():
    Llama.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Llama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


@pytest.fixture
def gate(llama):
    made = []

    def make(orch, backend_port=None, start_first=False):
        port = free_port()
        proxy = ProxyManager(orch)
        made.append(proxy)
        proxy.sync([Route("llama", RouteKind.GATE, "127.0.0.1", port, "127.0.0.1", backend_port or llama,
                          start_first=start_first)])
        return proxy, port

    yield make
    for p in made:
        p.shutdown()


def post(port, path, payload, timeout=10):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read(), r


def test_the_orchestrator_is_a_proxy_backend():
    from vram_orchestrator.orchestrator import Orchestrator

    for name, member in vars(Backend).items():
        if callable(member) and not name.startswith("_"):
            assert inspect.signature(getattr(Orchestrator, name)).parameters.keys() == \
                inspect.signature(member).parameters.keys(), name


def test_a_request_naming_a_model_waits_for_the_grant_then_reaches_the_tool(gate):
    orch = Orch(["wait", "wait", "granted"])
    _proxy, port = gate(orch)
    status, body, response = post(port, "/v1/chat/completions", {"model": "Qwen", "messages": []})
    assert status == 200 and json.loads(body) == {"echo": {"model": "Qwen", "messages": []}}
    assert [r[:2] for r in orch.requests] == [("llama", "Qwen")] * 3
    (method, path, _body, arrived, connection), = Llama.seen
    assert (method, path) == ("POST", "/v1/chat/completions") and arrived > orch.requests[-1][2]  # after the grant
    assert connection == "close" and response.getheader("Connection") == "close"  # one request per connection
    assert wait_for(lambda: orch.activity_for == ["llama"])  # it worked: the idle timer starts again


def test_requests_without_a_model_pass_straight_on(gate):
    orch = Orch(["wait"])  # would wait forever if asked
    _proxy, port = gate(orch)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/v1/models")
    assert json.loads(c.getresponse().read()) == {"data": [{"id": "Qwen"}]}
    assert orch.requests == []


@pytest.mark.parametrize("answer", ["unmanaged", "error"])
def test_a_request_the_orchestrator_cannot_gate_still_goes(gate, answer):
    orch = Orch([answer])
    _proxy, port = gate(orch)
    assert post(port, "/v1/completions", {"model": "other"})[0] == 200
    assert len(Llama.seen) == 1


def test_a_streamed_answer_comes_back_as_it_is_sent(gate):
    _proxy, port = gate(Orch())
    status, body, response = post(port, "/stream", {"model": "Qwen", "stream": True})
    assert status == 200 and response.getheader("Content-Type") == "text/event-stream"
    assert body == b"data: 0\n\ndata: 1\n\ndata: 2\n\n"  # http.client undid the chunks the tool sent


def test_a_chunked_request_and_expect_continue(gate):
    _proxy, port = gate(Orch())
    payload = json.dumps({"model": "Qwen"}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n"
                  b"Transfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n")
        assert s.recv(100).startswith(b"HTTP/1.1 100 Continue")
        s.sendall(b"%x\r\n%s\r\n0\r\n\r\n" % (len(payload), payload))
        answer = b""
        while chunk := s.recv(4096):
            answer += chunk
    assert answer.startswith(b"HTTP/1.1 200") and b'"echo": {"model": "Qwen"}' in answer
    assert Llama.seen[0][2] == payload  # de-chunked, sent with its length


def test_a_client_that_gives_up_waiting_is_not_sent_on(gate):
    orch = Orch(["wait"])
    _proxy, port = gate(orch)
    payload = json.dumps({"model": "Qwen"}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(payload), payload))
        deadline = time.monotonic() + 5
        while not orch.requests and time.monotonic() < deadline:
            time.sleep(0.02)
    time.sleep(0.3)
    asked = len(orch.requests)
    time.sleep(0.3)
    assert len(orch.requests) == asked  # stopped asking once the client left
    assert Llama.seen == []


def test_a_tool_that_does_not_answer_is_a_502_saying_where(gate):
    dead = free_port()
    _proxy, port = gate(Orch(), backend_port=dead)
    status, body, _ = post(port, "/v1/chat/completions", {"model": "Qwen"})
    assert status == 502 and f"127.0.0.1:{dead}" in json.loads(body)["error"]["message"]


def test_an_on_demand_tool_is_started_first(gate):
    orch = Orch()
    _proxy, port = gate(orch, start_first=True)
    assert post(port, "/v1/chat/completions", {"model": "Qwen"})[0] == 200 and orch.started == ["llama"]
    orch.running = False
    assert post(port, "/v1/chat/completions", {"model": "Qwen"})[0] == 503


def test_gate_traffic_counts_as_the_services_traffic_and_a_busy_port_is_said(gate, llama):
    proxy, port = gate(Orch())
    before = time.monotonic()
    post(port, "/v1/chat/completions", {"model": "Qwen"})
    assert wait_for(lambda: proxy.stats("llama")[0] == 0)
    assert proxy.stats("llama")[1] >= before
    assert proxy.listeners("llama") == {"gate": {"address": f"127.0.0.1:{port}", "error": "", "connections": 0}}

    orch = Orch()
    busy = ProxyManager(orch)
    try:
        busy.sync([Route("llama", RouteKind.GATE, "127.0.0.1", llama, "127.0.0.1", 1)])  # the tool's own port
        assert busy.listeners("llama")["gate"]["error"] and "VRAM gate proxy" in orch.events[0][1]
        assert busy.stats("llama") is None
    finally:
        busy.shutdown()


# ----- the HTTP pieces --------------------------------------------------------------------------


def reader_of(data: bytes) -> asyncio.StreamReader:
    """Inside a running event loop."""
    r = asyncio.StreamReader()
    r.feed_data(data)
    r.feed_eof()
    return r


def head_of(data: bytes):
    async def go():
        return await http_wire.read_head(reader_of(data))

    return asyncio.run(go())


def test_heads_bodies_and_models():
    async def go():
        r = reader_of(b"POST /v1/x HTTP/1.1\r\nHost: a\r\nConnection: keep-alive\r\nContent-Length: 17\r\n\r\n"
                      b'{"model": "Qwen"}')
        head = await http_wire.read_head(r)
        body = await http_wire.read_body(r, head)
        return head, body

    head, body = asyncio.run(go())
    assert head.method == "POST" and head.get("host") == "a" and http_wire.model_of(head, body) == "Qwen"
    out = head.for_next_hop(len(body))
    assert out.get("connection") == "close" and out.get("content-length") == "17"
    assert [k for k, _ in out.headers].count("Connection") == 1
    assert http_wire.model_of(head, b"[1]") == "" and http_wire.model_of(head, b"{bad") == ""
    assert http_wire.model_of(http_wire.Head("GET / HTTP/1.1"), body) == ""
    assert head_of(b"") is None
    with pytest.raises(http_wire.HttpError):
        head_of(b"GET / HTTP/1.1\r\nbroken\r\n\r\n")

    response = http_wire.Head("HTTP/1.1 200 OK", [("Transfer-Encoding", "chunked"), ("Keep-Alive", "5")]).closing()
    assert response.get("transfer-encoding") == "chunked" and response.get("keep-alive") == ""  # body as sent


# ----- the orchestrator's routes ----------------------------------------------------------------


def test_addresses():
    assert parse_listen("8090") == ("127.0.0.1", 8090)
    assert parse_listen("8090", "10.0.0.5") == ("10.0.0.5", 8090)
    assert parse_listen("[::1]:8090") == ("::1", 8090)
    with pytest.raises(ValueError):
        parse_listen("0")
    svc = ServiceConfig("llama", "llama", "llamacpp", url="http://192.0.2.10:8081", gate_listen="8090")
    assert svc.gate_address() is None  # off
    svc.gate_proxy = True
    assert svc.gate_address() == ("192.0.2.10", 8090)  # a port alone: on the URL's host
    svc.kind = "comfyui"
    assert svc.gate_address() is None
    svc.kind = "polystrata"
    assert svc.gate_address() == ("192.0.2.10", 8090)  # its requests name their model too


@pytest.fixture
def orch_for(tmp_path, monkeypatch):
    from vram_orchestrator import processes
    from vram_orchestrator.orchestrator import Orchestrator

    monkeypatch.setattr(processes, "LOG_DIR", tmp_path)
    made = []

    def make(*services):
        o = Orchestrator(Config(general=GlobalConfig(api_port=0), services=list(services)))
        made.append(o)
        return o

    yield make
    for o in made:
        o.shutdown()


def test_the_orchestrator_listens_where_the_services_say(orch_for):
    gate_port, demand_port = free_port(), free_port()
    llama = ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url="http://127.0.0.1:1",
                          gate_proxy=True, gate_listen=str(gate_port), listen=f"127.0.0.1:{demand_port}")
    comfy = ServiceConfig("comfy", "ComfyUI", "comfyui", "sleep 60", url="http://127.0.0.1:2",
                          gate_proxy=True, gate_listen="1")
    o = orch_for(llama, comfy)
    entry = {s["id"]: s for s in o.status()["services"]}
    assert entry["llama"]["listeners"] == {"gate": {"address": f"127.0.0.1:{gate_port}", "error": "", "connections": 0},
                                           "on_demand": {"address": f"127.0.0.1:{demand_port}", "error": "", "connections": 0}}
    assert entry["comfy"]["listeners"] == {}
    routes = {r.kind: r for r in o._routes(llama)}
    assert routes[RouteKind.GATE].start_first  # an on-demand router is started by its gate too

    llama.gate_proxy = False
    o.apply_config(Config(general=GlobalConfig(api_port=0), services=[llama, comfy]))
    assert set(o.status()["services"][0]["listeners"]) == {"on_demand"}


def test_a_model_already_granted_is_granted_again():
    from vram_orchestrator.scheduler import Scheduler

    s = Scheduler()
    s.set_services({"llama": (300, False)})
    s.observe_gpu(True, 24 * 1024**3, 24 * 1024**3)
    assert s.request("llama", "Qwen", 20 * 1024**3, 0.0).status == "granted"
    assert s.reserved("llama", "Qwen") and not s.reserved("llama", "Other")
    s.confirm_loaded("llama")
    assert not s.reserved("llama", "Qwen")


# ----- statuses in a streamed answer, and the request log ---------------------------------------


def sse_events(raw: bytes) -> list:
    return [json.loads(line[6:]) for line in raw.split(b"\n") if line.startswith(b"data: {")]


def test_a_streamed_chat_that_waits_hears_why_then_gets_the_tools_answer(gate):
    orch = Orch(["wait", "wait", "granted"])
    orch_message = iter(["unloading ComfyUI", "unloading ComfyUI"])
    real = orch.request
    orch.request = lambda *a: (lambda d: setattr(d, "message", next(orch_message, "")) or d)(real(*a))
    _proxy, port = gate(orch)
    status, body, response = post(port, "/v1/chat/completions", {"model": "Qwen", "stream": True})
    assert status == 200 and response.getheader("Content-Type") == "text/event-stream"
    events = sse_events(body)
    statuses = [e["event"]["data"] for e in events if "event" in e]
    assert statuses == [{"description": "Waiting: unloading ComfyUI", "done": False},  # once, not per poll
                        {"description": "GPU memory ready, loading model", "done": True}]
    assert all(e["choices"] == [] for e in events if "event" in e)  # clients skip them, as a usage chunk
    assert body.endswith(b"data: 0\n\ndata: 1\n\ndata: 2\n\n")  # then the tool's own stream, de-chunked
    assert orch.logged == [("llama", "127.0.0.1", "POST", "/v1/chat/completions", "Qwen", pytest.approx(0.1, abs=0.2),
                            False)]


def test_no_statuses_when_nothing_waits_or_nothing_streams(gate):
    orch = Orch(["granted"])
    _proxy, port = gate(orch)
    _status, body, response = post(port, "/v1/chat/completions", {"model": "Qwen", "stream": True})
    assert not any("event" in e for e in sse_events(body))
    assert response.getheader("Transfer-Encoding") == "chunked"  # the tool's answer, as it sent it

    orch = Orch(["wait", "granted"])
    _proxy, port = gate(orch)
    status, body, _ = post(port, "/v1/chat/completions", {"model": "Qwen"})  # not streamed: waits silently
    assert status == 200 and json.loads(body) == {"echo": {"model": "Qwen"}}
    _proxy, port = gate(Orch(["wait", "granted"]))
    _status, body, _ = post(port, "/v1/responses", {"model": "Qwen", "stream": True})  # only chat completions
    assert not any("event" in e for e in sse_events(body))


def test_an_error_after_the_statuses_is_an_error_in_the_stream(gate):
    _proxy, port = gate(Orch(["wait", "granted"]))
    status, body, _ = post(port, "/v1/chat/completions", {"model": "missing", "stream": True})
    assert status == 200  # already said, with the first status
    events = sse_events(body)
    assert events[-1] == {"error": {"message": "model not found", "type": "vram_orchestrator", "code": 404}}
    assert body.endswith(b"data: [DONE]\n\n")

    dead = free_port()
    _proxy, port = gate(Orch(["wait", "granted"]), backend_port=dead)
    _status, body, _ = post(port, "/v1/chat/completions", {"model": "Qwen", "stream": True})
    error = sse_events(body)[-1]["error"]
    assert error["code"] == 502 and f"127.0.0.1:{dead}" in error["message"]


def test_every_request_is_logged_and_one_that_gave_up_says_so(gate):
    orch = Orch(["wait"])
    _proxy, port = gate(orch)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("GET", "/v1/models?x=1")
    c.getresponse().read()
    assert wait_for(lambda: orch.logged)
    assert orch.logged[0] == ("llama", "127.0.0.1", "GET", "/v1/models?x=1", "", None, False)
    payload = json.dumps({"model": "Qwen"}).encode()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%s" % (len(payload), payload))
        assert wait_for(lambda: orch.requests)
    assert wait_for(lambda: len(orch.logged) == 2)
    assert orch.logged[1][4:] == ("Qwen", orch.logged[1][5], True) and orch.logged[1][5] >= 0


def test_the_request_log_keeps_every_request_raw_and_the_first_of_each_kind(tmp_path):
    from vram_orchestrator.request_log import RequestLog

    rl = RequestLog(tmp_path)
    rl.record("llama", "llama.cpp", "127.0.0.1", "POST", "/v1/chat/completions", "Qwen", 12.4)
    rl.record("llama", "llama.cpp", "127.0.0.1", "POST", "/v1/chat/completions?x", "Other", 0.0)  # same kind
    rl.record("llama", "llama.cpp", "10.0.0.2", "POST", "/v1/chat/completions", "Qwen", 0.0)  # another host
    rl.record("llama", "llama.cpp", "127.0.0.1", "POST", "/v1/responses", "Qwen", 0.0)  # another API
    rl.record("llama", "llama.cpp", "127.0.0.1", "GET", "/v1/models", "", None)
    unique = rl.path.read_text().splitlines()
    assert len(rl.raw_path.read_text().splitlines()) == 5 and len(unique) == 4
    assert unique[0].endswith("] Gate proxy (llama.cpp): From: 127.0.0.1\tPOST /v1/chat/completions\tQwen (waited 12 s)")
    assert unique[3].endswith("From: 127.0.0.1\tGET /v1/models")
    rl.new_run("llama")  # restarted: each kind once more
    rl.record("llama", "llama.cpp", "127.0.0.1", "POST", "/v1/chat/completions", "Qwen", 0.0)
    rl.record("llama", "llama.cpp", "127.0.0.1", "POST", "/v1/chat/completions", "Qwen", 0.0)
    assert len(rl.path.read_text().splitlines()) == 5


def test_a_restarted_service_logs_each_kind_again(orch_for, monkeypatch):
    from vram_orchestrator.processes import ProcState, ProcStatus

    o = orch_for(ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url="http://127.0.0.1:1"))
    proc = o.procs["llama"]
    pid = [100]
    monkeypatch.setattr(proc, "status", lambda: ProcStatus(ProcState.EXTERNAL, pid[0], {pid[0]}, False))

    def request():
        o.log_request("llama", "127.0.0.1", "POST", "/v1/chat/completions", "Qwen", 0.0)
        return len(o.request_log.path.read_text().splitlines())

    o.tick()
    assert request() == 1 and request() == 1
    o.tick()  # the same process: nothing forgotten
    assert request() == 1
    pid[0] = 200  # restarted (here, outside the orchestrator)
    o.tick()
    assert request() == 2 and request() == 2


def test_logs_list_the_request_logs(orch_for, tmp_path):
    from vram_orchestrator import logs

    o = orch_for(ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url="http://127.0.0.1:1"))
    o.log_request("llama", "127.0.0.1", "GET", "/v1/models", "", None)
    assert logs.path_of(o, logs.REQUESTS, False, tmp_path) == o.request_log.path
    assert logs.path_of(o, logs.REQUESTS, True, tmp_path) == o.request_log.raw_path
    (answer,) = logs.read_logs(o, [[logs.REQUESTS, False, None]], tmp_path)
    assert "GET /v1/models" in answer["text"]
    assert logs.clear_logs(o, [logs.REQUESTS], tmp_path) == [] and o.request_log.raw_path.stat().st_size == 0


def test_the_tray_shows_the_gate_and_where_it_forwards(orch_for):
    from vram_orchestrator.processes import ProcState, ProcStatus

    gate_port = free_port()
    svc = ServiceConfig("llama", "llama.cpp", "llamacpp", "sleep 60", url="http://127.0.0.1:8081",
                        gate_proxy=True, gate_listen=str(gate_port))
    o = orch_for(svc)
    running = ProcStatus(ProcState.RUNNING, 7, {7}, True)
    stopped = ProcStatus(ProcState.STOPPED, None, set(), False)
    assert o._address(svc, running, {7: {("127.0.0.1", 8081)}}) == f"lo:{gate_port}->8081"  # same interface
    assert o._address(svc, running, {7: {("0.0.0.0", 8081)}}) == f"lo:{gate_port}->ALL:8081"
    assert o._address(svc, stopped, {}) == f"lo:{gate_port}->8081"  # the gate listens while it is down

    demand = free_port()
    svc.listen = f"127.0.0.1:{demand}"
    o.apply_config(Config(general=GlobalConfig(api_port=0), services=[svc]))
    assert o._address(svc, stopped, {}) == f"lo:{gate_port}->8081, lo:{demand}"

    plain = ServiceConfig("comfy", "ComfyUI", "comfyui", "sleep 60", url="http://127.0.0.1:8188")
    assert o._address(plain, running, {7: {("127.0.0.1", 8188)}}) == "lo:8188"  # no gate: as before
