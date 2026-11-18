import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vram_orchestrator import adapters
from vram_orchestrator.config import ServiceConfig


class FakePolyStrata:
    """Answers the routes PolyStrataAdapter uses, like serve/server.py with --switch-on-request."""

    def __init__(self, tmp_path):
        self.current = "tiel"
        self.loaded = False
        self.switching = None
        self.in_flight = 0
        self.posts: list[tuple[str, dict]] = []
        self.configs = {}
        for mid, aliases in (("tiel", ["coder"]), ("flint", [])):
            cfg = tmp_path / f"strata-{mid}.json"
            gguf = tmp_path / f"{mid}.gguf"
            cfg.write_text(json.dumps({"exe": "x", "args": ["--model", str(gguf), "--max-context", "4096"]}))
            self.configs[mid] = (cfg, aliases)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code, body):
                raw = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/api/models":
                    models = []
                    for mid, (cfg, aliases) in fake.configs.items():
                        current = mid == fake.current
                        status = "loading" if fake.switching == mid else "available"
                        if current:
                            status = "loaded" if fake.loaded else "unloaded"
                        models.append(
                            {"id": mid, "config": str(cfg), "aliases": aliases, "current": current, "status": status}
                        )
                    self._json(200, {"models": models, "current": fake.current})
                elif self.path == "/v1/status":
                    self._json(200, {"loaded": fake.loaded, "activity": {"in_flight": fake.in_flight}})
                else:
                    self._json(404, {})

            def do_POST(self):
                assert self.headers["Content-Type"] == "application/json"  # PolyStrata refuses anything else
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.posts.append((self.path, body))
                if self.path.startswith("/v1/unload"):
                    fake.loaded = False
                elif self.path == "/v1/load":
                    fake.current, fake.loaded = body["model"], True
                self._json(200, {"status": "ok"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters.PolyStrataAdapter, "MEASURED_PATH", tmp_path / "measured.json")
    f = FakePolyStrata(tmp_path)
    yield f
    f.server.shutdown()


def make(fake):
    return adapters.make_adapter(ServiceConfig(id="ps", name="PolyStrata", kind="polystrata", url=fake.url))


def test_lists_and_resolves_names_like_polystrata(fake):
    a = make(fake)
    assert isinstance(a, adapters.PolyStrataAdapter)
    assert a.models() == ["flint", "tiel"]
    assert a.resolve("tiel") == "tiel"
    assert a.resolve("Coder") == "tiel"  # alias
    assert a.resolve("strata-flint.json") == "flint"  # config file name
    assert a.resolve("strata-flint") == "flint"  # config stem
    assert a.resolve("tie") is None  # never a partial name
    assert a.resolve("gpt-4o") is None


def test_poll_reports_loaded_model_and_busy(fake):
    a = make(fake)
    r = a.poll()
    assert (r.busy, r.detail["loaded"]) == (False, [])
    fake.loaded, fake.in_flight = True, 1
    r = a.poll()
    assert (r.busy, r.detail["loaded"]) == (True, ["tiel"])
    assert a.is_loaded("tiel") and not a.is_loaded("flint")
    fake.in_flight, fake.switching = 0, "flint"
    r = a.poll()
    assert r.busy  # a switch is loading
    assert sorted(r.detail["loaded"]) == ["flint", "tiel"]


def test_load_and_graceful_unload(fake):
    a = make(fake)
    a.models()
    a.load("flint")
    assert fake.posts[-1] == ("/v1/load", {"model": "flint"})
    a.unload(force=False)
    assert fake.posts[-1][0].startswith("/v1/unload?wait=")


def test_measured_usage_replaces_estimate(fake):
    a = make(fake)
    a.models()
    # No GGUF on disk: ask for the whole card (the scheduler caps it).
    assert a.estimate("tiel") == adapters.PolyStrataAdapter.WHOLE_CARD
    fake.loaded = True
    a.poll()
    a.observe_usage(9 * 2**30, busy=False)
    a.observe_usage(9 * 2**30, busy=False)
    assert a.estimate("tiel") == 9 * 2**30
    assert a.estimate("flint") == adapters.PolyStrataAdapter.WHOLE_CARD
