"""Stand-ins for the benchmarks' tests: a server that answers as PolyStrata's and llama.cpp's do, and right
answers to the tasks of the quality check."""

from vram_orchestrator.benchmarks.quality import tasks as T

# All requests together have room for ROOM tokens, whatever window was asked for. Files beside it change what it does:
# "broken" (it does not start), "hang" (it never finishes), "answers.json" ({the user's message: {"text", "calls"}}).
# With drafting on it is faster, and says how many guesses were right.
SERVER = """
import json, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
arg = lambda name, default=None: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
here = pathlib.Path(__file__).parent
said = {"argv": sys.argv[1:]}
if "--models-preset" in sys.argv:  # llama-server, in router mode
    text = pathlib.Path(arg("--models-preset")).read_text()
    name = text.split("[")[1].split("]")[0]
    opts = dict(ln.split(" = ", 1) for ln in text.split("]", 1)[1].strip().splitlines())
    said |= {"model": name, "opts": opts}
    kind, length = opts.get("spec-type", "none").replace("draft-", ""), int(opts.get("spec-draft-n-max", 0))
    broken = "broken" in name
else:
    cfg = json.loads(pathlib.Path(arg("--config")).read_text())
    said |= {"args": cfg["args"], "log": cfg.get("log"), "cfg": cfg}
    name, kind = "strata", cfg.get("drafting", "off")
    length = int(cfg["args"][cfg["args"].index("--spec") + 1]) if "--spec" in cfg["args"] else 0
    broken = "broken" in str(cfg.get("model_name"))
note = ""
if kind == "dflash2" and (here / "no-dflash2").exists():
    kind, note = "mtp", "Drafting: MTP (DFlash2 isn't downloaded)"
with open(here / "started.txt", "a") as f:
    f.write(json.dumps(said) + "\\n")
if broken or (here / "broken").exists():
    print("not enough VRAM for the model"); sys.exit(1)
answers = json.loads((here / "answers.json").read_text()) if (here / "answers.json").exists() else {}
held, lock, loaded = [0], threading.Lock(), [False]
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, what):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(what).encode())
    def do_GET(self):
        self.reply({"/health": {"loaded": True}, "/metrics": {"engine": {"drafting": kind, "drafting_note": note}},
                    "/models": {"data": [{"id": name, "status": {"value": "loaded" if loaded[0] else "unloaded"}}]}}[self.path])
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/models/load":
            loaded[0] = body["model"] == name
            return self.reply({"success": True})
        with open(here / "asked.txt", "a") as f:
            f.write(json.dumps({k: v for k, v in body.items() if k not in ("messages", "tools")}) + "\\n")
        user = [m["content"] for m in body["messages"] if m["role"] == "user"][-1]
        prompt = int(len(user) / 3.3)
        say = lambda event: (self.wfile.write(b"data: " + json.dumps(event).encode() + b"\\n\\n"), self.wfile.flush())
        self.send_response(200); self.end_headers()
        with lock: held[0] += prompt
        time.sleep(0.05)
        if held[0] > ROOM:
            say({"error": {"message": "not enough VRAM to grow the attention cache; existing rows are preserved"}})
        elif user in answers:
            right = answers[user]
            for i, call in enumerate(right.get("calls", [])):
                say({"choices": [{"delta": {"tool_calls": [{"index": i, "function": {"name": call[0], "arguments": ""}}]}}]})
                raw = json.dumps(call[1])
                for piece in (raw[:5], raw[5:]):
                    say({"choices": [{"delta": {"tool_calls": [{"index": i, "function": {"arguments": piece}}]}}]})
            say({"choices": [{"delta": {"content": right.get("text", "")}}]})
            say({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt, "completion_tokens": 50}})
        else:
            pause = 0.02 if kind in ("none", "off", "auto") else 0.02 / (1 + (length or 3) / 4)
            for i in range(4):
                say({"choices": [{"delta": {"content": "x"}}]}); time.sleep(pause)
            while (here / "hang").exists(): time.sleep(0.05)
            timings = {"prompt_per_second": 1234.0}
            if kind not in ("none", "off", "auto"): timings |= {"draft_n": 100, "draft_n_accepted": 80 - 5 * length}
            say({"choices": [{"delta": {}, "finish_reason": "length"}], "timings": timings,
                 "usage": {"prompt_tokens": prompt, "completion_tokens": body["max_tokens"]}})
        with lock: held[0] -= prompt
ThreadingHTTPServer(("127.0.0.1", int(arg("--port"))), Handler).serve_forever()
""".replace("ROOM", "40000")

_CODE = {
    "Roman numerals": """
def to_roman(n):
    if not 1 <= n <= 3999:
        raise ValueError(n)
    out = ""
    for value, sign in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= value:
            out, n = out + sign, n - value
    return out
""",
    "Merge intervals": """
from typing import List, Tuple

def merge(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out
""",
    "Durations": """
import re

def seconds(text):
    m = re.fullmatch(r"(?:(\\d+)d)?(?:(\\d+)h)?(?:(\\d+)m)?(?:(\\d+)s)?", text)
    if not text or m is None:
        raise ValueError(text)
    return sum(int(n or 0) * u for n, u in zip(m.groups(), (86400, 3600, 60, 1)))
""",
    "Top words": """
import re
from collections import Counter

def top_words(text, k):
    return sorted(Counter(re.findall("[a-z]+", text.lower())).items(), key=lambda p: (-p[1], p[0]))[:k]
""",
    "Calculator": """
import re

class Parser:
    def __init__(self, text):
        self.tokens = re.findall(r"\\d+\\.?\\d*|[-+*/()]", text)

    def next(self):
        return self.tokens[0] if self.tokens else None

    def sum(self):
        value = self.product()
        while self.next() in ("+", "-"):
            value = value + self.product() if self.tokens.pop(0) == "+" else value - self.product()
        return value

    def product(self):
        value = self.unary()
        while self.next() in ("*", "/"):
            value = value * self.unary() if self.tokens.pop(0) == "*" else value / self.unary()
        return value

    def unary(self):
        token = self.tokens.pop(0)
        if token == "-":
            return -self.unary()
        if token == "(":
            value = self.sum()
            self.tokens.pop(0)
            return value
        return float(token)

def calc(text):
    return Parser(text).sum()
""",
    "LRU cache": """
from collections import OrderedDict

class Cache:
    def __init__(self, size):
        self.size, self.items = size, OrderedDict()

    def get(self, key):
        if key not in self.items:
            return None
        self.items.move_to_end(key)
        return self.items[key]

    def put(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        if len(self.items) > self.size:
            self.items.popitem(last=False)
""",
    "Fix a search": """
def find(items, target):
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo if lo < len(items) and items[lo] == target else -1
""",
    "Matrix spiral": """
def spiral(matrix):
    rows, out = [list(r) for r in matrix], []
    while rows:
        out += rows.pop(0)
        rows = [list(r) for r in zip(*rows)][::-1]
    return out
""",
}
_TOOLS = {
    "One call": [("get_weather", {"city": "Oslo", "days": 3, "unit": "fahrenheit"})],
    "The right tool": [("search_files", {"query": "TODO", "folder": "src/parser", "extension": ".py"})],
    "Part of a file": [("read_file", {"path": "docs/setup.md", "first_line": 40, "last_line": 60})],
    "Two calls": [("get_weather", {"city": "Quito", "days": 1}), ("get_weather", {"city": "Lima", "days": 1, "unit": "celsius"})],
    "Nested arguments": [("create_event", {"title": "Budget review", "date": "2027-03-09", "start": "14:30", "attendees": [
        {"name": "Ana", "optional": False}, {"name": "Ben", "optional": True}]})],
}
_TEXT = {
    "No tool needed": "17 × 23 = 391", "Using the result": "Thursday: sunny, 17 degrees.",
    "Trains": "The gap is 84 km and closes at 42 km/h.\n252", "Shop": "60 × 1.25 = 75, less 32%:\n**51**", "Seating": "2 × 3! = \n12",
    "Read code": "`[1, 4, 3, 16]`", "Follow the format": "plum|fig|apple", "Find the fact": "Teal-47",
    "Extract JSON": '{"name": "Mara Lind", "age": 34, "languages": ["Swedish", "Greek"], "employed": false}',
}


def right_answer(task: T.Task) -> dict:
    """{"text", "calls"}: as the server above gives it."""
    if task.area == T.Area.CODE:
        return {"text": f"Here it is:\n\n```python\n{_CODE[task.name]}```\n"}
    if task.name in _TOOLS:
        return {"calls": _TOOLS[task.name]}
    return {"text": _TEXT[task.name]}


def right_answers() -> dict[str, dict]:
    return {[m["content"] for m in t.messages if m["role"] == "user"][-1]: right_answer(t) for t in T.TASKS}
