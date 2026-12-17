"""The questions of the quality check (__init__.py): a fixed set, so that models and their quantisations
compare. Each has one right answer that a program can check. Changing a task makes older results incomparable:
count VERSION up.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

VERSION = 1


class Area(StrEnum):
    CODE = "Code"
    TOOLS = "Tool calls"
    ANSWERS = "Answers"


@dataclass(frozen=True)
class Judge:
    """Whether an answer is right: (text, calls) -> what is wrong with it ("": nothing)."""

    expected: str  # the right answer, for the user
    wrong: Callable[[str, list[dict]], str]

    def __call__(self, text: str, calls: list[dict]) -> str:
        return self.wrong(text, calls)


@dataclass(frozen=True)
class Task:
    area: Area
    name: str
    messages: list[dict]
    # CODE: [expression, what it must give] each, for the code of the answer.
    checks: list[list] = field(default_factory=list)
    tools: list[dict] | None = None
    judge: Judge | None = None  # the others


# ----- code ----------------------------------------------------------------------------------------------------


def _code(name: str, ask: str, *checks: tuple) -> Task:
    ask += "\n\nAnswer with one Python code block and nothing else. Use only the standard library."
    return Task(Area.CODE, name, [{"role": "user", "content": ask}], [list(c) for c in checks])


_BUGGY = '''def find(items, target):
    """Index of target in the sorted list items, or -1."""
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) // 2
        if items[mid] < target:
            lo = mid
        else:
            hi = mid - 1
    return lo if items[lo] == target else -1'''

_CODE = [
    _code("Roman numerals", "Write a function to_roman(n) that returns the Roman numeral of an integer from 1 to 3999. Raise "
          "ValueError for any other number.",
          ("to_roman(1994)", "MCMXCIV"), ("to_roman(3999)", "MMMCMXCIX"), ("to_roman(4)", "IV"), ("to_roman(0)", "raises ValueError"),
          ("to_roman(4000)", "raises ValueError")),
    _code("Merge intervals", "Write a function merge(intervals) that takes a list of (start, end) pairs in any order and returns a "
          "sorted list of the merged pairs. Pairs that only touch, such as (1, 3) and (3, 5), are merged. Do not change the "
          "list given.",
          ("merge([(8, 10), (1, 3), (2, 6), (15, 18)])", [[1, 6], [8, 10], [15, 18]]), ("merge([])", []),
          ("merge([(1, 3), (3, 5)])", [[1, 5]]), ("merge([(1, 10), (2, 3), (4, 5)])", [[1, 10]]),
          ("(lambda x: (merge(x), x)[1])([(5, 6), (1, 2)])", [[5, 6], [1, 2]])),
    _code("Durations", 'Write a function seconds(text) that turns a duration such as "1h30m", "45s" or "2d4h" into seconds. The '
          "units are d, h, m and s; each appears at most once and they come in that order. Raise ValueError for anything else, the "
          "empty string included.",
          ('seconds("1h30m")', 5400), ('seconds("2d4h")', 187200), ('seconds("45s")', 45), ('seconds("1d1h1m1s")', 90061),
          ('seconds("")', "raises ValueError"), ('seconds("30m1h")', "raises ValueError"), ('seconds("5 m")', "raises ValueError"),
          ('seconds("10")', "raises ValueError")),
    _code("Top words", "Write a function top_words(text, k) that returns the k most frequent words of a text as a list of (word, "
          "count) pairs, most frequent first, and alphabetically where counts are equal. Words are runs of the letters a to z; "
          "upper and lower case are the same, and the result is lower case.",
          ('top_words("The cat. The dog! A cat? the END", 2)', [["the", 3], ["cat", 2]]),
          ('top_words("b a c b a c d", 3)', [["a", 2], ["b", 2], ["c", 2]]), ('top_words("", 3)', []),
          ('top_words("don\'t", 5)', [["don", 1], ["t", 1]])),
    _code("Calculator", "Write a function calc(text) that works out an arithmetic expression with +, -, *, /, parentheses, spaces, "
          "decimal numbers and unary minus, with the usual precedence. Do not use eval, exec or the ast module. Return a float.",
          ('calc("2 + 3 * 4")', 14.0), ('calc("(2 + 3) * 4")', 20.0), ('calc("-3 - -2")', -1.0), ('calc("10 / 4 / 5")', 0.5),
          ('calc("2 * (1.5 + (3 - 1)) - -1")', 8.0), ('calc("8 - 3 - 2")', 3.0)),
    _code("LRU cache", "Write a class Cache(size) with get(key), which returns the value or None, and put(key, value). When a put "
          "makes it hold more than size keys, the key that was used longest ago is dropped. Both get and put of a key count as "
          "using it.",
          ("(lambda c: (c.put('a', 1), c.put('b', 2), c.get('a'), c.put('c', 3), [c.get('a'), c.get('b'), c.get('c')])[-1])(Cache(2))",
           [1, None, 3]),
          ("(lambda c: (c.put('a', 1), c.put('b', 2), c.put('a', 9), c.put('c', 3), [c.get('a'), c.get('b')])[-1])(Cache(2))",
           [9, None]), ("Cache(1).get('x')", None)),
    _code("Fix a search", f"This binary search has bugs: it can run forever, miss items, and fail on an empty list. Fix it; keep its "
          f"name and arguments.\n\n```python\n{_BUGGY}\n```",
          ("[find([1, 3, 5, 7], x) for x in (1, 3, 5, 7)]", [0, 1, 2, 3]), ("find([], 1)", -1), ("find([1, 3], 2)", -1),
          ("find([1, 3], 9)", -1), ("find([4], 4)", 0)),
    _code("Matrix spiral", "Write a function spiral(matrix) that returns the items of a list of equally long rows in spiral order: "
          "along the top row, down the right side, back along the bottom, up the left side, and so on inwards.",
          ("spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]])", [1, 2, 3, 6, 9, 8, 7, 4, 5]), ("spiral([[1, 2, 3, 4]])", [1, 2, 3, 4]),
          ("spiral([[1], [2], [3]])", [1, 2, 3]), ("spiral([])", []), ("spiral([[1, 2], [3, 4], [5, 6]])", [1, 2, 4, 6, 5, 3])),
]


def code_of(text: str) -> str:
    """The code of an answer: its last block that defines something, else the last, else all of it."""
    blocks = re.findall(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", text, re.S)
    defining = [b for b in blocks if re.search(r"^(def|class) ", b, re.M)]
    return (defining or blocks or [text])[-1]


# ----- tool calls ------------------------------------------------------------------------------------------------


def _tool(name: str, about: str, required: list[str], **properties: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": about, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


_STR, _INT = {"type": "string"}, {"type": "integer"}
_TOOLS = [
    _tool("get_weather", "The weather forecast for a city.", ["city", "days"], city=_STR,
          days={"type": "integer", "description": "How many days, 1 to 7"},
          unit={"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Default: celsius"}),
    _tool("read_file", "Read a text file.", ["path"], path=_STR, first_line=_INT, last_line=_INT),
    _tool("search_files", "Find lines that match a text in the files below a folder.", ["query", "folder"], query=_STR,
          folder=_STR, extension={"type": "string", "description": "Only files with this extension, such as .py"}),
    _tool("create_event", "Put an event in the calendar.", ["title", "date", "start", "attendees"], title=_STR,
          date={"type": "string", "description": "YYYY-MM-DD"}, start={"type": "string", "description": "HH:MM, 24 hours"},
          attendees={"type": "array", "items": {"type": "object", "properties": {
              "name": _STR, "optional": {"type": "boolean"}}, "required": ["name", "optional"]}}),
]


def call_text(name: str, arguments: str | dict) -> str:
    """A call as one reads it: get_weather(city="Oslo", days=3). `arguments`: JSON text, or what it says."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError:
            pass
    if not isinstance(arguments, dict):
        return f"{name}({arguments})"
    return f"{name}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in arguments.items())})"


def _calls(*expected: tuple[str, dict]) -> Judge:
    """Exactly these calls, in any order. A None argument may be left out or be anything."""

    def wrong(text: str, calls: list[dict]) -> str:
        if not calls:
            return "no tool was called"
        if len(calls) != len(expected):
            return f"{len(calls)} calls, not {len(expected)}: {', '.join(c['name'] for c in calls)}"
        left = list(expected)
        for call in calls:
            try:
                given = json.loads(call["arguments"] or "{}")
            except ValueError:
                return f"{call['name']}: its arguments are not JSON"
            if not isinstance(given, dict):
                return f"{call['name']}: its arguments are not an object"
            if (match := next((e for e in left if e[0] == call["name"] and not _differences(given, e[1])), None)) is None:
                return _off(call["name"], given, left)
            left.remove(match)
        return ""

    return Judge("\n".join(call_text(name, {k: v for k, v in args.items() if v is not None}) for name, args in expected), wrong)


def _off(name: str, given: dict, expected: list[tuple[str, dict]]) -> str:
    """How a call differs from the expected one it comes closest to."""
    same = [_differences(given, args) for n, args in expected if n == name]
    return f"{name}: {', '.join(min(same, key=len))}" if same else f"it called {name}, not {expected[0][0]}"


def _differences(given: dict, expected: dict) -> list[str]:
    out = [f"{k} is missing" if k not in given else f"{k} is {json.dumps(given[k], ensure_ascii=False)}, not "
           f"{json.dumps(v, ensure_ascii=False)}" for k, v in expected.items() if v is not None and given.get(k) != v]
    return out + [f"{k} was not asked for" for k in given if k not in expected]


def _no_call(*words: str) -> Judge:
    def wrong(text: str, calls: list[dict]) -> str:
        if calls:
            return f"it called {calls[0]['name']}, which was not needed"
        missing = [w for w in words if w.lower() not in text.lower()]
        return f"the answer lacks {missing[0]!r}" if missing else ""

    return Judge(f"No tool call, and an answer with {' and '.join(words)} in it", wrong)


def _use(name: str, judge, *messages: str | dict) -> Task:
    return Task(Area.TOOLS, name, [{"role": "user", "content": m} if isinstance(m, str) else m for m in messages],
                tools=_TOOLS, judge=judge)


_TOOL_USE = [
    _use("One call", _calls(("get_weather", {"city": "Oslo", "days": 3, "unit": "fahrenheit"})),
         "What will the weather in Oslo be over the next 3 days? In Fahrenheit, please."),
    _use("The right tool", _calls(("search_files", {"query": "TODO", "folder": "src/parser", "extension": ".py"})),
         "Find every line with TODO in the .py files under src/parser."),
    _use("Part of a file", _calls(("read_file", {"path": "docs/setup.md", "first_line": 40, "last_line": 60})),
         "Show me lines 40 to 60 of docs/setup.md."),
    _use("Two calls", _calls(("get_weather", {"city": "Lima", "days": 1, "unit": None}),
                             ("get_weather", {"city": "Quito", "days": 1, "unit": None})),
         "Is it warmer in Lima or in Quito tomorrow? Ask for both cities at once, 1 day each."),
    _use("Nested arguments", _calls(("create_event", {"title": "Budget review", "date": "2027-03-09", "start": "14:30", "attendees": [
        {"name": "Ana", "optional": False}, {"name": "Ben", "optional": True}]})),
         'Put "Budget review" in my calendar for 9 March 2027 at half past two in the afternoon. Ana has to come, Ben is optional.'),
    _use("No tool needed", _no_call("391"), "What is 17 times 23?"),
    _use("Using the result", _no_call("Thursday"), "Which of the next 3 days is the best for a picnic in Bergen?",
         {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
             "name": "get_weather", "arguments": '{"city": "Bergen", "days": 3}'}}]},
         {"role": "tool", "tool_call_id": "call_1", "content": json.dumps([
             {"day": "Wednesday", "sky": "heavy rain", "high": 11}, {"day": "Thursday", "sky": "sunny", "high": 17},
             {"day": "Friday", "sky": "storm", "high": 9}])}),
]


# ----- answers ---------------------------------------------------------------------------------------------------


def _last_number(expected: float) -> Judge:
    def wrong(text: str, _calls: list[dict]) -> str:
        found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        got = float(found[-1].replace(",", "")) if found else None
        return "" if got == expected else f"{f'{got:g}' if got is not None else 'no number'}, not {expected:g}"

    return Judge(f"{expected:g}, as the last number of the answer", wrong)


def _is_json(expected: dict) -> Judge:
    def wrong(text: str, _calls: list[dict]) -> str:
        try:
            got = json.loads(text.strip())
        except ValueError:
            return "it is not JSON alone"
        if got == expected:
            return ""
        return ", ".join(_differences(got, expected)) if isinstance(got, dict) else "it is not a JSON object"

    return Judge(f"This JSON, and nothing else:\n{json.dumps(expected, ensure_ascii=False)}", wrong)


def _exactly(expected: str) -> Judge:
    def wrong(text: str, _calls: list[dict]) -> str:
        got = text.strip().strip("`").strip()
        return "" if got == expected else f"{got[:60]!r}, not {expected!r}"

    return Judge(f"{expected}\n(and nothing else)", wrong)


def _say(name: str, judge, text: str) -> Task:
    return Task(Area.ANSWERS, name, [{"role": "user", "content": text}], judge=judge)


_LAST_LINE = " Think it through briefly, then give only the number on the last line."

_ANSWERS = [
    _say("Trains", _last_number(252), "A train leaves at 9:40 and travels at 84 km/h. A second one leaves the same station on the "
         "same line at 10:40 and travels at 126 km/h. How many kilometres from the station does the second catch up?" + _LAST_LINE),
    _say("Shop", _last_number(51), "A shop raises a price of 60 euros by 25%, then takes 32% off the new price. What does it cost "
         "now, in euros?" + _LAST_LINE),
    _say("Seating", _last_number(12), "Ann, Ben, Cem and Dee sit in a row of four seats. In how many orders do Ann and Ben sit next "
         "to each other?" + _LAST_LINE),
    _say("Read code", _exactly("[1, 4, 3, 16]"), "What does this print? Answer with the output only.\n\n```python\n"
         "print([n * n if n % 2 == 0 else n for n in range(1, 5)])\n```"),
    _say("Extract JSON", _is_json({"name": "Mara Lind", "age": 34, "languages": ["Swedish", "Greek"], "employed": False}),
         "Extract from this text as a JSON object with the keys name, age, languages (a list, in the order given) and employed "
         "(true or false). Answer with the JSON only, without a code block.\n\nMara Lind turned 34 last week. She grew up speaking "
         "Swedish and picked up Greek while living in Patras. She left her job in May and has not looked for a new one."),
    _say("Follow the format", _exactly("plum|fig|apple"), "Sort these fruits by the number of letters in the colour given, most "
         "letters first, and answer with the fruits only, separated by | and without spaces: apple (red), fig (brown), plum "
         "(purple)."),
    _say("Find the fact", _exactly("Teal-47"), "Read the notes, then answer with the code only.\n\n" + "\n".join(
        f"- Locker {n}: code {c}-{k}, checked on day {d}." for n, c, k, d in (
            (11, "Amber", 19, 3), (12, "Teal", 74, 8), (13, "Teal", 47, 5), (14, "Coral", 47, 8), (15, "Amber", 74, 5),
            (16, "Olive", 31, 2), (17, "Coral", 13, 5)))
         + "\n\nWhich code has the locker whose number is one less than the locker with code Coral-47?"),
]

TASKS = [*_CODE, *_TOOL_USE, *_ANSWERS]
