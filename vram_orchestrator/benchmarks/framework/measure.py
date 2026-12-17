"""What several benchmarks do the same way when they measure a model: warm it up, leave room for a prompt, and
write figures."""

from __future__ import annotations

import re

from .servers import CHARS_PER_TOKEN, Server, long_prompts, long_text
from .suite import BenchError

WARMUP_TOKENS = 128
MARGIN = 1024  # tokens of the context beside the prompt and the reply: the chat template, and the estimate's error


def warm_up(server: Server) -> float:
    """Have it read and write a little. Returns how many characters of the long text make a token of its."""
    prompt, = long_prompts(1, 1000, long_text())
    answer, = server.ask(server.chat(prompt, WARMUP_TOKENS, full=True))
    if answer.error:
        raise BenchError(answer.error)
    return len(prompt) / answer.prompt_tokens if answer.prompt_tokens else CHARS_PER_TOKEN


def room_for(prompt: int, reply: int) -> int:
    """The context for a prompt of about this many tokens: how many it is depends on the model's tokenizer."""
    return prompt + prompt // 4 + reply + MARGIN


def figure(value: float | None, digits: int = 1) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


def parse_lengths(text: str, what: str, least: int, most: int) -> list[int]:
    """ "2k, 8192" as numbers, in order."""
    out = set()
    for word in re.split(r"[,\s]+", text.strip().lower()):
        m = re.fullmatch(r"(\d+)(k?)", word)
        n = int(m[1]) * (1024 if m[2] else 1) if m else 0
        if not least <= n <= most:
            raise BenchError(f"{what}: {text!r} is not a list of numbers from {least:,} to {most:,}.")
        out.add(n)
    return sorted(out)
