"""Speed parsing and request history (vram_orchestrator.perf). Lines are real tool output."""

import pytest

from vram_orchestrator.perf import (
    STEP,
    TOK,
    Done,
    LlamaParser,
    PerfMonitor,
    Progress,
    StrataParser,
    TqdmParser,
    format_duration,
    format_live,
    format_speed,
    parse_tqdm,
)

LLAMA_PROGRESS = "[60271] 14.45.306.623 I slot print_timing: id  0 | task 981 | n_gen =  99295, tg = 147.55 t/s, tg_3s = 162.29 t/s"
LLAMA_END = [
    "[60271] 3.31.699.177 I slot print_timing: id  0 | task 956 | prompt eval time =     634.81 ms /    62 tokens (   10.24 ms per token,    97.67 tokens per second)",
    "[60271] 3.31.699.180 I slot print_timing: id  0 | task 956 |        eval time =    4652.73 ms /    61 tokens (   77.55 ms per token,    12.90 tokens per second)",
    "[60271] 3.31.699.180 I slot print_timing: id  0 | task 956 |       total time =    5287.55 ms /   123 tokens",
]


# ----- formatting ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rate", "unit", "per_unit", "text"),
    [
        (3.0, STEP, False, "3 steps/s"),
        (0.15, STEP, False, "0.15 steps/s"),
        (1 / 3, STEP, True, "3 sec/step"),
        (147.55, TOK, False, "148 tok/s"),
        (6.8, TOK, False, "6.8 tok/s"),
        (0.5, TOK, True, "2 sec/tok"),
        (None, STEP, False, ""),
    ],
)
def test_format_speed(rate, unit, per_unit, text):
    assert format_speed(rate, unit, per_unit) == text


def test_format_duration_and_live():
    assert format_duration(13) == "0:13"
    assert format_duration(134) == "2:14"
    assert format_duration(3723) == "1:02:03"
    assert format_live({"rate": 3.0, "unit": STEP, "eta": 13}) == "3 steps/s - eta: 0:13"
    assert format_live({"rate": 0.15, "unit": STEP, "eta": 134}) == "0.15 steps/s - eta: 2:14"
    assert format_live({"rate": 1 / 3, "unit": STEP, "eta": 13}, per_unit=True) == "3 sec/step - eta: 0:13"
    assert format_live({"rate": 6.8, "unit": TOK, "eta": None}) == "6.8 tok/s"
    assert format_live({"rate": None, "unit": TOK}) == ""


# ----- parsers ---------------------------------------------------------------------------


def test_tqdm_rates_and_eta():
    p = parse_tqdm(" 45%|████▌     | 9/20 [00:03<00:04,  2.61it/s]")
    assert (p.done, p.total, p.elapsed, p.eta) == (9, 20, 3, 4)
    assert p.rate == pytest.approx(2.61)
    slow = parse_tqdm(" 88%|████████▊ | 7/8 [00:21<00:03,  3.03s/it]")
    assert slow.rate == pytest.approx(1 / 3.03)
    start = parse_tqdm("  0%|          | 0/20 [00:00<?, ?it/s]")
    assert start.rate is None and start.eta is None
    assert parse_tqdm("Downloading: 100%|██| 1.2G/1.2G [00:10<00:00, 120MB/s]") is None


def test_tqdm_parser_done_lines():
    p = TqdmParser()
    assert p.feed("Prompt executed in 12.34 seconds") == Done(12.34)
    assert p.feed("Prompt executed in 00:01:02") == Done(62)
    assert p.feed("TOTAL GRAPH EXECUTION TIME:  33.120s") == Done(33.12)
    assert p.feed("Requested to load SDXL") is None


def test_llama_parser():
    p = LlamaParser()
    progress = p.feed(LLAMA_PROGRESS)
    assert isinstance(progress, Progress)
    assert progress.rate == pytest.approx(162.29)  # the 3 s window, not the whole-request average
    assert p.feed(LLAMA_END[0]) is None  # prompt eval is not the generation speed
    assert p.feed(LLAMA_END[1]) is None
    done = p.feed(LLAMA_END[2])
    assert done == Done(pytest.approx(5.28755), 61, 12.90)
    assert p.feed("14.42.886.973 I srv  proxy_reques: proxying request to model X on port 60271") is None


def test_strata_parser():
    p = StrataParser()
    think = p.feed("[strata] thinking: 1464 of budget 97362 (max 129815) tokens, 6.8 tok/s, 230 s")
    assert (think.rate, think.done, think.phase) == (6.8, 1464, "")
    tool = p.feed("[strata] writing a tool call: write_file: 312 of max 129815 tokens, 7.1 tok/s, 40 s")
    assert tool.rate == 7.1
    prompt = p.feed("[strata] reading the prompt: 1,085 of 1,249 tokens, 13 s so far")
    assert prompt.phase == "prompt"
    assert prompt.rate == pytest.approx(1085 / 13)
    assert prompt.eta == pytest.approx((1249 - 1085) / (1085 / 13))
    assert p.feed("[strata] done: 1631 tokens in 253 s (6.9 tok/s) (stop, cancel=False), expert cache 8.2% hit") == Done(
        253, 1631, 6.9
    )
    assert p.feed("[strata] model unloaded; the next request loads it again") is None


# ----- monitor ---------------------------------------------------------------------------


def monitor(kind="comfyui"):
    m = PerfMonitor()
    m.configure({"svc": (kind, "Service")})
    return m


def test_llm_request_recorded_from_summary():
    m = monitor("llamacpp")
    m.observe("svc", True, "Qwen", now=0)
    m.feed("svc", LLAMA_PROGRESS, now=1)
    assert m.live(now=1)["svc"]["rate"] == pytest.approx(162.29)
    for line in LLAMA_END:
        m.feed("svc", line, now=2)
    assert "svc" not in m.live(now=2)
    [call] = m.calls()
    assert (call["model"], call["rate"], call["count"], call["unit"]) == ("Qwen", 12.90, 61, TOK)
    assert call["seconds"] == pytest.approx(5.28755)


def test_comfy_request_uses_longest_bar_and_executed_time():
    m = monitor("comfyui")
    m.observe("svc", True, now=0)
    m.note_request("svc", "AutoencoderKL", 300)
    m.note_request("svc", "SDXL", 7000)
    m.feed("svc", " 50%|█████     | 10/20 [00:04<00:04,  2.50it/s]", now=5)
    live = m.live(now=5)["svc"]
    assert (live["rate"], live["eta"], live["model"]) == (2.5, 4, "SDXL")
    m.feed("svc", "100%|██████████| 20/20 [00:08<00:00,  2.40it/s]", now=9)
    m.feed("svc", "100%|██████████| 4/4 [00:01<00:00,  3.90it/s]", now=10)  # VAE tiles: shorter bar
    m.feed("svc", "Prompt executed in 11.50 seconds", now=11)
    [call] = m.calls()
    assert (call["model"], call["rate"], call["seconds"], call["count"]) == ("SDXL", 2.4, 11.5, 20)
    # Idle afterwards records nothing more.
    m.observe("svc", False, now=12)
    assert len(m.calls()) == 1


def test_forge_request_ends_when_idle():
    m = monitor("forge")
    m.observe("svc", True, "juggernaut.safetensors", now=100)
    m.feed("svc", " 25%|██▌       | 5/20 [00:02<00:06,  2.30it/s]", now=102)
    m.feed("svc", "100%|██████████| 20/20 [00:08<00:00,  2.35it/s]", now=108)
    m.observe("svc", False, now=110)
    [call] = m.calls()
    assert call["model"] == "juggernaut.safetensors"
    assert call["seconds"] == pytest.approx(10)  # from busy to idle
    assert call["rate"] == 2.35
    assert m.live(now=110) == {}


def test_live_reading_goes_stale_and_eta_counts_down():
    m = monitor("comfyui")
    m.observe("svc", True, now=0)
    m.feed("svc", " 50%|█████     | 10/20 [00:04<00:10,  1.00it/s]", now=1)
    assert m.live(now=4)["svc"]["eta"] == pytest.approx(7)
    assert m.live(now=100) == {}


def test_history_keeps_last_50_newest_first():
    m = monitor("polystrata")
    for i in range(60):
        m.feed("svc", f"[strata] done: {i + 1} tokens in 1 s ({i + 1}.0 tok/s) (stop, cancel=False)", now=i)
    calls = m.calls()
    assert len(calls) == 50
    assert calls[0]["count"] == 60 and calls[-1]["count"] == 11


# ----- context ---------------------------------------------------------------------------


def test_format_context():
    from vram_orchestrator.perf import format_context, format_tokens

    assert [format_tokens(n) for n in (850, 1500, 1000, 11688, 131072)] == ["850", "1.5k", "1k", "12k", "131k"]
    assert format_context(11688, 131072) == "ctx: 12k/131k"
    assert format_context(11688, None) == "ctx: 12k"
    assert format_context(None, 131072) == ""
    assert format_live({"rate": 45.2, "unit": TOK, "ctx": 11688, "n_ctx": 131072}) == "45.2 tok/s - ctx: 12k/131k"
    assert format_live({"rate": None, "unit": TOK, "ctx": 11688, "n_ctx": 131072}) == "ctx: 12k/131k"


def test_strata_context_from_output():
    m = monitor("polystrata")
    m.feed("svc", "ready: http://127.0.0.1:8090/v1  (OpenAI: /v1/chat/completions, context 262144 tokens, images on)", now=0)
    m.feed("svc", "[strata] the model is now flint-abliterated-mix-24g (context 131072 tokens)", now=0)
    m.observe("svc", True, "flint", now=1)
    m.feed("svc", "[strata] reading the prompt: 1,085 of 11,249 tokens, 13 s so far", now=1)
    assert m.context("svc") == (1085, 131072)
    m.feed("svc", "[strata] thinking: 464 of budget 97362 (max 129815) tokens, 6.8 tok/s, 30 s", now=2)
    live = m.live(now=2)["svc"]
    assert (live["ctx"], live["n_ctx"]) == (11249 + 464, 131072)
    assert format_live(live) == "6.8 tok/s - ctx: 12k/131k"
    m.feed("svc", "[strata] done: 1631 tokens in 253 s (6.9 tok/s) (stop, cancel=False)", now=3)
    [call] = m.calls()
    assert (call["ctx"], call["n_ctx"]) == (11249 + 1631, 131072)


def test_strata_cached_prompt_and_profile_window():
    m = monitor("polystrata")
    m.observe("svc", True, "flint", now=0, n_ctx=65536)  # the profile's --max-context
    m.feed("svc", "[strata] reading the prompt: 1,249 tokens, 0 s so far", now=1)
    assert m.context("svc") == (1249, 65536)


def test_llama_context_from_poll_shown_before_speed():
    m = monitor("llamacpp")
    m.observe("svc", True, "Qwen", now=0, ctx=11688, n_ctx=131072)
    live = m.live(now=0)["svc"]
    assert live["rate"] is None and format_live(live) == "ctx: 12k/131k"
    m.observe("svc", True, "Qwen", now=1, ctx=11800, n_ctx=131072)
    for line in LLAMA_END:
        m.feed("svc", line, now=2)
    assert m.calls()[0]["ctx"] == 11800
    m.observe("svc", False, "Qwen", now=3)
    assert "svc" not in m.live(now=3)  # idle: no tray line
    m.observe("svc", False, "Other", now=4)
    assert m.context("svc") == (None, 131072)  # another model: its context is unknown


def test_llama_slot_context():
    from vram_orchestrator.adapters import _slot_context

    slot = {"n_prompt_tokens": 11688, "next_token": [{"n_decoded": 120}]}
    assert _slot_context(slot) == 11808
    assert _slot_context({"n_prompt_tokens": 5, "next_token": {"n_decoded": 2}}) == 7
    assert _slot_context({}) == 0
