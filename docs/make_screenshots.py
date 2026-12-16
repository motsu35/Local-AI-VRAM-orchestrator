"""Render the README screenshots (docs/images/*.png) from made-up demo data.

    QT_QPA_PLATFORM=offscreen uv run python docs/make_screenshots.py

The settings screenshots are rendered at 75% scale (QT_SCALE_FACTOR, so text is drawn at that size,
not shrunk afterwards); the tray menu, drawn over a mock desktop and taskbar, at full size in a
second pass (--tray).

Nothing here reads your config, your models or your running services: a demo config with the
usual tools is written to a temporary folder, and a stand-in for the orchestrator supplies a
minute of made-up activity, a CUDA trace, a GPU counter recording and request history. Run it
again after changing the UI.
"""

from __future__ import annotations

import math
import os
import random
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
TRAY_ONLY = "--tray" in sys.argv
os.environ["QT_SCALE_FACTOR"] = "1" if TRAY_ONLY else "0.75"  # before the QApplication exists
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
demo = Path(tempfile.mkdtemp(prefix="vram-orch-demo-"))
os.environ.update(VRAM_ORCH_STATE=str(demo / "state"), VRAM_ORCH_CONFIG=str(demo / "config.toml"))  # not this checkout's

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QPainter, QPixmap  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QTabWidget  # noqa: E402

app = QApplication([])

from vram_orchestrator import cuda_profiler as cp  # noqa: E402
from vram_orchestrator import gpu_counters as gc  # noqa: E402
from vram_orchestrator import gpu_tab  # noqa: E402
from vram_orchestrator.config import Config, GlobalConfig, ServiceConfig  # noqa: E402
from vram_orchestrator.config_history import ConfigHistory, ConfigTracker, Snapshot  # noqa: E402
from vram_orchestrator.gpu import GpuSnapshot  # noqa: E402
from vram_orchestrator.model_manager import ModelManager  # noqa: E402
from vram_orchestrator.network_map import Listen, NetNode, NetService  # noqa: E402
from vram_orchestrator.timeline import Limits, Sample, ServiceSample  # noqa: E402

from tests.model_files import CARD, PolyStrata, model  # noqa: E402

OUT = ROOT / "docs" / "images"
GB = 1024**3
MB = 1024**2
random.seed(7)
NOW = time.monotonic()
_real_monotonic = time.monotonic
time.monotonic = lambda: NOW  # a still clock: the views show round times and the data where it was placed

# ----- demo config and files -------------------------------------------------------------

models = demo / "models"
models.mkdir()
for name in ("Qwen3-30B-A3B-Q4_K_M", "gemma-3-12b-it-Q6_K", "Mistral-Small-3.2-24B-IQ4_XS", "Llama-3.1-8B-Instruct-Q8_0"):
    (models / f"{name}.gguf").write_bytes(b"")
(demo / "llama-presets.ini").write_text(
    """version = 1

[*]
n-gpu-layers = auto
ctx-size = 0
ctk = q8_0
ctv = q8_0
flash-attn = on

[Qwen3-30B-A3B-Q4_K_M]
ctx-size = 65536
n-cpu-moe = 20
jinja = on
temp = 0.7
top-p = 0.8
top-k = 20

[gemma-3-12b-it-Q6_K]
ctx-size = 32768
temp = 1.0
top-k = 64
"""
)
poly = PolyStrata(demo / "strata")
strata = poly.root


def strata_model(folder: str, quant: str, arch: str, experts: float, dense: float, layers: int = 40, pack: bool = True):
    weights = model(poly.models / folder / quant / f"{folder}-{quant}.gguf", arch, layers, int(experts * GB),
                    int(dense * GB), 262144, **{f"{arch}.attention.head_count_kv": 1, f"{arch}.full_attention_interval": 4})
    where = poly.models / folder / "strata" / "packs" / quant
    return weights, (poly.pack(where, native=True) if pack else where)


FLASH, FLASH_PACK = strata_model("Qwen3.8-Flash-Next", "IQ3_S", "qwen4exp", 40, 3.4, 48)
poly.profile("qwen3.8-flash-next-iq3_s", FLASH, FLASH_PACK, native=True, args=(
    "--max-context", "131072", "--kv", "int8", "--kv-resident", "32768", "--expert-cache", "auto", "--spec", "4"))
QWEN4, QWEN4_PACK = strata_model("Qwen4-35B-A3B", "UD-IQ4_XS", "qwen35moe", 16.8, 2.0)
poly.profile("qwen4-35b-a3b-ud-iq4_xs", QWEN4, QWEN4_PACK, args=("--max-context", "131072", "--kv", "q8_0", "--vram-pool"))
poly.profile("qwen4-35b-a3b-short", QWEN4, QWEN4_PACK, args=("--max-context", "16384", "--kv", "q8_0", "--vram-pool"))
GLM, GLM_PACK = strata_model("GLM-5.3-Flash", "IQ3_M", "glm5next", 60, 5.1, 46)
poly.profile("glm-5.3-flash-iq3_m", GLM, GLM_PACK, vision=poly.models / "GLM-5.3-Flash" / "mmproj-BF16.gguf",
             args=("--max-context", "32768"))
strata_model("Flint-40B-A2.5B", "Q4_K_M", "flint", 20, 1.8, pack=False)

SERVICES = [
    ServiceConfig("comfyui", "ComfyUI", "comfyui", "python main.py --listen 127.0.0.1 --port 8188", "~/ai/ComfyUI",
                  url="http://127.0.0.1:8188", autostart=True, idle_timeout=60),
    ServiceConfig("llama", "llama.cpp", "llamacpp",
                  f"llama-server --models-dir {models} --models-preset {demo / 'llama-presets.ini'} --port 8081",
                  "~/ai", url="http://127.0.0.1:8081", idle_timeout=300, gate_proxy=True, gate_listen="8082"),
    ServiceConfig("polystrata", "PolyStrata", "polystrata",
                  f"python plugins/polystrata/launch.py --engine strata --config {strata / 'strata-qwen3.8-flash-next-iq3_s.json'} --port 8090",
                  str(strata), url="http://127.0.0.1:8090", idle_timeout=300, switch_compositor=True),
    ServiceConfig("invokeai", "InvokeAI", "invokeai", "invokeai-web", "~/ai/invokeai", url="http://127.0.0.1:9090"),
    ServiceConfig("openwebui", "Open WebUI", "generic", "open-webui serve", "~/ai", url="http://127.0.0.1:8080",
                  autostart=True, idle_timeout=30),
    ServiceConfig("playwright", "Playwright", "generic", "npx @playwright/mcp --port 18931", "~",
                  url="http://127.0.0.1:18931", listen="127.0.0.1:8931", idle_timeout=600),
]
CONFIG = Config(GlobalConfig(auto_switch_compositor=True), SERVICES)
NAMES = {s.id: s.name for s in SERVICES}

# ----- a minute of activity -----------------------------------------------------------------


def phase_at(sid: str, ago: float):
    """(phase, mods, values) of a service `ago` seconds before now."""
    noise = random.uniform(-3, 3)
    if sid == "llama":
        vram = 4.2 * GB if ago < 58 else 0.3 * GB
        if 58 > ago >= 53:
            return "prompt", (), {"gpu": 96 + noise, "gpu_bw": 45 + noise, "vram": vram, "cpu": 6.0, "ram": 3.1 * GB,
                                  "disk": 0.0}
        if 53 > ago >= 41:
            return "generating", (), {"gpu": 72 + noise, "gpu_bw": 86 + noise, "vram": vram, "cpu": 4.0,
                                      "ram": 3.1 * GB, "disk": 0.0}
        return None, (), {"gpu": 0.0, "gpu_bw": 0.0, "vram": vram, "cpu": 0.2, "ram": 3.1 * GB, "disk": 0.0}
    if sid == "comfyui":
        base = {"cpu": 3.0, "ram": 11.5 * GB, "disk": 0.0}
        if 40 > ago >= 37:
            return "waiting", (), {**base, "gpu": 0.0, "gpu_bw": 0.0, "vram": 0.4 * GB}
        if 37 > ago >= 34:
            return "loading_disk", (), {**base, "gpu": 0.0, "gpu_bw": 0.0, "vram": 0.4 * GB, "disk": 1.9 * GB + noise * MB * 30}
        if 34 > ago >= 31.5:
            grown = 0.4 + (34 - ago) / 2.5 * 6.0
            return "loading_vram", (), {**base, "gpu": 4.0, "gpu_bw": 10.0, "vram": grown * GB}
        if 31.5 > ago >= 9:
            mods = ("pcie",) if 20 > ago >= 16 else ()
            return "generating", mods, {**base, "gpu": 98 + noise / 3, "gpu_bw": 55 + noise, "vram": 6.4 * GB, "cpu": 4.0}
        if 9 > ago >= 7:
            return "working", (), {**base, "gpu": 85 + noise, "gpu_bw": 70.0, "vram": 6.9 * GB}
        return None, (), {**base, "gpu": 0.0, "gpu_bw": 0.0, "vram": 6.4 * GB if ago < 9 else 0.4 * GB, "cpu": 0.3}
    return None, (), {"gpu": 0.0, "gpu_bw": 0.0, "vram": 0.0, "cpu": 0.1, "ram": 0.4 * GB, "disk": 0.0}


def build_samples() -> list[Sample]:
    samples = []
    for k in range(0, 900):
        ago = 90 - k * 0.1
        t = NOW - ago
        services = {}
        for sid in ("comfyui", "llama", "polystrata"):
            phase, mods, values = phase_at(sid, ago)
            notes = {}
            if phase == "generating" and sid == "comfyui":
                notes["phase"] = ("model: sdxl_base_1.0", "2.4 steps/s - eta: 0:09")
            elif phase == "generating":
                notes["phase"] = ("model: Qwen3-30B-A3B-Q4_K_M", "48.3 tok/s - ctx: 12k/65k")
            elif phase == "prompt":
                notes["phase"] = ("model: Qwen3-30B-A3B-Q4_K_M", "reading prompt: 2,210 tok/s - ctx: 11k/65k")
            elif phase == "loading_disk":
                notes["phase"] = ("granted 6.5 GB for sdxl_base_1.0",)
                notes["disk"] = ("reading sdxl_base_1.0.safetensors (3.1 GB of 6.5 GB, 1.9 GB/s)",)
            elif phase == "waiting":
                notes["phase"] = ("needs 6.5 GB for sdxl_base_1.0",)
            values["pcie_rx"] = 6.1 * GB if phase == "loading_vram" or "pcie" in mods else 40 * MB
            values["pcie_tx"] = 20 * MB if phase else 2 * MB
            values["power"] = 160.0 if phase in ("generating", "prompt", "working") else 30.0
            services[sid] = ServiceSample(phase, mods, values, notes)
        system = {
            "gpu": min(100.0, sum(s.values["gpu"] for s in services.values()) + 3),
            "gpu_bw": min(100.0, sum(s.values["gpu_bw"] for s in services.values()) + 2),
            "vram": sum(s.values["vram"] for s in services.values()) + 0.7 * GB,
            "pcie_rx": max(s.values["pcie_rx"] for s in services.values()) + 30 * MB,
            "pcie_tx": 25 * MB, "cpu": 9.0 + random.uniform(-2, 2),
            "ram": 28 * GB, "disk": sum(s.values["disk"] for s in services.values()) + 2 * MB,
            "power": 40 + sum(s.values["power"] - 30 for s in services.values()),
        }
        samples.append(Sample(t, system, services))
    return samples


SAMPLES = build_samples()


class DemoTimeline:
    limits = Limits(vram=12 * GB, ram=64 * GB, power=350, pcie=16 * 1969e6, disk=4 * 1969e6, gpu_clock=2160)
    hold = False
    held = False
    samples = SAMPLES

    def window(self, start, end):
        return [s for s in SAMPLES if start - 0.1 <= s.t <= end]


# ----- a CUDA trace with llama.cpp-style kernels ----------------------------------------------


def make_trace(path: Path, start: float) -> cp.Capture:
    base = int(start * 1e9)
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs INT, utcTime TEXT, localTime TEXT, systemClockNs INT);
        CREATE TABLE ANALYSIS_DETAILS (globalVid INT, duration INT, startTime INT, stopTime INT);
        CREATE TABLE StringIds (id INT PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INT, end INT, shortName INT, demangledName INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INT, end INT, bytes INT, copyKind INT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INT, end INT);
        CREATE TABLE CUDA_GPU_MEMORY_USAGE_EVENTS (start INT, bytes INT, memoryOperationType INT);
        """
    )
    names = [("mul_mat_vec_q", "mul_mat_vec_q<GGML_TYPE_Q4_K, 1>(const void*, const void*, float*, int, int)"),
             ("flash_attn_ext_vec", "flash_attn_ext_vec<128, 1, GGML_TYPE_Q8_0>(...)"),
             ("rms_norm_f32", "rms_norm_f32<1024>(const float*, float*, int, float)"),
             ("rope_neox", "rope_neox<float>(const float*, float*, int, ...)"),
             ("k_get_rows_float", "k_get_rows_float<float, float>(...)"),
             ("argmax_f32", "argmax_f32(const float*, int*, int)")]
    db.executemany("INSERT INTO StringIds VALUES (?, ?)",
                   [(i * 2 + 1, s) for i, (s, _) in enumerate(names)] + [(i * 2 + 2, d) for i, (_, d) in enumerate(names)])
    rows, t = [], 5_000_000
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?)", (1_000_000, 4_000_000, 96 * MB, 1))
    db.execute("INSERT INTO CUDA_GPU_MEMORY_USAGE_EVENTS VALUES (?, ?, ?)", (500_000, 768 * MB, 0))
    for token in range(260):
        for layer in range(48):
            for idx, dur in ((2, 9_000), (3, 6_000), (1, 70_000), (0, 230_000)):
                rows.append((t, t + dur, idx * 2 + 1, idx * 2 + 2))
                t += dur + 1_500
        rows.append((t, t + 20_000, 9, 10))  # k_get_rows
        t += 20_000
        rows.append((t, t + 12_000, 11, 12))  # argmax, then the CPU samples the token
        t += 12_000 + (3_200_000 if token % 9 else 14_000_000)
    db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?)", rows)
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (?, ?)", (t - 50_000_000, t - 30_000_000))
    db.execute("INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (0, '', '', ?)", (base,))
    db.execute("INSERT INTO ANALYSIS_DETAILS VALUES (0, 0, ?, ?)", (base, base + t + 100_000_000))
    db.commit()
    db.close()
    return cp.analyze(path, "llama")


TRACE = make_trace(demo / "trace.sqlite", NOW - 52)


# ----- a GPU counter recording ----------------------------------------------------------------


def make_counters(start: float, seconds: float) -> gc.CounterCapture:
    shape = {"sm_active": (92, 6), "sm_issue": (38, 10), "tensor": (55, 25), "warps": (48, 12),
             "warps_free": (40, 10), "dram_read": (62, 15), "dram_write": (18, 8), "pcie_rx": (6, 5),
             "pcie_tx": (2, 1), "copy": (5, 5), "gr_active": (99, 1), "clock": (1860, 25)}
    series = {}
    n = int(seconds * 1000)
    times = [start + i / 1000 for i in range(n)]
    for key, (mean, spread) in shape.items():
        values = []
        drift = 0.0
        for i in range(n):
            drift = max(-spread, min(spread, drift + random.uniform(-0.4, 0.4) * spread / 10))
            step = 1.0 if (i // 410) % 2 else 0.88  # sampler steps: a short dip between them
            v = mean * step + drift + random.uniform(-spread, spread) * 0.7
            if 4.2 < i / 1000 < 4.6:  # the VAE step: tensors idle, memory busy
                v = v * 0.3 if key in ("tensor", "sm_issue") else v
            values.append(max(0.0, min(v, 100.0)) if key != "clock" else v)
        series[key] = gc.Series(times, values)
    return gc.CounterCapture(start, start + seconds, series)


COUNTERS = make_counters(NOW - 30, 21)

# ----- the orchestrator stand-in ----------------------------------------------------------------

STATUS_SERVICES = {
    "comfyui": dict(state="running", running=True, loaded=True, busy=True, usage=int(6.4 * GB), held=int(6.0 * GB),
                    live={"rate": 2.4, "unit": "step", "eta": 9.0, "phase": "", "model": "sdxl_base_1.0"},
                    detail={"running": 1, "pending": 0}, address="lo:8188"),
    "llama": dict(listeners={"gate": {"address": "127.0.0.1:8082", "error": ""}},
                  state="running", running=True, loaded=True, busy=False, usage=int(4.2 * GB), held=int(3.9 * GB),
                  detail={"loaded": ["Qwen3-30B-A3B-Q4_K_M"], "ctx": 12100, "n_ctx": 65536}, address="ALL:8081"),
    "polystrata": dict(state="running", running=True, loaded=False, busy=False, usage=0, held=0, detail={},
                       address="ALL:8090"),
    "invokeai": dict(state="stopped", running=False, loaded=False, busy=False, usage=0, held=0, detail={}),
    "openwebui": dict(state="running", detail={}, address="lo:8080"),
    "playwright": dict(state="stopped", detail={}, on_demand="127.0.0.1:8931", address="lo:8931"),
}


def status() -> dict:
    services = []
    for svc in SERVICES:
        extra = STATUS_SERVICES[svc.id]
        entry = {"id": svc.id, "name": svc.name, "kind": svc.kind, "url": svc.url, "stuck": False,
                 "log": f"/tmp/{svc.id}.log", "on_demand": "", "address": "", "unload": None, **extra}
        services.append(entry)
    return {"gpu": {"available": True, "total": 12 * GB, "free": int(12 * GB - 11.6 * GB),
                    "name": "NVIDIA GeForce RTX 3080 Ti"},
            "services": services,
            "queue": [{"service": "polystrata", "model": "qwen3.8-flash-next-iq3_s", "bytes": int(9.5 * GB),
                       "waiting": 12.0, "forced": False}],
            "compositor": {"current": "0000:00:02.0", "kind": "integrated", "label": "Intel UHD Graphics 770",
                           "gpus": [{"pci": "0000:00:02.0", "label": "Intel UHD Graphics 770", "integrated": True},
                                    {"pci": "0000:01:00.0", "label": "NVIDIA GeForce RTX 3080 Ti", "integrated": False}],
                           "error": "", "switching": None}}


CALLS = []
for i, (sid, model, rate, unit, count, secs, ctx) in enumerate([
    ("comfyui", "sdxl_base_1.0", 2.41, "step", 30, 14.2, None),
    ("llama", "Qwen3-30B-A3B-Q4_K_M", 48.3, "tok", 612, 15.9, (12100, 65536)),
    ("comfyui", "flux1-dev-Q4_K_S", 0.62, "step", 20, 41.7, None),
    ("polystrata", "qwen3.8-flash-next-iq3_s", 52.8, "tok", 1840, 38.2, (24310, 131072)),
    ("llama", "gemma-3-12b-it-Q6_K", 31.5, "tok", 402, 13.8, (5120, 32768)),
    ("comfyui", "sdxl_base_1.0", 2.38, "step", 30, 13.9, None),
    ("llama", "Qwen3-30B-A3B-Q4_K_M", 47.9, "tok", 1288, 29.4, (9800, 65536)),
]):
    CALLS.append({"finished": time.time() - 60 * (i * 7 + 2), "service": sid, "name": NAMES[sid], "model": model,
                  "rate": rate, "unit": unit, "count": count, "seconds": secs, "ctx": ctx and ctx[0],
                  "n_ctx": ctx and ctx[1]})

PIDS = {"comfyui": {4101}, "llama": {4202, 4203}, "polystrata": {4301}}
PROCESS_INFO = {
    4101: ("python", "you", "python main.py --listen 127.0.0.1 --port 8188"),
    4203: ("llama-server", "you", "llama-server --model Qwen3-30B-A3B-Q4_K_M.gguf --port 50311 ..."),
    4301: ("strata", "you", "engine/strata --serve --pack packs/qwen3.8-flash-next-iq3_s ..."),
    1500: ("kwin_wayland", "you", "/usr/bin/kwin_wayland --wayland-fd 7 --socket wayland-0"),
    1610: ("plasmashell", "you", "/usr/bin/plasmashell --no-respawn"),
    2044: ("firefox", "you", "/usr/lib64/firefox/firefox"),
}
from vram_orchestrator import perf_tab  # noqa: E402

RSS = {4101: int(11.5 * GB), 4202: int(0.2 * GB), 4203: int(18.4 * GB), 4301: int(0.6 * GB)}
SNAPSHOT = GpuSnapshot(12 * GB, int(0.4 * GB),
                       per_pid={4101: int(6.4 * GB), 4203: int(4.2 * GB), 4301: int(0.3 * GB),
                                1500: 170 * MB, 1610: 210 * MB, 2044: 95 * MB},
                       kinds={4101: "compute", 4203: "compute", 4301: "compute", 1500: "compute+graphics",
                              1610: "graphics", 2044: "graphics"})

# The orchestrator as the GUI sees it (client.View), from the tests' stand-in so it offers all of it.
from tests.fakes import fake_profiler, fake_view, view_stores  # noqa: E402
from vram_orchestrator.client import ProcView  # noqa: E402

def _expand_for_docs(items):
    """Expanded as a real orchestrator does, with a made-up home folder (not this machine's)."""
    from vram_orchestrator.config import Expansion, expand_text

    home = str(Path.home())
    return [expand_text(t, Expansion(h)).replace(home, "/home/you") for h, t in items]


def _demo_memory(sid):
    """Performance → Memory for the demo's llama.cpp: a 30B MoE with most of its experts on the CPU."""
    from vram_orchestrator import memory_report as M

    if sid != "llama":
        return []
    U, src = M.UsageRow, M.Source
    g = lambda x: int(x * GB)  # noqa: E731
    args = ["llama-server", "--n-cpu-moe", "30", "-c", "65536", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]
    fl = M.flag_lookup(M.LLAMA_FLAGS, args)
    vram = M.Resource("VRAM", g(11.6), g(12), False, [
        U("Model weights", g(4.6), src.REPORTED, flags=fl("VRAM", "Model weights")),
        U("KV cache (context)", g(1.1), src.REPORTED, "65,536 tokens of context, cache types q8_0 / q8_0, "
          "17.6 KiB per token", flags=fl("VRAM", "KV cache (context)")),
        U("Compute buffers", g(0.45), src.REPORTED, "scratch memory for one batch of tokens",
          flags=fl("VRAM", "Compute buffers")),
        U("Not accounted for", g(0.25), src.DERIVED, "the CUDA context and driver, and memory reserved but not in use"),
        U("Other programs and services", g(5.2), src.MEASURED, "everything else in use"),
    ], "llama.cpp: 6.40 GB of it (measured)")
    ram = M.Resource("RAM", g(38), g(64), False, [
        U("Model weights", g(10.9), src.REPORTED, "weights llama.cpp keeps on the CPU",
          flags=fl("RAM", "Model weights")),
        U("KV cache (context)", 0, src.REPORTED, flags=fl("RAM", "KV cache (context)")),
        U("Compute buffers", 20 * MB, src.REPORTED, flags=fl("RAM", "Compute buffers")),
        U("Not accounted for", g(0.58), src.DERIVED, "the program, its libraries and the runtime"),
        U("Other programs and services", g(26.5), src.MEASURED, "everything else in use"),
    ], "llama.cpp: 11.50 GB of it (measured)")
    P = M.WeightPlace
    placement = [
        P("Routed experts (MoE)", g(15.24), g(3.3), g(10.59), g(1.35), 144),
        P("Attention", g(0.92), g(0.92), 0, 0, 192), P("Output head", g(0.31), g(0.31), 0, 0, 1),
        P("Token embeddings", g(0.31), 0, g(0.31), 0, 1), P("Expert router", g(0.02), g(0.02), 0, 0, 48),
        P("Norms", 2 * MB, 2 * MB, 0, 0, 193),
    ]
    disk = M.Resource("Disk", g(0.18), g(7.88), True, [
        U("Read by llama.cpp now", g(0.12), src.MEASURED, rate=True, flags=fl("Disk", "read")),
        U("Read by other programs now", g(0.06), src.MEASURED, rate=True),
        U("Model files", g(17.3), src.FILE, "Qwen3-30B-A3B-Q4_K_M.gguf", flags=fl("Disk", "files")),
        M._by_kind("Weights only on disk (read when first used)", placement, "disk",
                   "weights not in VRAM or RAM: read from the model file when a request needs them (slow)",
                   fl("Disk", "disk")),
        M._by_kind("Weights in RAM that could go back to disk", placement, "ram",
                   "memory-mapped weights in RAM: when RAM runs short the system drops them, and they are read "
                   "from disk again when needed", fl("Disk", "drop")),
    ], "read bandwidth now, of the fastest disk interface's")
    weights = [M.WeightRow(p.label, p.total, p.tensors) for p in placement]
    return [M.MemoryReport("llama.cpp", "Qwen3-30B-A3B-Q4_K_M", [vram, ram, disk], placement, weights,
                           ["--n-cpu-moe keeps most routed experts on the CPU; 1.35 GB of them have not been read "
                            "from disk yet."])]


BACKEND = SimpleNamespace(config=CONFIG, adapters={}, procs={})
BACKEND.tracker = ConfigTracker(BACKEND, ConfigHistory(demo / "history"))
ModelManager.machine = lambda self: CARD


def make_history() -> None:
    """The Qwen4 profile's last weeks: each change, and how fast the requests ran with it."""
    from datetime import datetime

    from vram_orchestrator.presets_store import StrataStore

    now = StrataStore(CONFIG).snapshots()["qwen4-35b-a3b-ud-iq4_xs"]
    day = lambda d, h, m: datetime(2026, 12, d, h, m).timestamp()  # noqa: E731
    without = lambda *keys: {k: v for k, v in now.settings.items() if k not in keys}  # noqa: E731
    past = [(day(2, 20, 14), {**without("--kv", "--vram-pool"), "--max-context": "65536"}, 61, 38),
            (day(5, 18, 40), without("--kv", "--vram-pool"), 57, 22),
            (day(9, 21, 5), without("--vram-pool"), 74, 41),
            (day(11, 19, 32), now.settings, 96, 63)]
    for when, settings, speed, requests in past:
        snapshot = Snapshot(now.text, settings)
        BACKEND.tracker.history.sync("strata", lambda s=snapshot: {"qwen4-35b-a3b-ud-iq4_xs": s}, 50, when)
        for _ in range(requests):
            BACKEND.tracker.history.record("strata", "qwen4-35b-a3b-ud-iq4_xs", when + 60, 900, 900 / speed)


def _demo_network() -> list[NetService]:
    """What would listen: ComfyUI, llama.cpp behind its gate and PolyStrata up, Playwright asleep."""
    yes, no, soon = Listen.YES, Listen.NO, Listen.SOON
    nodes = {
        "comfyui": NetNode(["127.0.0.1:8188"], yes, process="python (pid 4101)"),
        "llama": NetNode(["127.0.0.1:8081"], yes, process="llama-server (pid 4202)", also=["127.0.0.1:41873"]),
        "polystrata": NetNode(["0.0.0.0:8090"], yes, open=True, process="python (pid 4301)"),
        "invokeai": NetNode(["127.0.0.1:9090"], no, "stopped"),
        "openwebui": NetNode(["127.0.0.1:8080"], yes, "started outside the orchestrator"),
        "playwright": NetNode(["127.0.0.1:18931"], soon, "asleep: starts on the first connection"),
    }
    gates = {"llama": NetNode(["0.0.0.0:8082"], yes, open=True, connections=1)}
    demand = {"playwright": NetNode(["127.0.0.1:8931"], yes)}
    return [NetService(s.id, s.name, True, nodes[s.id], gates.get(s.id), demand.get(s.id)) for s in SERVICES]


make_history()
ORCH = fake_view(
    network=_demo_network,
    config=CONFIG,
    store=view_stores(BACKEND),
    expand_texts=_expand_for_docs,
    memory_report=_demo_memory,
    status=status,
    service_configs=lambda: [s for s in SERVICES if s.enabled],
    procs={s.id: ProcView(s, up=True, external=False) for s in SERVICES},
    proc_status={sid: SimpleNamespace(pids=pids, state="running") for sid, pids in PIDS.items()},
    gpu=SimpleNamespace(snapshot=lambda: SNAPSHOT, name="NVIDIA GeForce RTX 3080 Ti"),
    perf=SimpleNamespace(calls=lambda: CALLS, current_model=lambda sid: "", context=lambda sid: (12100, 65536)),
    timeline=DemoTimeline(),
    models=lambda sid: [],
    drain_events=lambda: [],
    monotonic=lambda: time.monotonic(),  # the still clock above
    process_info=lambda pid: PROCESS_INFO.get(pid, ("?", "you", "?")),
    rss=lambda pids: sum(RSS.get(p, 0) for p in pids),
)
ORCH.profiler = fake_profiler(
    available=True, version=1, captures={"llama": TRACE},
    attached=lambda sid: True, wanted=lambda sid: sid == "llama", auto="llama",
)
# Logs: made-up consolidated logs, for the Logs tab
from vram_orchestrator import logs as logs_mod  # noqa: E402

LOG_DIR_DEMO = demo / "logs"
(LOG_DIR_DEMO / "raw").mkdir(parents=True, exist_ok=True)
for _svc in SERVICES:
    ORCH.procs[_svc.id].log_path = LOG_DIR_DEMO / f"{_svc.id}.log"
    ORCH.procs[_svc.id].log = SimpleNamespace(raw_path=LOG_DIR_DEMO / "raw" / f"{_svc.id}.out")
(demo / "orchestrator.log").write_text(
    "2026-12-04 21:02:11,204 INFO vram_orchestrator.api: API listening on http://127.0.0.1:9555\n"
    "2026-12-04 21:02:11,310 INFO vram_orchestrator.processes: Starting llama.cpp\n"
    "2026-12-04 21:06:40,118 INFO vram_orchestrator.scheduler: comfyui waits for 9.1 GB; unloading llama (idle)\n"
    "2026-12-04 21:06:43,902 INFO vram_orchestrator.orchestrator: Loading on ComfyUI granted\n"
)
(LOG_DIR_DEMO / "llama.log").write_text(
    "[2026-12-04 21:02:11] ===== starting: llama-server --models-dir models --models-preset llama-presets.ini\n"
    "[2026-12-04 21:02:12] 0.00.744.520 W srv  server_setup: security: no API key is set\n"
    "[2026-12-04 21:02:12] 0.00.779.628 I srv  server_on_li: listening on http://127.0.0.1:8081\n"
    "[2026-12-04 21:03:05] [vram-orchestrator] model loads are gated (Open WebUI filter)\n"
    "[2026-12-04 21:06:41] 0.04.29.112 I srv  unload: model Qwen3-30B-A3B-Q4_K_M unloaded\n"
)
(LOG_DIR_DEMO / "comfyui.log").write_text(
    "[2026-12-04 21:04:02] ===== starting: venv/bin/python main.py --listen 127.0.0.1 --port 8188\n"
    "[2026-12-04 21:04:09] To see the GUI go to: http://127.0.0.1:8188\n"
    "[2026-12-04 21:04:09] [vram-orchestrator] model loads are gated as service comfyui\n"
    "[2026-12-04 21:05:30] !!! Exception during processing !!! Allocation on device\n"
    "[2026-12-04 21:05:30] Traceback (most recent call last):\n"
    "[2026-12-04 21:05:30]   File \"execution.py\", line 496, in execute\n"
    "[2026-12-04 21:05:30]     output_data = get_output_data(obj, input_data_all)\n"
    "[2026-12-04 21:05:30] torch.OutOfMemoryError: Allocation on device (custom node outside the orchestrator)\n"
)
(LOG_DIR_DEMO / "openwebui.log").write_text(
    "[2026-12-04 21:02:14] ===== starting: uvx --python 3.11 open-webui@0.6.36 serve\n"
    + "".join(f"[2026-12-04 21:02:{s:02d}] WARNI [open_webui.env] CORS_ALLOW_ORIGIN IS SET TO '*'\n" for s in (20, 21, 22, 23))
    + "[2026-12-04 21:02:31] INFO:     Uvicorn running on http://127.0.0.1:8080\n"
)
ORCH.log_sources = lambda: logs_mod.sources(ORCH)
ORCH.read_logs = lambda reqs: logs_mod.read_logs(ORCH, reqs, demo)

counters = gc.GpuCounters(ORCH, command=["true"])
counters.captures = [COUNTERS]
counters.state = "ready"
counters.auto = True
ORCH.gpu_counters = counters

# Benchmarks: the real tools' settings, and a made-up result
from vram_orchestrator import polystrata_install  # noqa: E402
from vram_orchestrator import strata_presets as _sp  # noqa: E402
from vram_orchestrator.benchmarks.framework import suite as bench_suite  # noqa: E402
from vram_orchestrator.benchmarks.framework import types as bench_types  # noqa: E402
from vram_orchestrator.benchmarks.model_comparison import ModelComparison  # noqa: E402

_PROFILES = _sp.profiles_dir(next(s for s in CONFIG.services if s.kind == "polystrata"))
polystrata_install.find = lambda svc: polystrata_install.Install(_PROFILES, "python3", _PROFILES)  # no checkout in the demo
_BENCH_TOOLS = bench_suite.Suite(SimpleNamespace(config=CONFIG), None, demo / "benchmarks")
_BENCH_INFOS = _BENCH_TOOLS.infos()
_BENCH = bench_types.BenchState(
    "models", "20261204-193002", {s.key: s.default for s in _BENCH_INFOS[0].settings},
    time.mktime((2026, 12, 4, 19, 30, 2, 0, 0, -1)), bench_types.Phase.DONE, progress=1.0, seconds=1260,
    folder="state/benchmarks/models/20261204-193002",
    tables=[bench_types.Table("Models", ModelComparison.COLUMNS, [
        ["Qwen3-30B-A3B-Q4_K_M (llama.cpp)", "48.3", "1,210", "6.7", "41.9", "19", "10.6", "18.6", ""],
        ["gemma-3-12b-it-Q6_K (llama.cpp)", "31.5", "1,874", "4.3", "28.8", "9", "10.9", "2.1", ""],
        ["qwen3.8-flash-next-iq3_s (PolyStrata)", "52.8", "655", "12.4", "44.1", "41", "11.2", "47.5", ""],
        ["qwen4-35b-a3b-ud-iq4_xs (PolyStrata)", "131.4", "590", "13.8", "112.6", "24", "11.1", "17.9", ""]],
        note="Long prompt: about 8,000 tokens. Context: 32,768.")])
ORCH.benchmarks = lambda: _BENCH_INFOS
ORCH.benchmark_state = lambda: None
ORCH.benchmark_runs = lambda tool: [
    bench_types.RunInfo(_BENCH.run, _BENCH.started, _BENCH.phase, "All 4", _BENCH.seconds)
] if tool == _BENCH.tool else []
ORCH.benchmark_facts = _BENCH_TOOLS.facts
ORCH.benchmark_result = lambda tool, run: _BENCH

# ----- shooting ---------------------------------------------------------------------------------


def settle(widget=None, rounds: int = 6) -> None:
    for _ in range(rounds):
        app.processEvents()
        time.sleep(0.02)


def save(widget, name: str) -> None:
    settle()
    OUT.mkdir(parents=True, exist_ok=True)
    widget.grab().save(str(OUT / name))
    print("wrote", OUT / name)


def with_tooltip(base: QPixmap, html: str, at: QPoint) -> QPixmap:
    """A screenshot with a hover tooltip drawn over it (offscreen windows cannot be grabbed)."""
    tip = QLabel(html)
    tip.setStyleSheet("QLabel { background: #ffffe8; color: #202020; border: 1px solid #a0a0a0; padding: 5px; }")
    tip.adjustSize()
    pm = QPixmap(base)
    p = QPainter(pm)
    x = min(at.x(), pm.width() - tip.width() - 4)
    y = min(at.y(), pm.height() - tip.height() - 4)
    p.drawPixmap(QPoint(x, y), tip.grab())
    p.end()
    return pm


def shoot_tray() -> None:
    from vram_orchestrator import tray as tray_mod
    from vram_orchestrator import tray_icons  # noqa: E402

    t = tray_mod.Tray.__new__(tray_mod.Tray)  # the menu only, no tray icon or timers
    t.app, t.orch, t.config = app, ORCH, CONFIG
    from PySide6.QtWidgets import QMenu

    t.menu, t._submenus, t._speed_actions, t._settings, t._signature = QMenu(), [], {}, None, None
    t.rebuild_menu(status())
    settle()
    menu = t.menu.grab()
    pm = on_mock_desktop(menu, tray_icons.draw_icon(0.62, True, True).pixmap(64, 64))
    OUT.mkdir(parents=True, exist_ok=True)
    pm.save(str(OUT / "tray_menu.png"))
    print("wrote", OUT / "tray_menu.png")


def on_mock_desktop(menu: QPixmap, icon: QPixmap) -> QPixmap:
    """The tray menu as it opens: above the orchestrator's icon in a taskbar, on a bit of desktop."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QBrush, QFont, QLinearGradient, QPen, QRadialGradient

    bar_h, pad = 44, 18
    mw, mh = menu.width(), menu.height()
    w, h = max(mw + 300, 680), mh + bar_h + 70
    pm = QPixmap(w, h)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    # wallpaper, and a window behind the menu
    grad = QLinearGradient(0, 0, w, h)
    grad.setColorAt(0, QColor("#1d2b44"))
    grad.setColorAt(1, QColor("#2f5d62"))
    p.fillRect(0, 0, w, h, grad)
    glow = QRadialGradient(w * 0.25, h * 0.35, w * 0.45)
    glow.setColorAt(0, QColor(120, 170, 220, 70))
    glow.setColorAt(1, QColor(120, 170, 220, 0))
    p.fillRect(0, 0, w, h, glow)
    win = QRectF(28, 26, w * 0.52, h - bar_h - 70)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(0, 0, 0, 60))
    p.drawRoundedRect(win.translated(4, 6), 8, 8)
    p.setBrush(QColor("#f3f4f6"))
    p.drawRoundedRect(win, 8, 8)
    p.setBrush(QColor("#d9dde3"))
    p.drawRoundedRect(QRectF(win.left(), win.top(), win.width(), 30), 8, 8)
    p.drawRect(QRectF(win.left(), win.top() + 15, win.width(), 15))
    for i, c in enumerate(("#ff6159", "#ffbd2e", "#28c941")):
        p.setBrush(QColor(c))
        p.drawEllipse(QRectF(win.right() - 70 + i * 20, win.top() + 9, 12, 12))
    p.setBrush(QColor("#c9ced6"))
    for i in range(7):
        p.drawRoundedRect(QRectF(win.left() + 18, win.top() + 48 + i * 22, (win.width() - 36) * (0.9 - 0.08 * (i % 4)), 9), 4, 4)
    # taskbar
    bar = QRectF(0, h - bar_h, w, bar_h)
    p.setBrush(QColor(22, 24, 29, 235))
    p.drawRect(bar)
    p.setBrush(QColor("#3daee9"))
    p.drawEllipse(QRectF(12, bar.top() + 9, 26, 26))
    for i, c in enumerate(("#e8a33d", "#5a8dee", "#8bc34a")):
        p.setBrush(QColor(c))
        p.drawRoundedRect(QRectF(52 + i * 40, bar.top() + 9, 26, 26), 6, 6)
    p.setBrush(QColor(255, 255, 255, 40))
    p.drawRoundedRect(QRectF(46, bar.top() + 4, 38, 36), 5, 5)
    # system tray: the clock, a few generic icons, and ours (open, so highlighted)
    font = QFont(p.font())
    font.setPointSize(10)
    p.setFont(font)
    p.setPen(QColor("#e8eaed"))
    clock = QRectF(w - 70, bar.top(), 60, bar_h)
    p.drawText(clock, Qt.AlignCenter, "21:06\n12/04/26")
    x = clock.left() - 34
    p.setPen(QPen(QColor("#c8ccd2"), 2))
    p.setBrush(Qt.NoBrush)
    for kind in ("net", "vol"):
        r = QRectF(x, bar.top() + 13, 18, 18)
        if kind == "vol":
            p.drawPolygon([QPointF(r.left(), r.top() + 6), QPointF(r.left() + 5, r.top() + 6),
                           QPointF(r.left() + 10, r.top() + 1), QPointF(r.left() + 10, r.bottom() - 1),
                           QPointF(r.left() + 5, r.bottom() - 6), QPointF(r.left(), r.bottom() - 6)])
            p.drawArc(QRectF(r.left() + 6, r.top() + 4, 10, 10), -60 * 16, 120 * 16)
        else:
            for k in range(3):
                p.drawRect(QRectF(r.left() + k * 6, r.bottom() - 4 - k * 5, 4, 4 + k * 5))
        x -= 30
    ours = QRectF(x - 4, bar.top() + 6, 32, 32)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 55))
    p.drawRoundedRect(ours, 5, 5)
    p.drawPixmap(ours.adjusted(5, 5, -5, -5).toRect(), icon)
    # the menu, opening upwards from our icon
    mx = int(min(max(ours.center().x() - mw * 0.75, pad), w - mw - 6))
    my = int(bar.top() - mh - 4)
    p.setBrush(QColor(0, 0, 0, 90))
    p.drawRoundedRect(QRectF(mx + 3, my + 5, mw, mh), 4, 4)
    p.drawPixmap(mx, my, menu)
    p.end()
    return pm


def shoot_settings() -> None:
    from vram_orchestrator.settings_dialog import SettingsDialog

    dlg = SettingsDialog(CONFIG, ORCH)
    dlg.resize(1400, 900)
    dlg.show()
    tabs = dlg.findChild(QTabWidget)
    names = [tabs.tabText(i) for i in range(tabs.count())]

    def show(title):
        tabs.setCurrentIndex(names.index(title))
        settle()

    show("General")
    dlg.resize(1100, 800)
    save(dlg, "settings_general.png")
    show("Services")
    dlg.resize(1100, 860)  # room for the help area under the form
    dlg.services.list.setCurrentRow(1)  # llama.cpp, with its gate proxy
    save(dlg, "settings_services.png")
    dlg.services.list.setCurrentRow(0)  # without the gate's rows, so the dialog can be as small as before
    dlg.resize(1400, 900)

    for label in dlg.findChildren(QLabel):
        if label.text().startswith("File: "):
            label.setText("File: " + Path(label.text()[6:]).name)  # no paths from this machine
    show("llama.cpp presets")
    pt = dlg.llama_page.presets
    items = [pt.models.item(i) for i in range(pt.models.count())]
    target = next((it for it in items if "Qwen3-30B" in it.text()), None)
    if target is not None:
        pt.models.setCurrentItem(target)
    dlg.resize(1100, 650)
    save(dlg, "presets_llama.png")
    show("Strata presets")
    page = dlg.strata_page
    page.presets.models.setCurrentRow(1)
    save(dlg, "presets_strata.png")

    page.setCurrentWidget(page.models)
    tab = page.models

    def loaded() -> None:
        while tab.calls.busy():
            app.processEvents()
        settle()

    loaded()
    tab.folder.setPlaceholderText("~/ai/strata-models (from your configs)")  # no paths from this machine
    tab.select(str(QWEN4), "qwen4-35b-a3b-ud-iq4_xs")
    loaded()
    dlg.resize(1250, 760)
    save(dlg, "models_strata.png")
    dlg.resize(1100, 500)
    show("GPU processes")
    save(dlg, "gpu_processes.png")

    show("Logs")
    dlg.resize(1250, 560)
    dlg.logs_page.logs.select_source(logs_mod.ORCHESTRATOR)
    src = dlg.logs_page.logs.sources
    src.setCurrentRow([src.item(i).text() for i in range(src.count())].index("All logs"))
    save(dlg, "logs.png")

    dlg.logs_page.setCurrentWidget(dlg.logs_page.network)
    while dlg.logs_page.network.calls.busy():
        app.processEvents()
    dlg.logs_page.network.status.setText("as of 21:06:14")
    dlg.resize(1250, 900)
    save(dlg, "network_view.png")

    dlg.resize(1400, 900)
    show("Performance")
    perf = tabs.widget(names.index("Performance"))
    perf.setCurrentIndex(0)
    perf.requests.refresh()
    dlg.resize(1250, 640)
    save(dlg, "performance_requests.png")

    # Memory: where llama.cpp's VRAM and RAM go
    perf.setCurrentIndex(2)
    mem = perf.memory
    mem.service.setCurrentIndex(mem.service.findData("llama"))
    deadline = time.monotonic() + 5
    while mem.usage.topLevelItemCount() == 0 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    dlg.resize(1250, 900)
    mem.usage.topLevelItem(1).setExpanded(False)  # RAM closed: VRAM and Disk both show
    settle()
    save(dlg, "performance_memory.png")

    perf.setCurrentIndex(3)
    bench = perf.benchmarks
    deadline = time.monotonic() + 5
    while (bench.page() is None or not bench.page().tables.count()) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    bench.page().settings.header.click()
    dlg.resize(1250, 760)
    settle()
    save(dlg, "performance_benchmarks.png")

    # Timeline, profiler closed: a minute of ComfyUI and llama.cpp
    dlg.resize(1400, 900)
    perf.setCurrentIndex(1)
    tv = perf.timeline
    tv._window_changed(60.0)
    tv.pause.setChecked(True)
    tv.graph.paused_at = NOW
    settle()
    save(dlg, "timeline.png")  # with the Settings and Performance tabs

    # Hover: ComfyUI loading from disk while llama.cpp idles
    from vram_orchestrator.timeline_text import hover_html

    g = tv.graph
    ago = 35.5
    s = min(SAMPLES, key=lambda smp: abs(smp.t - (NOW - ago)))
    _, _, sids = g._data()
    plot, _, _ = g._layout(sids)
    x = plot.left() + (60 - ago) / 60 * plot.width()
    g._hover_x = x
    g.update()
    settle()
    html = hover_html(s, sids, NAMES, g.measure, ago, g.palette())
    pm = with_tooltip(g.grab(), html, QPoint(int(x) + 14, 20))
    g._hover_x = None
    pm.save(str(OUT / "timeline_hover.png"))
    print("wrote", OUT / "timeline_hover.png")

    # VRAM as the vertical axis
    tv.metric_box.setCurrentIndex(tv.metric_box.findData("vram"))
    settle()
    save(tv, "timeline_vram.png")

    # Profiler open: CUDA trace of the llama.cpp request, a kernel row opened, events on the lane
    tv.metric_box.setCurrentIndex(tv.metric_box.findData("gpu"))
    tv.profiler.header.click()
    settle()
    panel = tv.profiler
    panel.service.setCurrentIndex(panel.service.findData("llama"))
    panel.refresh()
    settle()
    kernels = panel.table.topLevelItem(0)
    for i in range(kernels.childCount()):
        if kernels.child(i).text(1) == "argmax_f32":
            row = kernels.child(i)
            row.setExpanded(True)
            if row.childCount() > 2:
                panel.table.setCurrentItem(row.child(2))
            break
    tv.graph.paused_at = NOW - 38
    tv._window_changed(15.0)
    tv.graph.paused_at = NOW - 38
    settle()
    save(tv, "timeline_profiler.png")

    # GPU counters as the vertical axis, around the ComfyUI request
    tv.profiler.header.click()
    settle()
    tv._refresh_measures()
    tv.metric_box.setCurrentIndex(tv.metric_box.findData("gc:tensor"))
    tv._window_changed(60.0)
    tv.graph.paused_at = NOW
    settle()
    save(tv, "timeline_counters.png")
    dlg.close()


if __name__ == "__main__":
    if TRAY_ONLY:
        shoot_tray()
    else:
        shoot_settings()
        import subprocess

        subprocess.run([sys.executable, __file__, "--tray"], check=True)  # the tray at full size
    print("demo files in", demo)
