"""Model files for the tests: GGUFs with a real header and any size of tensors (the data is a hole in the
file, so gigabytes take no room), and a PolyStrata checkout whose tools are small stand-ins."""

import json
import struct
import sys
from pathlib import Path

from vram_orchestrator.config import Config, ServiceConfig
from vram_orchestrator.estimate import Machine

GiB = 1024**3
MiB = 1024**2
# A machine for the estimates, the same wherever the tests run.
CARD = Machine(vram=12 * GiB, vram_others=1 * GiB, ram=64 * GiB, ram_others=14 * GiB, cores=12, threads=24)


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _kv(key: str, value) -> bytes:
    if isinstance(value, str):
        return _s(key) + struct.pack("<I", 8) + _s(value)
    if isinstance(value, float):
        return _s(key) + struct.pack("<If", 6, value)
    return _s(key) + struct.pack("<II", 4, value)


def write_gguf(path: Path, meta: dict, tensors: list[tuple[str, int]] = ()) -> Path:
    """A GGUF with this metadata and these tensors (name, bytes: a multiple of 32)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(_kv(k, v) for k, v in meta.items())
    offset = 0
    for name, size in tensors:
        head += _s(name) + struct.pack("<IQIQ", 1, size, 24, offset)  # one dimension, type I8
        offset += size
    start = -(-len(head) // 32) * 32
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(head)
        f.truncate(start + offset)
    return path


def model(path: Path, arch: str = "qwen35moe", layers: int = 4, experts: int = 0, dense: int = 32 * MiB,
          context: int = 131072, **meta) -> Path:
    """A model with `experts` bytes of routed experts and `dense` bytes of other weights, in `layers` equal
    layers. Its KV cache takes 8 KB per token and layer in f16."""
    tensors = [("token_embd.weight", 32 * MiB), ("output.weight", 32 * MiB)]
    for i in range(layers):
        tensors.append((f"blk.{i}.attn_q.weight", dense // layers // 32 * 32))
        if experts:
            tensors.append((f"blk.{i}.ffn_up_exps.weight", experts // layers // 32 * 32))
    keys = {"block_count": layers, "context_length": context, "embedding_length": 2048, "attention.head_count": 8,
            "attention.head_count_kv": 8, "attention.key_length": 256, "attention.value_length": 256,
            "full_attention_interval": 1}
    if experts:
        keys["expert_count"] = 64
    return write_gguf(path, {"general.architecture": arch, "general.file_type": 15,
                             **{f"{arch}.{k}": v for k, v in keys.items()}, **meta}, tensors)


def mmproj(path: Path) -> Path:
    return write_gguf(path, {"general.architecture": "clip"}, [("v.blk.0.weight", 32 * MiB)])


# ----- a PolyStrata checkout --------------------------------------------------------------------------

_TOOLS = {
    "strata_inspect.py": """
import sys
if "refused" in sys.argv[1]:
    print("Strata: not a model it runs"); sys.exit(2)
print("Strata: it runs it")
""",
    "strata_tokenizer.py": """
import pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]) / "tokenizer"
out.mkdir(parents=True)
(out / "chat_template.jinja").write_text("new"); (out / "vocab.json").write_text("{}")
print("tokenizer/: vocab 1")
""",
    "iq_pack.py": """
import pathlib, subprocess, sys
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
if "ordinary" in sys.argv[sys.argv.index("--gguf") + 1] and "--compat-bf16" not in sys.argv:
    print("blk.0.x is Q8_0, but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)"); sys.exit(1)
for name in ("index.txt", "dense.bin", "native_experts.txt"):
    (out / name).write_text("new")
subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("strata_tokenizer.py")), "--out", str(out)], check=True)
""",
}


class PolyStrata:
    """A checkout in `root`/polystrata and a models folder in `root`/models."""

    def __init__(self, root: Path):
        self.root = root / "polystrata"
        self.models = root / "models"
        self.models.mkdir(parents=True)
        for name, text in _TOOLS.items():
            self._write(self.root / "tools" / name, text)
        self._write(self.root / "serve" / "runconfig.py", "EDITABLE = ()\n")
        for exe in ("engine/strata", "engine/strata-vision", "engine-poly/strata-poly", "engine-poly/strata-vision"):
            self._write(self.root / exe, "#!/bin/sh\n").chmod(0o755)

    @staticmethod
    def _write(path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def pack(self, folder: Path, native: bool = False) -> Path:
        self._write(folder / "tokenizer" / "vocab.json", "{}")
        for name in ("index.txt", "dense.bin", "native_experts.txt") if native else ():
            self._write(folder / name, "old")
        return folder

    def profile(self, name: str, weights: Path, pack: Path, vision: Path | None = None, native: bool = False,
                args: tuple[str, ...] = ("--max-context", "32768")) -> Path:
        engine = "engine/strata" if native else "engine-poly/strata-poly"
        own = ["--pack", str(pack), "--native", str(weights)] if native else \
            ["--model", str(weights), "--expert-profile", str(pack / "expert-profile.txt")]
        cfg = {"exe": str(self.root / engine), "args": [*own, *args], "cwd": str(self.root),
               "tokenizer": str(pack / "tokenizer"), "model_name": name, "args_written": own}
        if vision is not None:
            cfg["vision"] = {"exe": str(self.root / "engine" / "strata-vision"), "mmproj": str(vision),
                             "model": str(weights), "gpu": False}
        return self._write(self.root / f"strata-{name}.json", json.dumps(cfg, indent=1))

    def config(self, start: str, **general) -> Config:
        cfg = Config(services=[ServiceConfig(
            "poly", "PolyStrata", "polystrata",
            f"{sys.executable} serve/server.py --config {self.root / f'strata-{start}.json'}", url="http://127.0.0.1:1")])
        cfg.general.__dict__.update(general)
        return cfg


def llama_config(models: Path, presets: Path) -> Config:
    return Config(services=[ServiceConfig("llama", "llama.cpp", "llamacpp",
                                          f"llama-server --models-dir {models} --models-preset {presets}",
                                          url="http://127.0.0.1:1")])


def tree(folder: Path) -> list[str]:
    """Every file below `folder`, relative to it."""
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
