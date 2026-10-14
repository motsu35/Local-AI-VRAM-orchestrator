"""Estimate the VRAM a GGUF model needs: weights + KV cache + compute overhead.

Only the metadata header is read; tensor data is never touched.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from functools import lru_cache

MiB = 1024**2

# Bytes per element for KV cache types (block size accounted for).
KV_TYPE_BYTES = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}

# Architectures whose non-attention layers default to recurrent every N layers
# (see llama.cpp src/models/qwen35.cpp and friends).
DEFAULT_FULL_ATTENTION_INTERVAL = {"qwen3next": 4, "qwen35": 4, "qwen35moe": 4, "qwen4exp": 4}

# Compute buffers, CUDA graphs, and output buffers. Replaced by measurements after the first load.
BASE_OVERHEAD = 600 * MiB

_SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_STRING, _ARRAY = 8, 9


class GGUFError(Exception):
    pass


def read_metadata(path: str) -> dict:
    """Read GGUF key/value metadata. Large arrays (tokenizer vocab) are skipped, not stored."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise GGUFError(f"{path}: not a GGUF file")
        (version,) = struct.unpack("<I", f.read(4))
        if version < 2:
            raise GGUFError(f"{path}: GGUF v{version} not supported")
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def read_string() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def read_value(vtype: int, keep: bool):
            if vtype in _SCALARS:
                fmt = _SCALARS[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vtype == _STRING:
                return read_string()
            if vtype == _ARRAY:
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype in _SCALARS and not keep:
                    f.seek(struct.calcsize(_SCALARS[etype]) * count, os.SEEK_CUR)
                    return None
                values = [read_value(etype, keep) for _ in range(count)]
                return values if keep else None
            raise GGUFError(f"{path}: unknown GGUF value type {vtype}")

        meta = {}
        for _ in range(n_kv):
            key = read_string()
            (vtype,) = struct.unpack("<I", f.read(4))
            # Per-layer arrays are needed; tokenizer arrays are huge and are not.
            keep = not key.startswith("tokenizer.")
            meta[key] = read_value(vtype, keep)
        return meta


@dataclass
class Estimate:
    weights: int
    kv_cache: int
    overhead: int

    @property
    def total(self) -> int:
        return self.weights + self.kv_cache + self.overhead


def model_files_size(path: str) -> int:
    """Size of a model, including the other shards of a split GGUF (name-00001-of-00003.gguf)."""
    base = os.path.basename(path)
    if "-00001-of-" not in base:
        return os.path.getsize(path)
    prefix, rest = base.split("-00001-of-", 1)
    count = int(rest.split(".", 1)[0])
    folder = os.path.dirname(path)
    return sum(
        os.path.getsize(os.path.join(folder, f"{prefix}-{i:05d}-of-{rest}")) for i in range(1, count + 1)
    )


def _per_layer(value, n_layer: int) -> list:
    if isinstance(value, list):
        return value
    return [value] * n_layer


def kv_cache_bytes(meta: dict, n_ctx: int, type_k: str = "f16", type_v: str = "f16") -> int:
    arch = meta.get("general.architecture", "")
    n_layer = int(meta.get(f"{arch}.block_count", 0))
    if n_layer == 0:
        return 0
    n_head = _per_layer(meta.get(f"{arch}.attention.head_count", 0), n_layer)
    n_head_kv = _per_layer(meta.get(f"{arch}.attention.head_count_kv", n_head), n_layer)
    n_embd = int(meta.get(f"{arch}.embedding_length", 0))
    first_heads = next((int(h) for h in n_head if h), 1)
    head_k = int(meta.get(f"{arch}.attention.key_length", n_embd // first_heads))
    head_v = int(meta.get(f"{arch}.attention.value_length", head_k))

    recurrent = meta.get(f"{arch}.attention.recurrent_layers")
    if isinstance(recurrent, list):
        is_recurrent = [bool(x) for x in recurrent]
    else:
        interval = meta.get(f"{arch}.full_attention_interval", DEFAULT_FULL_ATTENTION_INTERVAL.get(arch))
        is_recurrent = [bool(interval) and (i + 1) % int(interval) != 0 for i in range(n_layer)]

    bk = KV_TYPE_BYTES.get(type_k, 2.0)
    bv = KV_TYPE_BYTES.get(type_v, 2.0)
    total = 0.0
    for i in range(n_layer):
        if i < len(is_recurrent) and is_recurrent[i]:
            continue
        kv_heads = int(n_head_kv[i]) if i < len(n_head_kv) else 0
        total += n_ctx * kv_heads * (head_k * bk + head_v * bv)
    return int(total)


@lru_cache(maxsize=64)
def _cached_meta(path: str, mtime: float) -> dict:
    return read_metadata(path)


def estimate(path: str, n_ctx: int | None, type_k: str = "f16", type_v: str = "f16", mmproj: str | None = None) -> Estimate:
    meta = _cached_meta(path, os.path.getmtime(path))
    arch = meta.get("general.architecture", "")
    if not n_ctx:
        n_ctx = int(meta.get(f"{arch}.context_length", 4096))
    weights = model_files_size(path)
    if mmproj and os.path.exists(mmproj):
        weights += os.path.getsize(mmproj)
    kv = kv_cache_bytes(meta, n_ctx, type_k, type_v)
    overhead = BASE_OVERHEAD + weights // 20
    return Estimate(weights=weights, kv_cache=kv, overhead=overhead)
