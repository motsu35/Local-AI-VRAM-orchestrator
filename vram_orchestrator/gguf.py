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


@dataclass
class ArrayInfo:
    """A metadata array too long to keep (tokenizer vocab): its element type, length and first values."""

    type: str
    count: int
    head: list


_VALUE_TYPE_NAMES = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32", 6: "float32", 7: "bool",
    8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64",
}
ARRAY_HEAD = 8


def _read_kv(f, path: str, n_kv: int, summarize, enough=None) -> dict:
    """Read n_kv key/value pairs at f. Arrays for which summarize(key, count) is true come back
    as ArrayInfo (the rest of them is skipped, not stored). `enough(meta)`: stop once it is true."""

    def read_string() -> str:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", errors="replace")

    def skip_values(etype: int, count: int) -> None:
        if etype in _SCALARS:
            f.seek(struct.calcsize(_SCALARS[etype]) * count, os.SEEK_CUR)
        elif etype == _STRING:
            for _ in range(count):
                (n,) = struct.unpack("<Q", f.read(8))
                f.seek(n, os.SEEK_CUR)
        else:
            for _ in range(count):
                read_value(etype, "")

    def read_value(vtype: int, key: str):
        if vtype in _SCALARS:
            fmt = _SCALARS[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vtype == _STRING:
            return read_string()
        if vtype == _ARRAY:
            etype, count = struct.unpack("<IQ", f.read(12))
            if key and summarize(key, count):
                head = [read_value(etype, "") for _ in range(min(count, ARRAY_HEAD))]
                skip_values(etype, count - len(head))
                return ArrayInfo(_VALUE_TYPE_NAMES.get(etype, str(etype)), count, head)
            return [read_value(etype, "") for _ in range(count)]
        raise GGUFError(f"{path}: unknown GGUF value type {vtype}")

    meta = {}
    for _ in range(n_kv):
        key = read_string()
        (vtype,) = struct.unpack("<I", f.read(4))
        meta[key] = read_value(vtype, key)
        if enough is not None and enough(meta):
            break
    return meta


def _open_header(f, path: str) -> tuple[int, int, int]:
    if f.read(4) != b"GGUF":
        raise GGUFError(f"{path}: not a GGUF file")
    (version,) = struct.unpack("<I", f.read(4))
    if version < 2:
        raise GGUFError(f"{path}: GGUF v{version} not supported")
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    return version, n_tensors, n_kv


def read_metadata(path: str) -> dict:
    """Read GGUF key/value metadata. Large arrays (tokenizer vocab) are skipped, not stored."""
    with open(path, "rb") as f:
        _version, _n_tensors, n_kv = _open_header(f, path)
        # Per-layer arrays are needed; tokenizer arrays are huge and are not.
        meta = _read_kv(f, path, n_kv, lambda key, _count: key.startswith("tokenizer."))
    return {k: None if isinstance(v, ArrayInfo) else v for k, v in meta.items()}


@lru_cache(maxsize=512)
def _identity(path: str, mtime: float) -> tuple[str, int | None]:
    with open(path, "rb") as f:
        _version, _n_tensors, n_kv = _open_header(f, path)
        # Both keys stand before the tokenizer, whose arrays take most of the time to get past.
        meta = _read_kv(f, path, n_kv, lambda key, _count: key.startswith("tokenizer."),
                        lambda m: {"general.architecture", "general.file_type"} <= m.keys()
                        or any(k.startswith("tokenizer.") for k in m))
    return str(meta.get("general.architecture", "")), meta.get("general.file_type")


def identity(path: str | os.PathLike) -> tuple[str, int | None]:
    """(architecture, general.file_type) of a GGUF: quick enough to ask of every file in a folder."""
    path = os.fspath(path)
    try:
        return _identity(path, os.path.getmtime(path))
    except struct.error:
        raise GGUFError(f"{path}: the file ends inside its header") from None


# ----- full header (Settings -> Model info) -------------------------------------------------

# ggml_type ids (ggml/include/ggml.h).
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
    23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3",
}

# general.file_type (llama_ftype in llama.cpp include/llama.h).
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M",
    18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S",
    25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M",
    32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0",
    42: "F8_E4M3",
}

# Metadata arrays longer than this are summarised (no per-layer array comes near it).
KEEP_ARRAY = 4096


@dataclass
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type: str
    nbytes: int  # on disk, alignment padding included
    offset: int = 0  # where its data starts in `file`
    file: str = ""  # the file (the shard) it is in

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class Header:
    """What a GGUF holds besides its tensor data. For a split model: every shard's tensors,
    the first shard's metadata."""

    paths: list[str]
    version: int
    metadata: dict
    tensors: list[TensorInfo]
    file_size: int


def _read_one(path: str) -> tuple[int, dict, list[TensorInfo]]:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        version, n_tensors, n_kv = _open_header(f, path)
        meta = _read_kv(f, path, n_kv, lambda _key, count: count > KEEP_ARRAY)
        raw = []
        for _ in range(n_tensors):
            (n,) = struct.unpack("<Q", f.read(8))
            name = f.read(n).decode("utf-8", errors="replace")
            (n_dims,) = struct.unpack("<I", f.read(4))
            shape = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            raw.append((name, shape, ttype, offset))
        align = int(meta.get("general.alignment", 32) or 32)
        data_start = -(-f.tell() // align) * align
    # Sizes from the gaps between offsets: right for every type, known to this table or not.
    ends = sorted({o for *_, o in raw} | {size - data_start})
    next_offset = {o: ends[i + 1] for i, o in enumerate(ends[:-1])}
    tensors = [
        TensorInfo(name, tuple(shape), GGML_TYPES.get(t, f"type {t}"), next_offset.get(o, 0) - o, data_start + o, path)
        for name, shape, t, o in raw
    ]
    return version, meta, tensors


def shard_paths(path: str) -> list[str]:
    """Every shard of a split GGUF (name-00001-of-00003.gguf) that is on disk; else [path]."""
    base = os.path.basename(path)
    if "-00001-of-" not in base:
        return [path]
    prefix, rest = base.split("-00001-of-", 1)
    count = int(rest.split(".", 1)[0])
    folder = os.path.dirname(path)
    shards = [os.path.join(folder, f"{prefix}-{i:05d}-of-{rest}") for i in range(1, count + 1)]
    return [p for p in shards if os.path.exists(p)]


def read_header(path: str) -> Header:
    paths = shard_paths(path)
    version, meta, tensors = _read_one(paths[0])
    for shard in paths[1:]:
        tensors += _read_one(shard)[2]
    return Header(paths, version, meta, tensors, sum(os.path.getsize(p) for p in paths))


@lru_cache(maxsize=16)
def _cached_header(path: str, mtime: float) -> Header:
    return read_header(path)


def header(path: str | os.PathLike) -> Header:
    """read_header, remembered until the file changes. Its paths are always str, whatever `path`
    is (a Path arrives as a Path over the control API)."""
    path = os.fspath(path)
    return _cached_header(path, os.path.getmtime(path))


def tensor_types(tensors: list[TensorInfo]) -> dict[str, tuple[int, int, int]]:
    """type -> (tensors, elements, bytes), largest share first."""
    out: dict[str, list[int]] = {}
    for t in tensors:
        row = out.setdefault(t.type, [0, 0, 0])
        row[0] += 1
        row[1] += t.n_elements
        row[2] += t.nbytes
    return {k: tuple(v) for k, v in sorted(out.items(), key=lambda kv: -kv[1][2])}


def tensor_roles(tensors: list[TensorInfo]) -> dict[str, dict[str, int]]:
    """Tensor name with its layer number replaced by '#' (blk.#.attn_q.weight) -> type -> count,
    in file order: shows which types each kind of layer tensor got."""
    out: dict[str, dict[str, int]] = {}
    for t in tensors:
        parts = t.name.split(".")
        if len(parts) > 2 and parts[0] == "blk" and parts[1].isdigit():
            parts[1] = "#"
        types = out.setdefault(".".join(parts), {})
        types[t.type] = types.get(t.type, 0) + 1
    return out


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


def metadata(path: str | os.PathLike) -> dict:
    """A file's metadata, without its tensors (kept until the file changes). As read_metadata()."""
    return _cached_meta(str(path), os.path.getmtime(path))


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
