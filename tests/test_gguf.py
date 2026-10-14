import struct

from vram_orchestrator import gguf

MiB = 1024**2


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path, kvs: list[tuple[str, int, bytes]]):
    """Minimal GGUF v3 writer: header + metadata, no tensors."""
    body = b"".join(_s(k) + struct.pack("<I", t) + v for k, t, v in kvs)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + body)


def u32(key, v):
    return (key, 4, struct.pack("<I", v))


def string(key, v):
    return (key, 8, _s(v))


def u32_array(key, values):
    return (key, 9, struct.pack("<IQ", 4, len(values)) + b"".join(struct.pack("<I", v) for v in values))


def str_array(key, values):
    return (key, 9, struct.pack("<IQ", 8, len(values)) + b"".join(_s(v) for v in values))


def test_dense_model_kv(tmp_path):
    p = tmp_path / "m.gguf"
    write_gguf(p, [
        string("general.architecture", "llama"),
        u32("llama.block_count", 32),
        u32("llama.embedding_length", 4096),
        u32("llama.attention.head_count", 32),
        u32("llama.attention.head_count_kv", 8),
        str_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
    ])
    meta = gguf.read_metadata(str(p))
    assert "tokenizer.ggml.tokens" in meta and meta["tokenizer.ggml.tokens"] is None
    # Llama-3-8B shape: 32 layers * 8 kv heads * 128 dim * (K+V) * f16 = 128 KiB per token.
    assert gguf.kv_cache_bytes(meta, 8192) == 8192 * 128 * 1024
    assert gguf.kv_cache_bytes(meta, 8192, "q8_0", "q8_0") == int(8192 * 32 * 8 * 128 * 2 * 34 / 32)


def test_hybrid_interval_and_per_layer_heads(tmp_path):
    p = tmp_path / "h.gguf"
    write_gguf(p, [
        string("general.architecture", "qwen35"),
        u32("qwen35.block_count", 8),
        u32("qwen35.embedding_length", 1024),
        u32("qwen35.attention.head_count", 8),
        u32("qwen35.attention.head_count_kv", 2),
        u32("qwen35.attention.key_length", 128),
        u32("qwen35.attention.value_length", 128),
    ])
    meta = gguf.read_metadata(str(p))
    # Default interval 4 -> layers 3 and 7 use attention.
    assert gguf.kv_cache_bytes(meta, 1024) == 2 * 1024 * 2 * 256 * 2

    p2 = tmp_path / "arr.gguf"
    write_gguf(p2, [
        string("general.architecture", "nemotron_h"),
        u32("nemotron_h.block_count", 4),
        u32("nemotron_h.embedding_length", 512),
        u32_array("nemotron_h.attention.head_count", [4, 4, 4, 4]),
        u32_array("nemotron_h.attention.head_count_kv", [0, 2, 0, 2]),
        u32("nemotron_h.attention.key_length", 64),
    ])
    meta2 = gguf.read_metadata(str(p2))
    assert gguf.kv_cache_bytes(meta2, 100) == 2 * 100 * 2 * (64 * 2 + 64 * 2)


def test_estimate_includes_split_shards(tmp_path):
    first = tmp_path / "big-00001-of-00002.gguf"
    write_gguf(first, [string("general.architecture", "llama"), u32("llama.block_count", 0)])
    (tmp_path / "big-00002-of-00002.gguf").write_bytes(b"\0" * 5000)
    est = gguf.estimate(str(first), 4096)
    assert est.weights == first.stat().st_size + 5000
    assert est.kv_cache == 0
