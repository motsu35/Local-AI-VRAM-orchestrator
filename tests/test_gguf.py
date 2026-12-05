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


def write_gguf_tensors(path, kvs, tensors, align=32):
    """GGUF v3 with tensor infos and (zeroed) data: tensors are (name, shape, ggml type id, nbytes)."""
    infos, offset = b"", 0
    for name, shape, ttype, nbytes in tensors:
        infos += _s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        infos += struct.pack("<IQ", ttype, offset)
        offset += -(-nbytes // align) * align
    body = b"".join(_s(k) + struct.pack("<I", t) + v for k, t, v in kvs)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + body + infos
    head += b"\0" * (-len(head) % align)
    path.write_bytes(head + b"\0" * offset)


def test_read_header_types_sizes_and_summarised_arrays(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf, "KEEP_ARRAY", 4)
    p = tmp_path / "t.gguf"
    write_gguf_tensors(p, [
        string("general.architecture", "llama"),
        u32("general.file_type", 15),
        string("tokenizer.chat_template", "{{ messages }}"),
        str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(20)]),
        u32_array("llama.attention.head_count_kv", [8, 8, 8]),
        u32("after.arrays", 7),  # the skipped array must leave the reader in the right place
    ], [
        ("token_embd.weight", (64, 10), 12, 360),
        ("blk.0.attn_q.weight", (64, 64), 12, 2304),
        ("blk.0.attn_norm.weight", (64,), 0, 256),
        ("blk.1.attn_q.weight", (64, 64), 14, 3360),
        ("blk.1.attn_norm.weight", (64,), 0, 256),
        ("odd.weight", (32,), 99, 10),
    ])
    h = gguf.read_header(str(p))
    tokens = h.metadata["tokenizer.ggml.tokens"]
    assert isinstance(tokens, gguf.ArrayInfo) and tokens.count == 20 and tokens.head[:2] == ["t0", "t1"]
    assert h.metadata["llama.attention.head_count_kv"] == [8, 8, 8]
    assert h.metadata["after.arrays"] == 7 and h.metadata["tokenizer.chat_template"] == "{{ messages }}"
    assert [t.type for t in h.tensors] == ["Q4_K", "Q4_K", "F32", "Q6_K", "F32", "type 99"]
    # Sizes come from the offsets (padded to the alignment); the last one runs to the end of the file.
    assert [t.nbytes for t in h.tensors] == [384, 2304, 256, 3360, 256, 32]
    assert h.tensors[1].n_elements == 4096
    assert gguf.tensor_types(h.tensors)["F32"] == (2, 128, 512)
    assert gguf.tensor_roles(h.tensors)["blk.#.attn_q.weight"] == {"Q4_K": 1, "Q6_K": 1}
    # read_metadata still drops tokenizer arrays and keeps per-layer ones.
    meta = gguf.read_metadata(str(p))
    assert meta["tokenizer.ggml.tokens"] is None and meta["llama.attention.head_count_kv"] == [8, 8, 8]


def test_read_header_joins_split_shards(tmp_path):
    first = tmp_path / "m-00001-of-00002.gguf"
    write_gguf_tensors(first, [string("general.architecture", "llama")], [("a.weight", (4,), 0, 16)])
    write_gguf_tensors(tmp_path / "m-00002-of-00002.gguf", [u32("split.no", 1)], [("b.weight", (4,), 1, 8)])
    h = gguf.read_header(str(first))
    assert len(h.paths) == 2 and [t.name for t in h.tensors] == ["a.weight", "b.weight"]
    assert h.metadata["general.architecture"] == "llama" and "split.no" not in h.metadata


def test_header_paths_are_text_whatever_it_is_given(tmp_path):
    from pathlib import Path

    from vram_orchestrator import gguf

    write_gguf(tmp_path / "m.gguf", [])
    for given in (tmp_path / "m.gguf", str(tmp_path / "m.gguf")):
        assert gguf.header(given).paths == [str(tmp_path / "m.gguf")]
    assert isinstance(gguf.header(Path(tmp_path / "m.gguf")).paths[0], str)
