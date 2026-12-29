# SPDX-License-Identifier: Apache-2.0
"""Tests for Hy4-flash CompressedIndexCache compact group storage."""

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import CacheList, KVCache

from omlx.cache.type_registry import CacheTypeRegistry
from omlx.patches.hy_v4 import apply_patch
from omlx.patches.hy_v4.config import ModelConfig
from omlx.patches.hy_v4.index_cache import (
    BatchCompressedIndexCache,
    CompressedIndexCache,
)
from omlx.patches.hy_v4.model import Model


def _flash_cfg():
    return {
        "model_type": "hy_v4_flash",
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "routed_expert_hidden_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "swa_num_attention_heads": 4,
            "q_lora_rank": 32,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "swa_qk_nope_head_dim": 16,
            "swa_qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "swa_v_head_dim": 16,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "hc_mult": 2,
            "sliding_window": 128,
            "index_topk": 16,
            "compressed_indexer_compress_ratio": 4,
            "compressed_indexer_num_attention_heads": 4,
            "compressed_indexer_head_dim": 16,
            "engram_layer_ids": [],
            "layer_types": [
                "deepseek_sparse_attention",
                "deepseek_sparse_attention",
                "sliding_attention",
                "sliding_attention",
            ],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        },
    }


def _plain_cache(lm):
    caches = []
    for c in lm.make_cache():
        if isinstance(c, CacheList):
            caches.append(CacheList(*(KVCache() for _ in c.caches)))
        else:
            caches.append(c)
    return caches


def test_compact_indexer_matches_kvcache_across_prefill_decode_and_trim():
    apply_patch()
    mx.random.seed(0)
    lm = Model(ModelConfig.from_dict(_flash_cfg())).language_model
    lm.eval()

    compact = lm.make_cache()
    plain = _plain_cache(lm)
    assert isinstance(compact[0].caches[1], CompressedIndexCache)

    # Mixed chunk sizes cross group boundaries (ratio=4) and exceed index_topk (16).
    tokens = mx.array([[(i * 7 + 3) % 128 for i in range(40)]], dtype=mx.int32)
    for start, end in ((0, 3), (3, 9), (9, 10), (10, 25)):
        c_out = lm(tokens[:, start:end], cache=compact).logits
        p_out = lm(tokens[:, start:end], cache=plain).logits
        mx.eval(c_out, p_out)
        assert mx.allclose(c_out, p_out, atol=1e-4, rtol=1e-4).item()

    # Single-token decode.
    for pos in range(25, 34):
        c_out = lm(tokens[:, pos : pos + 1], cache=compact).logits
        p_out = lm(tokens[:, pos : pos + 1], cache=plain).logits
        mx.eval(c_out, p_out)
        assert mx.allclose(c_out, p_out, atol=1e-4, rtol=1e-4).item()

    # Trim across a closed group boundary (34 -> 29 reopens group [28..31]) and re-decode.
    for c in compact:
        assert c.trim(5) == 5
    for c in plain:
        assert c.trim(5) == 5
    for pos in range(29, 38):
        c_out = lm(tokens[:, pos : pos + 1], cache=compact).logits
        p_out = lm(tokens[:, pos : pos + 1], cache=plain).logits
        mx.eval(c_out, p_out)
        assert mx.allclose(c_out, p_out, atol=1e-4, rtol=1e-4).item()


def test_compact_index_cache_trim_is_atomic_past_tail_limit():
    cache = CompressedIndexCache(ratio=4, tail_limit=16, tail_slack=4)
    tokens = mx.random.normal((1, 40, 16)).astype(mx.bfloat16)
    closed = mx.random.normal((1, 10, 16)).astype(mx.bfloat16)
    cache.append(tokens, closed)
    assert cache.offset == 40
    assert cache.num_groups == 10
    assert cache.tail_len == 16

    assert cache.trim(20) == 0
    assert (cache.offset, cache.num_groups, cache.tail_len) == (40, 10, 16)
    assert cache.trim(6) == 6
    assert (cache.offset, cache.num_groups, cache.tail_len) == (34, 8, 10)


def test_compact_index_cache_merge_extract_and_batch_parity():
    apply_patch()
    mx.random.seed(1)
    lm = Model(ModelConfig.from_dict(_flash_cfg())).language_model
    lm.eval()

    seq_a = mx.array([[(i * 5 + 1) % 128 for i in range(34)]], dtype=mx.int32)
    seq_b = mx.array([[(i * 9 + 2) % 128 for i in range(26)]], dtype=mx.int32)
    pa, pb = 26, 18

    ca = lm.make_cache()
    cb = lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ca).logits)
    mx.eval(lm(seq_b[:, :pb], cache=cb).logits)

    merged = [a.merge([a, b]) for a, b in zip(ca, cb)]
    assert isinstance(merged[0].caches[1], BatchCompressedIndexCache)

    # Decode 6 steps batched, compare against separate single runs.
    out_a, out_b = [], []
    for step in range(6):
        nxt = mx.array([[int(seq_a[0, pa + step].item())], [int(seq_b[0, pb + step].item())]], dtype=mx.int32)
        logits = lm(nxt, cache=merged).logits
        out_a.append(np.array(logits[0, -1]))
        out_b.append(np.array(logits[1, -1]))

    ref_a = lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ref_a).logits)
    for step in range(6):
        got = np.array(lm(seq_a[:, pa + step : pa + step + 1], cache=ref_a).logits[0, -1])
        np.testing.assert_allclose(out_a[step], got, atol=2e-4)

    ref_b = lm.make_cache()
    mx.eval(lm(seq_b[:, :pb], cache=ref_b).logits)
    for step in range(6):
        got = np.array(lm(seq_b[:, pb + step : pb + step + 1], cache=ref_b).logits[0, -1])
        np.testing.assert_allclose(out_b[step], got, atol=2e-4)

    ext_b = merged[0].caches[1].extract(1)
    assert isinstance(ext_b, CompressedIndexCache)
    assert ext_b.offset == pb + 6
    assert ext_b.num_groups == (pb + 6) // 4


def test_compact_index_cache_handler_round_trip():
    apply_patch()
    cache = CompressedIndexCache(ratio=4, tail_limit=16, tail_slack=4)
    tokens = mx.random.normal((1, 25, 16)).astype(mx.bfloat16)
    closed = mx.random.normal((1, 6, 16)).astype(mx.bfloat16)
    cache.append(tokens, closed)
    mx.eval(cache.keys, cache.values)

    handler = CacheTypeRegistry.get_handler_for_object(cache)
    assert handler.supports_block_slicing
    raw_state = handler.serialize_state(cache)
    meta_state = handler.serialize_meta_state(cache)
    restored = handler.deserialize_state(raw_state, meta_state)
    assert isinstance(restored, CompressedIndexCache)
    assert restored.meta_state == cache.meta_state
    assert mx.array_equal(restored.values, cache.values).item()
    assert mx.array_equal(restored.keys, cache.keys).item()

    # Block slicing and concatenation across aligned + partial tail block.
    full = handler.extract_state(cache)
    b0 = handler.slice_state(full, 0, 16)
    b1 = handler.slice_state(full, 16, 25)
    assert b0 is not None and b1 is not None
    assert handler.get_seq_len(b0) == 16
    assert handler.get_seq_len(b1) == 9
    # Prefix-only restore (aligned block) ignores stale full-cache meta_state.
    p_restored = handler.reconstruct_cache(b0, meta_state)
    assert (p_restored.offset, p_restored.num_groups, p_restored.tail_len) == (16, 4, 0)
    assert mx.array_equal(p_restored.values, cache.values[:, :, :4, :]).item()
    # Full concat restores exact offset and trailing tokens.
    cat = handler.concatenate_states([b0, b1])
    c_restored = handler.reconstruct_cache(cat, meta_state)
    assert (c_restored.offset, c_restored.num_groups) == (25, 6)
    assert c_restored.tail_len % 4 == 1
    assert mx.array_equal(c_restored.values, cache.values).item()
    # Dummy 1D placeholder tensor from safetensors is treated as empty.
    placeholder = handler.deserialize_state((mx.zeros((1,)), mx.zeros((1,))), meta_state)
    assert (placeholder.offset, placeholder.num_groups, placeholder.tail_len) == (0, 0, 0)


def test_compact_index_cache_singleton_passthrough():
    cache = CompressedIndexCache(ratio=4, tail_limit=16, tail_slack=4)
    tokens = mx.random.normal((1, 8, 16)).astype(mx.bfloat16)
    closed = mx.random.normal((1, 2, 16)).astype(mx.bfloat16)
    cache.append(tokens, closed)
    assert hasattr(cache, "filter") and hasattr(cache, "extract")
    assert cache.extract(0) is cache
    cache.filter([0])
    assert cache.offset == 8
    cache.filter([])
    assert cache.offset == 0 and cache.values is None and cache.keys is None


def test_batch_compact_index_cache_extend_and_long_right_pad():
    # 1. extend() keeps shorter sequence tail right-aligned at tail_len - 1.
    long_c = CompressedIndexCache(ratio=4, tail_limit=16, tail_slack=4)
    short_c = CompressedIndexCache(ratio=4, tail_limit=16, tail_slack=4)
    tok_long = mx.arange(40, dtype=mx.float32).reshape(1, 40, 1).astype(mx.bfloat16)
    tok_short = (mx.arange(10, dtype=mx.float32) + 100.0).reshape(1, 10, 1).astype(mx.bfloat16)
    long_c.append(tok_long, mx.zeros((1, 10, 1), dtype=mx.bfloat16))
    short_c.append(tok_short, mx.zeros((1, 2, 1), dtype=mx.bfloat16))
    b_long = BatchCompressedIndexCache.merge([long_c])
    b_short = BatchCompressedIndexCache.merge([short_c])
    b_long.extend(b_short)
    tail3 = b_long.tail_keys(3)
    assert mx.array_equal(tail3[0, :, 0], mx.array([37, 38, 39], dtype=mx.bfloat16)).item()
    assert mx.array_equal(tail3[1, :, 0], mx.array([107, 108, 109], dtype=mx.bfloat16)).item()

    # 2. Right-padded prefill with right_padding > tail_limit preserves short row tail.
    batch = BatchCompressedIndexCache([0, 0], ratio=4, tail_limit=16, tail_slack=4)
    batch.prepare(right_padding=[0, 26])
    r0 = mx.arange(32, dtype=mx.float32).reshape(1, 32, 1).astype(mx.bfloat16)
    r1_real = (mx.arange(6, dtype=mx.float32) + 200.0).reshape(1, 6, 1).astype(mx.bfloat16)
    r1 = mx.concatenate([r1_real, mx.zeros((1, 26, 1), dtype=mx.bfloat16)], axis=1)
    toks = mx.concatenate([r0, r1], axis=0)
    batch.append(toks, None, None)
    batch.finalize()
    assert batch.tail_len == 16
    t3 = batch.tail_keys(3)
    assert mx.array_equal(t3[0, :, 0], mx.array([29, 30, 31], dtype=mx.bfloat16)).item()
    assert mx.array_equal(t3[1, :, 0], mx.array([203, 204, 205], dtype=mx.bfloat16)).item()

    # 3. scheduler late-join calls to_batch([0]) on non-empty singletons.
    b_join = long_c.to_batch([0])
    assert b_join.size() == 40


def test_compact_index_cache_memory_savings():
    compact = CompressedIndexCache(ratio=4, tail_limit=512)
    plain = KVCache()
    length = 8192
    tokens = mx.zeros((1, length, 128), dtype=mx.bfloat16)
    closed = mx.zeros((1, length // 4, 128), dtype=mx.bfloat16)
    compact.append(tokens, closed)
    plain.update_and_fetch(tokens[:, None], tokens[:, None])
    mx.eval(compact.values, compact.keys, plain.keys, plain.values)
    # 8192 tokens: compact holds 2048 groups + 512 tail = 640 KiB vs 4096 KiB (>6x smaller).
    assert compact.nbytes * 6 < plain.nbytes
