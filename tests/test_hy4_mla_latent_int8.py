# SPDX-License-Identifier: Apache-2.0
"""Tests for opt-in Hy4 MLA latent INT8 cache."""

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from omlx.cache.type_registry import CacheTypeRegistry
from omlx.patches.hy_v4 import apply_patch
from omlx.patches.hy_v4.config import ModelConfig
from omlx.patches.hy_v4.latent_cache import MLALatentInt8Cache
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


def test_mla_latent_int8_cache_default_off_and_opt_in():
    apply_patch()
    lm = Model(ModelConfig.from_dict(_flash_cfg())).language_model
    assert isinstance(lm.make_cache()[0].caches[0], KVCache)
    lm.configure_mla_latent_cache("int8")
    assert isinstance(lm.make_cache()[0].caches[0], MLALatentInt8Cache)


def test_mla_latent_int8_forward_and_trim_match_closely():
    apply_patch()
    mx.random.seed(2)
    cfg = _flash_cfg()
    cfg["text_config"]["index_topk"] = 64
    lm = Model(ModelConfig.from_dict(cfg)).language_model
    lm.eval()
    base = lm.make_cache()
    lm.configure_mla_latent_cache("int8")
    quant = lm.make_cache()

    tokens = mx.array([[(i * 11 + 5) % 128 for i in range(36)]], dtype=mx.int32)
    b_out = lm(tokens[:, :28], cache=base).logits
    q_out = lm(tokens[:, :28], cache=quant).logits
    mx.eval(b_out, q_out)
    assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()

    # Verify gather_slots matches dequant_all bit-for-bit.
    c0 = quant[0].caches[0]
    lat_all, pe_all = c0.dequant_all(dtype=mx.bfloat16)
    idx = mx.array([0, 5, 12, 27], dtype=mx.int32)
    lat_s, pe_s = c0.gather_slots(idx, dtype=mx.bfloat16)
    assert mx.array_equal(lat_s, mx.take(lat_all, idx, axis=2)).item()
    assert mx.array_equal(pe_s, mx.take(pe_all, idx, axis=2)).item()

    for pos in range(28, 32):
        b_out = lm(tokens[:, pos : pos + 1], cache=base).logits
        q_out = lm(tokens[:, pos : pos + 1], cache=quant).logits
        mx.eval(b_out, q_out)
        assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()

    for c in base:
        assert c.trim(3) == 3
    for c in quant:
        assert c.trim(3) == 3
    b_out = lm(tokens[:, 29:33], cache=base).logits
    q_out = lm(tokens[:, 29:33], cache=quant).logits
    mx.eval(b_out, q_out)
    assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()


def test_mla_latent_int8_handler_round_trip_and_savings():
    apply_patch()
    qc = MLALatentInt8Cache()
    plain = KVCache()
    lat = mx.random.normal((1, 1, 1024, 512)).astype(mx.bfloat16)
    pe = mx.random.normal((1, 1, 1024, 64)).astype(mx.bfloat16)
    qc.update_quant(lat, pe)
    plain.update_and_fetch(lat, pe)
    mx.eval(qc.keys, qc.scales, qc.values, plain.keys, plain.values)

    assert qc.nbytes < plain.nbytes * 0.58

    handler = CacheTypeRegistry.get_handler_for_object(qc)
    assert handler.supports_block_slicing
    state = handler.serialize_state(qc)
    meta = handler.serialize_meta_state(qc)
    restored = handler.deserialize_state(state, meta)
    assert isinstance(restored, MLALatentInt8Cache)
    assert restored.offset == qc.offset
    assert mx.array_equal(restored.keys, qc.keys).item()
    assert mx.array_equal(restored.values, qc.values).item()

    # Block slicing & concat ignores stale meta_state offset.
    full = handler.extract_state(qc)
    b0 = handler.slice_state(full, 0, 512)
    b1 = handler.slice_state(full, 512, 1024)
    assert b0 is not None and b1 is not None
    p0 = handler.reconstruct_cache(b0, meta)
    assert p0.offset == 512
    assert mx.array_equal(p0.keys, qc.keys[:, :, :512, :]).item()
    cat = handler.concatenate_states([b0, b1])
    pc = handler.reconstruct_cache(cat, meta)
    assert pc.offset == 1024
    assert mx.array_equal(pc.keys, qc.keys).item()

    # Singleton passthrough + batch merge/extract.
    assert qc.extract(0) is qc
    qc.filter([0])
    assert qc.offset == 1024
    merged = qc.merge([qc])
    assert merged.size() == 1024
    ext = merged.extract(0)
    assert isinstance(ext, MLALatentInt8Cache) and ext.offset == 1024
    assert mx.array_equal(ext.keys, qc.keys).item()
    qc.filter([])
    assert qc.offset == 0 and qc.keys is None


def test_batch_mla_latent_int8_forward_extend_and_extract():
    apply_patch()
    mx.random.seed(11)
    cfg = _flash_cfg()
    cfg["text_config"]["index_topk"] = 64
    lm = Model(ModelConfig.from_dict(cfg)).language_model
    lm.eval()
    lm.configure_mla_latent_cache("int8")

    seq_a = mx.array([[(i * 5 + 1) % 128 for i in range(28)]], dtype=mx.int32)
    seq_b = mx.array([[(i * 7 + 3) % 128 for i in range(20)]], dtype=mx.int32)
    pa, pb = 22, 14

    ca = lm.make_cache()
    cb = lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ca).logits)
    mx.eval(lm(seq_b[:, :pb], cache=cb).logits)

    merged = [a.merge([a, b]) for a, b in zip(ca, cb)]
    ref_a = lm.make_cache()
    ref_b = lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ref_a).logits)
    mx.eval(lm(seq_b[:, :pb], cache=ref_b).logits)

    for step in range(4):
        nxt = mx.array(
            [[int(seq_a[0, pa + step].item())], [int(seq_b[0, pb + step].item())]],
            dtype=mx.int32,
        )
        got = lm(nxt, cache=merged).logits
        ra = lm(seq_a[:, pa + step : pa + step + 1], cache=ref_a).logits
        rb = lm(seq_b[:, pb + step : pb + step + 1], cache=ref_b).logits
        mx.eval(got, ra, rb)
        assert mx.allclose(got[0], ra[0], atol=2e-2, rtol=2e-2).item()
        assert mx.allclose(got[1], rb[0], atol=2e-2, rtol=2e-2).item()

    ext_b = merged[0].caches[0].extract(1)
    assert isinstance(ext_b, MLALatentInt8Cache) and ext_b.offset == pb + 4
    assert mx.array_equal(ext_b.keys, ref_b[0].caches[0].keys).item()

    # scheduler late-join calls to_batch([0]) on non-empty singletons.
    b_join = ca[0].caches[0].to_batch([0])
    assert b_join.size() == pa


def test_verify_sparse_int8_matches_dequantized_reference():
    from omlx.patches.hy_v4.latent_cache import (
        dequantize_latent_int8,
        quantize_latent_int8,
    )
    from omlx.patches.hy_v4.verify_sparse import attend, attend_int8

    mx.random.seed(7)
    total, rows, heads, width = 2200, 5, 32, 2048
    latent = mx.random.normal((1, 1, total, 512)).astype(mx.bfloat16)
    k_pe = mx.random.normal((1, 1, total, 64)).astype(mx.bfloat16)
    q_latent = mx.random.normal((1, heads, rows, 512)).astype(mx.bfloat16)
    q_pe = mx.random.normal((1, heads, rows, 64)).astype(mx.bfloat16)
    sinks = (mx.random.normal((heads,)) * 0.1).astype(mx.bfloat16)
    q_codes, scales = quantize_latent_int8(latent)
    lat_deq = dequantize_latent_int8(q_codes, scales, dtype=mx.bfloat16)
    base = mx.arange(width, dtype=mx.int32)[None, None, None, :]
    topk = mx.broadcast_to((base + mx.arange(rows)[:, None] * 17)[0:1], (1, 1, rows, width))
    # Include out-of-range slots to exercise masking.
    topk = mx.where(base % 257 == 0, total + 5, topk).astype(mx.int32)
    scale = 256**-0.5

    ref = attend(q_latent, q_pe, lat_deq, k_pe, topk, None, sinks, scale)
    got = attend_int8(q_latent, q_pe, q_codes, scales, k_pe, topk, None, sinks, scale)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got, ref, atol=2e-2, rtol=2e-2).item()


def test_rmsnorm_quant_latent_int8_matches_reference():
    from omlx.patches.hy_v4.latent_cache import (
        quantize_latent_int8,
        rmsnorm_quant_latent_int8,
    )

    mx.random.seed(19)
    w = (mx.random.normal((512,)) * 0.2 + 1.0).astype(mx.bfloat16)
    eps = 1e-6
    for shape in ((1, 1, 1, 512), (1, 1, 5, 512), (2, 1, 64, 512)):
        x = (mx.random.normal(shape) * 1.3).astype(mx.bfloat16)
        ref_n = mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), eps).astype(
            mx.bfloat16
        )
        ref_q, ref_s = quantize_latent_int8(ref_n)
        got_q, got_s, got_n = rmsnorm_quant_latent_int8(x, w, eps, emit_bf16=True)
        got_q2, got_s2, got_n2 = rmsnorm_quant_latent_int8(x, w, eps, emit_bf16=False)
        mx.eval(ref_n, ref_q, ref_s, got_q, got_s, got_n, got_q2, got_s2)
        assert got_n2 is None
        assert mx.allclose(got_n, ref_n, atol=1e-2, rtol=1e-2).item()
        max_n = float(mx.max(mx.abs(got_n.astype(mx.float32) - ref_n.astype(mx.float32))))
        assert max_n <= 2e-2
        assert mx.allclose(got_s, ref_s, atol=1e-3, rtol=1e-2).item()
        assert mx.array_equal(got_s, got_s2).item()
        # Allow +-1 code on exact half-way float rounding boundary.
        diff = mx.max(mx.abs(got_q.astype(mx.int32) - ref_q.astype(mx.int32))).item()
        assert diff <= 1
        assert mx.array_equal(got_q, got_q2).item()


def test_sparse_mla_nax_int8_batched_matches_reference():
    from omlx.patches.glm_moe_dsa.sparse_mla_nax import (
        nax_sparse_mla_available,
        sparse_mla_attention_nax,
        sparse_mla_attention_nax_int8,
    )
    from omlx.patches.hy_v4.latent_cache import (
        dequantize_latent_int8,
        quantize_latent_int8,
    )

    if not nax_sparse_mla_available():
        return
    mx.random.seed(23)
    B, H, L, K, width = 2, 32, 16, 2200, 2048
    scale = 256**-0.5
    q_lat = (mx.random.normal((B, H, L, 512)) * 0.5).astype(mx.bfloat16)
    q_pe = (mx.random.normal((B, H, L, 64)) * 0.5).astype(mx.bfloat16)
    kv_lat = (mx.random.normal((B, 1, K, 512)) * 0.5).astype(mx.bfloat16)
    k_pe = (mx.random.normal((B, 1, K, 64)) * 0.5).astype(mx.bfloat16)
    sinks = (mx.random.normal((H,)) * 0.3).astype(mx.bfloat16)
    q_codes, scales = quantize_latent_int8(kv_lat)
    kv_deq = dequantize_latent_int8(q_codes, scales, dtype=mx.bfloat16)
    topk = mx.random.randint(0, K, (B, 1, L, width), dtype=mx.int32)
    left_pad = mx.array([0, 40], dtype=mx.int32)

    got = sparse_mla_attention_nax_int8(
        q_lat,
        q_codes,
        scales,
        topk,
        scale,
        q_pe=q_pe,
        k_pe=k_pe,
        sinks=sinks,
        left_padding=left_pad,
    )
    assert got is not None
    for bi, lp in enumerate((0, 40)):
        # Reference masks slots < lp by shifting index out of range (>= K).
        idx_b = mx.where(topk[bi : bi + 1] < lp, K + 1, topk[bi : bi + 1])
        ref = sparse_mla_attention_nax(
            q_lat[bi : bi + 1],
            kv_deq[bi : bi + 1],
            idx_b,
            scale,
            q_pe=q_pe[bi : bi + 1],
            k_pe=k_pe[bi : bi + 1],
            sinks=sinks,
        )
        mx.eval(got, ref)
        max_abs = float(
            mx.max(mx.abs(got[bi : bi + 1].astype(mx.float32) - ref.astype(mx.float32)))
        )
        assert max_abs <= 2e-3, f"batch {bi}: max_abs={max_abs}"

    # Verify zero-copy backing buffer stride (valid_k < kv_stride) for B=2.
    pad_codes = mx.concatenate(
        [q_codes, mx.zeros((B, 1, 512, 512), dtype=mx.int8)], axis=2
    )
    pad_scales = mx.concatenate(
        [scales, mx.zeros((B, 1, 512, 1), dtype=mx.bfloat16)], axis=2
    )
    pad_pe = mx.concatenate(
        [k_pe, mx.zeros((B, 1, 512, 64), dtype=mx.bfloat16)], axis=2
    )
    got_padded = sparse_mla_attention_nax_int8(
        q_lat,
        pad_codes,
        pad_scales,
        topk,
        scale,
        q_pe=q_pe,
        k_pe=pad_pe,
        sinks=sinks,
        left_padding=left_pad,
        valid_k=K,
    )
    assert got_padded is not None
    mx.eval(got_padded)
    assert mx.array_equal(got_padded, got).item()


def test_verify_sparse_int8_batched_matches_reference():
    from omlx.patches.hy_v4.latent_cache import (
        dequantize_latent_int8,
        quantize_latent_int8,
    )
    from omlx.patches.hy_v4.verify_sparse import attend, attend_int8

    mx.random.seed(29)
    B, total, rows, heads, width = 2, 2200, 5, 32, 2048
    latent = mx.random.normal((B, 1, total, 512)).astype(mx.bfloat16)
    k_pe = mx.random.normal((B, 1, total, 64)).astype(mx.bfloat16)
    q_latent = mx.random.normal((B, heads, rows, 512)).astype(mx.bfloat16)
    q_pe = mx.random.normal((B, heads, rows, 64)).astype(mx.bfloat16)
    sinks = (mx.random.normal((heads,)) * 0.1).astype(mx.bfloat16)
    q_codes, scales = quantize_latent_int8(latent)
    lat_deq = dequantize_latent_int8(q_codes, scales, dtype=mx.bfloat16)
    topk = mx.random.randint(0, total + 10, (B, 1, rows, width), dtype=mx.int32)
    left_pad = mx.array([0, 32], dtype=mx.int32)
    scale = 256**-0.5

    got = attend_int8(
        q_latent,
        q_pe,
        q_codes,
        scales,
        k_pe,
        topk,
        None,
        sinks,
        scale,
        left_padding=left_pad,
    )
    for bi, lp in enumerate((0, 32)):
        idx_b = mx.where(topk[bi : bi + 1] < lp, total + 5, topk[bi : bi + 1])
        ref = attend(
            q_latent[bi : bi + 1],
            q_pe[bi : bi + 1],
            lat_deq[bi : bi + 1],
            k_pe[bi : bi + 1],
            idx_b,
            None,
            sinks,
            scale,
        )
        mx.eval(got, ref)
        assert mx.allclose(got[bi : bi + 1], ref, atol=2e-2, rtol=2e-2).item()


def test_mla_and_index_cache_geometric_growth_and_small_decode():
    from omlx.patches.hy_v4.index_cache import CompressedIndexCache

    c = MLALatentInt8Cache()
    lat = mx.zeros((1, 1, 2048, 512), dtype=mx.bfloat16)
    pe = mx.zeros((1, 1, 2048, 64), dtype=mx.bfloat16)
    c.update_quant(lat, pe)
    assert c._q_latent.shape[2] == 2048
    c.update_quant(lat, pe)
    assert c._q_latent.shape[2] == 4096
    # Bulk append doubles capacity to avoid O(K^2) allocator-pool growth.
    c.update_quant(lat, pe)
    assert c._q_latent.shape[2] == 8192
    # Single-token decode after reaching capacity grows linearly by step=256.
    c.offset = 8192
    c.update_quant(lat[:, :, :1, :], pe[:, :, :1, :])
    assert c._q_latent.shape[2] == 8448

    ic = CompressedIndexCache(ratio=4, tail_limit=512)
    tok = mx.zeros((1, 2048, 128), dtype=mx.bfloat16)
    grp = mx.zeros((1, 512, 128), dtype=mx.bfloat16)
    ic.append(tok, grp)
    assert ic._groups.shape[2] == 512
    ic.append(tok, grp)
    assert ic._groups.shape[2] == 1024
    ic.append(tok, grp)
    assert ic._groups.shape[2] == 2048
    ic.num_groups = 2048
    ic.append(tok[:, :4, :], grp[:, :1, :])
    assert ic._groups.shape[2] == 2112
