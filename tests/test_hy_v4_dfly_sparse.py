# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the M5 NAX zero-copy DFly sparse MLA attention kernel."""

from __future__ import annotations

import mlx.core as mx
import pytest

from omlx.patches.hy_v4 import dfly, dfly_sparse

needs_nax = pytest.mark.skipif(
    not dfly_sparse.available(), reason="tensor-unit (NAX) GPU required"
)


def _reference_attention(
    q_latent, q_pe, hist_latent, hist_pe, own_latent, own_pe, index, first, end, sinks, scale
):
    width = q_latent.shape[2]
    topk = index.shape[0]
    first_i = int(first.item()) if isinstance(first, mx.array) else int(first)
    end_i = int(end.item()) if isinstance(end, mx.array) else int(end)
    valid = (index >= first_i) & (index < end_i)
    safe = mx.maximum(mx.minimum(index, end_i - 1), first_i)
    lat = mx.concatenate([hist_latent[:, :, safe], own_latent], axis=2)
    kp = mx.concatenate([hist_pe[:, :, safe], own_pe], axis=2)
    rows = mx.arange(width)[:, None]
    cols = mx.arange(topk + width)[None]
    allowed = ((cols < topk) | (cols - topk <= rows)) & mx.concatenate(
        [valid, mx.ones((width,), dtype=mx.bool_)]
    )
    scores = (q_pe * scale) @ kp.swapaxes(-1, -2)
    scores = mx.where(
        allowed, scores, mx.array(mx.finfo(scores.dtype).min, scores.dtype)
    )
    return mx.fast.scaled_dot_product_attention(
        q_latent, lat, lat, scale=scale, mask=scores, sinks=sinks
    )


@needs_nax
@pytest.mark.parametrize(
    ("width", "dtype", "heads", "topk"),
    [
        (4, mx.bfloat16, 32, 2048),
        (8, mx.bfloat16, 32, 2048),
        (4, mx.float16, 32, 2048),
        (7, mx.float16, 32, 2048),
        (4, mx.bfloat16, 32, 64),
        (6, mx.bfloat16, 32, 200),
        (5, mx.bfloat16, 12, 256),
    ],
)
def test_dfly_sparse_matches_reference(width, dtype, heads, topk):
    mx.random.seed(100 + width + topk)
    capacity = 4096
    scale = 256**-0.5
    q_lat = (mx.random.normal((1, heads, width, 512)) * 0.5).astype(dtype)
    q_pe = (mx.random.normal((1, heads, width, 64)) * 0.5).astype(dtype)
    hist_lat = (mx.random.normal((1, 1, capacity, 512)) * 0.5).astype(dtype)
    hist_pe = (mx.random.normal((1, 1, capacity, 64)) * 0.5).astype(dtype)
    own_lat = (mx.random.normal((1, 1, width, 512)) * 0.5).astype(dtype)
    own_pe = (mx.random.normal((1, 1, width, 64)) * 0.5).astype(dtype)
    sinks = (mx.random.normal((heads,)) * 0.5).astype(dtype)
    index = mx.random.randint(-50, capacity + 50, (topk,), dtype=mx.int32)
    first, end = mx.array([40], dtype=mx.int32), mx.array([capacity - 30], dtype=mx.int32)
    history = dfly_sparse.SparseHistory(hist_lat, hist_pe, index, first, end)

    actual = dfly_sparse.attend_dfly_sparse(
        q_lat, q_pe, history, own_lat, own_pe, sinks, scale
    )
    assert actual is not None
    expected = _reference_attention(
        q_lat, q_pe, hist_lat, hist_pe, own_lat, own_pe, index, first, end, sinks, scale
    )
    mx.eval(actual, expected)
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    assert bool(mx.all(mx.isfinite(actual)))
    max_abs = float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))))
    tol = 2e-3 if dtype == mx.bfloat16 else 5e-4
    assert max_abs <= tol


@needs_nax
def test_dfly_sparse_handles_all_invalid_history():
    mx.random.seed(7)
    width, heads = 7, 32
    scale = 256**-0.5
    q_lat = (mx.random.normal((1, heads, width, 512)) * 0.5).astype(mx.bfloat16)
    q_pe = (mx.random.normal((1, heads, width, 64)) * 0.5).astype(mx.bfloat16)
    hist_lat = mx.zeros((1, 1, 256, 512), dtype=mx.bfloat16)
    hist_pe = mx.zeros((1, 1, 256, 64), dtype=mx.bfloat16)
    own_lat = (mx.random.normal((1, 1, width, 512)) * 0.5).astype(mx.bfloat16)
    own_pe = (mx.random.normal((1, 1, width, 64)) * 0.5).astype(mx.bfloat16)
    sinks = mx.zeros((heads,), dtype=mx.bfloat16)
    index = mx.full((2048,), -1, dtype=mx.int32)
    history = dfly_sparse.SparseHistory(hist_lat, hist_pe, index, 0, 256)

    actual = dfly_sparse.attend_dfly_sparse(
        q_lat, q_pe, history, own_lat, own_pe, sinks, scale
    )
    assert actual is not None
    expected = _reference_attention(
        q_lat, q_pe, hist_lat, hist_pe, own_lat, own_pe, index, 0, 256, sinks, scale
    )
    mx.eval(actual, expected)
    assert bool(mx.all(mx.isfinite(actual)))
    assert bool(
        mx.allclose(
            actual.astype(mx.float32), expected.astype(mx.float32), atol=2e-3, rtol=1e-2
        )
    )


@needs_nax
def test_dfly_sparse_matches_for_array_and_int_extents():
    mx.random.seed(13)
    width, heads = 5, 32
    scale = 256**-0.5
    q_lat = (mx.random.normal((1, heads, width, 512)) * 0.5).astype(mx.bfloat16)
    q_pe = (mx.random.normal((1, heads, width, 64)) * 0.5).astype(mx.bfloat16)
    hist_lat = (mx.random.normal((1, 1, 2560, 512)) * 0.5).astype(mx.bfloat16)
    hist_pe = (mx.random.normal((1, 1, 2560, 64)) * 0.5).astype(mx.bfloat16)
    own_lat = (mx.random.normal((1, 1, width, 512)) * 0.5).astype(mx.bfloat16)
    own_pe = (mx.random.normal((1, 1, width, 64)) * 0.5).astype(mx.bfloat16)
    sinks = (mx.random.normal((heads,)) * 0.5).astype(mx.bfloat16)
    index = mx.random.randint(-10, 2570, (2048,), dtype=mx.int32)
    early = dfly_sparse.attend_dfly_sparse(
        q_lat,
        q_pe,
        dfly_sparse.SparseHistory(
            hist_lat,
            hist_pe,
            index,
            mx.array([16], dtype=mx.int32),
            mx.array([2500], dtype=mx.int32),
        ),
        own_lat,
        own_pe,
        sinks,
        scale,
    )
    late = dfly_sparse.attend_dfly_sparse(
        q_lat,
        q_pe,
        dfly_sparse.SparseHistory(hist_lat, hist_pe, index, 16, 2500),
        own_lat,
        own_pe,
        sinks,
        scale,
    )
    assert early is not None and late is not None
    mx.eval(early, late)
    assert bool(mx.array_equal(early, late))


def test_dfly_attention_falls_back_when_sparse_kernel_unavailable(monkeypatch):
    monkeypatch.setattr(dfly_sparse, "is_nax_available", lambda: False)
    from omlx.patches.hy_v4.config import ModelConfig

    cfg = ModelConfig.from_dict(
        {
            "model_type": "hy_v4_flash",
            "text_config": {
                "hidden_size": 128,
                "num_attention_heads": 32,
                "q_lora_rank": 32,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 192,
                "qk_rope_head_dim": 64,
                "v_head_dim": 256,
                "rms_norm_eps": 1e-5,
                "rope_parameters": {"rope_theta": 10000.0},
            },
        }
    )
    attn = dfly.DFlyAttention(cfg.text_config, post_proj_norm=False)
    x = mx.random.normal((1, 4, 128)).astype(mx.bfloat16)
    hist_lat = mx.random.normal((1, 1, 64, 512)).astype(mx.bfloat16)
    hist_pe = mx.random.normal((1, 1, 64, 64)).astype(mx.bfloat16)
    index = mx.arange(16, dtype=mx.int32)
    sparse = dfly_sparse.SparseHistory(hist_lat, hist_pe, index, 0, 64)
    valid = (index >= 0) & (index < 64)
    dense = (hist_lat[:, :, index], hist_pe[:, :, index], valid)
    out_sparse = attn(x, 64, sparse)
    out_dense = attn(x, 64, dense)
    mx.eval(out_sparse, out_dense)
    assert mx.array_equal(out_sparse, out_dense).item()


@needs_nax
@pytest.mark.parametrize(
    ("width", "dtype", "heads", "topk"),
    [
        (2, mx.bfloat16, 32, 2048),
        (4, mx.bfloat16, 32, 2048),
        (8, mx.bfloat16, 32, 2048),
        (5, mx.float16, 32, 2048),
        (4, mx.bfloat16, 32, 200),
    ],
)
def test_dfly_sparse_int8_matches_dequantized_reference(width, dtype, heads, topk):
    from omlx.patches.hy_v4.latent_cache import (
        dequantize_latent_int8,
        quantize_latent_int8,
    )

    mx.random.seed(300 + width + topk)
    capacity = 4096
    scale = 256**-0.5
    q_lat = (mx.random.normal((1, heads, width, 512)) * 0.5).astype(dtype)
    q_pe = (mx.random.normal((1, heads, width, 64)) * 0.5).astype(dtype)
    hist_lat = (mx.random.normal((1, 1, capacity, 512)) * 0.5).astype(mx.bfloat16)
    q_codes, scales = quantize_latent_int8(hist_lat)
    hist_deq = dequantize_latent_int8(q_codes, scales, dtype=dtype)
    hist_pe = (mx.random.normal((1, 1, capacity, 64)) * 0.5).astype(dtype)
    own_lat = (mx.random.normal((1, 1, width, 512)) * 0.5).astype(dtype)
    own_pe = (mx.random.normal((1, 1, width, 64)) * 0.5).astype(dtype)
    sinks = (mx.random.normal((heads,)) * 0.5).astype(dtype)
    index = mx.random.randint(-50, capacity + 50, (topk,), dtype=mx.int32)
    first, end = mx.array([40], dtype=mx.int32), mx.array([capacity - 30], dtype=mx.int32)
    history = dfly_sparse.SparseInt8History(q_codes, scales, hist_pe, index, first, end)

    actual = dfly_sparse.attend_dfly_sparse(
        q_lat, q_pe, history, own_lat, own_pe, sinks, scale
    )
    assert actual is not None
    expected = _reference_attention(
        q_lat, q_pe, hist_deq, hist_pe, own_lat, own_pe, index, first, end, sinks, scale
    )
    mx.eval(actual, expected)
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    assert bool(mx.all(mx.isfinite(actual)))
    max_abs = float(mx.max(mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))))
    tol = 2e-3 if dtype == mx.bfloat16 else 5e-4
    assert max_abs <= tol
