# SPDX-License-Identifier: Apache-2.0
"""Parity tests for dense BlockFP8 W8A8 INT8 NAX and split-operand SWA NAX."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from omlx.patches.hy_v4 import block_fp8, swa_nax, w8a8  # noqa: E402
from omlx.patches.hy_v4.model import dequantize_block_fp8  # noqa: E402


def _cos(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    return (
        mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)
    ).item()


@pytest.mark.parametrize(("m", "n", "k"), [(128, 256, 512), (257, 512, 1024), (512, 512, 1024)])
def test_w8a8_block_fp8_parity(m: int, n: int, k: int):
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    mx.random.seed(17)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    x = (mx.random.normal((m, k)) * 0.25).astype(mx.bfloat16)
    ref = x @ dequantize_block_fp8(raw, sc).T

    prev = w8a8.enabled()
    try:
        w8a8.configure_fp8_w8a8(True)
        got = w8a8.linear_fp8_w8a8(x, raw, sc)
        assert got is not None
        mx.eval(ref, got)
        assert got.shape == (m, n)
        assert got.dtype == mx.bfloat16
        assert _cos(ref, got) > 0.9998
    finally:
        w8a8.configure_fp8_w8a8(prev)


def test_w8a8_fused_gated_o_proj_parity():
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    h, m, d, n = 4, 192, 256, 256
    k = h * d
    mx.random.seed(23)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    values = (mx.random.normal((1, h, m, d)) * 0.25).astype(mx.bfloat16)
    gate = mx.sigmoid(mx.random.normal((1, m, h, d)).astype(mx.bfloat16))
    ref = (values.swapaxes(1, 2) * gate).reshape(1, m, k) @ dequantize_block_fp8(raw, sc).T

    prev = w8a8.enabled()
    try:
        w8a8.configure_fp8_w8a8(True)
        got = w8a8.linear_fp8_gated_w8a8(values, gate, raw, sc)
        assert got is not None
        mx.eval(ref, got)
        assert got.shape == (1, m, n)
        assert _cos(ref, got) > 0.9998
        raw_gate = (mx.random.normal((1, m, h, d)) * 2.0).astype(mx.bfloat16)
        sig_ref = (values.swapaxes(1, 2) * mx.sigmoid(raw_gate)).reshape(
            1, m, k
        ) @ dequantize_block_fp8(raw, sc).T
        got_sig = w8a8.linear_fp8_gated_w8a8(
            values, raw_gate, raw, sc, apply_sigmoid=True
        )
        assert got_sig is not None
        mx.eval(sig_ref, got_sig)
        assert _cos(sig_ref, got_sig) > 0.9998
        # Ensure BlockFP8Linear respects toggle cleanly
        lin = block_fp8.BlockFP8Linear(n, k)
        lin.weight, lin.weight_scale = raw, sc
        got2 = lin((values.swapaxes(1, 2) * gate).reshape(1, m, k))
        mx.eval(got2)
        assert _cos(ref, got2) > 0.9998
    finally:
        w8a8.configure_fp8_w8a8(prev)


@pytest.mark.parametrize("has_sinks", [False, True])
def test_swa_nax_split_matches_concat(has_sinks: bool):
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    b, h, length, kn, window = 1, 8, 129, 641, 512
    mx.random.seed(31)
    q_nope = (mx.random.normal((b, h, length, 192)) * 0.3).astype(mx.bfloat16)
    q_pe = (mx.random.normal((b, h, length, 64)) * 0.3).astype(mx.bfloat16)
    k_nope = (mx.random.normal((b, h, kn, 192)) * 0.3).astype(mx.bfloat16)
    k_pe = (mx.random.normal((b, 1, kn, 64)) * 0.3).astype(mx.bfloat16)
    values = (mx.random.normal((b, h, kn, 256)) * 0.3).astype(mx.bfloat16)
    sinks = mx.random.normal((h,)).astype(mx.bfloat16) if has_sinks else None

    q_cat = mx.concatenate([q_nope, q_pe], axis=-1)
    k_cat = mx.concatenate([k_nope, mx.broadcast_to(k_pe, (b, h, kn, 64))], axis=-1)
    ref = swa_nax.swa_attention_nax(q_cat, k_cat, values, 256**-0.5, window, sinks=sinks)
    got = swa_nax.swa_attention_nax_split(
        q_nope, q_pe, k_nope, k_pe, values, 256**-0.5, window, sinks=sinks
    )
    assert ref is not None and got is not None
    mx.eval(ref, got)
    assert mx.array_equal(ref, got).item()


def test_w8a8_per_instance_isolation_and_noncontiguous_gated():
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    h, m, d, n = 4, 137, 256, 256
    k = h * d
    mx.random.seed(41)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    lin_on = block_fp8.BlockFP8Linear(n, k)
    lin_on.weight, lin_on.weight_scale, lin_on.use_w8a8 = raw, sc, True
    lin_off = block_fp8.BlockFP8Linear(n, k)
    lin_off.weight, lin_off.weight_scale, lin_off.use_w8a8 = raw, sc, False

    x = (mx.random.normal((m, k)) * 0.25).astype(mx.bfloat16)
    ref_bf16 = x @ dequantize_block_fp8(raw, sc).T
    prev = w8a8.enabled()
    try:
        w8a8.configure_fp8_w8a8(False)
        assert lin_on.w8a8_active() is True
        assert lin_off.w8a8_active() is False
        y_on = lin_on(x)
        w8a8.configure_fp8_w8a8(True)
        y_off = lin_off(x)
        mx.eval(ref_bf16, y_on, y_off)
        assert _cos(ref_bf16, y_on) > 0.9998
        assert mx.array_equal(ref_bf16, y_off).item()

        # Transposed/sliced views are non-contiguous and must still match.
        v_src = (mx.random.normal((1, m, h, d)) * 0.25).astype(mx.bfloat16)
        g_src = (mx.random.normal((1, h, m, d)) * 0.5).astype(mx.bfloat16)
        values = v_src.swapaxes(1, 2)
        gate = g_src.swapaxes(1, 2)
        ref_g = (values.swapaxes(1, 2) * gate).reshape(1, m, k) @ dequantize_block_fp8(raw, sc).T
        got_g = w8a8.linear_fp8_gated_w8a8(values, gate, raw, sc, enabled=True)
        assert got_g is not None
        mx.eval(ref_g, got_g)
        assert _cos(ref_g, got_g) > 0.9998
    finally:
        w8a8.configure_fp8_w8a8(prev)
