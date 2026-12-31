# SPDX-License-Identifier: Apache-2.0
"""Tests for bias-free symmetric INT4 g128 MoE (decode/verify + A16 + W4A8)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from omlx.patches.deepseek_v4.switch_layers import (  # noqa: E402
    QuantizedSwitchLinear,
    SwitchGLU,
)
from omlx.patches.hy_v4 import layers, moe_sym4  # noqa: E402
from omlx.patches.hy_v4.config import ModelConfig  # noqa: E402
from omlx.patches.hy_v4.model import Model  # noqa: E402


def _make_sym4_pair(num_experts: int, out_dim: int, in_dim: int, seed: int):
    mx.random.seed(seed)
    w_fp = (mx.random.normal((num_experts, out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
    wq, sc, _ = mx.quantize(w_fp, group_size=128, bits=4, mode="affine")
    sc = (mx.abs(sc) + 1e-4).astype(mx.bfloat16)
    bi = (-8.0 * sc.astype(mx.float32)).astype(mx.bfloat16)
    return wq, sc, bi


def _build_switches(num_experts: int, k: int, n: int, limit: float = 10.0):
    ref = SwitchGLU(k, n, num_experts, activation=layers.ClampedSwiGLU(limit))
    sym = SwitchGLU(k, n, num_experts, activation=layers.ClampedSwiGLU(limit))
    for name, (out_d, in_d), seed in (
        ("gate_proj", (n, k), 11),
        ("up_proj", (n, k), 22),
        ("down_proj", (k, n), 33),
    ):
        wq, sc, bi = _make_sym4_pair(num_experts, out_d, in_d, seed)
        q = QuantizedSwitchLinear(in_d, out_d, num_experts, bias=False, group_size=128, bits=4)
        q.weight, q.scales, q.biases = wq, sc, bi
        ref[name] = q

        s = moe_sym4.SymmetricInt4SwitchLinear(out_d, in_d, num_experts)
        s.weight, s.scales = wq, sc
        sym[name] = s
    ref.eval()
    sym.eval()
    return ref, sym


def _cos(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    return (
        mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)
    ).item()


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8])
def test_sym4_decode_and_verify_parity(rows: int):
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym = _build_switches(num_experts, k, n)
    mx.random.seed(100 + rows)
    x = (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16)
    logits = mx.random.normal((rows, num_experts))
    inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
    scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(mx.float32)

    y_ref = ref(x, inds, scores=scores, weighted_sum=True)
    if y_ref.ndim == x.ndim + 1:
        y_ref = (y_ref * scores[..., None].astype(y_ref.dtype)).sum(axis=-2)
    y_sym = moe_sym4.routed_experts_sym4(sym, x, inds, scores, 10.0)
    assert y_sym is not None
    if y_sym.ndim == x.ndim + 1:
        y_sym = (y_sym * scores[..., None].astype(y_sym.dtype)).sum(axis=-2)
    mx.eval(y_ref, y_sym)
    max_diff = mx.max(mx.abs(y_ref.astype(mx.float32) - y_sym.astype(mx.float32))).item()
    assert _cos(y_ref, y_sym) > 0.9999
    assert max_diff < 5e-3


def test_sym4_prefill_a16_and_w4a8():
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym = _build_switches(num_experts, k, n)
    prev = moe_sym4.w4a8_prefill_enabled()
    try:
        for rows in (16, 64, 256):
            mx.random.seed(300 + rows)
            x = (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16)
            logits = mx.random.normal((rows, num_experts))
            inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
            scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(
                mx.float32
            )
            y_ref = ref(x, inds, scores=scores, weighted_sum=True)

            moe_sym4.configure_w4a8_prefill(False)
            y_a16 = moe_sym4.prefill_experts_sym4(sym, x, inds, scores, 10.0)
            if y_a16 is None:
                y_a16 = sym(x, inds, scores=scores, weighted_sum=True)
            mx.eval(y_ref, y_a16)
            assert _cos(y_ref, y_a16) > 0.999999
            assert mx.max(mx.abs(y_ref.astype(mx.float32) - y_a16.astype(mx.float32))).item() < 1e-3

            moe_sym4.configure_w4a8_prefill(True)
            y_w4a8 = moe_sym4.prefill_experts_sym4(sym, x, inds, scores, 10.0)
            assert y_w4a8 is not None
            mx.eval(y_w4a8)
            assert _cos(y_ref, y_w4a8) > 0.999
    finally:
        moe_sym4.configure_w4a8_prefill(prev)


def test_sym4_sanitize_drops_biases_and_compiles(monkeypatch):
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    from omlx.patches.hy_v4 import verify_dispatch

    monkeypatch.setattr(verify_dispatch, "eligible", lambda rows: 2 <= rows <= 6)
    cfg = ModelConfig.from_dict(
        {
            "model_type": "hy_v4_flash",
            "text_config": {
                "model_type": "hy_v4_flash",
                "vocab_size": 64,
                "hidden_size": 512,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "swa_num_attention_heads": 4,
                "q_lora_rank": 128,
                "kv_lora_rank": 128,
                "qk_nope_head_dim": 64,
                "qk_rope_head_dim": 32,
                "v_head_dim": 64,
                "swa_qk_nope_head_dim": 64,
                "swa_qk_rope_head_dim": 32,
                "swa_v_head_dim": 64,
                "layer_types": ["sliding_attention", "sliding_attention"],
                "mlp_layer_types": ["dense", "sparse"],
                "n_routed_experts": 8,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 512,
                "routed_expert_hidden_size": 512,
                "sliding_window": 128,
                "hc_mult": 2,
            },
        }
    )
    model = Model(cfg).eval()
    assert isinstance(model.language_model.model.layers[1].mlp.switch_mlp.gate_proj, nn.Module)

    gu_packed = mx.zeros((8, 1024, 512 // 2), dtype=mx.uint8)
    gu_scale = mx.ones((8, 1024, 512 // 128), dtype=mx.bfloat16)
    dn_packed = mx.zeros((8, 512, 512 // 2), dtype=mx.uint8)
    dn_scale = mx.ones((8, 512, 512 // 128), dtype=mx.bfloat16)
    raw = {
        "model.layers.1.mlp.experts.gate_up_proj_packed": gu_packed,
        "model.layers.1.mlp.experts.gate_up_proj_scale": gu_scale,
        "model.layers.1.mlp.experts.down_proj_packed": dn_packed,
        "model.layers.1.mlp.experts.down_proj_scale": dn_scale,
    }
    prev = moe_sym4.enabled()
    try:
        moe_sym4.configure_sym4_moe(True)
        sanitized = model.sanitize(raw)
        assert not any(".biases" in key for key in sanitized)
        sw = model.language_model.model.layers[1].mlp.switch_mlp
        assert moe_sym4.is_sym4_switch(sw)
        assert "biases" not in sw.gate_proj
        assert sw.gate_proj.input_dims == 512
        assert sw.gate_proj.output_dims == 512
        sample = mx.zeros((1, 4, 512), dtype=mx.bfloat16)
        assert model.language_model.model.layers[1]._can_compile_moe(sample)
        # Verify mx.compile works cleanly over sym4 verify MoE
        layer = model.language_model.model.layers[1]
        model.load_weights(list(sanitized.items()), strict=False)
        out = layer._mlp_forward(sample)
        mx.eval(out)
        assert out.shape == sample.shape
    finally:
        moe_sym4.configure_sym4_moe(prev)


def test_sym4_w4a8_per_instance_isolation_and_unseen_rows():
    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym_on = _build_switches(num_experts, k, n)
    _, sym_off = _build_switches(num_experts, k, n)
    for proj in sym_on.projections():
        proj.use_w4a8 = True
    for proj in sym_off.projections():
        proj.use_w4a8 = False
    mx.random.seed(505)
    x = (mx.random.normal((137, k)) * 0.5).astype(mx.bfloat16)
    logits = mx.random.normal((137, num_experts))
    inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
    scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(
        mx.float32
    )
    y_ref = ref(x, inds, scores=scores, weighted_sum=True)
    prev = moe_sym4.w4a8_prefill_enabled()
    try:
        moe_sym4.configure_w4a8_prefill(False)
        y_on = moe_sym4.prefill_experts_sym4(sym_on, x, inds, scores, 10.0)
        moe_sym4.configure_w4a8_prefill(True)
        y_off = moe_sym4.prefill_experts_sym4(sym_off, x, inds, scores, 10.0)
        assert y_on is not None and y_off is not None
        mx.eval(y_ref, y_on, y_off)
        assert _cos(y_ref, y_on) > 0.999
        assert mx.max(mx.abs(y_ref.astype(mx.float32) - y_off.astype(mx.float32))).item() < 1e-3
    finally:
        moe_sym4.configure_w4a8_prefill(prev)
