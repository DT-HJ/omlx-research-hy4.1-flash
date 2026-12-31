# SPDX-License-Identifier: Apache-2.0
"""Match split affine Hy4 MoE verification with the stock projection path."""

import pytest

mx = pytest.importorskip("mlx.core")

from omlx.custom_kernels.oqh import fast as oqh_fast  # noqa: E402
from omlx.oqh.modules import OqhAffineSwitchLinear  # noqa: E402
from omlx.oqh.runtime import _install_mlp  # noqa: E402
from omlx.patches.deepseek_v4.switch_layers import SwitchGLU  # noqa: E402
from omlx.patches.hy_v4 import (  # noqa: E402
    exact,
    language,
    verify_dispatch,
    verify_moe,
)
from omlx.patches.hy_v4.layers import ClampedSwiGLU  # noqa: E402


def test_dispatch_arms_only_short_non_row_exact_gpu_verify(monkeypatch):
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    assert not verify_dispatch.eligible(4)
    try:
        language.set_dspark_verify_armed(True)
        assert verify_dispatch.eligible(2)
        assert verify_dispatch.eligible(8)
        assert not verify_dispatch.eligible(1)
        assert not verify_dispatch.eligible(9)
        exact.set_armed(True)
        assert not verify_dispatch.eligible(4)
    finally:
        language.set_dspark_verify_armed(False)
    assert not verify_dispatch.eligible(4)


@pytest.fixture
def fast_gpu():
    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    with mx.stream(mx.gpu):
        yield


@pytest.mark.parametrize(
    ("bits", "down_bits", "group_size"),
    [
        (3, 4, 64),
        (4, 4, 64),
        (4, 4, 128),
        (5, 5, 64),
        (6, 6, 64),
        (6, 6, 32),
        (6, 8, 64),
        (8, 8, 64),
    ],
)
@pytest.mark.parametrize("experts", [16, 24])
def test_fused_routed_experts_match_stock_slot_order(
    fast_gpu, bits, down_bits, group_size, experts
):
    mx.random.seed(315)
    switch = SwitchGLU(1536, 1536, experts, activation=ClampedSwiGLU(7.0))
    for name, precision in (
        ("gate_proj", bits),
        ("up_proj", bits),
        ("down_proj", down_bits),
    ):
        projection = switch[name]
        projection.weight = projection.weight.astype(mx.bfloat16)
        switch[name] = projection.to_quantized(group_size=group_size, bits=precision)
    switch.eval()
    mx.eval(switch.parameters())
    routed = (mx.random.normal((4, 1536)) * 0.2).astype(mx.bfloat16)
    indices = mx.argsort(mx.random.uniform(shape=(4, experts)), axis=-1)[..., :16]
    scores = mx.softmax(mx.random.normal((4, 16)), axis=-1)

    expected = switch(routed, indices, scores=scores, weighted_sum=True)
    actual = verify_moe.routed_experts(
        switch, routed, indices, scores, switch.activation.limit
    )
    if experts == 16:
        # The stock sorted path uses a matrix kernel at this route density.
        assert actual is None
        return
    assert actual is not None
    assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()


@pytest.mark.parametrize("group_size", [64, 128])
@pytest.mark.parametrize("block", [128, 256])
@pytest.mark.parametrize("down_bits", [4, 5])
def test_fused_oqh_affine_routed_experts_match_stock_slot_order(
    fast_gpu, group_size, block, down_bits
):
    if not oqh_fast.is_native_available():
        pytest.skip("oQh native extension unavailable")
    mx.random.seed(317)
    experts = 24
    switch = SwitchGLU(1536, 1536, experts, activation=ClampedSwiGLU(10.0))
    signs_gu = (
        mx.where(mx.random.uniform(shape=(1536 // block, block)) > 0.5, 1.0, -1.0)
        .astype(mx.bfloat16)
    )
    signs_d = (
        mx.where(mx.random.uniform(shape=(1536 // block, block)) > 0.5, 1.0, -1.0)
        .astype(mx.bfloat16)
    )
    for name, signs, bits in (
        ("gate_proj", signs_gu, 4),
        ("up_proj", signs_gu, 4),
        ("down_proj", signs_d, down_bits),
    ):
        proj = switch[name]
        w = proj.weight.astype(mx.bfloat16)
        qw, qs, qb = mx.quantize(w, group_size=group_size, bits=bits, mode="affine")
        oqh_mod = OqhAffineSwitchLinear(1536, 1536, experts, bits, group_size, block)
        oqh_mod.weight = qw
        oqh_mod.oqh_scales = qs
        oqh_mod.oqh_biases = qb
        oqh_mod.oqh_signs = signs
        switch[name] = oqh_mod
    _install_mlp(switch)
    switch.eval()
    mx.eval(switch.parameters())

    routed = (mx.random.normal((6, 1536)) * 0.2).astype(mx.bfloat16)
    indices = mx.argsort(mx.random.uniform(shape=(6, experts)), axis=-1)[..., :16]
    scores = mx.softmax(mx.random.normal((6, 16)), axis=-1)

    expected = switch(routed, indices, scores=scores, weighted_sum=True)
    actual = verify_moe.routed_experts(
        switch, routed, indices, scores, switch.activation.limit
    )
    assert actual is not None
    assert mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item()

    compiled = mx.compile(
        lambda r, i, s: verify_moe.routed_experts(
            switch, r, i, s, switch.activation.limit
        ),
        inputs=switch.state,
    )
    actual_compiled = compiled(routed, indices, scores)
    mx.eval(actual_compiled)
    assert mx.array_equal(
        expected.view(mx.uint16), actual_compiled.view(mx.uint16)
    ).item()


def _make_sym4_pair(num_experts: int, out_dim: int, in_dim: int, seed: int):
    mx.random.seed(seed)
    w_fp = (mx.random.normal((num_experts, out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
    wq, sc, _ = mx.quantize(w_fp, group_size=128, bits=4, mode="affine")
    sc = (mx.abs(sc) + 1e-4).astype(mx.bfloat16)
    bi = (-8.0 * sc.astype(mx.float32)).astype(mx.bfloat16)
    return wq, sc, bi


def _build_sym4_switches(num_experts: int, k: int, n: int, limit: float = 10.0):
    from omlx.patches.deepseek_v4.switch_layers import QuantizedSwitchLinear
    from omlx.patches.hy_v4 import moe_sym4

    ref = SwitchGLU(k, n, num_experts, activation=ClampedSwiGLU(limit))
    sym = SwitchGLU(k, n, num_experts, activation=ClampedSwiGLU(limit))
    for name, (out_d, in_d), seed in (
        ("gate_proj", (n, k), 11),
        ("up_proj", (n, k), 22),
        ("down_proj", (k, n), 33),
    ):
        wq, sc, bi = _make_sym4_pair(num_experts, out_d, in_d, seed)
        q = QuantizedSwitchLinear(
            in_d, out_d, num_experts, bias=False, group_size=128, bits=4
        )
        q.weight, q.scales, q.biases = wq, sc, bi
        ref[name] = q

        s = moe_sym4.SymmetricInt4SwitchLinear(out_d, in_d, num_experts)
        s.weight, s.scales = wq, sc
        sym[name] = s
    ref.eval()
    sym.eval()
    return ref, sym


def _sym4_cos(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    return (
        mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)
    ).item()


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8])
def test_sym4_decode_and_verify_parity(rows: int):
    from omlx.patches.hy_v4 import moe_sym4

    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym = _build_sym4_switches(num_experts, k, n)
    mx.random.seed(100 + rows)
    x = (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16)
    logits = mx.random.normal((rows, num_experts))
    inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
    scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(
        mx.float32
    )

    y_ref = ref(x, inds, scores=scores, weighted_sum=True)
    if y_ref.ndim == x.ndim + 1:
        y_ref = (y_ref * scores[..., None].astype(y_ref.dtype)).sum(axis=-2)
    y_sym = moe_sym4.routed_experts_sym4(sym, x, inds, scores, 10.0)
    if y_sym is None:
        y_sym = sym(x, inds, scores=scores, weighted_sum=True)
    if y_sym.ndim == x.ndim + 1:
        y_sym = (y_sym * scores[..., None].astype(y_sym.dtype)).sum(axis=-2)
    mx.eval(y_ref, y_sym)
    max_diff = mx.max(
        mx.abs(y_ref.astype(mx.float32) - y_sym.astype(mx.float32))
    ).item()
    assert _sym4_cos(y_ref, y_sym) > 0.9999
    assert max_diff < 5e-3


def test_sym4_prefill_a16_and_w4a8():
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.hy_v4 import moe_sym4

    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym = _build_sym4_switches(num_experts, k, n)
    for rows in (16, 64, 256):
        mx.random.seed(300 + rows)
        x = (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16)
        logits = mx.random.normal((rows, num_experts))
        inds = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
        scores = mx.softmax(mx.take_along_axis(logits, inds, axis=-1), axis=-1).astype(
            mx.float32
        )
        y_ref = ref(x, inds, scores=scores, weighted_sum=True)

        for proj in sym.projections():
            proj.use_w4a8 = False
        y_a16 = moe_sym4.prefill_experts_sym4(sym, x, inds, scores, 10.0)
        if y_a16 is None:
            y_a16 = sym(x, inds, scores=scores, weighted_sum=True)
        mx.eval(y_ref, y_a16)
        assert _sym4_cos(y_ref, y_a16) > 0.999999
        assert (
            mx.max(mx.abs(y_ref.astype(mx.float32) - y_a16.astype(mx.float32))).item()
            < 1e-3
        )

        if is_nax_available():
            for proj in sym.projections():
                proj.use_w4a8 = True
                proj.a8_min_tokens = 16
            y_w4a8 = moe_sym4.prefill_experts_sym4(sym, x, inds, scores, 10.0)
            assert y_w4a8 is not None
            mx.eval(y_w4a8)
            assert _sym4_cos(y_ref, y_w4a8) > 0.999


def test_sym4_sanitize_drops_biases_and_compiles(monkeypatch):
    import mlx.nn as nn

    from omlx.patches.hy_v4 import moe_sym4, verify_dispatch
    from omlx.patches.hy_v4.config import ModelConfig
    from omlx.patches.hy_v4.model import Model

    if mx.default_device() != mx.gpu:
        pytest.skip("GPU required")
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
    assert isinstance(
        model.language_model.model.layers[1].mlp.switch_mlp.gate_proj, nn.Module
    )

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
    sanitized = model.sanitize(raw)
    assert not any(".biases" in key for key in sanitized)
    sw = model.language_model.model.layers[1].mlp.switch_mlp
    assert moe_sym4.is_sym4_switch(sw)
    assert "biases" not in sw.gate_proj
    assert sw.gate_proj.input_dims == 512
    assert sw.gate_proj.output_dims == 512
    sample = mx.zeros((1, 4, 512), dtype=mx.bfloat16)
    assert model.language_model.model.layers[1]._can_compile_moe(sample)
    layer = model.language_model.model.layers[1]
    model.load_weights(list(sanitized.items()), strict=False)
    out = layer._mlp_forward(sample)
    mx.eval(out)
    assert out.shape == sample.shape


def test_sym4_w4a8_per_instance_isolation_and_unseen_rows():
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.hy_v4 import moe_sym4

    if mx.default_device() != mx.gpu or not is_nax_available():
        pytest.skip("M5 NAX GPU required")
    num_experts, k, n, top_k = 32, 512, 512, 16
    ref, sym_on = _build_sym4_switches(num_experts, k, n)
    _, sym_off = _build_sym4_switches(num_experts, k, n)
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
    y_on = moe_sym4.prefill_experts_sym4(sym_on, x, inds, scores, 10.0)
    y_off = moe_sym4.prefill_experts_sym4(sym_off, x, inds, scores, 10.0)
    assert y_on is not None and y_off is not None
    mx.eval(y_ref, y_on, y_off)
    assert _sym4_cos(y_ref, y_on) > 0.999
    assert (
        mx.max(mx.abs(y_ref.astype(mx.float32) - y_off.astype(mx.float32))).item()
        < 1e-3
    )
