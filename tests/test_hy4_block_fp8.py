# SPDX-License-Identifier: Apache-2.0
"""Parity and model-sanitize tests for native 128x128 block-FP8 linears."""

from __future__ import annotations

import mlx.core as mx
import pytest

from omlx.patches.hy_v4 import block_fp8
from omlx.patches.hy_v4.model import dequantize_block_fp8


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 128])
@pytest.mark.parametrize(("n", "k"), [(256, 512), (512, 1024)])
def test_block_fp8_linear_matches_dequant_bf16(m, n, k):
    mx.random.seed(42)
    # Use finite E4M3 codes (0..126 and 128..254; skip 127/255 NaN)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8)
    sign = mx.random.randint(0, 2, (n, k), dtype=mx.uint8) * mx.array(128, dtype=mx.uint8)
    w_u8 = raw + sign
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    x = mx.random.normal((m, k), dtype=mx.bfloat16) * 0.25

    layer = block_fp8.BlockFP8Linear(n, k)
    layer.weight = w_u8
    layer.weight_scale = sc
    w_ref = dequantize_block_fp8(w_u8, sc)
    ref = x @ w_ref.T
    got = layer(x)
    mx.eval(ref, got)
    if m == 0:
        assert got.shape == (0, n)
        return
    assert got.dtype == mx.bfloat16
    assert not mx.isnan(got).any().item()
    assert not mx.isinf(got).any().item()
    diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
    denom = float(mx.abs(ref.astype(mx.float32)).mean().item()) + 1e-6
    assert float(diff.mean().item()) / denom < 0.005


def test_block_fp8_dequant_fast_bitwise_exact():
    mx.random.seed(11)
    n, k = 256, 1024
    raw = mx.random.randint(0, 127, (n, k), dtype=mx.uint8)
    sign = mx.random.randint(0, 2, (n, k), dtype=mx.uint8) * mx.array(128, dtype=mx.uint8)
    w_u8 = raw + sign
    sc = mx.random.uniform(0.001, 0.1, (n // 128, k // 128), dtype=mx.bfloat16)
    ref = dequantize_block_fp8(w_u8, sc)
    got = block_fp8.dequant_fast_bf16(w_u8, sc)
    mx.eval(ref, got)
    assert mx.array_equal(ref, got).item()


def test_block_fp8_sanitize_replaces_backbone_and_dfly_and_head():
    from omlx.patches.hy_v4.config import ModelConfig
    from omlx.patches.hy_v4.model import Model

    cfg_dict = {
        "model_type": "hy_v4_flash",
        "text_config": {
            "model_type": "hy_v4_flash",
            "vocab_size": 256,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "swa_num_attention_heads": 4,
            "q_lora_rank": 512,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 64,
            "v_head_dim": 64,
            "swa_qk_nope_head_dim": 64,
            "swa_qk_rope_head_dim": 64,
            "swa_v_head_dim": 64,
            "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 256,
            "routed_expert_hidden_size": 256,
            "sliding_window": 512,
            "hc_mult": 2,
        },
        "dfly_num_hidden_layers": 1,
        "dfly_target_kv_layers": [0],
        "dfly_target_index_layer": [0],
        "dfly_block_size": 4,
        "dfly_mask_token_id": 1,
        "dfly_attn_causal": True,
        "dfly_enable_ihc": False,
        "dfly_has_own_lm_head": True,
    }
    block_fp8.configure_dfly_fp8_lm_head(True)
    try:
        model = Model(ModelConfig.from_dict(cfg_dict))
        weights = {
            "model.layers.1.self_attn.linear_gate.weight": mx.zeros((256, 512), dtype=mx.uint8),
            "model.layers.1.self_attn.linear_gate.weight_scale": mx.ones((2, 4), dtype=mx.bfloat16),
            "model.dfly_layers.0.mlp.gate_proj.weight": mx.zeros((1536, 512), dtype=mx.uint8),
            "model.dfly_layers.0.mlp.gate_proj.weight_scale": mx.ones((12, 4), dtype=mx.bfloat16),
            "model.dfly_layers.lm_head.weight": mx.zeros((256, 512), dtype=mx.uint8),
            "model.dfly_layers.lm_head.weight_scale": mx.ones((2, 4), dtype=mx.bfloat16),
        }
        san = model.sanitize(weights)
        assert isinstance(
            model.language_model.model.layers[1].self_attn.linear_gate,
            block_fp8.BlockFP8Linear,
        )
        assert isinstance(
            model.language_model.dfly.layers[0].mlp.gate_proj,
            block_fp8.BlockFP8Linear,
        )
        assert isinstance(
            model.language_model.dfly.lm_head,
            block_fp8.BlockFP8Linear,
        )
        assert "language_model.layers.1.self_attn.linear_gate.weight" in san or "language_model.model.layers.1.self_attn.linear_gate.weight" in san
        assert san["language_model.model.layers.1.self_attn.linear_gate.weight"].dtype == mx.uint8
        assert san["language_model.dfly.layers.0.mlp.gate_proj.weight"].dtype == mx.uint8
        assert san["language_model.dfly.lm_head.weight"].dtype == mx.uint8
        model.load_weights(list(san.items()), strict=False)
    finally:
        block_fp8.configure_dfly_fp8_lm_head(False)
