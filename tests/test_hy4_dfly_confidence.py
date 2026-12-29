# SPDX-License-Identifier: Apache-2.0
"""Tests for DFly2.1 learned confidence_head loading and probability output."""

import mlx.core as mx

from omlx.patches.hy_v4.config import ModelConfig
from omlx.patches.hy_v4.model import Model


def _dfly21_conf_cfg():
    return {
        "model_type": "hy_v4_flash",
        "dfly_num_hidden_layers": 2,
        "dfly_block_size": 8,
        "dfly_mask_token_id": 127,
        "dfly_target_kv_layers": [1, 3],
        "dfly_target_index_layer": [1, 3],
        "dfly_sample_from_anchor": True,
        "dfly_mtp_fusion": "fuse012",
        "dfly_enable_lm_head_fp32": False,
        "dfly_enable_hidden_correction": False,
        "dfly_enable_logit_correction": True,
        "dfly_logit_correction_intermediate_size": 64,
        "dfly_logit_correction_rank": 16,
        "dfly_logit_correction_num_slots": 7,
        "dfly_enable_confidence_head": True,
        "dfly_confidence_head_with_lc": True,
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
            "sliding_window": 16,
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


def test_dfly21_confidence_head_loads_and_matches_linear():
    mx.random.seed(0)
    cfg = _dfly21_conf_cfg()
    model = Model(ModelConfig.from_dict(cfg))
    dfly = model.language_model.dfly
    assert "confidence_head" in dfly
    assert dfly.confidence_head.proj.weight.shape == (1, 64 + 16)

    raw = {
        "model.dfly_layers.confidence_head.proj.weight": mx.ones((1, 80), mx.bfloat16),
        "model.dfly_layers.confidence_head.proj.bias": mx.zeros((1,), mx.bfloat16),
    }
    sanitized = model.sanitize(raw)
    assert "language_model.dfly.confidence_head.proj.weight" in sanitized
    assert "language_model.dfly.confidence_head.proj.bias" in sanitized

    embed = model.language_model.model.embed_tokens
    hidden = mx.random.normal((1, 64), dtype=mx.bfloat16)
    base = mx.zeros((1, 128), dtype=mx.bfloat16)
    prev = mx.array([5], dtype=mx.int32)
    corrected, conf = dfly.correct_logits_with_confidence(embed, hidden, prev, 0, base)
    plain = dfly.correct_logits(embed, hidden, prev, 0, base)
    mx.eval(corrected, plain, conf)
    assert mx.array_equal(corrected, plain).item()
    assert conf.shape == (1,)
    assert 0.0 <= float(conf.item()) <= 1.0
