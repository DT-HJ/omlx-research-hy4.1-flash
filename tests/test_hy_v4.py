# SPDX-License-Identifier: Apache-2.0
"""Tests for the Hy4 / Hy4-flash text models on tiny synthetic checkpoints."""

from __future__ import annotations

import gc
import io
import json
import weakref
import zlib

import numpy as np
import pytest
from PIL import Image

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_vlm.utils import load_model as load_vlm_model  # noqa: E402
from mlx_lm.models.cache import (  # noqa: E402
    BatchKVCache,
    BatchRotatingKVCache,
    CacheList,
    KVCache,
)

from omlx import oq  # noqa: E402
from omlx.adapter.output_parser import correct_tool_parser_type  # noqa: E402
from omlx.api.thinking import prompt_opens_thinking  # noqa: E402
from omlx.custom_kernels import nax  # noqa: E402
from omlx.engine.vlm import (  # noqa: E402
    _apply_template_thinking_mode,
    _count_image_tokens_real,
)
from omlx.models.vlm import VLMModelAdapter  # noqa: E402
from omlx.patches.hy_v4 import (  # noqa: E402
    apply_patch,
    exact,
    indexing,
    language,  # noqa: E402
    layers,
    verify_dispatch,
)
from omlx.patches.hy_v4.config import VisionConfig  # noqa: E402
from omlx.patches.hy_v4.flash import CompressedIndexer, Engram  # noqa: E402
from omlx.patches.hy_v4.language import set_dspark_verify_armed  # noqa: E402
from omlx.patches.hy_v4.layers import Indexer  # noqa: E402
from omlx.patches.hy_v4.model import (  # noqa: E402
    Model,
    ModelConfig,
    dequantize_block_fp8,
)
from omlx.patches.hy_v4.processor import (  # noqa: E402
    HyV4ImageProcessor,
    HyV4Processor,
)
from omlx.patches.hy_v4.rope import rope_index  # noqa: E402
from omlx.patches.hy_v4.tool_parser import parse_tool_call  # noqa: E402
from omlx.patches.hy_v4.vision import VisionModel  # noqa: E402
from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.patches.mlx_lm_mtp import cache_rollback  # noqa: E402
from omlx.patches.qwen35_verify_qmm import apply_verify_qmm_patch  # noqa: E402
from tests.test_oq import _assert_streamed_sensitivity_matches  # noqa: E402

VOCAB = 320
SEQ = 40

_COMMON = dict(
    vocab_size=VOCAB,
    hidden_size=128,
    intermediate_size=256,
    moe_intermediate_size=64,
    num_hidden_layers=6,
    num_attention_heads=4,
    q_lora_rank=64,
    kv_lora_rank=64,
    qk_nope_head_dim=32,
    qk_rope_head_dim=16,
    v_head_dim=32,
    n_routed_experts=16,
    num_experts_per_tok=4,
    routed_scaling_factor=2.5,
    # A small top-k puts the sequences below on the sparse path. Many indexer
    # heads keep exact ReLU-zero ties, which order differently, unlikely.
    index_topk=16,
    index_n_heads=16,
    index_head_dim=64,
)


def _hy4_config():
    text = dict(
        _COMMON,
        model_type="hy_v4",
        indexer_types=["full", "full", "shared", "shared", "full", "shared"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "mrope_section": [4, 2, 2],
        },
    )
    return {"model_type": "hy_v4_vl", "text_config": text}


def _flash_config():
    primes = [101, 103, 107, 109, 113, 127, 131, 137]
    text = dict(
        _COMMON,
        model_type="hy_v4_flash",
        swa_num_attention_heads=8,
        routed_expert_hidden_size=64,
        layer_types=["deepseek_sparse_attention"] * 2
        + ["sliding_attention"] * 3
        + ["deepseek_sparse_attention"],
        rope_parameters={
            "deepseek_sparse_attention": {
                "rope_type": "default",
                "rope_theta": 1e7,
                "mrope_section": [4, 2, 2],
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 1e4,
                "mrope_section": [4, 2, 2],
            },
        },
        sliding_window=8,
        compressed_indexer_compress_ratio=4,
        engram_layer_ids=[2, 5],
        engram_n_head_per_ngram=2,
        engram_n_embed_per_ngram=32,
        engram_layer_head_vocab_sizes={
            "2": [primes[0:2], primes[2:4]],
            "5": [primes[4:6], primes[6:8]],
        },
        engram_pad_id=2,
        engram_lookup_table_size=300,
    )
    return {"model_type": "hy_v4_flash", "text_config": text}


def _model(config):
    mx.random.seed(0)
    model = Model(ModelConfig.from_dict(config))
    params = []
    for name, value in tree_flatten(model.parameters()):
        if name.endswith("lookup_table"):
            params.append((name, mx.arange(value.size, dtype=mx.int32) % 250))
        elif mx.issubdtype(value.dtype, mx.floating):
            scale = value.shape[-1] ** -0.5 if value.ndim > 1 else 0.3
            noise = mx.random.normal(value.shape) * scale
            base = 1.0 if ("norm" in name or "gamma" in name) else 0.0
            params.append((name, (base + noise).astype(mx.float32)))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


def _ids(seed, n=SEQ):
    return np.random.default_rng(seed).integers(10, VOCAB - 20, size=n)


@pytest.mark.parametrize("affine", [False, True])
def test_engram_ssd_matches_resident(tmp_path, monkeypatch, affine):
    from mlx_vlm import utils

    from omlx.patches.hy_v4 import apply_patch
    from omlx.patches.hy_v4.engram_ssd import load, plan_engram_ssd

    apply_patch()
    config = _flash_config()
    config["text_config"]["engram_n_embed_per_ngram"] = 64
    weights = dict(tree_flatten(_model(config).parameters()))
    recipe = {"bits": 4, "group_size": 32, "mode": "affine"}
    index = {}
    for i, (key, value) in enumerate(list(weights.items())):
        if not key.endswith(".multi_head_embedding.embedding.weight"):
            continue
        tensors = {key: value.astype(mx.bfloat16)}
        if affine:
            prefix = key.removesuffix(".weight")
            packed, scales, biases = mx.quantize(tensors[key], **recipe)
            tensors = {key: packed}
            tensors.update({f"{prefix}.scales": scales, f"{prefix}.biases": biases})
            config.setdefault("quantization", dict(recipe))[prefix] = dict(recipe)
        shard = f"table-{i}.safetensors"
        mx.save_safetensors(str(tmp_path / shard), tensors, metadata={"format": "mlx"})
        index.update(dict.fromkeys(tensors, shard))
        del weights[key]
    mx.save_safetensors(
        str(tmp_path / "backbone.safetensors"), weights, metadata={"format": "mlx"}
    )
    index.update(dict.fromkeys(weights, "backbone.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index})
    )
    monkeypatch.setattr(utils, "load_processor", lambda *a, **k: object())
    monkeypatch.setattr(utils, "load_image_processor", lambda *a, **k: None)

    resident, _ = utils.load(tmp_path)
    expected = _run(resident, _ids(3), [24, 9, 7])
    model, _ = load(tmp_path)
    try:
        params = dict(tree_flatten(model.parameters()))
        skipped = plan_engram_ssd(tmp_path).skipped.values()
        assert not any(k in params for keys in skipped for k in keys)
        np.testing.assert_array_equal(expected, _run(model, _ids(3), [24, 9, 7]))
    finally:
        model._omlx_engram_ssd.close()


def _run(model, ids, chunks):
    cache = model.make_cache()
    outs, start = [], 0
    for size in chunks:
        chunk = mx.array(ids[None, start : start + size].astype(np.int32))
        outs.append(model.language_model(chunk, cache=cache).logits)
        start += size
    return np.array(mx.concatenate(outs, axis=1))[0]


@pytest.fixture(params=["hy4", "flash"], scope="module")
def model(request):
    return _model(_hy4_config() if request.param == "hy4" else _flash_config())


def test_flash_engram_gate_matches_bf16_pytorch():
    config = _flash_config()
    config["text_config"].update(hidden_size=8, hc_mult=1)
    engram = Engram(ModelConfig.from_dict(config).text_config, layer_id=2)
    engram.set_dtype(mx.bfloat16)
    # Unit keys and values make each output channel equal to the gate.
    for proj in (engram.key_projs[0], engram.value_proj):
        proj.weight = mx.zeros_like(proj.weight)
        proj.bias = mx.ones_like(proj.bias)
    streams = mx.array(
        [[-2, -2, -1, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 1, 1, 2]], dtype=mx.bfloat16
    )[None, :, None, :]
    ngrams = mx.zeros((1, 2, engram.max_order), dtype=mx.int32)
    out = engram(streams, ngrams, mx.ones((1, 2), dtype=mx.bool_))

    # Recorded from the Transformers gate with BF16 RMS-normalized queries.
    assert out.dtype == mx.bfloat16
    np.testing.assert_array_equal(
        out[0, :, 0, 0].astype(mx.float32), [0.21484375, 0.74609375]
    )


def test_incremental_matches_full_forward(model):
    ids = _ids(1)
    full = _run(model, ids, [SEQ])
    # Prefill, ragged chunks (open compressed-indexer groups) and decode steps.
    for chunks in ([24] + [1] * 16, [7, 7, 7, 7, 7, 5], [1] * 20 + [20]):
        np.testing.assert_allclose(_run(model, ids, chunks), full, atol=2e-4)


def test_flash_engram_submits_ids_before_prefix_only_for_ssd(tmp_path, monkeypatch):
    from omlx.patches.deepseek_v41.storage import DiskEngramEmbedding

    config = _flash_config()
    config["text_config"].update(hidden_size=8, hc_mult=1)
    engram = Engram(ModelConfig.from_dict(config).text_config, layer_id=2)
    engram.set_dtype(mx.bfloat16)
    weight = engram.multi_head_embedding.embedding.weight
    streams = mx.ones((1, 2, 1, 8), dtype=mx.bfloat16)
    ngrams = mx.zeros((1, 2, engram.max_order), dtype=mx.int32)
    keep = mx.ones((1, 2), dtype=mx.bool_)
    table_path = tmp_path / "engram.safetensors"
    mx.save_safetensors(str(table_path), {"weight": weight})
    submitted = []
    by_lookup = []
    async_eval = mx.async_eval
    lookup = Engram.lookup
    verifying = True

    def record(array):
        submitted.append(array)
        async_eval(array)

    def record_lookup(self, rows):
        by_lookup.append(len(submitted))
        return lookup(self, rows)

    monkeypatch.setattr(mx, "async_eval", record)
    monkeypatch.setattr(Engram, "lookup", record_lookup)
    monkeypatch.setattr(
        verify_dispatch, "eligible", lambda rows: verifying and rows == 2
    )

    engram(streams, ngrams, keep)
    assert submitted == []
    reader = DiskEngramEmbedding(table_path, "weight", None)
    engram.multi_head_embedding.embedding = reader
    try:
        verifying = False
        expected = engram(streams, ngrams, keep)
        assert submitted == []
        verifying = True
        actual = engram(streams, ngrams, keep)
        assert len(submitted) == 2 and submitted[1] is streams
        assert by_lookup == [0, 0, 2]
        np.testing.assert_array_equal(submitted[0], engram.hash_rows(ngrams))
        np.testing.assert_array_equal(
            actual.astype(mx.float32), expected.astype(mx.float32)
        )
    finally:
        reader.close()


def _batch_cache(model, left):
    caches = []
    for c in model.make_cache():
        if isinstance(c, CacheList):
            caches.append(CacheList(*[BatchKVCache(left) for _ in c.caches]))
        else:
            caches.append(BatchRotatingKVCache(c.max_size, left))
    return caches


@pytest.mark.parametrize("short", [20, 8])
def test_left_padded_batch_rows_match_single_runs(model, short):
    # A short row (8 tokens) has fewer visible keys or closed groups than the
    # indexer keeps, so its selection also covers masked slots.
    a, b = _ids(2), _ids(3, n=short + 14)
    pa, pb = 26, short
    pad = pa - pb
    lm = model.language_model
    cache = _batch_cache(model, [0, pad])
    prompt = np.stack([a[:pa], np.concatenate([np.zeros(pad, int), b[:pb]])])
    out = lm(mx.array(prompt.astype(np.int32)), cache=cache).logits
    rows = [[np.array(out[0, -1])], [np.array(out[1, -1])]]
    for step in range(14):
        nxt = np.array([[a[pa + step]], [b[pb + step]]], dtype=np.int32)
        out = lm(mx.array(nxt), cache=cache).logits
        rows[0].append(np.array(out[0, -1]))
        rows[1].append(np.array(out[1, -1]))
    for seq, start, got in ((a, pa, rows[0]), (b, pb, rows[1])):
        single = _run(model, seq, [len(seq)])
        expected = single[start - 1 : start - 1 + len(got)]
        np.testing.assert_allclose(np.stack(got), expected, atol=2e-4)


def _with_dfly(config):
    return dict(
        config,
        dfly_num_hidden_layers=2,
        dfly_block_size=4,
        dfly_mask_token_id=VOCAB - 1,
        dfly_target_kv_layers=[1, 5],
        dfly_target_index_layer=[1, 5],
    )


def _with_dfly21(config):
    return dict(
        _with_dfly(config),
        dfly_block_size=8,
        dfly_sample_from_anchor=True,
        dfly_mtp_fusion="fuse012",
        dfly_enable_lm_head_fp32=False,
        dfly_enable_hidden_correction=False,
        dfly_enable_logit_correction=True,
        dfly_logit_correction_num_slots=7,
        dfly_logit_correction_rank=128,
    )


def _draft_block(lm, hidden, row, anchor, cache):
    block, _ = lm.dspark_forward(
        hidden[:, : row + 1], mx.array([int(anchor)]), cache, draft_length=3
    )
    return np.array(lm.dspark_step_logits(block, 2, mx.array([int(anchor)])))


@pytest.mark.parametrize("kind", ["hy4", "flash", "flash-dfly21"])
def test_dfly_cycles_roll_back_to_the_accepted_prefix(kind):
    # Verify blocks of 4 on an 8-slot sliding window rotate the ring, close
    # compressed-indexer groups and extend the Engram history; a rejected
    # tail must leave every cache as if only the accepted prefix had run.
    cache_rollback.apply()
    config = _hy4_config() if kind == "hy4" else _flash_config()
    with_dfly = _with_dfly21 if kind == "flash-dfly21" else _with_dfly
    model = _model(with_dfly(config))
    lm = model.language_model
    lm.configure_mtp(True, 3)
    seq = _ids(4, n=SEQ + 8)
    reference = _run(model, seq, [len(seq)])

    cache = model.make_cache()
    committed = 20
    out = lm(
        mx.array(seq[None, :committed].astype(np.int32)),
        cache=cache,
        return_hidden=True,
    )
    row = committed - 1
    for accepted in (3, 0, 1, 2, 3):
        anchor = seq[committed]
        drafted = _draft_block(lm, out.hidden_states[0], row, anchor, cache)
        fresh = model.make_cache()
        plain = lm(
            mx.array(seq[None, :committed].astype(np.int32)),
            cache=fresh,
            return_hidden=True,
        )
        expected = _draft_block(
            lm, plain.hidden_states[0], committed - 1, anchor, fresh
        )
        np.testing.assert_allclose(drafted, expected, atol=2e-4)

        block = seq[committed : committed + 4].copy()
        block[accepted + 1 :] += 1
        cache_rollback.set_undo_armed(True)
        try:
            out = lm(
                mx.array(block[None].astype(np.int32)), cache=cache, return_hidden=True
            )
        finally:
            cache_rollback.set_undo_armed(False)
        np.testing.assert_allclose(
            np.array(out.logits[0, : accepted + 1]),
            reference[committed : committed + accepted + 1],
            atol=2e-4,
        )
        assert lm.mtp_partial_rollback(cache, accepted, 3)
        committed += accepted + 1
        row = accepted


def _quantized_model(kind, bits, dfly=False, calm=False, dtype=mx.bfloat16):
    config = _hy4_config() if kind == "hy4" else _flash_config()
    if calm:
        # No discrete routing or slot selection, and wide logit gaps, so batch
        # rounding (in fp32) does not flip a token; logic errors still do.
        config["text_config"].update(
            n_routed_experts=4, num_experts_per_tok=4, index_topk=64
        )
    model = _model(_with_dfly(config) if dfly else config)
    if calm:
        lm = model.language_model
        lm.lm_head.weight = lm.lm_head.weight * 8
    model.set_dtype(dtype)
    if bits:
        mxfp8 = bits == "mxfp8"
        nn.quantize(
            model.language_model,
            group_size=32 if mxfp8 else 64,
            bits=8 if mxfp8 else bits,
            mode="mxfp8" if mxfp8 else "affine",
            # oQ keeps the compressed indexer's fp32 key pooling in float.
            class_predicate=lambda path, m: hasattr(m, "to_quantized")
            and not isinstance(m, nn.Embedding)
            and "compressed_indexer.key_" not in path
            and m.weight.shape[-1] % 64 == 0,
        )
    mx.eval(model.parameters())
    return model


def _decode_logits(lm, cache, tokens):
    return [
        lm(mx.array([[int(t)]], dtype=mx.int32), cache=cache).logits for t in tokens
    ]


@pytest.mark.parametrize(
    ("kind", "bits", "batched"),
    [
        ("hy4", None, False),
        ("hy4", 4, True),
        ("hy4", 3, False),
        ("hy4", "mxfp8", True),
        ("flash", None, True),
        ("flash", 4, False),
        ("flash", 3, True),
        ("flash", "mxfp8", False),
    ],
)
def test_exact_verify_rows_match_decode(monkeypatch, kind, bits, batched):
    # Past the index top-k and the 8-slot sliding window, so sparse selection
    # and a rotated ring are both in play. mlx-lm's generator hands even one
    # request one-row batch caches.
    apply_verify_qmm_patch()
    cache_rollback.apply()
    monkeypatch.setattr(language, "EXACT_VERIFY", True)
    model = _quantized_model(kind, bits)
    lm = model.language_model
    ids = _ids(7, n=SEQ)
    prompt, block = 28, 6

    def primed():
        cache = _batch_cache(model, [0]) if batched else model.make_cache()
        lm(mx.array(ids[None, :prompt].astype(np.int32)), cache=cache)
        return cache

    decoded = _decode_logits(lm, primed(), ids[prompt : prompt + block])
    cache = primed()
    cache_rollback.set_undo_armed(True)
    set_dspark_verify_armed(True)
    try:
        rows = lm(
            mx.array(ids[None, prompt : prompt + block].astype(np.int32)), cache=cache
        ).logits
    finally:
        set_dspark_verify_armed(False)
        cache_rollback.set_undo_armed(False)
    assert mx.array_equal(rows, mx.concatenate(decoded, axis=1)).item()

    # Keep the bonus row and two drafts, then both caches decode alike.
    assert lm.mtp_partial_rollback(cache, accepted=2, num_drafts=block - 1)
    reference = primed()
    _decode_logits(lm, reference, ids[prompt : prompt + 3])
    tail = ids[prompt + 3 : prompt + 6] + 1
    for got, want in zip(
        _decode_logits(lm, cache, tail), _decode_logits(lm, reference, tail)
    ):
        assert mx.array_equal(got, want).item()


def test_exact_block_kernels_match_one_row_calls():
    # Release-sized layers: the weight-once MXFP8 kernel and the bf16-storage
    # fp32 head, whose tiny-model shapes take the per-row fallback instead.
    linear = nn.Linear(512, 1024, bias=False)
    linear.weight = mx.random.normal((1024, 512)) * 0.05
    mxfp8 = linear.to_quantized(group_size=32, bits=8, mode="mxfp8")
    head = nn.Linear(256, 4096, bias=False)
    head.weight = (mx.random.normal((4096, 256)) * 0.05).astype(mx.bfloat16)
    x = mx.random.normal((1, 7, 512)).astype(mx.bfloat16)
    h = mx.random.normal((1, 7, 256)).astype(mx.bfloat16)
    one_x = [mxfp8(x[:, i : i + 1]) for i in range(7)]
    one_h = [exact.fp32_head(head, h[:, i : i + 1]) for i in range(7)]
    one_d = [head(h[:, i : i + 1]) for i in range(7)]
    assert mx.array_equal(
        exact.fp32_head(head, h), mx.concatenate(one_h, axis=1)
    ).item()
    exact.set_armed(True)
    try:
        with exact.scope(mx.zeros((1, 7), dtype=mx.int32), [None]):
            rows_x = exact.linear(mxfp8, x)
            rows_h = exact.fp32_head(head, h)
            rows_d = exact.linear(head, h)
    finally:
        exact.set_armed(False)
    assert mx.array_equal(rows_x, mx.concatenate(one_x, axis=1)).item()
    assert mx.array_equal(rows_d, mx.concatenate(one_d, axis=1)).item()
    assert rows_h.dtype == mx.float32
    assert mx.array_equal(rows_h, mx.concatenate(one_h, axis=1)).item()


@pytest.mark.skipif(not indexing.available(), reason="needs sparse_index kernels")
def test_exact_block_index_selection_matches_one_row_decode():
    # Release geometry past the top-k, where a verify block scores its rows
    # in one decode-kernel call; each row must select what its decode step did.
    config = _hy4_config()
    config["text_config"].update(
        index_topk=2048, index_n_heads=32, index_head_dim=128, hidden_size=256
    )
    args = ModelConfig.from_dict(config).text_config
    indexer = Indexer(args)
    mx.random.seed(5)
    indexer.update(
        tree_unflatten(
            [
                (k, mx.random.normal(v.shape) * v.shape[-1] ** -0.5)
                for k, v in tree_flatten(indexer.parameters())
            ]
        )
    )
    indexer.set_dtype(mx.bfloat16)
    prompt, rows = 2100, 6
    x = mx.random.normal((1, prompt + rows, args.hidden_size)).astype(mx.bfloat16)
    qr = mx.random.normal((1, prompt + rows, args.q_lora_rank)).astype(mx.bfloat16)

    def primed():
        cache = KVCache()
        indexer(x[:, :prompt], qr[:, :prompt], None, cache)
        return cache

    cache = primed()
    decoded = [
        indexer(
            x[:, prompt + i : prompt + i + 1],
            qr[:, prompt + i : prompt + i + 1],
            None,
            cache,
            prompt + i,
        )
        for i in range(rows)
    ]
    cache = primed()
    mask = mx.arange(prompt, prompt + rows)[:, None] >= mx.arange(prompt + rows)
    exact.set_armed(True)
    try:
        with exact.scope(mx.zeros((1, rows), dtype=mx.int32), [cache]):
            block = indexer(x[:, prompt:], qr[:, prompt:], mask, cache, prompt)
    finally:
        exact.set_armed(False)
    assert len(block) == rows
    for got, want in zip(block, decoded):
        assert mx.array_equal(got, want).item()


def _generate(model, prompts, count, use_mtp, depth=3):
    """Greedy tokens per prompt from mlx-lm's BatchGenerator with the MTP loop."""
    from types import SimpleNamespace

    from mlx_lm.generate import BatchGenerator

    from omlx.models.vlm import VLMModelAdapter

    lm = model.language_model
    lm.configure_mtp(use_mtp, depth)
    lm._omlx_mtp_depth_fixed = True
    adapter = VLMModelAdapter(
        SimpleNamespace(
            config=SimpleNamespace(model_type=lm.model_type), language_model=lm
        )
    )
    generator = BatchGenerator(
        adapter,
        max_tokens=count,
        prefill_step_size=512,
        sampler=lambda lp: mx.argmax(lp, -1),
    )
    tokens = {}
    try:
        uids = generator.insert([list(map(int, p)) for p in prompts])
        for _ in range(8 * count):
            _, responses = generator.next()
            for r in responses:
                tokens.setdefault(r.uid, []).append(r.token)
            if all(len(tokens.get(u, [])) >= count for u in uids):
                break
    finally:
        generator.close()
    return [tokens[u][:count] for u in uids]


@pytest.mark.parametrize(("kind", "bits"), [("hy4", 4), ("flash", 3)])
def test_mtp_generation_matches_greedy(monkeypatch, kind, bits):
    """Through the generator (draft, exact verify, accept, rollback), alone and
    with a second request, MTP emits each request's own greedy tokens."""
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

    assert apply_mlx_lm_mtp_patch()
    monkeypatch.setattr(language, "EXACT_VERIFY", True)
    model = _quantized_model(kind, bits, dfly=True)
    lm = model.language_model
    drafts = []
    original = type(lm).dspark_forward

    def tracked(self, *args, **kwargs):
        drafts.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(lm), "dspark_forward", tracked)
    prompt = _ids(11, n=26)
    expected = _generate(model, [prompt], 12, use_mtp=False)
    assert _generate(model, [prompt], 12, use_mtp=True) == expected
    assert drafts, "the MTP loop must draft"


def test_dfly21_anchor_generation(monkeypatch):
    assert apply_mlx_lm_mtp_patch()
    monkeypatch.setattr(language, "EXACT_VERIFY", True)
    model = _model(_with_dfly21(_flash_config()))
    model.set_dtype(mx.bfloat16)
    lm = model.language_model
    step = type(lm).dspark_step_logits
    seen = set()

    def track(self, block, index, previous):
        seen.add((block[0].shape[1], index))
        return step(self, block, index, previous)

    monkeypatch.setattr(type(lm), "dspark_step_logits", track)
    prompt = [_ids(12, n=26)]
    expected = _generate(model, prompt, 16, use_mtp=False)
    assert _generate(model, prompt, 16, use_mtp=True, depth=7) == expected
    assert (7, 6) in seen


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="prepares on the GPU")
def test_dfly21_block_prepared_before_the_rollback_matches_one_after(monkeypatch):
    cache_rollback.apply()
    config = _with_dfly21(_flash_config())
    config["text_config"]["index_topk"] = 2048
    model = _model(config)
    model.set_dtype(mx.bfloat16)
    model.eval()
    lm = model.language_model
    lm.configure_mtp(True, 7)
    ids = mx.array(_ids(5, n=2108)[None])
    for accepted, depth in ((7, 7), (3, 4), (0, 1)):
        cache = model.make_cache()
        lm(ids[:, :2100], cache=cache, skip_logits=True)
        cache_rollback.set_undo_armed(True)
        try:
            hidden = lm(ids[:, 2100:], cache=cache, return_hidden=True).hidden_states[0]
        finally:
            cache_rollback.set_undo_armed(False)
        anchor = mx.array([9])
        early = lm.dspark_prepare_block(
            cache, hidden, mx.array([accepted]), anchor, 7, depth
        )()
        assert lm.mtp_partial_rollback(cache, accepted, 7)
        late, _ = lm.dspark_forward(
            hidden[:, : accepted + 1], anchor, cache, draft_length=depth
        )
        assert early[0].shape[1] == depth
        for before, after in zip(early, late, strict=True):
            assert mx.array_equal(before, after)


def test_dfly21_draft_math_follows_the_reference_formulas():
    config = ModelConfig.from_dict(_with_dfly21(_flash_config()))
    draft = _model(_with_dfly21(_flash_config())).language_model.dfly
    draft.layers, draft.final_norm = [], nn.Identity()
    weights = {k: np.array(v, np.float64) for k, v in tree_flatten(draft.parameters())}
    eps = config.text_config.rms_norm_eps
    rng = np.random.default_rng(0)
    table = rng.normal(size=(VOCAB, 128))
    hidden = rng.normal(size=128)

    def norm(x, name):
        return x / np.sqrt(np.mean(x * x) + eps) * weights[name + ".weight"]

    def embed(ids):
        return mx.array(table, dtype=mx.float32)[ids]

    rows = draft.block_hidden(
        embed, mx.array(hidden, dtype=mx.float32)[None, None], mx.array([7]), 0, [], 5
    )
    z = [norm(table[7], "mtp_fusion.enorm"), norm(hidden, "mtp_fusion.hnorm")]
    fused = weights["mtp_fusion.eh_proj.weight"] @ np.concatenate(z)
    expected = table[[7] + [VOCAB - 1] * 4]
    for row, gate in enumerate(("gate", "gate1", "gate2")):
        expected[row] += weights[f"mtp_fusion.{gate}"] * fused
    np.testing.assert_allclose(rows[0], expected, atol=1e-4)

    base = rng.normal(size=VOCAB)
    lc = "logit_correction."
    z = [norm(hidden, lc + "hidden_norm"), norm(table[9], lc + "embed_norm")]
    gate, up = (
        weights[f"{lc}{name}.weight"] @ np.concatenate(z)
        for name in ("gate_proj", "up_proj")
    )
    low_rank = weights[lc + "down_proj.weight"] @ (gate / (1 + np.exp(-gate)) * up)
    for slot in (0, 6):
        got = draft.correct_logits(
            embed,
            mx.array(hidden, dtype=mx.float32)[None],
            mx.array([9]),
            slot,
            mx.array(base, dtype=mx.float32)[None],
        )
        scaled = low_rank * weights[lc + "slot_scale"][slot]
        expected = base + weights[lc + "out_proj.weight"] @ scaled
        np.testing.assert_allclose(got[0], expected, atol=1e-4)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"dfly_enable_hidden_correction": True}, "either hidden or logit"),
        ({"dfly_logit_correction_num_slots": 6}, "scales 6 slots of a 7-draft"),
        ({"dfly_mtp_fusion": "fuse9"}, "Unsupported DFly fusion"),
    ],
)
def test_dfly21_rejects_layouts_it_cannot_draft(override, message):
    config = dict(_with_dfly21(_flash_config()), **override)
    with pytest.raises(ValueError, match=message):
        Model(ModelConfig.from_dict(config))


def _draft_as_released(weights):
    draft = {
        k.replace("language_model.dfly.", "model.dfly_layers.").replace(
            "_layers.layers.", "_layers."
        ): v
        for k, v in weights.items()
        if k.startswith("language_model.dfly.")
    }
    for key in [k for k in draft if k.endswith("embed_q.weight")]:
        base = key.removesuffix("embed_q.weight")
        q, v = draft.pop(key), draft.pop(base + "unembed_out.weight")
        both = mx.concatenate([q.swapaxes(-1, -2), v], axis=1)
        draft[base + "kv_b_proj.weight"] = both.reshape(-1, both.shape[-1])
    draft["model.dfly_layers.confidence_head.proj.weight"] = mx.zeros((1, 128))
    return draft


def _bf16_parameters(model):
    return {
        k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
        for k, v in tree_flatten(model.parameters())
    }


@pytest.mark.parametrize("with_dfly", [_with_dfly, _with_dfly21])
def test_oq_build_with_its_drafter_loads(tmp_path, with_dfly):
    apply_patch()
    config = with_dfly(_flash_config())
    weights = _bf16_parameters(_model(config))
    target = {k: v for k, v in weights.items() if ".dfly." not in k}
    source, out = tmp_path / "source", tmp_path / "oq"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(config))
    released = {**target, **_draft_as_released(weights)}
    mx.save_safetensors(str(source / "model.safetensors"), released)

    loaded = load_vlm_model(source, strict=True)
    for key, value in tree_flatten(loaded.parameters()):
        assert mx.array_equal(value, weights[key]), key

    oq.quantize_oq_streaming(
        str(source),
        str(out),
        4,
        preserve_mtp=True,
        sensitivity_map_override=dict.fromkeys(range(6), 0.01),
    )
    draft = load_vlm_model(out, strict=True).language_model.dfly
    assert isinstance(draft.layers[0].mlp.gate_proj, nn.QuantizedLinear)

    shard = next(out.glob("*.safetensors"))
    tensors = mx.load(str(shard))
    del tensors["language_model.dfly.layers.0.mlp.gate_proj.biases"]
    (out / "model.safetensors.index.json").unlink(missing_ok=True)
    mx.save_safetensors(str(shard), tensors)
    with pytest.raises(ValueError, match="dfly.layers.0.mlp.gate_proj.biases"):
        load_vlm_model(out, strict=True)


def test_int4_release_loads(tmp_path):
    apply_patch()
    config = _with_dfly21(_flash_config())
    config["text_config"].update(
        routed_expert_hidden_size=128, moe_intermediate_size=128
    )
    weights = _bf16_parameters(_model(config))
    released = {
        k.removeprefix("language_model."): v
        for k, v in weights.items()
        if ".dfly." not in k and ".switch_mlp." not in k
    }
    released.update(_draft_as_released(weights))
    expected = {}

    def pack(*shape):
        codes = mx.random.randint(0, 16, (*shape[:-1], shape[-1] // 8, 8))
        shifts = 4 * mx.arange(8, dtype=mx.uint32)
        words = (codes.astype(mx.uint32) << shifts).sum(axis=-1).view(mx.int32)
        scales = mx.full((*shape[:-1], shape[-1] // 128), 0.25, mx.bfloat16)
        return words, scales, (codes.flatten(-2) - 8) * 0.25

    for layer in range(1, 6):
        source = f"model.layers.{layer}.mlp.experts"
        target = f"model.layers.{layer}.mlp.switch_mlp"
        for name, rows in (("gate_up_proj", 256), ("down_proj", 128)):
            words, scales, value = pack(16, rows, 128)
            released[f"{source}.{name}_packed"] = words
            released[f"{source}.{name}_scale"] = scales
            expected[f"{target}.{name}"] = value
        both = expected.pop(f"{target}.gate_up_proj")
        expected[f"{target}.gate_proj"] = both[:, :128]
        expected[f"{target}.up_proj"] = both[:, 128:]
    for name in ("gate_proj", "up_proj", "down_proj", "out_proj"):
        base = f"model.dfly_layers.logit_correction.{name}"
        shape = released.pop(f"{base}.weight").shape
        words, scales, expected[f"dfly.logit_correction.{name}"] = pack(*shape)
        released[f"{base}.weight_packed"] = words
        released[f"{base}.weight_scale"] = scales
        released[f"{base}.weight_shape"] = mx.array(shape)
    released["model.dfly_layers.lm_head.weight"] = mx.zeros((VOCAB, 128), mx.uint8)
    released["model.dfly_layers.lm_head.weight_scale"] = mx.ones((3, 1), mx.bfloat16)

    int4 = {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
    fp8 = {"num_bits": 8, "type": "float", "block_structure": [128, 128]}
    config["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
            "linear_fp8": {"format": "float-quantized", "weights": fp8},
            "moe_int4": {"format": "pack-quantized", "weights": int4},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), released)

    model = load_vlm_model(tmp_path, strict=True)
    modules = dict(model.language_model.named_modules())
    for path, value in expected.items():
        m = modules[path]
        biases = m.biases if hasattr(m, "biases") else -8 * m.scales
        got = mx.dequantize(m.weight, m.scales, biases, m.group_size, m.bits)
        assert mx.array_equal(got, value), path
        assert memoryview(m.weight).c_contiguous, path


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_mtp_drafts_for_concurrent_requests(monkeypatch, kind):
    """Two requests draft at once, each from its own caches.

    In fp32 the batched and single-request arithmetic agree far below the
    logit gaps, so each request must emit what it emits alone.
    """
    from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch

    assert apply_mlx_lm_mtp_patch()
    model = _quantized_model(kind, None, dfly=True, calm=True, dtype=mx.float32)
    lm = model.language_model
    drafts, caches = [], []
    original, note = type(lm).dspark_forward, type(lm)._note_position_delta

    def tracked(self, *args, **kwargs):
        drafts.append(1)
        return original(self, *args, **kwargs)

    def noted(self, positions, cache, length):
        caches.append(weakref.ref(cache[0]))
        return note(self, positions, cache, length)

    monkeypatch.setattr(type(lm), "dspark_forward", tracked)
    monkeypatch.setattr(type(lm), "_note_position_delta", noted)
    prompts = [_ids(11, n=26), _ids(12, n=19)]
    expected = [_generate(model, [p], 10, use_mtp=False)[0] for p in prompts]
    drafts.clear()
    assert _generate(model, prompts, 10, use_mtp=True) == expected
    assert len(drafts) > 2
    gc.collect()
    assert caches and not any(ref() for ref in caches)


def test_concurrent_mtp_rows_verify_at_one_buffer_size(monkeypatch):
    assert apply_mlx_lm_mtp_patch()
    model = _quantized_model("flash", None, dfly=True, calm=True, dtype=mx.float32)
    widths = []
    verify = bg._run_verify_cycle

    def tracked(row, state):
        verify(row, state)
        widths.append(row.prompt_cache[0].caches[0].keys.shape[2])

    monkeypatch.setattr(bg, "_run_verify_cycle", tracked)
    _generate(model, [_ids(11, n=26), _ids(12, n=19)], 10, use_mtp=True)
    assert len(widths) > 4
    assert set(widths) == {768}


def _checkpoint(path, cfg, model):
    """Save a tiny model as an oMLX-layout BF16 checkpoint."""
    weights = {
        k: v.astype(mx.bfloat16) if v.dtype == mx.float32 else v
        for k, v in tree_flatten(model.parameters())
    }
    path.mkdir()
    (path / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(path / "model.safetensors"), weights)


def test_calibration_walk_matches_native_forward(model):
    # Past the index top-k, so shared indexer layers read the carried top-k.
    lm, core = model.language_model, model.language_model.model
    tokens = mx.array(_ids(5, n=24)[None].astype(np.int32))
    inputs = core.embed_tokens(tokens)
    inputs, masks, state = oq._prepare_layer_inputs(model, model.layers, tokens, inputs)
    for i, layer in enumerate(model.layers):
        inputs, aux = oq._forward_layer_result(
            layer, inputs, masks[i], state, layer_idx=i
        )
        oq._commit_layer_forward_aux(state, i, aux)
    engram = lm._engram_inputs(tokens, None) if lm.config.engram_layer_ids else None
    native = core(tokens, engram_inputs=engram)
    assert mx.array_equal(core.norm(core.hc_head(inputs)), native).item()


def test_text_decode_leaves_no_unread_position_history():
    lm = _model(_flash_config()).language_model
    cache = lm.make_cache()
    for token in (11, 12, 13, 14, 15, 16):
        mx.eval(lm(mx.array([[token]]), cache=cache).logits)
    graph = io.StringIO()
    mx.export_to_dot(graph, cache[0].caches[2].values)
    assert graph.getvalue().count("SliceUpdate") <= 1


@pytest.mark.parametrize("config", [_hy4_config, _flash_config])
def test_short_context_leaves_no_unread_index_history(config):
    lm = _model(config()).language_model
    cache = lm.make_cache()
    for token in (11, 12, 13, 14, 15, 16):
        mx.eval(lm(mx.array([[token]]), cache=cache).logits)
    index = cache[0].caches[1]
    for array in (index.keys, index.values):
        graph = io.StringIO()
        mx.export_to_dot(graph, array)
        assert graph.getvalue().count("SliceUpdate") <= 1


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_streamed_calibration_matches_resident(tmp_path, monkeypatch, kind):
    from mlx_vlm.utils import load_model

    from omlx.patches.hy_v4 import apply_patch

    apply_patch()
    cfg = _hy4_config() if kind == "hy4" else _flash_config()
    schedule = "indexer_types" if kind == "hy4" else "layer_types"
    cfg["text_config"].update(
        {"num_hidden_layers": 4, schedule: cfg["text_config"][schedule][:4]}
    )
    source = tmp_path / "source"
    _checkpoint(source, cfg, _model(cfg))
    resident_model = load_model(source, lazy=False, strict=True)
    tokens = mx.array(np.stack([_ids(10 + i, n=12) for i in range(4)]).astype(np.int32))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)
    monkeypatch.setattr("mlx_lm.tokenizer_utils.load", lambda *a, **kw: object())
    resident, _ = oq._collect_imatrix_from_model(
        resident_model,
        object(),
        cfg,
        calib_dataset=oq._OQE_CALIB_DATASET,
        num_samples=2,
        seq_length=12,
    )
    streamed = oq._load_or_collect_imatrix(
        str(source),
        cfg,
        cache_path=str(tmp_path / "imatrix.npz"),
        reuse_cache=False,
        num_samples=2,
        seq_length=12,
        strict=True,
        trust_remote_code=False,
        stream_calibration=True,
        require_mtp_entries=False,
    )
    assert "language_model.lm_head" in streamed.entries
    assert streamed.entries.keys() == resident.keys()
    if kind == "flash":
        indexer = "language_model.model.layers.0.self_attn.compressed_indexer"
        assert f"{indexer}.query_projection" in streamed.entries
    for name, entry in resident.items():
        np.testing.assert_array_equal(streamed.entries[name].counts, entry.counts)
        np.testing.assert_allclose(
            streamed.entries[name].in_sum2, entry.in_sum2, rtol=1e-5
        )


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_streamed_sensitivity_matches_resident(tmp_path, monkeypatch, kind):
    apply_patch()
    cfg = _hy4_config() if kind == "hy4" else _flash_config()
    schedule = "indexer_types" if kind == "hy4" else "layer_types"
    cfg["text_config"].update(
        {"num_hidden_layers": 4, schedule: cfg["text_config"][schedule][:4]}
    )
    tmp_path.joinpath("config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        dict(tree_flatten(_model(cfg).parameters())),
    )
    tokens = mx.array(np.stack([_ids(10 + i, n=12) for i in range(2)]).astype(np.int32))
    _assert_streamed_sensitivity_matches(
        monkeypatch,
        tmp_path,
        cfg,
        tokens,
        lambda: load_vlm_model(tmp_path, lazy=False, strict=True),
    )


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_bf16_sensitivity_at_release_head_widths(monkeypatch, kind):
    apply_patch()
    cfg = _hy4_config() if kind == "hy4" else _flash_config()
    schedule = "indexer_types" if kind == "hy4" else "layer_types"
    cfg["text_config"].update(
        {
            "num_hidden_layers": 2,
            schedule: cfg["text_config"][schedule][:2],
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "v_head_dim": 256,
        }
    )
    model = _model(cfg)
    model.set_dtype(mx.bfloat16)
    tokens = mx.array(np.stack([_ids(10 + i, n=32) for i in range(2)]).astype(np.int32))
    monkeypatch.setattr(oq, "_load_calibration_data", lambda *a, **kw: tokens)

    scores = oq._measure_sensitivity_from_model(model, object(), cfg, 3)

    assert sorted(scores) == [0, 1]
    assert all(np.isfinite(v) and v > 0 for v in scores.values())


@pytest.mark.skipif(not indexing.available(), reason="needs sparse_index kernels")
@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_native_index_selection_matches_mlx(monkeypatch, kind):
    # Release geometry: 128-dim heads, top-k 2048 (512 flash groups).
    config = _hy4_config() if kind == "hy4" else _flash_config()
    config["text_config"].update(
        index_topk=2048,
        index_n_heads=32,
        index_head_dim=128,
        compressed_indexer_num_attention_heads=16,
        compressed_indexer_head_dim=128,
    )
    args = ModelConfig.from_dict(config).text_config
    indexer = Indexer(args) if kind == "hy4" else CompressedIndexer(args)
    mx.random.seed(3)
    indexer.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * v.shape[-1] ** -0.5).astype(v.dtype))
                for k, v in tree_flatten(indexer.parameters())
            ]
        )
    )
    total = 2600
    x = mx.random.normal((2, total, args.hidden_size)).astype(mx.bfloat16)
    qr = mx.random.normal((2, total, args.q_lora_rank)).astype(mx.bfloat16)
    mask = mx.arange(total)[:, None] >= mx.arange(total)
    native = np.array(indexer(x, qr, mask, None))
    monkeypatch.setattr(indexing, "available", lambda: False)
    reference = np.array(indexer(x, qr, mask, None))
    assert native.shape == reference.shape
    overlap = []
    for a, b in zip(
        native.reshape(-1, native.shape[-1]), reference.reshape(-1, native.shape[-1])
    ):
        a, b = set(a[a < total]), set(b[b < total])
        assert len(a) == len(b)
        overlap.append(len(a & b) / max(len(b), 1))
    # bf16 scores reorder only near-ties at the cutoff.
    assert np.mean(overlap) > 0.995 and np.min(overlap) > 0.95


@pytest.mark.skipif(not indexing.available(), reason="needs sparse_index kernels")
@pytest.mark.parametrize(
    ("batch", "length", "count"),
    [(1, 1, 4096), (2, 1, 2048), (1, 5, 32768)],
)
def test_flash_decode_16h_matches_mlx(batch, length, count):
    if not indexing.decode_rows_ready(16, 4096, mx.bfloat16):
        pytest.skip("needs 16-head dsa_decode_scores kernel")
    mx.random.seed(17 + batch + length)
    q = (mx.random.normal((batch, 16, length, 128)) * 0.3).astype(mx.bfloat16)
    keys = (mx.random.normal((batch, 1, count, 128)) * 0.3).astype(mx.bfloat16)
    w = (mx.random.normal((batch, length, 16)) * 0.3).astype(mx.float32)

    if batch == 1 and length == 1:
        assert indexing.scores(q, keys[:, :, :2048, :], w, causal=False) is None
    got = (
        indexing.scores(q, keys, w, causal=False)
        if length == 1
        else indexing.decode_batch_scores(q, keys, w)
    )
    assert got is not None
    assert got.shape == (batch, 1, length, count)
    dots = q.astype(mx.float32) @ keys.astype(mx.float32).swapaxes(-1, -2)
    ref = (mx.maximum(dots, 0.0) * w.swapaxes(-1, -2)[..., None]).sum(
        axis=1, keepdims=True
    )
    g_np, r_np = np.array(got.astype(mx.float32)), np.array(ref)
    assert np.max(np.abs(g_np - r_np)) / max(np.max(np.abs(r_np)), 1e-6) < 2e-2

    indexer = CompressedIndexer(ModelConfig.from_dict(_flash_config()).text_config)
    own = mx.full((batch, length), count, dtype=mx.int32)
    valid = mx.ones((batch, count), dtype=mx.bool_)
    native = indexer._native_select(q, keys[:, 0], w, own, valid, 511)
    assert native is not None
    chosen, picked = native
    assert bool(mx.all(picked).item())
    ref_top = np.array(mx.argpartition(-ref[:, 0], kth=510, axis=-1)[..., :511])
    got_top = np.array(chosen)
    for a, b_row in zip(got_top.reshape(-1, 511), ref_top.reshape(-1, 511)):
        assert len(set(a) & set(b_row)) / 511 > 0.98


def _sparse_reference(q, kv, idx, scale, q_pe, k_pe, sinks):
    """fp32 sparse MLA with sinks: softmax over each row's usable slots."""
    total, length = kv.shape[2], q.shape[2]
    rows = []
    for i in range(length):
        sel = idx[0, 0, i]
        valid = (sel >= 0) & (sel < total) & (sel <= total - length + i)
        safe = mx.where(valid, sel, 0)
        keys = kv[0, 0][safe].astype(mx.float32)
        s = q[0, :, i].astype(mx.float32) @ keys.T
        s = s + q_pe[0, :, i].astype(mx.float32) @ k_pe[0, 0][safe].astype(mx.float32).T
        s = mx.where(valid[None], s * scale, -mx.inf)
        p = mx.softmax(mx.concatenate([s, sinks[:, None]], axis=1), axis=-1)
        rows.append(p[:, :-1] @ keys)
    return mx.stack(rows, axis=1)[None]


@pytest.mark.skipif(not nax.is_nax_available(), reason="needs M5 tensor units")
def test_nax_paths_match_their_references():
    from omlx.patches.glm_moe_dsa.sparse_mla_nax import sparse_mla_attention_nax

    def rel(a, b):
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        return (mx.abs(a - b).max() / mx.abs(b).max()).item()

    mx.random.seed(0)
    heads, length, total = 32, 16, 3000
    q = (mx.random.normal((1, heads, length, 512)) * 0.3).astype(mx.bfloat16)
    q_pe = (mx.random.normal((1, heads, length, 64)) * 0.3).astype(mx.bfloat16)
    kv = (mx.random.normal((1, 1, total, 512)) * 0.3).astype(mx.bfloat16)
    k_pe = (mx.random.normal((1, 1, total, 64)) * 0.3).astype(mx.bfloat16)
    idx = mx.stack(
        [
            mx.random.permutation(total - length + i + 1)[:2048].astype(mx.int32)
            for i in range(length)
        ]
    )[None, None]
    sinks = mx.random.normal((heads,))
    scale = 576**-0.5
    out = sparse_mla_attention_nax(q, kv, idx, scale, q_pe=q_pe, k_pe=k_pe, sinks=sinks)
    assert rel(out, _sparse_reference(q, kv, idx, scale, q_pe, k_pe, sinks)) < 2e-2

    # Index scores: tensor units against the SIMD kernel (both bf16 out).
    k = (mx.random.normal((1, 1, total, 128)) * 0.3).astype(mx.bfloat16)
    w = mx.random.normal((1, 64, 32)).astype(mx.bfloat16)
    qi = (mx.random.normal((1, 32, 64, 128)) * 0.3).astype(mx.bfloat16)
    for causal in (True, False):
        got = indexing._nax_scores(qi, k, w, causal)
        want = indexing.index_fast.dsa_indexer_scores(qi, k, w, causal=causal)
        finite = want > -mx.inf
        assert mx.array_equal(got > -mx.inf, finite).item()
        assert rel(mx.where(finite, got, 0), mx.where(finite, want, 0)) < 1e-2

    # 256-wide heads with sinks: the fused SDPA against MLX's reference path.
    qs = (mx.random.normal((1, 8, 64, 256)) * 0.3).astype(mx.bfloat16)
    ks = (mx.random.normal((1, 8, 600, 256)) * 0.3).astype(mx.bfloat16)
    vs = mx.random.normal((1, 8, 600, 256)).astype(mx.bfloat16)
    mask = mx.arange(536, 600)[:, None] >= mx.arange(600)
    sink = mx.random.normal((8,)).astype(mx.bfloat16)
    fused = layers._nax_attention(qs, ks, vs, 0.0625, mask, sink)
    plain = mx.fast.scaled_dot_product_attention(
        qs, ks, vs, scale=0.0625, mask=mask, sinks=sink
    )
    assert rel(fused, plain) < 1e-2


def test_sanitize_dequantizes_fp8_and_stacks_experts():
    config = _hy4_config()
    model = Model(ModelConfig.from_dict(config))
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 192, 256)).astype(np.float32)
    scale = rng.uniform(0.5, 2.0, size=(2, 2, 2)).astype(np.float32)
    codes = mx.to_fp8(mx.array(w))
    expected = np.array(mx.from_fp8(codes, dtype=mx.float32)) * np.repeat(
        np.repeat(scale, 128, axis=1)[:, :192], 128, axis=2
    )
    got = dequantize_block_fp8(codes, mx.array(scale))
    np.testing.assert_allclose(np.array(got.astype(mx.float32)), expected, rtol=1e-2)

    experts, mid, hidden = 16, 64, 128
    gate_up = mx.random.normal((experts, 2 * mid, hidden))
    down = mx.random.normal((experts, hidden, mid))
    per_expert = {
        f"model.layers.2.mlp.experts.{e}.{name}.weight": tensor[e]
        for e in range(experts)
        for name, tensor in (
            ("gate_proj", gate_up[:, :mid]),
            ("up_proj", gate_up[:, mid:]),
            ("down_proj", down),
        )
    }
    fused = {
        "model.layers.1.mlp.experts.gate_up_proj": gate_up,
        "model.layers.1.mlp.experts.down_proj": down,
    }
    out = model.sanitize({**fused, **per_expert})
    for layer in (1, 2):
        prefix = f"language_model.model.layers.{layer}.mlp.switch_mlp"
        assert mx.array_equal(out[f"{prefix}.gate_proj.weight"], gate_up[:, :mid])
        assert mx.array_equal(out[f"{prefix}.up_proj.weight"], gate_up[:, mid:])
        assert mx.array_equal(out[f"{prefix}.down_proj.weight"], down)


def test_tool_calls_and_thinking_switches():
    text = (
        "<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource>"
        "<arg_value:opensource>Seoul</arg_value:opensource>"
        "<arg_key:opensource>days</arg_key:opensource>"
        "<arg_value:opensource>3</arg_value:opensource></tool_call:opensource>"
        "<tool_call:opensource>now</tool_call:opensource>"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    }
                },
            },
        }
    ]
    assert parse_tool_call(text, tools) == [
        {"name": "get_weather", "arguments": {"city": "Seoul", "days": 3}},
        {"name": "now", "arguments": {}},
    ]
    template = (
        "{%- set HYTK = ':opensource' %}{%- set k = '<arg_key{}>'.format(HYTK) %}"
    )
    assert correct_tool_parser_type(None, template) == "hy_v4"
    assert correct_tool_parser_type("glm47", template + "<tool_sep>") == "glm47"

    for kwargs, expected in (
        ({"reasoning_effort": "none"}, "no_think"),
        ({"enable_thinking": False}, "no_think"),
        ({"reasoning_effort": "high", "enable_thinking": False}, "high"),
        ({"enable_thinking": True}, None),
    ):
        kwargs = dict(kwargs)
        _apply_template_thinking_mode("hy_v4_flash", kwargs)
        assert kwargs.get("reasoning_effort") == expected
        assert "enable_thinking" not in kwargs


_TINY_VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    out_hidden_size=16,
    patch_size=4,
    spatial_merge_size=2,
    max_image_size=64,
)
_IMAGE_ID = 300
# One 8 x 12 patch image: 4 merged rows of 6 columns plus a newline slot each.
_GRID = [[1, 8, 12]]
_IMAGE_SLOTS = 4 * (6 + 1)


def _vision_value(name, shape):
    """Portable per-tensor weights, also used to record the reference values."""
    x = np.random.default_rng(zlib.crc32(name.encode())).standard_normal(shape)
    x = x.astype(np.float32)
    if name.endswith("norm.weight") or "layernorm.weight" in name:
        return 1 + 0.1 * x
    if name.endswith(".bias"):
        return 0.1 * x
    if name.endswith("image_newline"):
        return x
    if name.endswith("position_embedding.weight"):
        return 0.5 * x
    return x * shape[-1] ** -0.5


@pytest.mark.parametrize(
    ("grid", "seed", "row_sums", "row_norms"),
    [
        # The 16 x 16 position table is resampled down to 4 x 6 patches.
        (
            (1, 4, 6),
            1,
            [-3.4509, -6.5598, 8.1656, -4.0989, 0.9282, 0.9485, 4.2884, -4.0989],
            [5.5319, 5.4043, 4.6774, 3.5577, 3.2572, 5.5758, 7.4323, 3.5577],
        ),
        # And up to 24 columns: a wide image is not limited to the table size.
        (
            (1, 2, 24),
            2,
            [3.9254, -0.5263, 4.648, -0.2905, 0.2562, 1.8193, -2.6161]
            + [-3.2218, -5.719, 0.8748, 0.9433, 1.9788, -4.0989],
            [5.136, 5.0762, 5.8957, 4.9402, 5.3277, 5.8483, 4.3241]
            + [4.7421, 5.6187, 3.4543, 3.7057, 3.1879, 3.5577],
        ),
    ],
)
def test_vision_tower_matches_the_transformers_reference(
    grid, seed, row_sums, row_norms
):
    tower = VisionModel(VisionConfig.from_dict(_TINY_VISION))
    params = [
        (name, mx.array(_vision_value(name, value.shape)))
        for name, value in tree_flatten(tower.parameters())
    ]
    tower.update(tree_unflatten(params))
    shape = (grid[1] * grid[2], 3 * 4 * 4)
    pixels = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
    out = np.array(tower(mx.array(pixels), [list(grid)]))
    # Merged rows of columns / 2 slots, each closed by the newline vector.
    assert out.shape == (len(row_sums), 16)
    for newline in out[grid[2] // 2 :: grid[2] // 2 + 1]:
        np.testing.assert_array_equal(newline, out[-1])
    # Recorded from transformers' HYV4VLVisionModel with the same weights.
    np.testing.assert_allclose(out.sum(-1), row_sums, atol=5e-4)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), row_norms, atol=5e-4)


def _vision_config(config):
    config = json.loads(json.dumps(config))
    config.update(image_token_id=_IMAGE_ID, video_token_id=_IMAGE_ID + 1)
    config["vision_config"] = dict(_TINY_VISION, out_hidden_size=128)
    return config


@pytest.mark.parametrize("effort", ["high", "no_think"])
def test_loaded_processor_detects_prompt_opened_thinking(tmp_path, effort):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "prompt": 1}, "[UNK]")),
        unk_token="[UNK]",
        chat_template=(
            "prompt<think:opensource>"
            "{% if reasoning_effort == 'no_think' %}</think:opensource>{% endif %}"
        ),
    )
    tokenizer.add_tokens(["<think:opensource>", "</think:opensource>"])
    tokenizer.save_pretrained(tmp_path)
    processor = HyV4Processor.from_pretrained(tmp_path)
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": "Hi"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    detected, _ = prompt_opens_thinking(processor.tokenizer, prompt)
    assert detected == (effort == "high")


def test_sanitize_maps_checkpoint_vision_weights():
    model = Model(ModelConfig.from_dict(_vision_config(_hy4_config())))
    own = dict(tree_flatten(model.vision_tower.parameters()))
    raw = {}
    for name, value in own.items():
        # The checkpoint stores torch conv layouts and numbered projector layers.
        key = "vit." + name.replace("proj_conv", "proj.0").replace("proj_out", "proj.2")
        if name.endswith("patch_embedding.weight"):
            value = value.reshape(value.shape[0], 3, 4, 4)
        elif name.endswith("proj_conv.weight"):
            value = value.transpose(0, 3, 1, 2)
        elif name.endswith("proj_out.weight"):
            value = value[:, :, None, None]
        raw[key] = value
    out = model.sanitize(dict(raw))
    assert out.keys() == {"vision_tower." + name for name in own}
    for name, value in own.items():
        assert mx.array_equal(out["vision_tower." + name], value).item()

    text_only = Model(ModelConfig.from_dict(_hy4_config()))
    assert text_only.vision_tower is None
    assert text_only.sanitize(dict(raw)) == {}


def _image(width, height, mode="RGB"):
    channels = 4 if mode == "RGBA" else 3
    rng = np.random.default_rng(width + height)
    return Image.fromarray(
        rng.integers(0, 256, (height, width, channels), dtype=np.uint8), mode
    )


@pytest.mark.parametrize(
    ("size", "mode", "grid", "tokens", "total", "magnitude"),
    [
        ((31, 17), "RGB", [1, 4, 6], 8, -172.5095, 7472.8944),
        ((200, 150), "RGB", [1, 10, 12], 35, -243.1197, 35381.4603),
        ((1000, 700), "RGB", [1, 44, 62], 704, 1313.2888, 820166.5362),
        ((4000, 40), "RGB", [1, 2, 250], 126, -640.0552, 151049.4651),
        # Transparent pixels are composited onto white.
        ((40, 40), "RGBA", [1, 4, 4], 6, 6053.4905, 6701.1297),
    ],
)
def test_image_processor_matches_the_transformers_reference(
    size, mode, grid, tokens, total, magnitude
):
    processor = HyV4ImageProcessor()
    out = processor(_image(*size, mode))
    assert out["image_grid_thw"].tolist() == [grid]
    assert out["pixel_values"].shape == (grid[1] * grid[2], 3 * 16 * 16)
    # Reference sums over the float32 pixel values (rescale, mean/std 0.5).
    pixels = out["pixel_values"].astype(np.float64)
    assert pixels.sum() == pytest.approx(total, abs=1e-3)
    assert np.abs(pixels).sum() == pytest.approx(magnitude, abs=1e-3)
    height, width = size[1], size[0]
    assert processor.count_image_tokens(height, width) == tokens
    assert tokens <= processor.max_image_tokens
    # The request-size guard counts the row newline slots too.
    guard = _count_image_tokens_real(
        [], HyV4Processor(processor, _Tokenizer()), images=[_image(*size, mode)]
    )
    assert guard == tokens


class _Tokenizer:
    image_token = "<img>"
    model_input_names = ["input_ids", "attention_mask"]

    def convert_tokens_to_ids(self, token):
        return 7 if token == self.image_token else 1

    def __call__(self, texts, **kwargs):
        assert kwargs["add_special_tokens"] is False
        words = [t.replace("<img>", " <img> ").split() for t in texts]
        ids = [[self.convert_tokens_to_ids(w) for w in row] for row in words]
        return {"input_ids": ids, "attention_mask": [[1] * len(r) for r in ids]}


def test_processor_expands_image_placeholders_to_the_token_count():
    processor = HyV4Processor(HyV4ImageProcessor(), _Tokenizer())
    images = [_image(31, 17), _image(40, 40, "RGBA")]
    out = processor(
        text="a <img> b <img> c", images=images, padding=True, return_tensors="np"
    )
    # Grids 4 x 6 and 4 x 4 take 2 x 4 and 2 x 3 slots, newline slots included.
    ids = out["input_ids"][0]
    assert (ids == 7).sum() == 8 + 6
    assert ids.tolist() == [1] + [7] * 8 + [1] + [7] * 6 + [1]
    assert out["mm_token_type_ids"][0].tolist() == [int(i == 7) for i in ids]
    assert out["image_grid_thw"].tolist() == [[1, 4, 6], [1, 4, 4]]
    with pytest.raises(ValueError, match="image placeholders"):
        processor(text="a <img> b", images=images)
    with pytest.raises(ValueError, match="no images"):
        processor(text="a <img> b")
    with pytest.raises(ValueError, match="image input only"):
        processor(text="a", videos=[object()])


def test_rope_index_follows_the_reference_rule():
    # Text counts all three planes together. A 2 x 3 merged grid fills 2 x 4
    # slots (a newline closes every row): rows and columns count from the
    # image's first position and text resumes after the largest one.
    ids = np.array([[11, 12] + [_IMAGE_ID] * 8 + [13, 14, 15]])
    planes, deltas = rope_index(ids, _IMAGE_ID, [[1, 4, 6]], 2)
    assert planes[:, 0].tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 6, 7, 8],
        [0, 1, 2, 2, 2, 2, 3, 3, 3, 3, 6, 7, 8],
        [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7, 8],
    ]
    assert deltas.tolist() == [[-4]]
    # A left-padded row ignores its padding.
    padded = np.concatenate([np.zeros((1, 2), int), ids], axis=1)
    mask = np.array([[0, 0] + [1] * 13])
    shifted, _ = rope_index(padded, _IMAGE_ID, [[1, 4, 6]], 2, mask)
    assert shifted[:, 0, 2:].tolist() == planes[:, 0].tolist()
    assert shifted[:, 0, :2].tolist() == [[0, 0]] * 3
    with pytest.raises(ValueError, match="image_grid_thw"):
        rope_index(ids, _IMAGE_ID, [[1, 8, 12]], 2)


@pytest.fixture(params=["hy4", "flash"], scope="module")
def image_model(request):
    config = _hy4_config() if request.param == "hy4" else _flash_config()
    return _model(_vision_config(config))


def _image_prompt(model):
    ids = np.concatenate(
        [_ids(5, n=6), np.full(_IMAGE_SLOTS, _IMAGE_ID), _ids(6, n=10)]
    ).astype(np.int32)
    pixels = mx.array(
        np.random.default_rng(3).standard_normal((96, 48)).astype(np.float32)
    )
    merged = model.get_input_embeddings(
        mx.array(ids[None]), pixels, image_grid_thw=mx.array(_GRID)
    )
    return ids, merged


def test_image_features_replace_the_placeholder_slots(image_model):
    ids, merged = _image_prompt(image_model)
    slots = slice(6, 6 + _IMAGE_SLOTS)
    pixels = np.random.default_rng(3).standard_normal((96, 48)).astype(np.float32)
    features = image_model.encode_image(mx.array(pixels), mx.array(_GRID))
    assert features.shape == (_IMAGE_SLOTS, 128)
    embeds = np.array(merged.inputs_embeds[0])
    np.testing.assert_array_equal(embeds[slots], np.array(features))
    text = image_model.language_model.model.embed_tokens(mx.array(ids[None]))
    np.testing.assert_array_equal(embeds[:6], np.array(text[0, :6]))
    np.testing.assert_array_equal(embeds[slots.stop :], np.array(text[0, slots.stop :]))
    # The image starts at position 6; its largest position is 12 (the newline
    # column), so the 10 text tokens after it run 13 .. 22.
    planes = np.array(merged.position_ids[:, 0])
    assert planes[0, slots].tolist() == [6] * _IMAGE_SLOTS
    assert planes[1, slots].tolist() == [6 + i // 7 for i in range(_IMAGE_SLOTS)]
    assert planes[2, slots].tolist() == [6 + i % 7 for i in range(_IMAGE_SLOTS)]
    assert planes[:, slots.stop :].tolist() == [list(range(13, 23))] * 3
    assert np.array(merged.rope_deltas).tolist() == [[-21]]
    with pytest.raises(ValueError, match="image tokens"):
        image_model.get_input_embeddings(
            mx.array(np.delete(ids, 10)[None]),
            mx.array(pixels),
            image_grid_thw=mx.array(_GRID),
        )


def test_image_prompt_chunks_and_decode_follow_the_positions(image_model):
    lm = image_model.language_model
    ids, merged = _image_prompt(image_model)
    embeds, planes = merged.inputs_embeds, merged.position_ids
    full = np.array(
        lm(
            mx.array(ids[None]),
            cache=image_model.make_cache(),
            inputs_embeds=embeds,
            position_ids=planes,
        ).logits[0]
    )
    # Chunks split the image and its compressed-indexer groups anywhere.
    for chunks in ([11, 5, 28], [7, 9, 3, 25]):
        cache, outs, start = image_model.make_cache(), [], 0
        for size in chunks:
            part = slice(start, start + size)
            outs.append(
                lm(
                    mx.array(ids[None, part]),
                    cache=cache,
                    inputs_embeds=embeds[:, part],
                    position_ids=planes[..., part],
                ).logits
            )
            start += size
        np.testing.assert_allclose(
            np.array(mx.concatenate(outs, axis=1))[0], full, atol=2e-4
        )
    # Counting the image slots one by one instead gives other logits.
    sequential = mx.broadcast_to(mx.arange(len(ids))[None, None], (3, 1, len(ids)))
    other = lm(
        mx.array(ids[None]),
        cache=image_model.make_cache(),
        inputs_embeds=embeds,
        position_ids=sequential,
    ).logits
    assert np.abs(np.array(other[0]) - full).max() > 0.1

    # Decode continues at slot + delta through the server adapter.
    extra = _ids(9, n=12).astype(np.int32)
    extended = np.concatenate([ids, extra])
    grown = mx.concatenate([embeds, lm.model.embed_tokens(mx.array(extra[None]))], 1)
    extended_planes, _ = rope_index(extended[None], _IMAGE_ID, _GRID, 2)
    reference = np.array(
        lm(
            mx.array(extended[None]),
            cache=image_model.make_cache(),
            inputs_embeds=grown,
            position_ids=mx.array(extended_planes),
        ).logits[0]
    )
    cache = image_model.make_cache()
    lm(mx.array(ids[None]), cache=cache, inputs_embeds=embeds, position_ids=planes)
    adapter = VLMModelAdapter(image_model)
    adapter.set_step_rope_deltas(merged.rope_deltas.reshape(-1), [0])
    steps = [
        np.array(adapter(mx.array([[int(token)]]), cache=cache))[0, 0]
        for token in extra
    ]
    np.testing.assert_allclose(np.stack(steps), reference[len(ids) :], atol=2e-4)


def test_text_decode_through_the_adapter_is_unchanged(model):
    # Text requests reach the model with plain position ids and delta 0.
    ids = _ids(1).astype(np.int32)
    lm = model.language_model
    cache, plain = model.make_cache(), model.make_cache()
    lm(mx.array(ids[None, :24]), cache=cache)
    positions = mx.broadcast_to(mx.arange(24)[None, None], (3, 1, 24))
    lm(mx.array(ids[None, :24]), cache=plain, position_ids=positions)
    adapter = VLMModelAdapter(model)
    adapter.set_step_rope_deltas(mx.array([0]), [0])
    for token in ids[24:]:
        step = mx.array([[int(token)]])
        expected = lm(step, cache=cache).logits
        assert mx.array_equal(adapter(step, cache=plain), expected).item()


@pytest.mark.parametrize("kind", ["hy4", "flash"])
def test_dfly_anchor_position_includes_the_image_delta(kind):
    config = _hy4_config() if kind == "hy4" else _flash_config()
    model = _model(_with_dfly(_vision_config(config)))
    lm = model.language_model
    lm.configure_mtp(True, 3)
    ids, merged = _image_prompt(model)
    cache = model.make_cache()
    out = lm(
        mx.array(ids[None]),
        cache=cache,
        inputs_embeds=merged.inputs_embeds,
        position_ids=merged.position_ids,
        return_hidden=True,
    )
    assert lm._position_delta.value.tolist() == [-21]
    hidden = out.hidden_states[0]
    shifted = _draft_block(lm, hidden, len(ids) - 1, ids[-1], cache)
    lm._position_delta.value = None
    plain = _draft_block(lm, hidden, len(ids) - 1, ids[-1], cache)
    assert np.abs(shifted - plain).max() > 1e-3


def test_flash_history_restored_without_positions_still_serves_text():
    model = _model(_flash_config())
    lm = model.language_model
    ids = _ids(1).astype(np.int32)
    expected = _run(model, ids, [24] + [1] * 16)
    cache = model.make_cache()
    lm(mx.array(ids[None, :24]), cache=cache)
    # Cache blocks written before positions were stored carry zero-width values.
    history = cache[0].caches[2]
    history.values = history.values[..., :0]
    steps = [
        np.array(lm(mx.array([[int(t)]]), cache=cache).logits)[0, 0] for t in ids[24:]
    ]
    np.testing.assert_allclose(np.stack(steps), expected[24:], atol=2e-4)


def test_refine_slots_releases_engram_embedding_before_writer():
    cfg = _flash_config()
    text = ModelConfig.from_dict(cfg).text_config
    layer_idx = text.engram_layer_ids[0] - 1
    block = language.DecoderLayer(text, layer_idx)
    mx.eval(block.parameters())
    assert block.engram_layer.multi_head_embedding.embedding.weight.size > 0
    seen_sizes = []

    class DummyWriter:
        def process(self, collector, modules, stats):
            seen_sizes.append(
                block.engram_layer.multi_head_embedding.embedding.weight.size
            )

        def layer_done(self, idx):
            pass

    oq._refine_slots(
        block,
        f"language_model.model.layers.{layer_idx}.",
        layer_idx,
        lambda collector: True,
        DummyWriter(),
        {"skipped_layers": 0},
    )
    assert seen_sizes == [0]


# ---------------------------------------------------------------------------
# BlockFP8, W8A8 NAX, Packed CompressedIndexer, Affine8 MLA, DFly confidence,
# and Engram prefetch / scoped load-hook tests
# ---------------------------------------------------------------------------


def _hy4_cos(a: mx.array, b: mx.array) -> float:
    af = a.astype(mx.float32).reshape(-1)
    bf = b.astype(mx.float32).reshape(-1)
    return (
        mx.sum(af * bf) / (mx.sqrt(mx.sum(af * af)) * mx.sqrt(mx.sum(bf * bf)) + 1e-12)
    ).item()


def _hy4_flash_small_cfg():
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
            "sliding_window": 64,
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


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 32, 128])
@pytest.mark.parametrize(("n", "k"), [(256, 512), (512, 1024)])
def test_block_fp8_linear_matches_dequant_bf16(m, n, k):
    from omlx.patches.hy_v4 import block_fp8
    from omlx.patches.hy_v4.model import dequantize_block_fp8

    mx.random.seed(42)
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
    from omlx.patches.hy_v4 import block_fp8
    from omlx.patches.hy_v4.model import dequantize_block_fp8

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
    from omlx.patches.hy_v4 import block_fp8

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
    assert "language_model.dfly.lm_head.weight" not in san
    assert san["language_model.model.layers.1.self_attn.linear_gate.weight"].dtype == mx.uint8
    assert san["language_model.dfly.layers.0.mlp.gate_proj.weight"].dtype == mx.uint8
    model.load_weights(list(san.items()), strict=False)


@pytest.mark.parametrize(("m", "n", "k"), [(128, 256, 512), (257, 512, 1024), (512, 512, 1024)])
def test_w8a8_block_fp8_parity(m: int, n: int, k: int):
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.hy_v4 import w8a8
    from omlx.patches.hy_v4.model import dequantize_block_fp8

    if mx.default_device() != mx.gpu or not is_nax_available():
        pytest.skip("M5 NAX GPU required")
    mx.random.seed(17)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    x = (mx.random.normal((m, k)) * 0.25).astype(mx.bfloat16)
    ref = x @ dequantize_block_fp8(raw, sc).T

    got = w8a8.linear_fp8_w8a8(x, raw, sc, enabled=True)
    assert got is not None
    mx.eval(ref, got)
    assert got.shape == (m, n)
    assert got.dtype == mx.bfloat16
    assert _hy4_cos(ref, got) > 0.9998


@pytest.mark.parametrize("batch", [1, 4])
def test_w8a8_fused_gated_o_proj_parity(batch: int):
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.hy_v4 import block_fp8, w8a8
    from omlx.patches.hy_v4.model import dequantize_block_fp8

    if mx.default_device() != mx.gpu or not is_nax_available():
        pytest.skip("M5 NAX GPU required")
    h, m, d, n = 4, 64 if batch > 1 else 192, 256, 256
    k = h * d
    mx.random.seed(23 + batch)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    values = (mx.random.normal((batch, h, m, d)) * 0.25).astype(mx.bfloat16)
    gate = mx.sigmoid(mx.random.normal((batch, m, h, d)).astype(mx.bfloat16))
    ref = (values.swapaxes(1, 2) * gate).reshape(batch, m, k) @ dequantize_block_fp8(
        raw, sc
    ).T

    got = w8a8.linear_fp8_gated_w8a8(values, gate, raw, sc, enabled=True)
    assert got is not None
    mx.eval(ref, got)
    assert got.shape == (batch, m, n)
    assert _hy4_cos(ref, got) > 0.9998
    raw_gate = (mx.random.normal((batch, m, h, d)) * 2.0).astype(mx.bfloat16)
    sig_ref = (values.swapaxes(1, 2) * mx.sigmoid(raw_gate)).reshape(
        batch, m, k
    ) @ dequantize_block_fp8(raw, sc).T
    got_sig = w8a8.linear_fp8_gated_w8a8(
        values, raw_gate, raw, sc, apply_sigmoid=True, enabled=True
    )
    assert got_sig is not None
    mx.eval(sig_ref, got_sig)
    assert _hy4_cos(sig_ref, got_sig) > 0.9998
    lin = block_fp8.BlockFP8Linear(n, k)
    lin.weight, lin.weight_scale, lin.use_w8a8 = raw, sc, True
    lin._a8_call = w8a8.linear_fp8_w8a8
    got2 = lin((values.swapaxes(1, 2) * gate).reshape(batch, m, k))
    mx.eval(got2)
    assert _hy4_cos(ref, got2) > 0.9998


def test_w8a8_per_instance_isolation_and_noncontiguous_gated():
    from omlx.custom_kernels.nax import is_nax_available
    from omlx.patches.hy_v4 import block_fp8, w8a8
    from omlx.patches.hy_v4.model import dequantize_block_fp8

    if mx.default_device() != mx.gpu or not is_nax_available():
        pytest.skip("M5 NAX GPU required")
    h, m, d, n = 4, 137, 256, 256
    k = h * d
    mx.random.seed(41)
    raw = mx.random.randint(0, 120, (n, k), dtype=mx.uint8) + mx.random.randint(
        0, 2, (n, k), dtype=mx.uint8
    ) * mx.array(128, dtype=mx.uint8)
    sc = mx.random.uniform(0.001, 0.02, (n // 128, k // 128), dtype=mx.bfloat16)
    lin_on = block_fp8.BlockFP8Linear(n, k)
    lin_on.weight, lin_on.weight_scale, lin_on.use_w8a8 = raw, sc, True
    lin_on._a8_call = w8a8.linear_fp8_w8a8
    lin_off = block_fp8.BlockFP8Linear(n, k)
    lin_off.weight, lin_off.weight_scale, lin_off.use_w8a8 = raw, sc, False

    x = (mx.random.normal((m, k)) * 0.25).astype(mx.bfloat16)
    ref_bf16 = x @ dequantize_block_fp8(raw, sc).T
    assert lin_on.w8a8_active() is True
    assert lin_off.w8a8_active() is False
    y_on = lin_on(x)
    y_off = lin_off(x)
    mx.eval(ref_bf16, y_on, y_off)
    assert _hy4_cos(ref_bf16, y_on) > 0.9998
    assert mx.array_equal(ref_bf16, y_off).item()

    v_src = (mx.random.normal((1, m, h, d)) * 0.25).astype(mx.bfloat16)
    g_src = (mx.random.normal((1, h, m, d)) * 0.5).astype(mx.bfloat16)
    values = v_src.swapaxes(1, 2)
    gate = g_src.swapaxes(1, 2)
    ref_g = (values.swapaxes(1, 2) * gate).reshape(1, m, k) @ dequantize_block_fp8(
        raw, sc
    ).T
    got_g = w8a8.linear_fp8_gated_w8a8(values, gate, raw, sc, enabled=True)
    assert got_g is not None
    mx.eval(ref_g, got_g)
    assert _hy4_cos(ref_g, got_g) > 0.9998


def test_packed_indexer_matches_uncached_full_forward_and_trim():
    from mlx_lm.models.cache import CacheList, KVCache

    apply_patch()
    mx.random.seed(1)
    lm = Model(ModelConfig.from_dict(_hy4_flash_small_cfg())).language_model
    lm.eval()

    tokens = mx.array([[(i * 7 + 3) % 128 for i in range(41)]], dtype=mx.int32)
    ref_full = lm(tokens[:, :37]).logits

    cache = lm.make_cache()
    assert isinstance(cache[0], CacheList)
    assert len(cache[0].caches) == 2
    assert isinstance(cache[0].caches[0], KVCache)
    assert isinstance(cache[0].caches[1], KVCache)

    p0 = lm(tokens[:, :17], cache=cache).logits
    p1 = lm(tokens[:, 17:34], cache=cache).logits
    dec = [lm(tokens[:, i : i + 1], cache=cache).logits for i in range(34, 37)]
    got = mx.concatenate([p0, p1, *dec], axis=1)
    mx.eval(ref_full, got)
    assert mx.allclose(got, ref_full, atol=1e-2, rtol=1e-2).item()

    g_kv = cache[0].caches[1]
    assert g_kv.offset == 37
    assert g_kv.keys.shape[-1] == 16
    assert g_kv.values.shape[-1] == 16

    assert lm.mtp_partial_rollback(cache, 0, 3) is True
    assert g_kv.offset == 34
    dec_re = [lm(tokens[:, i : i + 1], cache=cache).logits for i in range(34, 37)]
    mx.eval(dec_re)
    for a, b in zip(dec, dec_re):
        assert mx.array_equal(a, b).item()


def test_packed_indexer_batched_left_and_right_padding_matches_single():
    from mlx_lm.models.cache import BatchKVCache

    apply_patch()
    mx.random.seed(5)
    lm = Model(ModelConfig.from_dict(_hy4_flash_small_cfg())).language_model
    lm.eval()

    seq_a = mx.array([[(i * 5 + 1) % 128 for i in range(35)]], dtype=mx.int32)
    seq_b = mx.array([[(i * 9 + 2) % 128 for i in range(27)]], dtype=mx.int32)
    pa, pb = 29, 21

    ca, cb = lm.make_cache(), lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ca).logits)
    mx.eval(lm(seq_b[:, :pb], cache=cb).logits)

    merged = [a.merge([a, b]) for a, b in zip(ca, cb)]
    assert isinstance(merged[0].caches[1], BatchKVCache)

    ref_a, ref_b = lm.make_cache(), lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ref_a).logits)
    mx.eval(lm(seq_b[:, :pb], cache=ref_b).logits)

    for step in range(5):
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

    batch_cache = [c.merge([c, c2]) for c, c2 in zip(lm.make_cache(), lm.make_cache())]
    rp = [0, 5]
    for c in batch_cache:
        c.prepare(lengths=[24, 19], right_padding=rp)
    padded_in = mx.concatenate(
        [
            seq_a[:, :24],
            mx.concatenate([seq_b[:, :19], mx.zeros((1, 5), dtype=mx.int32)], axis=1),
        ],
        axis=0,
    )
    mx.eval(lm(padded_in, cache=batch_cache).logits)
    for c in batch_cache:
        c.finalize()

    ref_a2, ref_b2 = lm.make_cache(), lm.make_cache()
    mx.eval(lm(seq_a[:, :24], cache=ref_a2).logits)
    mx.eval(lm(seq_b[:, :19], cache=ref_b2).logits)
    for step in range(4):
        nxt = mx.array(
            [[int(seq_a[0, 24 + step].item())], [int(seq_b[0, 19 + step].item())]],
            dtype=mx.int32,
        )
        got = lm(nxt, cache=batch_cache).logits
        ra = lm(seq_a[:, 24 + step : 24 + step + 1], cache=ref_a2).logits
        rb = lm(seq_b[:, 19 + step : 19 + step + 1], cache=ref_b2).logits
        mx.eval(got, ra, rb)
        assert mx.allclose(got[0], ra[0], atol=2e-2, rtol=2e-2).item()
        assert mx.allclose(got[1], rb[0], atol=2e-2, rtol=2e-2).item()


def test_packed_indexer_cachelist_blocks_are_fully_sliceable_in_prefix_cache(tmp_path):
    from unittest.mock import MagicMock

    from mlx_lm.models.cache import CacheList, KVCache

    from omlx.cache.paged_cache import PagedCacheManager
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
    from omlx.cache.prefix_cache import BlockAwarePrefixCache
    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.patches.hy_v4 import mla_affine8

    apply_patch()
    block_size = 16
    ssd = PagedSSDCacheManager(
        cache_dir=tmp_path / "ssd_cache",
        max_size_bytes=64 * 1024 * 1024,
        hot_cache_max_bytes=16 * 1024 * 1024,
        hot_cache_only=True,
        expected_model_name="test-hy4",
    )
    paged = PagedCacheManager(
        block_size=block_size,
        max_blocks=32,
        model_name="test-hy4",
        initial_blocks=32,
    )
    model = MagicMock()
    model.layers = [MagicMock()]
    model.args.num_hidden_layers = 1
    pc = BlockAwarePrefixCache(
        model=model,
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
    )
    try:
        for use_int8 in (False, True):
            full_len = 52
            hit_len = 48
            kv = KVCache()
            lat_in = mx.repeat(
                mx.arange(full_len, dtype=mx.float32).reshape(1, 1, full_len, 1),
                16,
                axis=-1,
            ).astype(mx.bfloat16)
            pe_in = mx.zeros((1, 1, full_len, 8), dtype=mx.bfloat16)
            if use_int8:
                kv.update_and_fetch(
                    mla_affine8.pack(lat_in),
                    mx.contiguous(pe_in).view(mx.uint8),
                )
            else:
                kv.update_and_fetch(lat_in, pe_in)

            g_kv = KVCache()
            g_kv.update_and_fetch(
                mx.repeat(
                    mx.arange(full_len, dtype=mx.float32).reshape(1, 1, full_len, 1),
                    4,
                    axis=-1,
                ).astype(mx.bfloat16),
                mx.repeat(
                    mx.arange(full_len, dtype=mx.float32).reshape(1, 1, full_len, 1),
                    16,
                    axis=-1,
                ).astype(mx.bfloat16),
            )
            hist = KVCache()
            hist.update_and_fetch(
                mx.arange(full_len, dtype=mx.int32).reshape(1, 1, full_len, 1),
                mx.zeros((1, 1, full_len, 3), dtype=mx.int32),
            )

            cl_handler = CacheTypeRegistry.get_handler_by_class_name("CacheList")
            sd = cl_handler.extract_state(CacheList(kv, g_kv, hist))
            extracted = [
                {
                    "state": list(sd["sub_states"]),
                    "meta_state": (
                        list(sd["sub_class_names"]),
                        list(sd["sub_meta_states"]),
                    ),
                    "class_name": "CacheList",
                    "cache_type": "CacheList",
                }
            ]

            seed_tokens = [100 + (1000 if use_int8 else 0) + i for i in range(full_len)]
            query_tokens = seed_tokens[:hit_len] + [999, 998, 997, 996]
            pc.store_cache(f"seed_{int(use_int8)}", seed_tokens, extracted)
            bt, rem = pc.fetch_cache(f"query_{int(use_int8)}", query_tokens)
            assert bt is not None and bt.num_tokens == hit_len and len(rem) == 4
            restored = pc.reconstruct_cache(bt)
            assert restored is not None
            r_kv, r_g, r_hist = restored[0].caches
            assert r_kv.offset == hit_len
            assert r_g.offset == hit_len
            assert r_hist.offset == hit_len
            assert mx.array_equal(
                r_g.keys[0, 0, :, 0],
                mx.arange(hit_len, dtype=mx.float32).astype(mx.bfloat16),
            ).item()
            assert mx.array_equal(
                r_g.values[0, 0, :, 0],
                mx.arange(hit_len, dtype=mx.float32).astype(mx.bfloat16),
            ).item()
    finally:
        ssd.close()


def test_mla_affine8_uses_standard_kvcache_and_revision():
    from mlx_lm.models.cache import KVCache

    from omlx.cache.paged_ssd_cache import numerics_revision_for_model

    apply_patch()
    lm = Model(ModelConfig.from_dict(_hy4_flash_small_cfg())).language_model
    assert isinstance(lm.make_cache()[0].caches[0], KVCache)
    assert "kv-affine8-1" not in (numerics_revision_for_model(lm) or "")
    lm.configure_kv_affine8(True)
    assert isinstance(lm.make_cache()[0].caches[0], KVCache)
    assert "kv-affine8-1" in (numerics_revision_for_model(lm) or "")


def test_mla_affine8_forward_and_trim_match_closely():
    apply_patch()
    mx.random.seed(2)
    cfg = _hy4_flash_small_cfg()
    cfg["text_config"]["index_topk"] = 64
    cfg["text_config"]["sliding_window"] = 64
    lm = Model(ModelConfig.from_dict(cfg)).language_model
    lm.eval()
    base = lm.make_cache()
    tokens = mx.array([[(i * 11 + 5) % 128 for i in range(36)]], dtype=mx.int32)
    b_out = lm(tokens[:, :28], cache=base).logits

    lm.configure_kv_affine8(True)
    quant = lm.make_cache()
    q_out = lm(tokens[:, :28], cache=quant).logits
    mx.eval(b_out, q_out)
    assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()

    c0 = quant[0].caches[0]
    assert c0.keys.dtype == mx.uint8 and c0.values.dtype == mx.uint8
    assert c0.keys.shape[-1] == 32 + 4

    for pos in range(28, 32):
        lm.configure_kv_affine8(False)
        b_out = lm(tokens[:, pos : pos + 1], cache=base).logits
        lm.configure_kv_affine8(True)
        q_out = lm(tokens[:, pos : pos + 1], cache=quant).logits
        mx.eval(b_out, q_out)
        assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()

    for c in base:
        assert c.trim(3) == 3
    for c in quant:
        assert c.trim(3) == 3
    lm.configure_kv_affine8(False)
    b_out = lm(tokens[:, 29:33], cache=base).logits
    lm.configure_kv_affine8(True)
    q_out = lm(tokens[:, 29:33], cache=quant).logits
    mx.eval(b_out, q_out)
    assert mx.allclose(b_out, q_out, atol=2e-2, rtol=2e-2).item()


def test_mla_affine8_kvcache_handler_round_trip_and_savings():
    from mlx_lm.models.cache import KVCache

    from omlx.cache.type_registry import CacheTypeRegistry
    from omlx.patches.hy_v4 import mla_affine8

    apply_patch()
    qc = KVCache()
    plain = KVCache()
    lat = mx.random.normal((1, 1, 1024, 512)).astype(mx.bfloat16)
    pe = mx.random.normal((1, 1, 1024, 64)).astype(mx.bfloat16)
    qc.update_and_fetch(mla_affine8.pack(lat), mx.contiguous(pe).view(mx.uint8))
    plain.update_and_fetch(lat, pe)
    mx.eval(qc.keys, qc.values, plain.keys, plain.values)

    assert qc.nbytes < plain.nbytes * 0.58

    handler = CacheTypeRegistry.get_handler_for_object(qc)
    assert handler.supports_block_slicing
    full = handler.extract_state(qc)
    b0 = handler.slice_state(full, 0, 512)
    b1 = handler.slice_state(full, 512, 1024)
    assert b0 is not None and b1 is not None
    cat = handler.concatenate_states([b0, b1])
    pc = handler.reconstruct_cache(cat)
    assert pc.offset == 1024
    assert mx.array_equal(pc.keys, qc.keys).item()
    assert mx.array_equal(pc.values, qc.values).item()


def test_batch_mla_affine8_forward_and_extract():
    from mlx_lm.models.cache import KVCache

    apply_patch()
    mx.random.seed(11)
    cfg = _hy4_flash_small_cfg()
    cfg["text_config"]["index_topk"] = 64
    cfg["text_config"]["sliding_window"] = 64
    lm = Model(ModelConfig.from_dict(cfg)).language_model
    lm.eval()
    lm.configure_kv_affine8(True)

    seq_a = mx.array([[(i * 5 + 1) % 128 for i in range(28)]], dtype=mx.int32)
    seq_b = mx.array([[(i * 7 + 3) % 128 for i in range(20)]], dtype=mx.int32)
    pa, pb = 22, 14

    ca, cb = lm.make_cache(), lm.make_cache()
    mx.eval(lm(seq_a[:, :pa], cache=ca).logits)
    mx.eval(lm(seq_b[:, :pb], cache=cb).logits)

    merged = [a.merge([a, b]) for a, b in zip(ca, cb)]
    ref_a, ref_b = lm.make_cache(), lm.make_cache()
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
    assert isinstance(ext_b, KVCache) and ext_b.offset == pb + 4
    assert mx.array_equal(
        ext_b.keys[..., : ext_b.offset, :],
        ref_b[0].caches[0].keys[..., : ext_b.offset, :],
    ).item()


def test_verify_sparse_packed_int8_matches_dequantized_reference():
    from omlx.patches.hy_v4 import mla_affine8
    from omlx.patches.hy_v4.verify_sparse import attend, attend_packed_int8

    mx.random.seed(7)
    total, rows, heads, width = 2200, 5, 32, 2048
    latent = mx.random.normal((1, 1, total, 512)).astype(mx.bfloat16)
    k_pe = mx.random.normal((1, 1, total, 64)).astype(mx.bfloat16)
    q_latent = mx.random.normal((1, heads, rows, 512)).astype(mx.bfloat16)
    q_pe = mx.random.normal((1, heads, rows, 64)).astype(mx.bfloat16)
    sinks = (mx.random.normal((heads,)) * 0.1).astype(mx.bfloat16)
    packed = mla_affine8.pack(latent)
    lat_deq = mla_affine8.unpack(packed, dtype=mx.bfloat16)
    base = mx.arange(width, dtype=mx.int32)[None, None, None, :]
    topk = mx.broadcast_to(
        (base + mx.arange(rows)[:, None] * 17)[0:1], (1, 1, rows, width)
    )
    topk = mx.where(base % 257 == 0, total + 5, topk).astype(mx.int32)
    scale = 256**-0.5

    ref = attend(q_latent, q_pe, lat_deq, k_pe, topk, None, sinks, scale)
    got = attend_packed_int8(q_latent, q_pe, packed, k_pe, topk, None, sinks, scale)
    mx.eval(ref, got)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.allclose(got, ref, atol=2e-2, rtol=2e-2).item()


def test_rmsnorm_pack_matches_reference():
    from omlx.patches.hy_v4 import mla_affine8

    mx.random.seed(19)
    w = (mx.random.normal((512,)) * 0.2 + 1.0).astype(mx.bfloat16)
    eps = 1e-6
    for shape in ((1, 1, 1, 512), (1, 1, 5, 512), (2, 1, 64, 512)):
        x = (mx.random.normal(shape) * 1.3).astype(mx.bfloat16)
        ref_n = mx.fast.rms_norm(
            x.astype(mx.float32), w.astype(mx.float32), eps
        ).astype(mx.bfloat16)
        ref_p = mla_affine8.pack(ref_n)
        got_p, got_n = mla_affine8.rmsnorm_pack(x, w, eps, emit_bf16=True)
        got_p2, got_n2 = mla_affine8.rmsnorm_pack(x, w, eps, emit_bf16=False)
        mx.eval(ref_n, ref_p, got_p, got_n, got_p2)
        assert got_n2 is None
        assert mx.allclose(got_n, ref_n, atol=1e-2, rtol=1e-2).item()
        assert mx.array_equal(got_p, got_p2).item()
        assert mx.allclose(
            mla_affine8.unpack(got_p, mx.bfloat16),
            mla_affine8.unpack(ref_p, mx.bfloat16),
            atol=5e-2,
            rtol=2e-2,
        ).item()


def test_sparse_mla_nax_packed_batched_matches_reference():
    from omlx.patches.glm_moe_dsa.sparse_mla_nax import (
        nax_sparse_mla_available,
        sparse_mla_attention_nax,
    )
    from omlx.patches.hy_v4 import mla_affine8

    if not nax_sparse_mla_available():
        return
    mx.random.seed(23)
    b, h, seq_len, k_len, width = 2, 32, 16, 2200, 2048
    scale = 256**-0.5
    q_lat = (mx.random.normal((b, h, seq_len, 512)) * 0.5).astype(mx.bfloat16)
    q_pe = (mx.random.normal((b, h, seq_len, 64)) * 0.5).astype(mx.bfloat16)
    kv_lat = (mx.random.normal((b, 1, k_len, 512)) * 0.5).astype(mx.bfloat16)
    k_pe = (mx.random.normal((b, 1, k_len, 64)) * 0.5).astype(mx.bfloat16)
    sinks = (mx.random.normal((h,)) * 0.3).astype(mx.bfloat16)
    packed = mla_affine8.pack(kv_lat)
    kv_deq = mla_affine8.unpack(packed, dtype=mx.bfloat16)
    topk = mx.random.randint(0, k_len, (b, 1, seq_len, width), dtype=mx.int32)
    left_pad = mx.array([0, 40], dtype=mx.int32)

    got = mla_affine8.sparse_mla_attention_nax_packed(
        q_lat,
        packed,
        topk,
        scale,
        q_pe=q_pe,
        k_pe=k_pe,
        sinks=sinks,
        left_padding=left_pad,
    )
    assert got is not None
    for bi, lp in enumerate((0, 40)):
        idx_b = mx.where(topk[bi : bi + 1] < lp, k_len + 1, topk[bi : bi + 1])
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
            mx.max(
                mx.abs(got[bi : bi + 1].astype(mx.float32) - ref.astype(mx.float32))
            )
        )
        assert max_abs <= 2e-3, f"batch {bi}: max_abs={max_abs}"

    pad_packed = mx.concatenate(
        [packed, mx.zeros((b, 1, 512, mla_affine8.ROW_BYTES), dtype=mx.uint8)], axis=2
    )
    pad_pe = mx.concatenate(
        [k_pe, mx.zeros((b, 1, 512, 64), dtype=mx.bfloat16)], axis=2
    )
    got_padded = mla_affine8.sparse_mla_attention_nax_packed(
        q_lat,
        pad_packed,
        topk,
        scale,
        q_pe=q_pe,
        k_pe=pad_pe,
        sinks=sinks,
        left_padding=left_pad,
        valid_k=k_len,
    )
    assert got_padded is not None
    mx.eval(got_padded)
    assert mx.array_equal(got_padded, got).item()


def test_verify_sparse_packed_int8_batched_matches_reference():
    from omlx.patches.hy_v4 import mla_affine8
    from omlx.patches.hy_v4.verify_sparse import attend, attend_packed_int8

    mx.random.seed(29)
    b, total, rows, heads, width = 2, 2200, 5, 32, 2048
    latent = mx.random.normal((b, 1, total, 512)).astype(mx.bfloat16)
    k_pe = mx.random.normal((b, 1, total, 64)).astype(mx.bfloat16)
    q_latent = mx.random.normal((b, heads, rows, 512)).astype(mx.bfloat16)
    q_pe = mx.random.normal((b, heads, rows, 64)).astype(mx.bfloat16)
    sinks = (mx.random.normal((heads,)) * 0.1).astype(mx.bfloat16)
    packed = mla_affine8.pack(latent)
    lat_deq = mla_affine8.unpack(packed, dtype=mx.bfloat16)
    topk = mx.random.randint(0, total + 10, (b, 1, rows, width), dtype=mx.int32)
    left_pad = mx.array([0, 32], dtype=mx.int32)
    scale = 256**-0.5

    got = attend_packed_int8(
        q_latent,
        q_pe,
        packed,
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


def test_engram_prefetch_scope_and_load_hooks():
    from types import SimpleNamespace

    import mlx.nn as nn
    import mlx_vlm.utils as vlm_utils

    from omlx.patches.deepseek_v41.storage import ADVISE_MAX_ROWS, DiskEngramEmbedding
    from omlx.patches.hy_v4 import block_fp8, engram_ssd, moe_sym4, verify_dispatch
    from omlx.patches.hy_v4.config import TextConfig as HyV4TextConfig
    from omlx.patches.hy_v4.flash import Engram, engram_prefetch_scope

    class _FakeDiskTable(DiskEngramEmbedding):
        def __init__(self, layer_id, log):
            self.layer_id = layer_id
            self.log = log
            self._resident = None
            self._started = None
            self._prefetched = None

        def start(self, ids):
            host = np.asarray(ids, dtype=np.int64)
            self.log.append(("start", self.layer_id, int(host.size)))
            self._started = (host, True)
            return True

    class _FakePrefetch:
        def __init__(self, log):
            self.log = log

        def submit(self, table, ids):
            self.log.append(("submit", table.layer_id, int(ids.size)))

        def drain(self):
            self.log.append(("drain", None, 0))

    def _fake_layer(layer_id, log):
        table = _FakeDiskTable(layer_id, log)
        eng = SimpleNamespace(
            layer_id=layer_id,
            hash_rows=lambda ng, lid=layer_id: ng + lid,
            multi_head_embedding=SimpleNamespace(embedding=table),
        )
        return SimpleNamespace(engram_layer=eng)

    log = []
    layers = [_fake_layer(2, log), _fake_layer(12, log)]
    ngrams = mx.zeros((1, 4, 16), dtype=mx.int32)
    assert ngrams.size <= ADVISE_MAX_ROWS
    with engram_prefetch_scope(layers, ngrams, _FakePrefetch(log)):
        assert log == [("start", 2, 64), ("start", 12, 64)]
    assert all(
        t._started is None
        for t in (lyr.engram_layer.multi_head_embedding.embedding for lyr in layers)
    )

    log.clear()
    ngrams_big = mx.zeros((1, 32, 16), dtype=mx.int32)
    assert ngrams_big.size > ADVISE_MAX_ROWS
    released = []
    try:
        with engram_prefetch_scope(
            layers,
            ngrams_big,
            _FakePrefetch(log),
            carry_release=lambda: released.append(1),
        ):
            assert log == [("submit", 2, 512)]
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert log[-1] == ("drain", None, 0)
    assert released == [1]

    log.clear()
    verify_dispatch.set_armed(True)
    try:
        with engram_prefetch_scope(layers, mx.zeros((1, 5, 16), dtype=mx.int32), _FakePrefetch(log)):
            assert log == []
    finally:
        verify_dispatch.set_armed(False)

    cfg = HyV4TextConfig(
        hidden_size=256,
        num_hidden_layers=4,
        engram_layer_ids=[2],
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=8,
        engram_n_embed_per_ngram=256,
        engram_lookup_table_size=1024,
        engram_pad_id=1,
        engram_seed=1234,
        engram_layer_head_vocab_sizes={
            "2": [
                [101, 103, 107, 109, 113, 127, 131, 137],
                [139, 149, 151, 157, 163, 167, 173, 179],
            ]
        },
        hc_mult=4,
    )
    eng = Engram(cfg, 2)
    eng.lookup_table = mx.array(
        np.random.default_rng(7).integers(0, 300, size=(1024,), dtype=np.int32)
    )
    ng = np.random.default_rng(9).integers(0, 1200, size=(1, 128, 3), dtype=np.int32)
    assert np.array_equal(np.asarray(eng.hash_rows(mx.array(ng))), eng.hash_rows_np(ng))

    orig_read = vlm_utils._load_safetensors
    orig_transform = vlm_utils.transform_quantized_weights
    orig_load_weights = vlm_utils.load_model_weights
    with engram_ssd._scoped_load_hooks(vlm_utils):
        assert vlm_utils.transform_quantized_weights is not orig_transform
    assert vlm_utils._load_safetensors is orig_read
    assert vlm_utils.transform_quantized_weights is orig_transform
    assert vlm_utils.load_model_weights is orig_load_weights

    from unittest.mock import patch
    from omlx.cache.paged_ssd_cache import numerics_revision_for_model
    from omlx.patches.hy_v4 import a8 as hy4_a8

    class _Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = block_fp8.BlockFP8Linear(128, 512)
            self.sw = moe_sym4.SymmetricInt4SwitchLinear(512, 512, 2)

    holder_no_nax = _Holder()
    with patch("omlx.custom_kernels.quant_matmul.fast.oq_a8_available", return_value=False):
        assert hy4_a8.tag(holder_no_nax, 64) == 0
    assert holder_no_nax.lin.use_w8a8 is False
    assert holder_no_nax.sw.use_w4a8 is False
    assert "a8-prefill-1" not in (numerics_revision_for_model(holder_no_nax) or "")

    holder_oq = nn.Linear(128, 128, bias=False)
    with (
        patch("omlx.custom_kernels.quant_matmul.fast.oq_a8_available", return_value=True),
        patch("omlx.patches.hy_v4.a8.is_nax_available", return_value=True),
        patch("omlx.patches.hy_v4.w8a8.available", return_value=True),
        patch("omlx.patches.hy_v4.moe_sym4.w4a8_available", return_value=True),
    ):
        assert hy4_a8.tag(holder_oq, 64) == 0
        holder_on = _Holder()
        assert hy4_a8.tag(holder_on, 64) == 2
        assert holder_on.lin.use_w8a8 is True and holder_on.lin.a8_min_tokens == 64
        assert holder_on.sw.use_w4a8 is True and holder_on.sw.a8_min_tokens == 64
        assert "a8-prefill-1" in (numerics_revision_for_model(holder_on) or "")

    seen = []

    def _fake_load(target, **kwargs):
        seen.append(target)
        return SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace())), None

    with patch.object(vlm_utils, "load", side_effect=_fake_load):
        engram_ssd.load("tencent/Hy4.1-flash-INT4", engram_ssd_offload=False)
    assert seen == ["tencent/Hy4.1-flash-INT4"]


def test_affine8_exact_verify_matches_single_token_decode():
    from mlx_lm.models.cache import CacheList, KVCache
    from omlx.patches.hy_v4 import exact as hy4_exact
    from omlx.patches.hy_v4 import mla_affine8
    from omlx.patches.hy_v4.config import TextConfig
    from omlx.patches.hy_v4.layers import Attention

    apply_patch()
    mx.random.seed(11)
    lm = Model(ModelConfig.from_dict(_hy4_flash_small_cfg())).language_model
    lm.configure_kv_affine8(True)
    lm.eval()

    tokens = mx.array([[(i * 11 + 5) % 128 for i in range(44)]], dtype=mx.int32)
    c_one = lm.make_cache()
    c_blk = lm.make_cache()
    # Prefill and M=1 decode run with exact unarmed (matching MTP-OFF).
    mx.eval(lm(tokens[:, :36], cache=c_one).logits)
    mx.eval(lm(tokens[:, :36], cache=c_blk).logits)
    one_logits = mx.concatenate(
        [lm(tokens[:, i : i + 1], cache=c_one).logits for i in range(36, 40)],
        axis=1,
    )
    # Only the multi-row verify forward arms exact (matching MTP-ON + EXACT_VERIFY).
    hy4_exact.set_armed(True)
    try:
        blk_logits = lm(tokens[:, 36:40], cache=c_blk).logits
    finally:
        hy4_exact.set_armed(False)
    mx.eval(one_logits, blk_logits)
    assert mx.array_equal(one_logits, blk_logits).item()

    # Also verify full-width rank=512, heads=32, topk=2048 fused rmsnorm_pack +
    # attend_sparse_verify_int8 exact verify matches unarmed M=1 decode bit-for-bit.
    if mx.default_device() == mx.gpu:
        cfg = TextConfig.from_dict(
            {
                **_hy4_flash_small_cfg()["text_config"],
                "num_hidden_layers": 1,
                "hidden_size": 128,
                "q_lora_rank": 64,
                "kv_lora_rank": 512,
                "num_attention_heads": 32,
                "qk_nope_head_dim": 64,
                "qk_rope_head_dim": 64,
                "v_head_dim": 64,
                "sparse_num_attention_heads": 32,
                "sparse_qk_nope_head_dim": 64,
                "sparse_qk_rope_head_dim": 64,
                "sparse_v_head_dim": 64,
                "index_topk": 2048,
                "compressed_indexer_num_attention_heads": 16,
                "compressed_indexer_head_dim": 128,
                "layer_types": ["deepseek_sparse_attention"],
                "mlp_layer_types": ["dense"],
                "kv_affine8": True,
            }
        )
        attn = Attention(cfg, 0)
        attn.set_dtype(mx.bfloat16)
        attn.eval()
        raw_lat = mx.random.normal((1, 1, 4, 512)).astype(mx.bfloat16)
        p_blk, _ = mla_affine8.rmsnorm_pack(
            raw_lat, attn.kv_a_layernorm.weight, attn.kv_a_layernorm.eps
        )
        p_rows = mx.concatenate(
            [
                mla_affine8.rmsnorm_pack(
                    raw_lat[:, :, i : i + 1],
                    attn.kv_a_layernorm.weight,
                    attn.kv_a_layernorm.eps,
                )[0]
                for i in range(4)
            ],
            axis=2,
        )
        mx.eval(p_blk, p_rows)
        assert mx.array_equal(p_blk, p_rows).item()

        k_prev = 2100
        init_k = mla_affine8.pack(
            mx.random.normal((1, 1, k_prev, 512)).astype(mx.bfloat16)
        )
        init_pe = mx.random.normal((1, 1, k_prev, 64)).astype(mx.bfloat16)
        init_pe_u8 = mx.contiguous(init_pe).view(mx.uint8)
        c1 = CacheList(KVCache(), KVCache())
        c2 = CacheList(KVCache(), KVCache())
        c1[0].update_and_fetch(init_k, init_pe_u8)
        c2[0].update_and_fetch(mx.array(init_k), mx.array(init_pe_u8))
        # Pre-seed indexer cache with enough tokens so total > 2048.
        idx_k = mx.random.normal((1, 1, k_prev, cfg.compressed_indexer_head_dim)).astype(
            mx.bfloat16
        )
        idx_v = mx.random.normal((1, 1, k_prev, cfg.compressed_indexer_head_dim)).astype(
            mx.bfloat16
        )
        c1[1].update_and_fetch(idx_k, idx_v)
        c2[1].update_and_fetch(mx.array(idx_k), mx.array(idx_v))

        x = mx.random.normal((1, 4, cfg.hidden_size)).astype(mx.bfloat16)
        one_outs = [attn(x[:, i : i + 1], None, cache=c1)[0] for i in range(4)]
        one_out = mx.concatenate(one_outs, axis=1)
        hy4_exact.set_armed(True)
        try:
            with hy4_exact.scope(mx.zeros((1, 4), dtype=mx.int32), [c2]):
                blk_out, _ = attn(x, None, cache=c2)
        finally:
            hy4_exact.set_armed(False)
        mx.eval(one_out, blk_out)
        assert mx.array_equal(one_out, blk_out).item()


def test_block_fp8_lora_exact_and_non_nax_guard():
    from unittest.mock import patch
    from omlx.lora_adapters import LoRALinear, _activation_dtype
    from omlx.patches.hy_v4 import block_fp8, exact as hy4_exact

    mx.random.seed(19)
    n, k = 128, 512
    base = block_fp8.BlockFP8Linear(n, k)
    base.weight = mx.random.randint(0, 120, shape=(n, k), dtype=mx.uint8)
    base.weight_scale = (mx.random.normal((n // 128, k // 128)) * 0.05).astype(mx.bfloat16)
    assert _activation_dtype(base) == mx.bfloat16

    lora_a = (mx.random.normal((4, k)) * 0.02).astype(mx.bfloat16)
    lora_b = (mx.random.normal((4, n)) * 0.02).astype(mx.bfloat16)
    wrapped = LoRALinear(base, lora_a, lora_b)

    x = mx.random.normal((1, 4, k)).astype(mx.bfloat16)
    hy4_exact.set_armed(True)
    try:
        ref = mx.concatenate([wrapped(x[:, i : i + 1]) for i in range(4)], axis=1)
        with hy4_exact.scope(mx.zeros((1, 4), dtype=mx.int32), []):
            got = hy4_exact.linear(wrapped, x)
        mx.eval(ref, got)
        assert mx.array_equal(ref, got).item()
    finally:
        hy4_exact.set_armed(False)

    x8 = mx.random.normal((1, 8, k)).astype(mx.bfloat16)
    with (
        patch.object(block_fp8, "_is_nax_host", return_value=False),
        patch.object(base, "_qmv_forward", side_effect=AssertionError("must not call qmv at M=8 on non-NAX")),
    ):
        y8 = base(x8)
        mx.eval(y8)
        assert y8.shape == (1, 8, n)
