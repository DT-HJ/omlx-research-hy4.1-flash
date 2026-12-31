# SPDX-License-Identifier: Apache-2.0
"""Tests for Hy4-flash Engram prefetch and native row-read scheduling."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from omlx.patches.deepseek_v41.storage import ADVISE_MAX_ROWS, DiskEngramEmbedding
from omlx.patches.hy_v4.flash import engram_prefetch_scope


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

    def __call__(self, indices):
        self.log.append(("call", self.layer_id, self._started is not None))
        return indices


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


def test_engram_prefetch_scope_uses_start_for_decode_sizes():
    log = []
    layers = [_fake_layer(2, log), _fake_layer(12, log)]
    ngrams = mx.zeros((1, 4, 16), dtype=mx.int32)
    assert ngrams.size <= ADVISE_MAX_ROWS
    with engram_prefetch_scope(layers, ngrams, _FakePrefetch(log)):
        assert log == [("start", 2, 64), ("start", 12, 64)]
    assert all(t._started is None for t in (lyr.engram_layer.multi_head_embedding.embedding for lyr in layers))


def test_engram_prefetch_scope_pipelines_prefill_and_drains_on_error():
    log = []
    layers = [_fake_layer(2, log), _fake_layer(12, log)]
    ngrams = mx.zeros((1, 32, 16), dtype=mx.int32)
    assert ngrams.size > ADVISE_MAX_ROWS
    pf = _FakePrefetch(log)
    try:
        with engram_prefetch_scope(layers, ngrams, pf):
            assert log == [("submit", 2, 512)]
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert log[-1] == ("drain", None, 0)


def test_engram_prefetch_scope_skips_when_verify_armed():
    from omlx.patches.hy_v4 import verify_dispatch

    log = []
    layers = [_fake_layer(2, log)]
    ngrams = mx.zeros((1, 5, 16), dtype=mx.int32)
    verify_dispatch.set_armed(True)
    try:
        with engram_prefetch_scope(layers, ngrams, _FakePrefetch(log)):
            assert log == []
    finally:
        verify_dispatch.set_armed(False)


def test_engram_hash_rows_np_matches_gpu():
    from omlx.patches.hy_v4.config import TextConfig
    from omlx.patches.hy_v4.flash import Engram

    cfg = TextConfig(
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


def test_engram_prefetch_scope_releases_carry_once():
    log = []
    layers = [_fake_layer(2, log), _fake_layer(12, log)]
    ngrams = mx.zeros((1, 32, 16), dtype=mx.int32)
    released = []
    with engram_prefetch_scope(
        layers, ngrams, _FakePrefetch(log), carry_release=lambda: released.append(1)
    ):
        pass
    assert released == [1]


def test_engram_load_options_are_scoped_to_contextvar():
    import mlx.nn as nn

    from omlx.patches.hy_v4 import block_fp8, engram_ssd, moe_sym4

    prev_fp8 = block_fp8.enabled()
    prev_head = block_fp8.use_dfly_lm_head()
    prev_sym4 = moe_sym4.enabled()
    try:
        block_fp8.configure_block_fp8(True)
        block_fp8.configure_dfly_fp8_lm_head(False)
        moe_sym4.configure_sym4_moe(True)
        state = engram_ssd._Load(
            plan=None,
            block_fp8_native=False,
            dfly_fp8_lm_head=True,
            sym4_moe=False,
        )
        tok = engram_ssd._current_load.set(state)
        try:
            assert engram_ssd.current_load_options() == (False, True, False)
        finally:
            engram_ssd._current_load.reset(tok)
        assert block_fp8.enabled() is True
        assert block_fp8.use_dfly_lm_head() is False
        assert moe_sym4.enabled() is True

        class _Holder(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = block_fp8.BlockFP8Linear(128, 128)
                self.sw = moe_sym4.SymmetricInt4SwitchLinear(128, 128, 2)

        holder = _Holder()
        engram_ssd._apply_runtime_flags(holder, w4a8_prefill=True, fp8_w8a8_prefill=False)
        assert holder.lin.use_w8a8 is False
        assert holder.sw.use_w4a8 is True
    finally:
        block_fp8.configure_block_fp8(prev_fp8)
        block_fp8.configure_dfly_fp8_lm_head(prev_head)
        moe_sym4.configure_sym4_moe(prev_sym4)
