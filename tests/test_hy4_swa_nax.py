# SPDX-License-Identifier: Apache-2.0
"""Parity and safety tests for the M5 NAX sliding-window attention kernel."""

from __future__ import annotations

import mlx.core as mx
import pytest

from omlx.patches.hy_v4.swa_nax import available, swa_attention_nax

pytestmark = pytest.mark.skipif(not available(), reason="M5 NAX GPU required")


@pytest.mark.parametrize(
    ("b", "h", "length", "kn", "window"),
    [
        (1, 4, 1, 1, 512),
        (1, 4, 17, 17, 512),
        (1, 4, 32, 600, 512),
        (1, 4, 33, 544, 512),
        (1, 8, 128, 640, 512),
        (1, 8, 512, 1024, 512),
        (2, 4, 65, 577, 512),
        (1, 4, 100, 300, 64),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("with_sinks", [True, False])
def test_swa_nax_matches_sdpa(b, h, length, kn, window, dtype, with_sinks):
    mx.random.seed(0)
    q = mx.random.normal((b, h, length, 256), dtype=dtype)
    k = mx.random.normal((b, h, kn, 256), dtype=dtype)
    v = mx.random.normal((b, h, kn, 256), dtype=dtype)
    sinks = (mx.random.normal((h,), dtype=mx.float32) * 0.5).astype(dtype) if with_sinks else None
    rows = mx.arange(kn - length, kn)[:, None]
    cols = mx.arange(kn)[None, :]
    mask = (cols <= rows) & ((rows - cols) < window)
    ref = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=256**-0.5, mask=mask, sinks=sinks
    )
    got = swa_attention_nax(q, k, v, 256**-0.5, window, sinks=sinks)
    assert got is not None
    mx.eval(ref, got)
    assert not mx.isnan(got).any().item()
    assert not mx.isinf(got).any().item()
    diff = mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))
    assert float(diff.max().item()) < (0.03 if dtype == mx.bfloat16 else 0.01)
    assert float(diff.mean().item()) < (0.002 if dtype == mx.bfloat16 else 0.0005)


def test_swa_nax_chained_window_rollover():
    """Verify multiple consecutive chunked calls mimic RotatingKVCache rollover."""
    mx.random.seed(7)
    h, window = 8, 512
    full_k = mx.random.normal((1, h, 1024, 256), dtype=mx.bfloat16)
    full_v = mx.random.normal((1, h, 1024, 256), dtype=mx.bfloat16)
    full_q = mx.random.normal((1, h, 1024, 256), dtype=mx.bfloat16)
    sinks = mx.zeros((h,), dtype=mx.bfloat16)
    for lo, hi in [(0, 256), (256, 768), (768, 1024)]:
        k_lo = max(0, lo - window)
        kc = full_k[:, :, k_lo:hi]
        vc = full_v[:, :, k_lo:hi]
        qc = full_q[:, :, lo:hi]
        length = hi - lo
        kn = hi - k_lo
        rows = mx.arange(kn - length, kn)[:, None]
        cols = mx.arange(kn)[None, :]
        mask = (cols <= rows) & ((rows - cols) < window)
        ref = mx.fast.scaled_dot_product_attention(
            qc, kc, vc, scale=256**-0.5, mask=mask, sinks=sinks
        )
        got = swa_attention_nax(qc, kc, vc, 256**-0.5, window, sinks=sinks)
        mx.eval(ref, got)
        assert not mx.isnan(got).any().item()
        assert float(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)).max().item()) < 0.03
