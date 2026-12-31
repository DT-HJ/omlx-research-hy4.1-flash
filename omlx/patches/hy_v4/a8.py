# SPDX-License-Identifier: Apache-2.0
"""INT8-activation (A8) prefill tagging for Hy4.1 Flash on NAX GPUs."""

from __future__ import annotations

from ...custom_kernels.nax import is_nax_available
from ...custom_kernels.quant_matmul import fast as quant_fast
from . import block_fp8, w8a8


def tag(model, min_tokens: int) -> int:
    """Attach A8 prefill to native BlockFP8 modules of ``model``.

    Returns how many modules were tagged; returns 0 without NAX / A8 kernels or
    on checkpoints (such as oQ builds) that hold standard quantized modules.
    """
    if not quant_fast.oq_a8_available() or not is_nax_available():
        return 0
    if not w8a8.available():
        return 0
    min_tok = max(int(min_tokens), 1)
    tagged = 0
    for _, module in model.named_modules():
        if isinstance(module, block_fp8.BlockFP8Linear):
            module.use_w8a8 = True
            module.a8_min_tokens = min_tok
            module._a8_call = w8a8.linear_fp8_w8a8
            tagged += 1
    return tagged
