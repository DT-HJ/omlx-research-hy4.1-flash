# SPDX-License-Identifier: Apache-2.0
"""Read Hy4 Flash Engram tables from their Safetensors on demand."""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from ..deepseek_v41.residency import header_with_offset

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Table:
    weight_file: Path
    weight_key: str
    scale_file: Path | None = None
    scale_key: str | None = None
    bias_key: str | None = None
    bits: int | None = None
    group_size: int = 32


@dataclass(frozen=True)
class Plan:
    path: Path
    tables: dict[int, Table]
    skipped: dict[Path, frozenset[str]]
    table_bytes: int


def plan_engram_ssd(model_path: str | Path) -> Plan:
    """Locate every Engram table without reading its payload."""
    path = Path(model_path).resolve()
    config = json.loads((path / "config.json").read_text())
    layers = (config.get("text_config") or {}).get("engram_layer_ids") or []
    if config.get("model_type") != "hy_v4_flash" or not layers:
        raise ValueError("This checkpoint has no Hy4 Flash Engram tables")
    quant = config.get("quantization") or config.get("quantization_config") or {}
    index = json.loads((path / "model.safetensors.index.json").read_text())
    mapping = index["weight_map"]
    skipped: dict[Path, set[str]] = {}
    table_bytes = 0

    def locate(key, dtype):
        nonlocal table_bytes
        file = path / mapping[key]
        info = file.stat()
        entries, _ = header_with_offset(str(file), info.st_size, info.st_mtime_ns)
        if entries[key]["dtype"] != dtype:
            raise ValueError(f"Unsupported Hy4 Engram tensor: {key}")
        start, end = entries[key]["data_offsets"]
        table_bytes += end - start
        skipped.setdefault(file, set()).add(key)
        return file

    tables = {}
    for layer in layers:
        name = f"model.layers.{layer - 1}.engram_layer.multi_head_embedding.embedding"
        prefix = next(
            (p for p in (name, f"language_model.{name}") if f"{p}.weight" in mapping),
            None,
        )
        if prefix is None:
            raise ValueError(f"Missing Hy4 Engram table for layer {layer}")
        weight_key = f"{prefix}.weight"
        if f"{prefix}.scales" not in mapping:
            tables[layer] = Table(locate(weight_key, "BF16"), weight_key)
            continue
        recipe = quant.get(prefix, quant)
        scale_file = locate(f"{prefix}.scales", "BF16")
        if locate(f"{prefix}.biases", "BF16") != scale_file:
            raise ValueError(
                f"Hy4 Engram scales and biases must share a shard: {prefix}"
            )
        tables[layer] = Table(
            locate(weight_key, "U32"),
            weight_key,
            scale_file,
            f"{prefix}.scales",
            f"{prefix}.biases",
            recipe["bits"],
            recipe["group_size"],
        )
    return Plan(
        path,
        tables,
        {file: frozenset(keys) for file, keys in skipped.items()},
        table_bytes,
    )


class _Load:
    def __init__(
        self,
        plan,
        *,
        block_fp8_native: bool | None = None,
        dfly_fp8_lm_head: bool | None = None,
        sym4_moe: bool | None = None,
        w4a8_prefill: bool | None = None,
        fp8_w8a8_prefill: bool | None = None,
    ):
        self.plan = plan
        self.block_fp8_native = block_fp8_native
        self.dfly_fp8_lm_head = dfly_fp8_lm_head
        self.sym4_moe = sym4_moe
        self.w4a8_prefill = w4a8_prefill
        self.fp8_w8a8_prefill = fp8_w8a8_prefill
        self.readers = {}
        self.prefetch = None
        self.next_prefetch = None

    def close(self):
        if self.next_prefetch is not None:
            self.next_prefetch.close()
            self.next_prefetch = None
        if self.prefetch is not None:
            self.prefetch.close()
            self.prefetch = None
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()


_current_load: ContextVar[_Load | None] = ContextVar(
    "hy4_engram_ssd_load", default=None
)
_hook_lock = Lock()
_hooks_installed = False


def current_load_options() -> tuple[bool, bool, bool]:
    """Return ``(block_fp8_native, dfly_fp8_lm_head, sym4_moe)`` for the active load.

    Reads per-load options from the ``ContextVar`` when inside :func:`load` so
    concurrent or sequential model loads never mutate process-global flags.
    Falls back to the module-level helpers for standalone tests/scripts.
    """
    from . import block_fp8, moe_sym4

    state = _current_load.get()
    if state is None:
        return block_fp8.enabled(), block_fp8.use_dfly_lm_head(), moe_sym4.enabled()
    return (
        block_fp8.enabled()
        if state.block_fp8_native is None
        else bool(state.block_fp8_native),
        block_fp8.use_dfly_lm_head()
        if state.dfly_fp8_lm_head is None
        else bool(state.dfly_fp8_lm_head),
        moe_sym4.enabled() if state.sym4_moe is None else bool(state.sym4_moe),
    )


def open_embedding(layer):
    """Called by the Hy4 model constructor before allocating resident weights."""
    state = _current_load.get()
    if state is None:
        return None
    from ..deepseek_v41.storage import DiskEngramEmbedding

    table = state.plan.tables[layer]
    reader = DiskEngramEmbedding(
        table.weight_file,
        table.weight_key,
        table.scale_key,
        table.scale_file,
        bias_key=table.bias_key,
        bits=table.bits,
        group_size=table.group_size,
    )
    state.readers[layer] = reader
    return reader


def _install_load_hooks(vlm_utils):
    """Drop Engram tables from mlx-vlm's load and keep 128x128 FP8 raw."""
    global _hooks_installed
    with _hook_lock:
        if _hooks_installed:
            return
        from . import block_fp8

        read = vlm_utils._load_safetensors
        load_weights = vlm_utils.load_model_weights
        transform_quantized = vlm_utils.transform_quantized_weights

        def read_shard(path):
            state = _current_load.get()
            skipped = state.plan.skipped.get(Path(path).resolve()) if state else None
            if not skipped:
                return read(path)
            return {k: v for k, v in read(path).items() if k not in skipped}

        def transform_hy4_weights(weights, quantization_config):
            state = _current_load.get()
            if state is None:
                return transform_quantized(weights, quantization_config)
            fp8_native = (
                block_fp8.enabled()
                if state.block_fp8_native is None
                else bool(state.block_fp8_native)
            )
            if (
                not fp8_native
                or not isinstance(quantization_config, dict)
                or quantization_config.get("quant_method") != "compressed-tensors"
                or quantization_config.get("format")
                not in {"mixed-precision", "float-quantized"}
            ):
                return transform_quantized(weights, quantization_config)
            import mlx.core as mx

            keep_dfly_head = (
                block_fp8.use_dfly_lm_head()
                if state.dfly_fp8_lm_head is None
                else bool(state.dfly_fp8_lm_head)
            )
            raw_fp8: dict[str, tuple[mx.array, mx.array]] = {}
            packed = {
                k[: -len(".weight_packed")]
                for k in weights
                if k.endswith(".weight_packed")
            }
            for key in [k for k in weights if k.endswith(".weight_scale")]:
                prefix = key[: -len(".weight_scale")]
                if prefix in packed:
                    continue
                if not keep_dfly_head and prefix == "model.dfly_layers.lm_head":
                    weights.pop(key, None)
                    weights.pop(f"{prefix}.weight", None)
                    continue
                w_key = f"{prefix}.weight"
                w_arr = weights.get(w_key)
                s_arr = weights.get(key)
                if (
                    w_arr is not None
                    and s_arr is not None
                    and w_arr.dtype == mx.uint8
                    and w_arr.ndim == 2
                    and s_arr.ndim == 2
                    and w_arr.shape[0] % 128 == 0
                    and w_arr.shape[1] % 128 == 0
                    and s_arr.shape == (w_arr.shape[0] // 128, w_arr.shape[1] // 128)
                ):
                    raw_fp8[prefix] = (weights.pop(w_key), weights.pop(key))
            new_weights, quant = transform_quantized(weights, quantization_config)
            for prefix, (w_arr, s_arr) in raw_fp8.items():
                new_weights[f"{prefix}.weight"] = w_arr
                new_weights[f"{prefix}.weight_scale"] = s_arr
            return new_weights, quant

        def load_model_weights(model, config, weights, model_path, **kwargs):
            state = _current_load.get()
            if state is not None and Path(model_path).resolve() == state.plan.path:
                prefixes = set()
                for table in state.plan.tables.values():
                    bare = table.weight_key.removesuffix(".weight")
                    bare = bare.removeprefix("language_model.")
                    prefixes.update((bare, f"language_model.{bare}"))
                config = dict(config)
                for key in ("quantization", "quantization_config"):
                    if isinstance(config.get(key), dict):
                        config[key] = {
                            k: v for k, v in config[key].items() if k not in prefixes
                        }
            return load_weights(model, config, weights, model_path, **kwargs)

        vlm_utils._load_safetensors = read_shard
        vlm_utils.transform_quantized_weights = transform_hy4_weights
        vlm_utils.load_model_weights = load_model_weights
        _hooks_installed = True


def _apply_runtime_flags(model, *, w4a8_prefill: bool | None, fp8_w8a8_prefill: bool | None):
    if w4a8_prefill is None and fp8_w8a8_prefill is None:
        return
    from . import block_fp8, moe_sym4

    for _, mod in model.named_modules():
        if fp8_w8a8_prefill is not None and isinstance(mod, block_fp8.BlockFP8Linear):
            mod.use_w8a8 = bool(fp8_w8a8_prefill)
        if w4a8_prefill is not None and isinstance(mod, moe_sym4.SymmetricInt4SwitchLinear):
            mod.use_w4a8 = bool(w4a8_prefill)


def load(
    model_path,
    *,
    trust_remote_code=False,
    lazy=False,
    block_fp8_native: bool | None = None,
    dfly_fp8_lm_head: bool | None = None,
    sym4_moe: bool | None = None,
    w4a8_prefill: bool | None = None,
    fp8_w8a8_prefill: bool | None = None,
):
    """Load Hy4 Flash with its Engram tables read from SSD."""
    from mlx_vlm import utils

    state = _Load(
        plan_engram_ssd(model_path),
        block_fp8_native=block_fp8_native,
        dfly_fp8_lm_head=dfly_fp8_lm_head,
        sym4_moe=sym4_moe,
        w4a8_prefill=w4a8_prefill,
        fp8_w8a8_prefill=fp8_w8a8_prefill,
    )
    _install_load_hooks(utils)
    token = _current_load.set(state)
    try:
        model, processor = utils.load(
            state.plan.path, trust_remote_code=trust_remote_code, lazy=lazy
        )
        if state.readers.keys() != state.plan.tables.keys():
            raise ValueError("Hy4 SSD load did not attach every Engram table")
    except BaseException:
        state.close()
        raise
    finally:
        _current_load.reset(token)
    _apply_runtime_flags(
        model,
        w4a8_prefill=w4a8_prefill,
        fp8_w8a8_prefill=fp8_w8a8_prefill,
    )
    from ..deepseek_v41.storage import EngramPrefetch

    state.prefetch = EngramPrefetch()
    state.next_prefetch = EngramPrefetch()
    model.language_model.model._engram_prefetch = state.prefetch
    model.language_model.model._engram_next_prefetch = state.next_prefetch
    model._omlx_engram_ssd = state
    logger.info(
        "Hy4 Engram SSD offload: %d tables, %.2f GiB",
        len(state.readers),
        state.plan.table_bytes / 1024**3,
    )
    return model, processor
