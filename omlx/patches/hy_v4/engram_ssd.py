# SPDX-License-Identifier: Apache-2.0
"""Read Hy4 Flash Engram tables from their Safetensors on demand."""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import mlx.core as mx

from ..deepseek_v41.residency import header_with_offset
from ..deepseek_v41.storage import DiskEngramEmbedding, EngramPrefetch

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
    def __init__(self, plan):
        self.plan = plan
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


def open_embedding(layer):
    """Called by the Hy4 model constructor before allocating resident weights."""
    state = _current_load.get()
    if state is None or state.plan is None:
        return None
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


@contextmanager
def _scoped_load_hooks(vlm_utils):
    """Temporarily hook mlx-vlm's loader during a Hy4 load and restore on exit."""
    with _hook_lock:
        read = vlm_utils._load_safetensors
        load_weights = vlm_utils.load_model_weights
        transform_quantized = vlm_utils.transform_quantized_weights

        def read_shard(path):
            state = _current_load.get()
            plan = state.plan if state is not None else None
            skipped = plan.skipped.get(Path(path).resolve()) if plan is not None else None
            if not skipped:
                return read(path)
            return {k: v for k, v in read(path).items() if k not in skipped}

        def transform_hy4_weights(weights, quantization_config):
            state = _current_load.get()
            if state is None:
                return transform_quantized(weights, quantization_config)
            if (
                not isinstance(quantization_config, dict)
                or quantization_config.get("quant_method") != "compressed-tensors"
                or quantization_config.get("format")
                not in {"mixed-precision", "float-quantized"}
            ):
                return transform_quantized(weights, quantization_config)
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
                if prefix == "model.dfly_layers.lm_head":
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
            plan = state.plan if state is not None else None
            if plan is not None and Path(model_path).resolve() == plan.path:
                prefixes = set()
                for table in plan.tables.values():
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
        try:
            yield
        finally:
            vlm_utils._load_safetensors = read
            vlm_utils.transform_quantized_weights = transform_quantized
            vlm_utils.load_model_weights = load_weights


def load(
    model_path,
    *,
    trust_remote_code=False,
    lazy=False,
    engram_ssd_offload: bool = True,
):
    """Load Hy4 Flash, optionally reading its Engram tables from SSD."""
    from mlx_vlm import utils

    raw_path = Path(model_path)
    load_target = raw_path.resolve() if raw_path.exists() else model_path
    plan = plan_engram_ssd(load_target) if engram_ssd_offload else None
    state = _Load(plan)
    token = _current_load.set(state)
    try:
        with _scoped_load_hooks(utils):
            model, processor = utils.load(
                load_target, trust_remote_code=trust_remote_code, lazy=lazy
            )
        if plan is not None and state.readers.keys() != plan.tables.keys():
            raise ValueError("Hy4 SSD load did not attach every Engram table")
    except BaseException:
        state.close()
        raise
    finally:
        _current_load.reset(token)
    if plan is not None:
        state.prefetch = EngramPrefetch()
        state.next_prefetch = EngramPrefetch()
        model.language_model.model._engram_prefetch = state.prefetch
        model.language_model.model._engram_next_prefetch = state.next_prefetch
        model._omlx_engram_ssd = state
        logger.info(
            "Hy4 Engram SSD offload: %d tables, %.2f GiB",
            len(state.readers),
            plan.table_bytes / 1024**3,
        )
    return model, processor
