"""3-State Hybrid DynamicCache policy & chunk-boundary reset controller for Qwen4-35B-A3B.

Clean-room MIT implementation mirroring Hugging Face transformers >= 5.27.1 hybrid cache
semantics (`LinearAttentionLayer(number_of_states=3)` + `DynamicCompressedLayer`) while fixing
HF's `recurrent_states_history` reset omission and clearing QSA compressed indexer tails cleanly
between MemT chunks and query turns. Pure Python 3.11+ stdlib at import time.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeGuard

from strataq.backbone.ple_offload import get_ple_zero_based_layer_indices
from strataq.config import ConfigValidationError, MemTQwen4Config

__all__ = [
    "CONV_STATE_GDN_IDX",
    "CONV_STATE_PLE_CONV_IDX",
    "CONV_STATE_PLE_NGRAM_IDX",
    "DEFAULT_CACHE_POLICY",
    "DEFAULT_COMPRESSED_STREAM_NAME",
    "NUMBER_OF_STATES",
    "RECURRENT_STATE_GDN_IDX",
    "CachePolicyError",
    "CompressedAttentionCacheSlot",
    "HybridCacheInspection",
    "HybridCacheLayoutSpec",
    "HybridCachePolicyController",
    "LinearAttentionCacheSlot",
    "LinearLayerCacheSpec",
    "PurePythonHybridCache",
    "QSALayerCacheSpec",
    "build_hybrid_cache_layout",
    "create_fresh_hybrid_cache",
    "inspect_hybrid_cache",
    "reset_cache_for_chunk",
    "reset_hybrid_cache",
]


class CachePolicyError(ValueError):
    """Raised on 3-state hybrid cache policy, layout, or isolation verification failure."""


CONV_STATE_GDN_IDX: Final[int] = 0
CONV_STATE_PLE_CONV_IDX: Final[int] = 1
CONV_STATE_PLE_NGRAM_IDX: Final[int] = 2
RECURRENT_STATE_GDN_IDX: Final[int] = 0
DEFAULT_CACHE_POLICY: Final[str] = "reset_per_chunk"
NUMBER_OF_STATES: Final[int] = 3
DEFAULT_COMPRESSED_STREAM_NAME: Final[str] = "indexer"


def _is_layer_sequence(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(obj, Sequence):
        return True
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        return False
    return (
        callable(getattr(obj, "__len__", None))
        and callable(getattr(obj, "__getitem__", None))
        and callable(getattr(obj, "__iter__", None))
    )


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_pos_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value <= 0:
        raise CachePolicyError(f"{name} must be a positive integer (not bool), got {value!r}")
    return int(value)


def _require_nonneg_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value < 0:
        raise CachePolicyError(f"{name} must be a non-negative integer (not bool), got {value!r}")
    return int(value)


def _validate_config(config: MemTQwen4Config) -> None:
    if not isinstance(config, MemTQwen4Config):
        raise CachePolicyError(
            f"config must be a MemTQwen4Config instance, got {type(config).__name__}"
        )
    try:
        config.validate(strict=False)
    except ConfigValidationError as exc:
        raise CachePolicyError(str(exc)) from exc


def _is_torch_tensor_no_import(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


def _is_buffer_nonzero(obj: Any) -> bool:
    if obj is None:
        return False
    if _is_torch_tensor_no_import(obj):
        if obj.numel() == 0:
            return False
        torch_mod = sys.modules["torch"]
        return bool(torch_mod.count_nonzero(obj).item() != 0)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return any(obj)
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return obj != 0
    if isinstance(obj, Sequence) and not isinstance(obj, str):
        return any(_is_buffer_nonzero(item) for item in obj)
    if isinstance(obj, Mapping):
        return any(_is_buffer_nonzero(v) for v in obj.values())
    return True


def _zero_buffer_in_place_or_copy(obj: Any) -> Any:
    if obj is None:
        return None
    if _is_torch_tensor_no_import(obj):
        obj.zero_()
        return obj
    if isinstance(obj, bytearray):
        for i in range(len(obj)):
            obj[i] = 0
        return obj
    if isinstance(obj, bytes):
        return bytes(len(obj))
    if isinstance(obj, list):
        return [_zero_buffer_in_place_or_copy(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_zero_buffer_in_place_or_copy(item) for item in obj)
    if isinstance(obj, bool):
        return False
    if isinstance(obj, int):
        return 0
    if isinstance(obj, float):
        return 0.0
    return None


def _read_int_counter(val: Any) -> int:
    if val is None:
        return 0
    if _is_torch_tensor_no_import(val):
        if val.numel() == 0:
            return 0
        return int(val.item())
    if _is_strict_int(val):
        return int(val)
    return 0


def _zero_int_counter(obj: Any, attr: str) -> None:
    if not hasattr(obj, attr):
        return
    val = getattr(obj, attr)
    if _is_torch_tensor_no_import(val):
        val.zero_()
    else:
        setattr(obj, attr, 0)


@dataclass(frozen=True)
class LinearLayerCacheSpec:
    """Expected 3-state cache shapes for a linear_attention (GDN + optional PLE) layer."""

    layer_idx: int
    has_ple: bool
    number_of_states: int
    gdn_conv_shape: tuple[int, int, int]
    ple_conv_shape: tuple[int, int, int] | None
    ple_ngram_history_shape: tuple[int, int] | None
    gdn_recurrent_shape: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "has_ple": self.has_ple,
            "number_of_states": self.number_of_states,
            "gdn_conv_shape": list(self.gdn_conv_shape),
            "ple_conv_shape": None if self.ple_conv_shape is None else list(self.ple_conv_shape),
            "ple_ngram_history_shape": (
                None if self.ple_ngram_history_shape is None else list(self.ple_ngram_history_shape)
            ),
            "gdn_recurrent_shape": list(self.gdn_recurrent_shape),
        }


@dataclass(frozen=True)
class QSALayerCacheSpec:
    """Expected KV + compressed indexer cache spec for an indexed_attention (QSA) layer."""

    layer_idx: int
    kv_heads: int
    head_dim: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_compress_ratio: int
    indexer_budget: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "indexer_kv_heads": self.indexer_kv_heads,
            "indexer_head_dim": self.indexer_head_dim,
            "indexer_compress_ratio": self.indexer_compress_ratio,
            "indexer_budget": self.indexer_budget,
        }


@dataclass(frozen=True)
class HybridCacheLayoutSpec:
    """Full-model hybrid cache layout across all Qwen4 GDN + PLE + QSA layers."""

    num_layers: int
    batch_size: int
    number_of_conv_states: int
    policy: str
    linear_layer_indices: tuple[int, ...]
    qsa_layer_indices: tuple[int, ...]
    ple_layer_indices: tuple[int, ...]
    linear_specs: dict[int, LinearLayerCacheSpec]
    qsa_specs: dict[int, QSALayerCacheSpec]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "batch_size": self.batch_size,
            "number_of_conv_states": self.number_of_conv_states,
            "policy": self.policy,
            "linear_layer_indices": list(self.linear_layer_indices),
            "qsa_layer_indices": list(self.qsa_layer_indices),
            "ple_layer_indices": list(self.ple_layer_indices),
            "linear_specs": {str(k): v.to_dict() for k, v in sorted(self.linear_specs.items())},
            "qsa_specs": {str(k): v.to_dict() for k, v in sorted(self.qsa_specs.items())},
        }


def build_hybrid_cache_layout(
    config: MemTQwen4Config,
    batch_size: int = 1,
) -> HybridCacheLayoutSpec:
    """Derive exact 3-state linear + QSA compressed cache geometry from MemTQwen4Config."""
    _validate_config(config)
    bsz = _require_pos_int(batch_size, "batch_size")
    bb = config.backbone
    layer_types = bb.resolved_layer_types
    ple_zero = get_ple_zero_based_layer_indices(config)
    ple_set = set(ple_zero)
    num_states = bb.number_of_conv_states

    lin_qkv_channels = (
        2 * bb.linear_num_key_heads * bb.linear_key_head_dim
        + bb.linear_num_value_heads * bb.linear_value_head_dim
    )
    gdn_conv_shape = (bsz, lin_qkv_channels, bb.linear_conv_kernel_dim)
    gdn_rec_shape = (
        bsz,
        bb.linear_num_value_heads,
        bb.linear_key_head_dim,
        bb.linear_value_head_dim,
    )
    ple_conv_len = (bb.ple_conv_kernel_size - 1) * bb.ngram_size
    ple_conv_shape = (bsz, bb.hc_count * bb.hidden_size, ple_conv_len)
    ple_ngram_shape = (bsz, bb.ngram_size - 1)

    linear_indices: list[int] = []
    qsa_indices: list[int] = []
    linear_specs: dict[int, LinearLayerCacheSpec] = {}
    qsa_specs: dict[int, QSALayerCacheSpec] = {}

    for idx, ltype in enumerate(layer_types):
        if ltype == "linear_attention":
            linear_indices.append(idx)
            has_ple = idx in ple_set
            linear_specs[idx] = LinearLayerCacheSpec(
                layer_idx=idx,
                has_ple=has_ple,
                number_of_states=num_states,
                gdn_conv_shape=gdn_conv_shape,
                ple_conv_shape=ple_conv_shape if has_ple else None,
                ple_ngram_history_shape=ple_ngram_shape if has_ple else None,
                gdn_recurrent_shape=gdn_rec_shape,
            )
        else:
            qsa_indices.append(idx)
            qsa_specs[idx] = QSALayerCacheSpec(
                layer_idx=idx,
                kv_heads=bb.num_key_value_heads,
                head_dim=bb.head_dim,
                indexer_kv_heads=bb.indexer_kv_heads,
                indexer_head_dim=bb.indexer_head_dim,
                indexer_compress_ratio=bb.indexer_compress_ratio,
                indexer_budget=bb.indexer_budget,
            )

    return HybridCacheLayoutSpec(
        num_layers=bb.num_hidden_layers,
        batch_size=bsz,
        number_of_conv_states=num_states,
        policy=config.memt.linear_attention_state_policy,
        linear_layer_indices=tuple(linear_indices),
        qsa_layer_indices=tuple(qsa_indices),
        ple_layer_indices=ple_zero,
        linear_specs=linear_specs,
        qsa_specs=qsa_specs,
    )


class LinearAttentionCacheSlot:
    """Pure-Python mirror of Hugging Face `LinearAttentionLayer(number_of_states=3)`."""

    def __init__(
        self,
        layer_idx: int,
        number_of_states: int = 3,
        *,
        has_ple: bool = False,
        record_past: bool = False,
    ) -> None:
        self.layer_idx: int = _require_nonneg_int(layer_idx, "layer_idx")
        self.number_of_states: int = _require_pos_int(number_of_states, "number_of_states")
        self.has_ple: bool = bool(has_ple)
        self.record_past: bool = bool(record_past)

        self.conv_states: dict[int, Any] = {i: None for i in range(self.number_of_states)}
        self.recurrent_states: dict[int, Any] = {i: None for i in range(self.number_of_states)}
        self.is_conv_states_initialized: dict[int, bool] = {
            i: False for i in range(self.number_of_states)
        }
        self.is_recurrent_states_initialized: dict[int, bool] = {
            i: False for i in range(self.number_of_states)
        }
        self.has_previous_state: dict[int, bool] = {
            i: False for i in range(self.number_of_states)
        }
        self.conv_kernel_size: dict[int, int | None] = {
            i: None for i in range(self.number_of_states)
        }
        self.cumulative_length_linear: int = 0
        self.recurrent_states_history: dict[int, list[Any]] = {
            i: [] for i in range(self.number_of_states)
        }

    def _validate_state_idx(self, state_idx: int) -> int:
        idx = _require_nonneg_int(state_idx, "state_idx")
        if idx >= self.number_of_states:
            raise ValueError(
                f"state_idx {idx} out of range for layer {self.layer_idx} "
                f"(number_of_states={self.number_of_states})"
            )
        return idx

    def update_conv_state(
        self,
        conv_states: Any,
        state_idx: int = CONV_STATE_GDN_IDX,
        conv_kernel_size: int | None = None,
        tokens_added: int = 1,
    ) -> Any:
        idx = self._validate_state_idx(state_idx)
        toks = _require_nonneg_int(tokens_added, "tokens_added")
        self.conv_states[idx] = conv_states
        self.is_conv_states_initialized[idx] = conv_states is not None
        self.has_previous_state[idx] = True
        if conv_kernel_size is not None:
            self.conv_kernel_size[idx] = _require_pos_int(conv_kernel_size, "conv_kernel_size")
        if idx == CONV_STATE_GDN_IDX:
            self.cumulative_length_linear += toks
        return self.conv_states[idx]

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        state_idx: int = RECURRENT_STATE_GDN_IDX,
    ) -> Any:
        idx = self._validate_state_idx(state_idx)
        if self.record_past and self.recurrent_states[idx] is not None:
            self.recurrent_states_history[idx].append(self.recurrent_states[idx])
        self.recurrent_states[idx] = recurrent_states
        self.is_recurrent_states_initialized[idx] = recurrent_states is not None
        self.has_previous_state[idx] = True
        return self.recurrent_states[idx]

    def get_conv_state(self, state_idx: int = CONV_STATE_GDN_IDX) -> Any:
        idx = self._validate_state_idx(state_idx)
        return self.conv_states[idx] if self.has_previous_state[idx] else None

    def get_recurrent_state(self, state_idx: int = RECURRENT_STATE_GDN_IDX) -> Any:
        idx = self._validate_state_idx(state_idx)
        return self.recurrent_states[idx] if self.has_previous_state[idx] else None

    def get_seq_length(self) -> int:
        return self.cumulative_length_linear

    def reset(self, *, drop_buffers: bool = False) -> None:
        self.cumulative_length_linear = 0
        for idx in range(self.number_of_states):
            if drop_buffers:
                self.conv_states[idx] = None
                self.recurrent_states[idx] = None
                self.is_conv_states_initialized[idx] = False
                self.is_recurrent_states_initialized[idx] = False
            else:
                if self.conv_states[idx] is not None:
                    self.conv_states[idx] = _zero_buffer_in_place_or_copy(self.conv_states[idx])
                if self.recurrent_states[idx] is not None:
                    self.recurrent_states[idx] = _zero_buffer_in_place_or_copy(
                        self.recurrent_states[idx]
                    )
            self.has_previous_state[idx] = False
            self.recurrent_states_history[idx].clear()


class CompressedAttentionCacheSlot:
    """Pure-Python mirror of Hugging Face `DynamicCompressedLayer` (QSA KV + indexer tails)."""

    def __init__(self, layer_idx: int, *, record_past: bool = False) -> None:
        self.layer_idx: int = _require_nonneg_int(layer_idx, "layer_idx")
        self.record_past: bool = bool(record_past)
        self.keys: Any = None
        self.values: Any = None
        self.is_initialized: bool = False
        self.cumulative_length: int = 0
        self.compressed_states: dict[str, Any] = {}
        self.compression_tails: dict[str, Any] = {}
        self.compression_history: dict[str, list[Any]] = {}

    def update(
        self,
        key_states: Any,
        value_states: Any,
        seq_len_delta: int = 1,
    ) -> tuple[Any, Any]:
        delta = _require_nonneg_int(seq_len_delta, "seq_len_delta")
        self.keys = key_states
        self.values = value_states
        self.is_initialized = True
        self.cumulative_length += delta
        return self.keys, self.values

    def update_compressed_states(
        self,
        states: Any,
        *,
        attention_mask: Any = None,
        query_length: int = 0,
        group_size: int = 4,
        name: str = DEFAULT_COMPRESSED_STREAM_NAME,
        tail: Any = None,
        groups: Any = None,
    ) -> Any:
        _ = (attention_mask, query_length, group_size)
        if not isinstance(name, str) or not name:
            raise ValueError(f"compressed stream name must be non-empty str, got {name!r}")
        if self.record_past and name in self.compressed_states:
            self.compression_history.setdefault(name, []).append(self.compressed_states[name])
        stored = groups if groups is not None else states
        self.compressed_states[name] = stored
        if tail is not None:
            self.compression_tails[name] = tail
        return self.compressed_states[name]

    def get_compression_tail(self, name: str = DEFAULT_COMPRESSED_STREAM_NAME) -> Any:
        return self.compression_tails.get(name)

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def reset(self) -> None:
        self.keys = None
        self.values = None
        self.is_initialized = False
        self.cumulative_length = 0
        self.compressed_states.clear()
        self.compression_tails.clear()
        self.compression_history.clear()


class PurePythonHybridCache:
    """HF DynamicCache-compatible 3-state hybrid cache runnable on zero-ML CPU DevBox."""

    def __init__(
        self,
        config: MemTQwen4Config,
        *,
        batch_size: int = 1,
        record_past: bool = False,
    ) -> None:
        self.config: MemTQwen4Config = config
        self.layout: HybridCacheLayoutSpec = build_hybrid_cache_layout(
            config, batch_size=batch_size
        )
        self.layers: list[LinearAttentionCacheSlot | CompressedAttentionCacheSlot] = []
        for idx in range(self.layout.num_layers):
            if idx in self.layout.linear_specs:
                spec = self.layout.linear_specs[idx]
                self.layers.append(
                    LinearAttentionCacheSlot(
                        layer_idx=idx,
                        number_of_states=spec.number_of_states,
                        has_ple=spec.has_ple,
                        record_past=record_past,
                    )
                )
            else:
                self.layers.append(
                    CompressedAttentionCacheSlot(layer_idx=idx, record_past=record_past)
                )

    def __len__(self) -> int:
        return len(self.layers)

    def _get_linear_layer(self, layer_idx: int) -> LinearAttentionCacheSlot:
        idx = _require_nonneg_int(layer_idx, "layer_idx")
        if idx >= len(self.layers):
            raise ValueError(f"layer_idx {idx} out of range [0, {len(self.layers)})")
        layer = self.layers[idx]
        if not isinstance(layer, LinearAttentionCacheSlot):
            raise ValueError(
                f"Layer {idx} is a QSA indexed_attention layer, not a linear_attention layer"
            )
        return layer

    def _get_qsa_layer(self, layer_idx: int) -> CompressedAttentionCacheSlot:
        idx = _require_nonneg_int(layer_idx, "layer_idx")
        if idx >= len(self.layers):
            raise ValueError(f"layer_idx {idx} out of range [0, {len(self.layers)})")
        layer = self.layers[idx]
        if not isinstance(layer, CompressedAttentionCacheSlot):
            raise ValueError(
                f"Layer {idx} is a linear_attention layer, not a QSA indexed_attention layer"
            )
        return layer

    def get_conv_state(self, layer_idx: int, state_idx: int = CONV_STATE_GDN_IDX) -> Any:
        return self._get_linear_layer(layer_idx).get_conv_state(state_idx=state_idx)

    def update_conv_state(
        self,
        conv_states: Any,
        layer_idx: int,
        state_idx: int = CONV_STATE_GDN_IDX,
        conv_kernel_size: int | None = None,
        tokens_added: int = 1,
    ) -> Any:
        return self._get_linear_layer(layer_idx).update_conv_state(
            conv_states,
            state_idx=state_idx,
            conv_kernel_size=conv_kernel_size,
            tokens_added=tokens_added,
        )

    def get_recurrent_state(
        self, layer_idx: int, state_idx: int = RECURRENT_STATE_GDN_IDX
    ) -> Any:
        return self._get_linear_layer(layer_idx).get_recurrent_state(state_idx=state_idx)

    def update_recurrent_state(
        self,
        recurrent_states: Any,
        layer_idx: int,
        state_idx: int = RECURRENT_STATE_GDN_IDX,
    ) -> Any:
        return self._get_linear_layer(layer_idx).update_recurrent_state(
            recurrent_states, state_idx=state_idx
        )

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        seq_len_delta: int = 1,
    ) -> tuple[Any, Any]:
        return self._get_qsa_layer(layer_idx).update(
            key_states, value_states, seq_len_delta=seq_len_delta
        )

    def update_compressed_states(
        self,
        states: Any,
        layer_idx: int,
        *,
        attention_mask: Any = None,
        query_length: int = 0,
        group_size: int = 4,
        name: str = DEFAULT_COMPRESSED_STREAM_NAME,
        tail: Any = None,
        groups: Any = None,
    ) -> Any:
        return self._get_qsa_layer(layer_idx).update_compressed_states(
            states,
            attention_mask=attention_mask,
            query_length=query_length,
            group_size=group_size,
            name=name,
            tail=tail,
            groups=groups,
        )

    def get_compression_tail(
        self, layer_idx: int, name: str = DEFAULT_COMPRESSED_STREAM_NAME
    ) -> Any:
        return self._get_qsa_layer(layer_idx).get_compression_tail(name=name)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        idx = _require_nonneg_int(layer_idx, "layer_idx")
        if idx >= len(self.layers):
            raise ValueError(f"layer_idx {idx} out of range [0, {len(self.layers)})")
        return self.layers[idx].get_seq_length()

    def reset(self, *, drop_buffers: bool = False) -> None:
        for layer in self.layers:
            if isinstance(layer, LinearAttentionCacheSlot):
                layer.reset(drop_buffers=drop_buffers)
            else:
                layer.reset()


@dataclass(frozen=True)
class HybridCacheInspection:
    """Audit result for 3-state linear + QSA compressed hybrid cache cleanliness."""

    num_layers: int
    linear_layers_checked: int
    qsa_layers_checked: int
    ple_layers_checked: int
    active_linear_conv_slots: tuple[tuple[int, int], ...]
    active_linear_recurrent_slots: tuple[tuple[int, int], ...]
    active_qsa_kv_layers: tuple[int, ...]
    active_qsa_compressed_layers: tuple[int, ...]
    active_qsa_tail_layers: tuple[int, ...]
    max_seq_length: int
    is_clean: bool
    anomalies: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_layers": self.num_layers,
            "linear_layers_checked": self.linear_layers_checked,
            "qsa_layers_checked": self.qsa_layers_checked,
            "ple_layers_checked": self.ple_layers_checked,
            "active_linear_conv_slots": [list(pair) for pair in self.active_linear_conv_slots],
            "active_linear_recurrent_slots": [
                list(pair) for pair in self.active_linear_recurrent_slots
            ],
            "active_qsa_kv_layers": list(self.active_qsa_kv_layers),
            "active_qsa_compressed_layers": list(self.active_qsa_compressed_layers),
            "active_qsa_tail_layers": list(self.active_qsa_tail_layers),
            "max_seq_length": self.max_seq_length,
            "is_clean": self.is_clean,
            "anomalies": list(self.anomalies),
        }


def _iter_state_container(container: Any, num_slots: int) -> list[tuple[int, Any]]:
    if container is None:
        return []
    if isinstance(container, Mapping):
        keys = sorted(
            {int(k) for k in container if _is_strict_int(k)} | set(range(num_slots))
        )
        return [(k, container.get(k)) for k in keys]
    if isinstance(container, Sequence) and not isinstance(container, (str, bytes)):
        return [(idx, val) for idx, val in enumerate(container)]
    return [(0, container)]


def inspect_hybrid_cache(
    cache: Any,
    config: MemTQwen4Config,
    *,
    check_tensor_values: bool = True,
) -> HybridCacheInspection:
    """Inspect a PurePythonHybridCache or HF DynamicCache for residual state or anomalies."""
    _validate_config(config)
    if not isinstance(check_tensor_values, bool):
        raise CachePolicyError(
            f"check_tensor_values must be bool, got {check_tensor_values!r}"
        )

    bb = config.backbone
    layer_types = bb.resolved_layer_types
    ple_set = set(get_ple_zero_based_layer_indices(config))
    expected_num_states = bb.number_of_conv_states

    layers = getattr(cache, "layers", None)
    anomalies: list[str] = []
    if not _is_layer_sequence(layers):
        anomalies.append("Cache object does not expose a sequence '.layers' attribute")
        return HybridCacheInspection(
            num_layers=0,
            linear_layers_checked=0,
            qsa_layers_checked=0,
            ple_layers_checked=0,
            active_linear_conv_slots=(),
            active_linear_recurrent_slots=(),
            active_qsa_kv_layers=(),
            active_qsa_compressed_layers=(),
            active_qsa_tail_layers=(),
            max_seq_length=0,
            is_clean=False,
            anomalies=tuple(anomalies),
        )

    if len(layers) != bb.num_hidden_layers:
        anomalies.append(
            f"Cache layer count ({len(layers)}) != config.backbone.num_hidden_layers "
            f"({bb.num_hidden_layers})"
        )

    linear_checked = 0
    qsa_checked = 0
    ple_checked = 0
    active_conv: list[tuple[int, int]] = []
    active_rec: list[tuple[int, int]] = []
    active_qsa_kv: list[int] = []
    active_qsa_comp: list[int] = []
    active_qsa_tail: list[int] = []
    max_seq_len = 0

    limit = min(len(layers), len(layer_types))
    for layer_idx in range(limit):
        layer = layers[layer_idx]
        ltype = layer_types[layer_idx]

        if ltype == "linear_attention":
            linear_checked += 1
            if layer_idx in ple_set:
                ple_checked += 1

            raw_nstates = getattr(layer, "number_of_states", None)
            if _is_strict_int(raw_nstates):
                n_states = int(raw_nstates)
                if n_states < expected_num_states:
                    anomalies.append(
                        f"Linear layer {layer_idx} has number_of_states={n_states} < "
                        f"expected {expected_num_states}"
                    )
            else:
                n_states = expected_num_states

            has_prev = getattr(layer, "has_previous_state", {})
            conv_states = getattr(layer, "conv_states", {})
            rec_states = getattr(layer, "recurrent_states", {})
            rec_hist = getattr(layer, "recurrent_states_history", {})

            conv_map = dict(_iter_state_container(conv_states, n_states))
            rec_map = dict(_iter_state_container(rec_states, n_states))
            all_indices = sorted(
                set(range(n_states))
                | set(conv_map.keys())
                | set(rec_map.keys())
                | (
                    {int(k) for k in has_prev if _is_strict_int(k)}
                    if isinstance(has_prev, Mapping)
                    else set()
                )
                | (
                    {int(k) for k in rec_hist if _is_strict_int(k)}
                    if isinstance(rec_hist, Mapping)
                    else set()
                )
            )

            for s_idx in all_indices:
                prev_flag = False
                if isinstance(has_prev, Mapping):
                    prev_flag = bool(has_prev.get(s_idx, False))
                elif isinstance(has_prev, Sequence) and s_idx < len(has_prev):
                    prev_flag = bool(has_prev[s_idx])
                elif isinstance(has_prev, bool) and s_idx == 0:
                    prev_flag = has_prev

                conv_val = conv_map.get(s_idx)
                rec_val = rec_map.get(s_idx)
                hist_items: Any = None
                if isinstance(rec_hist, Mapping):
                    hist_items = rec_hist.get(s_idx)
                elif isinstance(rec_hist, Sequence) and s_idx < len(rec_hist):
                    hist_items = rec_hist[s_idx]
                has_hist = bool(hist_items)

                conv_active = prev_flag or (check_tensor_values and _is_buffer_nonzero(conv_val))
                rec_active = (
                    prev_flag
                    or has_hist
                    or (check_tensor_values and _is_buffer_nonzero(rec_val))
                )
                if conv_active:
                    active_conv.append((layer_idx, s_idx))
                if rec_active:
                    active_rec.append((layer_idx, s_idx))
                if has_hist:
                    anomalies.append(
                        f"Linear layer {layer_idx} slot {s_idx} has non-empty "
                        f"recurrent_states_history"
                    )

            seq_len = _read_int_counter(getattr(layer, "cumulative_length_linear", 0))
            if seq_len > max_seq_len:
                max_seq_len = seq_len
        else:
            qsa_checked += 1
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            is_init = bool(getattr(layer, "is_initialized", False))
            if is_init or keys is not None or values is not None:
                active_qsa_kv.append(layer_idx)

            comp_states = getattr(layer, "compressed_states", None)
            comp_hist = getattr(layer, "compression_history", None)
            has_comp = (isinstance(comp_states, Mapping) and len(comp_states) > 0) or (
                isinstance(comp_hist, Mapping)
                and any(bool(v) for v in comp_hist.values())
            )
            if has_comp:
                active_qsa_comp.append(layer_idx)

            comp_tails = getattr(layer, "compression_tails", None)
            if isinstance(comp_tails, Mapping) and len(comp_tails) > 0:
                active_qsa_tail.append(layer_idx)

            seq_len = _read_int_counter(getattr(layer, "cumulative_length", 0))
            if seq_len == 0 and callable(getattr(layer, "get_seq_length", None)):
                try:
                    seq_len = max(seq_len, _read_int_counter(layer.get_seq_length()))
                except Exception:
                    pass
            if seq_len > max_seq_len:
                max_seq_len = seq_len

    is_clean = (
        len(active_conv) == 0
        and len(active_rec) == 0
        and len(active_qsa_kv) == 0
        and len(active_qsa_comp) == 0
        and len(active_qsa_tail) == 0
        and max_seq_len == 0
        and len(anomalies) == 0
    )

    return HybridCacheInspection(
        num_layers=len(layers),
        linear_layers_checked=linear_checked,
        qsa_layers_checked=qsa_checked,
        ple_layers_checked=ple_checked,
        active_linear_conv_slots=tuple(active_conv),
        active_linear_recurrent_slots=tuple(active_rec),
        active_qsa_kv_layers=tuple(active_qsa_kv),
        active_qsa_compressed_layers=tuple(active_qsa_comp),
        active_qsa_tail_layers=tuple(active_qsa_tail),
        max_seq_length=max_seq_len,
        is_clean=is_clean,
        anomalies=tuple(anomalies),
    )


def _reset_state_container(container: Any, *, drop_buffers: bool) -> None:
    if isinstance(container, dict):
        for key in list(container.keys()):
            if drop_buffers:
                container[key] = None
            else:
                container[key] = _zero_buffer_in_place_or_copy(container[key])
    elif isinstance(container, list):
        for idx in range(len(container)):
            if drop_buffers:
                container[idx] = None
            else:
                container[idx] = _zero_buffer_in_place_or_copy(container[idx])


def _clear_bool_container(container: Any) -> None:
    if isinstance(container, dict):
        for key in list(container.keys()):
            container[key] = False
    elif isinstance(container, list):
        for idx in range(len(container)):
            container[idx] = False


def _reset_linear_layer_slot(layer: Any, *, drop_buffers: bool) -> None:
    if isinstance(layer, LinearAttentionCacheSlot):
        layer.reset(drop_buffers=drop_buffers)
    elif callable(getattr(layer, "reset", None)):
        layer.reset()

    # Explicitly zero/drop every slot & clear history even if HF reset() omitted it.
    if hasattr(layer, "conv_states"):
        _reset_state_container(layer.conv_states, drop_buffers=drop_buffers)
    if hasattr(layer, "recurrent_states"):
        _reset_state_container(layer.recurrent_states, drop_buffers=drop_buffers)
    if drop_buffers:
        if hasattr(layer, "is_conv_states_initialized"):
            if isinstance(layer.is_conv_states_initialized, bool):
                layer.is_conv_states_initialized = False
            else:
                _clear_bool_container(layer.is_conv_states_initialized)
        if hasattr(layer, "is_recurrent_states_initialized"):
            if isinstance(layer.is_recurrent_states_initialized, bool):
                layer.is_recurrent_states_initialized = False
            else:
                _clear_bool_container(layer.is_recurrent_states_initialized)
    if hasattr(layer, "has_previous_state"):
        if isinstance(layer.has_previous_state, bool):
            layer.has_previous_state = False
        else:
            _clear_bool_container(layer.has_previous_state)
    _zero_int_counter(layer, "cumulative_length_linear")

    rec_hist = getattr(layer, "recurrent_states_history", None)
    if isinstance(rec_hist, dict):
        for hist_list in rec_hist.values():
            if isinstance(hist_list, list):
                hist_list.clear()
    elif isinstance(rec_hist, list):
        for hist_item in rec_hist:
            if isinstance(hist_item, list):
                hist_item.clear()


def _reset_qsa_layer_slot(layer: Any) -> None:
    if callable(getattr(layer, "reset", None)):
        layer.reset()
    if hasattr(layer, "keys"):
        layer.keys = None
    if hasattr(layer, "values"):
        layer.values = None
    if hasattr(layer, "is_initialized"):
        layer.is_initialized = False
    _zero_int_counter(layer, "cumulative_length")

    for dict_attr in ("compressed_states", "compression_tails", "compression_history"):
        val = getattr(layer, dict_attr, None)
        if isinstance(val, dict):
            val.clear()
        elif isinstance(val, list):
            val.clear()


def reset_hybrid_cache(
    cache: Any,
    config: MemTQwen4Config,
    *,
    drop_buffers: bool = False,
    verify_clean: bool = True,
) -> HybridCacheInspection:
    """Thoroughly reset all 3-state linear layers and QSA compressed cache layers.

    Explicitly clears `recurrent_states_history` on linear layers (fixing HF's
    `LinearAttentionLayer.reset()` omission) and clears `compressed_states`,
    `compression_tails`, and `compression_history` on QSA `DynamicCompressedLayer`s.
    """
    _validate_config(config)
    if not isinstance(drop_buffers, bool):
        raise CachePolicyError(f"drop_buffers must be bool, got {drop_buffers!r}")
    if not isinstance(verify_clean, bool):
        raise CachePolicyError(f"verify_clean must be bool, got {verify_clean!r}")

    layers = getattr(cache, "layers", None)
    if not _is_layer_sequence(layers):
        raise CachePolicyError("cache must expose a sequence '.layers' attribute")
    if len(layers) != config.backbone.num_hidden_layers:
        raise CachePolicyError(
            f"cache has {len(layers)} layers, expected {config.backbone.num_hidden_layers}"
        )

    layer_types = config.backbone.resolved_layer_types
    for layer, ltype in zip(layers, layer_types, strict=True):
        if ltype == "linear_attention":
            _reset_linear_layer_slot(layer, drop_buffers=drop_buffers)
        else:
            _reset_qsa_layer_slot(layer)
    if hasattr(cache, "_seen_tokens"):
        _zero_int_counter(cache, "_seen_tokens")

    inspection = inspect_hybrid_cache(cache, config, check_tensor_values=True)
    if verify_clean and not inspection.is_clean:
        raise CachePolicyError(
            f"Hybrid cache failed post-reset cleanliness verification: {inspection.to_dict()}"
        )
    return inspection


def reset_cache_for_chunk(
    cache: Any,
    config: MemTQwen4Config | None = None,
    *,
    drop_buffers: bool = True,
    verify_clean: bool = True,
) -> Any:
    """Reset a 3-state hybrid cache (HF DynamicCache, PurePythonHybridCache, or dict) at a chunk boundary.

    Returns the reset cache object directly so callers can pass it straight back into model forward.
    """
    if not isinstance(drop_buffers, bool):
        raise CachePolicyError(f"drop_buffers must be bool, got {drop_buffers!r}")
    if not isinstance(verify_clean, bool):
        raise CachePolicyError(f"verify_clean must be bool, got {verify_clean!r}")
    if cache is None:
        return None
    if isinstance(cache, dict):
        cache.clear()
        return cache
    if config is not None:
        _validate_config(config)
        if config.memt.linear_attention_state_policy != "reset_per_chunk":
            raise CachePolicyError(
                f"Unsupported linear_attention_state_policy "
                f"{config.memt.linear_attention_state_policy!r}; expected 'reset_per_chunk'"
            )
        reset_hybrid_cache(cache, config, drop_buffers=drop_buffers, verify_clean=verify_clean)
        return cache

    layers = getattr(cache, "layers", None)
    if not _is_layer_sequence(layers):
        if callable(getattr(cache, "reset", None)):
            cache.reset()
            return cache
        raise CachePolicyError(
            f"cache of type {type(cache).__name__} lacks '.layers' sequence and '.reset()'"
        )
    for layer in layers:
        is_linear = (
            isinstance(layer, LinearAttentionCacheSlot)
            or hasattr(layer, "conv_states")
            or hasattr(layer, "recurrent_states")
            or hasattr(layer, "cumulative_length_linear")
        )
        if is_linear:
            _reset_linear_layer_slot(layer, drop_buffers=drop_buffers)
        else:
            _reset_qsa_layer_slot(layer)
    if hasattr(cache, "_seen_tokens"):
        _zero_int_counter(cache, "_seen_tokens")
    return cache


def create_fresh_hybrid_cache(
    config: MemTQwen4Config,
    *,
    prefer_hf: bool = False,
    batch_size: int = 1,
    record_past: bool = False,
) -> Any:
    """Create a fresh, guaranteed-clean Qwen4 3-state hybrid cache (pure-Python or HF)."""
    _validate_config(config)
    if not isinstance(prefer_hf, bool):
        raise CachePolicyError(f"prefer_hf must be bool, got {prefer_hf!r}")
    if prefer_hf:
        from strataq.backbone.adapter import MIN_TRANSFORMERS_VERSION, require_transformers

        transformers = require_transformers(MIN_TRANSFORMERS_VERSION)
        hf_cfg = transformers.Qwen4MoeTextConfig(**config.backbone.to_hf_text_config_dict())
        return transformers.DynamicCache(config=hf_cfg)
    return PurePythonHybridCache(config, batch_size=batch_size, record_past=record_past)


class HybridCachePolicyController:
    """Stateful chunk-boundary isolation controller for Qwen4's 3-state hybrid cache.

    Enforces `linear_attention_state_policy == "reset_per_chunk"` across commit chunks,
    query turns, and direct `reset_cache(...)` calls with full epoch & reset accounting.
    """

    def __init__(self, config: MemTQwen4Config, *, batch_size: int = 1) -> None:
        _validate_config(config)
        if config.memt.linear_attention_state_policy != "reset_per_chunk":
            raise CachePolicyError(
                f"Unsupported linear_attention_state_policy "
                f"{config.memt.linear_attention_state_policy!r}; expected 'reset_per_chunk'"
            )
        self.config: MemTQwen4Config = config
        self.layout: HybridCacheLayoutSpec = build_hybrid_cache_layout(
            config, batch_size=batch_size
        )
        self.policy: str = config.memt.linear_attention_state_policy
        self.epoch: int = 0
        self.chunk_index: int = 0
        self.query_count: int = 0
        self.active_phase: str | None = None
        self._reset_count: int = 0
        self._history: list[dict[str, Any]] = []

    @property
    def reset_count(self) -> int:
        """Total number of cache resets / clean boundary isolations performed."""
        return self._reset_count

    def _record_event(self, phase: str, **details: Any) -> None:
        self._history.append({"epoch": self.epoch, "phase": phase, **details})
        if len(self._history) > 64:
            del self._history[:-64]

    def reset_cache(
        self,
        cache: Any = None,
        *,
        drop_buffers: bool = False,
        verify_clean: bool = True,
    ) -> Any:
        """Reset an existing hybrid cache (or record a clean boundary when `cache is None`)."""
        if cache is not None:
            reset_hybrid_cache(
                cache,
                self.config,
                drop_buffers=drop_buffers,
                verify_clean=verify_clean,
            )
        self._reset_count += 1
        self.epoch += 1
        self._record_event(
            "reset",
            cache_present=cache is not None,
            drop_buffers=drop_buffers,
        )
        return cache

    def begin_commit_chunk(
        self,
        cache: Any | None = None,
        *,
        chunk_tokens: int = 0,
        create_fresh: bool = False,
        prefer_hf: bool = False,
        drop_buffers: bool = False,
        enforce_chunk_limit: bool = True,
    ) -> Any:
        """Prepare a guaranteed-isolated 3-state cache for a MemT history commit chunk."""
        toks = _require_nonneg_int(chunk_tokens, "chunk_tokens")
        if not isinstance(create_fresh, bool):
            raise CachePolicyError(f"create_fresh must be bool, got {create_fresh!r}")
        if not isinstance(enforce_chunk_limit, bool):
            raise CachePolicyError(
                f"enforce_chunk_limit must be bool, got {enforce_chunk_limit!r}"
            )
        if enforce_chunk_limit and toks > self.config.memt.chunk_tokens:
            raise CachePolicyError(
                f"Commit chunk length {toks} exceeds config.memt.chunk_tokens "
                f"({self.config.memt.chunk_tokens})"
            )

        if create_fresh or cache is None:
            out_cache = create_fresh_hybrid_cache(
                self.config, prefer_hf=prefer_hf, batch_size=self.layout.batch_size
            )
        else:
            reset_hybrid_cache(
                cache,
                self.config,
                drop_buffers=drop_buffers,
                verify_clean=True,
            )
            out_cache = cache

        self.epoch += 1
        self.chunk_index += 1
        self._reset_count += 1
        self.active_phase = "commit"
        self._record_event(
            "commit",
            chunk_index=self.chunk_index,
            chunk_tokens=toks,
            created_fresh=create_fresh or cache is None,
        )
        return out_cache

    def begin_query_turn(
        self,
        cache: Any | None = None,
        *,
        create_fresh: bool = False,
        prefer_hf: bool = False,
        drop_buffers: bool = False,
    ) -> Any:
        """Prepare a guaranteed-isolated 3-state cache for a query/readout turn."""
        if not isinstance(create_fresh, bool):
            raise CachePolicyError(f"create_fresh must be bool, got {create_fresh!r}")

        if create_fresh or cache is None:
            out_cache = create_fresh_hybrid_cache(
                self.config, prefer_hf=prefer_hf, batch_size=self.layout.batch_size
            )
        else:
            reset_hybrid_cache(
                cache,
                self.config,
                drop_buffers=drop_buffers,
                verify_clean=True,
            )
            out_cache = cache

        self.epoch += 1
        self.query_count += 1
        self._reset_count += 1
        self.active_phase = "query"
        self._record_event(
            "query",
            query_count=self.query_count,
            created_fresh=create_fresh or cache is None,
        )
        return out_cache

    def assert_isolated(self, cache: Any) -> HybridCacheInspection:
        """Verify `cache` has zero leaked GDN/PLE/QSA state; raise CachePolicyError if dirty."""
        inspection = inspect_hybrid_cache(cache, self.config, check_tensor_values=True)
        if not inspection.is_clean:
            raise CachePolicyError(
                f"Hybrid cache isolation violated: "
                f"active_conv={inspection.active_linear_conv_slots}, "
                f"active_rec={inspection.active_linear_recurrent_slots}, "
                f"active_qsa_kv={inspection.active_qsa_kv_layers}, "
                f"active_qsa_compressed={inspection.active_qsa_compressed_layers}, "
                f"active_qsa_tails={inspection.active_qsa_tail_layers}, "
                f"max_seq_len={inspection.max_seq_length}, "
                f"anomalies={inspection.anomalies}"
            )
        return inspection

    def stats(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "epoch": self.epoch,
            "chunk_index": self.chunk_index,
            "query_count": self.query_count,
            "reset_count": self._reset_count,
            "active_phase": self.active_phase,
            "num_layers": self.layout.num_layers,
            "number_of_conv_states": self.layout.number_of_conv_states,
            "linear_layers": len(self.layout.linear_layer_indices),
            "qsa_layers": len(self.layout.qsa_layer_indices),
            "ple_layers": list(self.layout.ple_layer_indices),
            "recent_boundaries": list(self._history[-10:]),
        }
