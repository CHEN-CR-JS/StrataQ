"""Verified Qwen/Qwen4-35B-A3B + StrataQ configuration schema, validator, and Colab planner.

Clean-room MIT implementation of StrataQ (Stratified QSA Evolving Tensor Memory),
derived from the published MemT-1.0 specification (arXiv:2610.26825v3, MemTensor/MemT-1.0)
and verified public Qwen/Qwen4-35B-A3B architecture metadata.
Pure Python 3.11+ standard library only.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Final

__all__ = [
    "ALLOWED_ARCHITECTURES",
    "ALLOWED_ATTN_IMPLEMENTATIONS",
    "ALLOWED_BACKBONE_PRECISIONS",
    "ALLOWED_GDN_VERSIONS",
    "ALLOWED_LINEAR_STATE_POLICIES",
    "ALLOWED_MODEL_TYPES",
    "ALLOWED_PLE_DEVICES",
    "ALLOWED_PLE_PRECISIONS",
    "ALLOWED_RAW_LAYER_TYPES",
    "CANONICAL_LAYER_TYPES",
    "COLAB_GPU_SPECS",
    "ColabGPUSpec",
    "ConfigValidationError",
    "MemTConfig",
    "MemTQwen4Config",
    "Qwen4BackboneSpec",
    "ResourcePlan",
    "StrataQConfig",
    "StrataQMemoryConfig",
    "normalize_layer_types",
    "plan_colab_resources",
]


class ConfigValidationError(ValueError):
    """Raised when a StrataQ / MemT-Qwen4 configuration or resource-planning input is invalid."""


ALLOWED_MODEL_TYPES: Final[frozenset[str]] = frozenset({"strataq_qwen4_moe", "memt_qwen4_moe"})
ALLOWED_ARCHITECTURES: Final[frozenset[str]] = frozenset(
    {"StrataQQwen4MoeForCausalLM", "MemTQwen4MoeForCausalLM"}
)


ALLOWED_ATTN_IMPLEMENTATIONS: Final[frozenset[str]] = frozenset({"sdpa", "eager"})
ALLOWED_BACKBONE_PRECISIONS: Final[frozenset[str]] = frozenset({"bf16", "fp8", "int4"})
ALLOWED_PLE_PRECISIONS: Final[frozenset[str]] = frozenset({"bf16", "fp8"})
ALLOWED_PLE_DEVICES: Final[frozenset[str]] = frozenset({"cpu", "cuda", "auto"})
ALLOWED_LINEAR_STATE_POLICIES: Final[frozenset[str]] = frozenset({"reset_per_chunk"})
ALLOWED_GDN_VERSIONS: Final[frozenset[str]] = frozenset({"stable_gdn2"})
ALLOWED_RAW_LAYER_TYPES: Final[frozenset[str]] = frozenset(
    {"linear_attention", "indexed_attention", "full_attention"}
)
CANONICAL_LAYER_TYPES: Final[frozenset[str]] = frozenset({"linear_attention", "indexed_attention"})

_BACKBONE_BYTES_PER_PARAM: Final[dict[str, float]] = {
    "bf16": 2.0,
    "fp8": 1.07,
    "int4": 0.56,
}
_PLE_BYTES_PER_PARAM: Final[dict[str, float]] = {
    "bf16": 2.0,
    "fp8": 1.04,
}
_PRECISION_RANK: Final[dict[str, int]] = {
    "int4": 0,
    "fp8": 1,
    "bf16": 2,
}
_MAX_NUM_HIDDEN_LAYERS: Final[int] = 100_000


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ConfigValidationError(f"Duplicate JSON key in config file: {key!r}")
        out[key] = val
    return out


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ConfigValidationError(f"Invalid non-standard JSON constant in config file: {token!r}")


def _rope_param_values_equal(rope_key: str, top_val: Any, nested_val: Any) -> bool:
    if rope_key == "mrope_interleaved":
        return isinstance(top_val, bool) and isinstance(nested_val, bool) and top_val is nested_val
    if rope_key == "mrope_section":
        if (
            isinstance(top_val, (str, bytes))
            or isinstance(nested_val, (str, bytes))
            or not isinstance(top_val, Sequence)
            or not isinstance(nested_val, Sequence)
            or len(top_val) != len(nested_val)
        ):
            return False
        return all(
            _is_strict_int(a) and _is_strict_int(b) and int(a) == int(b)
            for a, b in zip(top_val, nested_val, strict=True)
        )
    if (
        isinstance(top_val, bool)
        or isinstance(nested_val, bool)
        or not isinstance(top_val, (int, float))
        or not isinstance(nested_val, (int, float))
    ):
        return False
    try:
        fa, fb = float(top_val), float(nested_val)
    except OverflowError:
        return False
    return math.isfinite(fa) and math.isfinite(fb) and fa == fb


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_pos_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value <= 0:
        raise ConfigValidationError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _require_nonneg_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value < 0:
        raise ConfigValidationError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _require_finite_float(
    value: Any,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{name} must be a finite number, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ConfigValidationError(
            f"{name} overflows float64 finite range, got {value!r}"
        ) from exc
    if not math.isfinite(fval):
        raise ConfigValidationError(f"{name} must be finite (not NaN/Inf), got {value!r}")
    if strictly_positive and fval <= 0.0:
        raise ConfigValidationError(f"{name} must be strictly positive, got {value!r}")
    if non_negative and fval < 0.0:
        raise ConfigValidationError(f"{name} must be non-negative, got {value!r}")
    return fval


def _compute_rotary_dim(head_dim: int, partial_rot: float) -> int:
    try:
        raw_rotary_dim = head_dim * partial_rot
    except OverflowError as exc:
        raise ConfigValidationError(
            "backbone.head_dim * backbone.partial_rotary_factor overflows float64 finite range"
        ) from exc
    if not math.isfinite(raw_rotary_dim):
        raise ConfigValidationError(
            f"backbone.head_dim * backbone.partial_rotary_factor produced non-finite value "
            f"({head_dim} * {partial_rot} = {raw_rotary_dim})"
        )
    try:
        rounded_rotary_dim = round(raw_rotary_dim)
        is_exact = math.isclose(raw_rotary_dim, rounded_rotary_dim, abs_tol=1e-9)
    except OverflowError as exc:
        raise ConfigValidationError(
            "backbone.head_dim * backbone.partial_rotary_factor overflows float64 finite range"
        ) from exc
    if not is_exact:
        raise ConfigValidationError(
            f"backbone.head_dim * backbone.partial_rotary_factor "
            f"({head_dim} * {partial_rot} = {raw_rotary_dim}) must be an exact integer"
        )
    return int(rounded_rotary_dim)


def _coerce_int_tuple(value: Any, name: str, *, allow_scalar: bool = False) -> tuple[int, ...]:
    if allow_scalar and _is_strict_int(value):
        return (int(value),)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigValidationError(f"{name} must be a sequence of integers, got {value!r}")
    result: list[int] = []
    for elem in value:
        if not _is_strict_int(elem):
            raise ConfigValidationError(
                f"{name} must contain only integers (not bool/str/float), got {elem!r}"
            )
        result.append(int(elem))
    return tuple(result)


def _coerce_str_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigValidationError(f"{name} must be a sequence of strings, got {value!r}")
    result: list[str] = []
    for elem in value:
        if not isinstance(elem, str):
            raise ConfigValidationError(f"{name} must contain only strings, got {elem!r}")
        result.append(elem)
    return tuple(result)


def normalize_layer_types(
    raw_types: Sequence[str],
    *,
    target: str = "indexed_attention",
) -> tuple[str, ...]:
    """Normalize Qwen4 layer_types between 'full_attention' and 'indexed_attention'.

    - Default target='indexed_attention' maps 'full_attention' -> 'indexed_attention'
      (matching Hugging Face Qwen4MoeTextConfig.__post_init__).
    - target='full_attention' maps 'indexed_attention' -> 'full_attention'
      (for raw checkpoint config export).
    - Rejects bare strings, non-sequences, unknown layer names, or invalid targets
      with ConfigValidationError.
    """
    if target not in ("indexed_attention", "full_attention"):
        raise ConfigValidationError(
            f"normalize_layer_types target must be 'indexed_attention' or 'full_attention', "
            f"got {target!r}"
        )
    if isinstance(raw_types, (str, bytes)) or not isinstance(raw_types, Sequence):
        raise ConfigValidationError(
            f"layer_types must be a sequence of layer type strings (not a bare string), "
            f"got {raw_types!r}"
        )
    normalized: list[str] = []
    for idx, item in enumerate(raw_types):
        if not isinstance(item, str) or item not in ALLOWED_RAW_LAYER_TYPES:
            raise ConfigValidationError(
                f"Invalid layer type at index {idx}: {item!r}; "
                f"expected one of {sorted(ALLOWED_RAW_LAYER_TYPES)}"
            )
        if item == "linear_attention":
            normalized.append("linear_attention")
        else:
            normalized.append(target)
    return tuple(normalized)


@dataclass
class Qwen4BackboneSpec:
    """Verified architectural specification for Qwen/Qwen4-35B-A3B (qwen4_moe)."""

    model_type: str = "qwen4_moe"
    text_model_type: str = "qwen4_moe_text"
    vocab_size: int = 248_320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    backbone_gdn_output_gate_type: str = "sigmoid"
    hc_count: int = 4
    hc_lowrank: int = 256
    ple_layer_ids: tuple[int, ...] = (2,)
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 128
    split_ngram_parts: int = 128
    ple_seed: int = 1234
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 0.001
    max_position_embeddings: int = 1_048_576
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: tuple[int, ...] = (11, 11, 10)
    mrope_interleaved: bool = True
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    bos_token_id: int = 248_044
    pad_token_id: int = 248_044
    eos_token_id: tuple[int, ...] = (248_046, 248_044)
    attn_implementation: str = "sdpa"
    layer_types: tuple[str, ...] | None = None
    quantization_method: str | None = None
    quantization_block_size: tuple[int, int] | None = None
    mtp_num_hidden_layers: int = 0

    normalize_layer_types = staticmethod(normalize_layer_types)

    @property
    def resolved_ple_embed_dim(self) -> int:
        """Return effective PLE embedding dimension (defaults to hidden_size)."""
        return self.hidden_size if self.ple_embed_dim is None else self.ple_embed_dim

    @property
    def rotary_dim(self) -> int:
        """Return rotary embedding dimension per attention head."""
        head_dim = _require_pos_int(self.head_dim, "backbone.head_dim")
        partial_rot = _require_finite_float(
            self.partial_rotary_factor,
            "backbone.partial_rotary_factor",
            strictly_positive=True,
        )
        return _compute_rotary_dim(head_dim, partial_rot)

    @property
    def number_of_conv_states(self) -> int:
        """Return number of linear-attention cache slots (3 with PLE, 1 without)."""
        return 3 if self.ple_layer_ids else 1

    @property
    def resolved_layer_types(self) -> tuple[str, ...]:
        """Return normalized per-layer attention type schedule."""
        if self.layer_types is not None:
            return normalize_layer_types(self.layer_types, target="indexed_attention")
        num_layers = _require_pos_int(self.num_hidden_layers, "backbone.num_hidden_layers")
        if num_layers > _MAX_NUM_HIDDEN_LAYERS:
            raise ConfigValidationError(
                f"backbone.num_hidden_layers ({num_layers}) exceeds maximum supported "
                f"layer count ({_MAX_NUM_HIDDEN_LAYERS})"
            )
        _require_pos_int(self.full_attention_interval, "backbone.full_attention_interval")
        return tuple(
            "linear_attention"
            if (idx + 1) % self.full_attention_interval != 0
            else "indexed_attention"
            for idx in range(num_layers)
        )

    @property
    def qsa_layer_indices(self) -> tuple[int, ...]:
        """Return 0-indexed layer positions using indexed (QSA) attention."""
        return tuple(
            idx
            for idx, layer_type in enumerate(self.resolved_layer_types)
            if layer_type == "indexed_attention"
        )

    def estimate_core_and_ple_params(self) -> tuple[int, int]:
        """Analytically estimate (backbone_core_params, ple_table_params).

        Derived from first principles across embeddings, lm_head, 4-stream hyper-connections,
        QSA attention + indexer, GDN linear attention, Sparse MoE + shared expert, and PLE.
        """
        layer_types = self.resolved_layer_types
        n_qsa = sum(1 for lt in layer_types if lt == "indexed_attention")
        n_lin = sum(1 for lt in layer_types if lt == "linear_attention")
        h = self.hidden_size

        embed_params = self.vocab_size * h
        lm_head_params = 0 if self.tie_word_embeddings else self.vocab_size * h
        final_norm_params = h + self.hc_count * h

        # Two Hyper-Connection blocks per layer (attn + mlp) mixing hc_count streams via low-rank.
        hc_per_block = (
            self.hc_count * h * self.hc_lowrank
            + self.hc_lowrank * (self.hc_count * self.hc_count + 2 * self.hc_count)
            + self.hc_count * h
        )
        hc_params = self.num_hidden_layers * 2 * hc_per_block

        # Sparse MoE FFN + gated shared expert on every layer.
        moe_per_layer = (
            h * self.num_experts
            + self.num_experts * 3 * h * self.moe_intermediate_size
            + 3 * h * self.shared_expert_intermediate_size
            + h
        )
        moe_params = self.num_hidden_layers * moe_per_layer

        # QSA full/indexed attention + sparse indexer.
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        qsa_per_layer = (
            h * (2 * q_dim)  # interleaved [q_h, gate_h]
            + h * kv_dim  # k_proj
            + h * kv_dim  # v_proj
            + q_dim * h  # o_proj
            + 2 * self.head_dim  # q_norm, k_norm
            + h * (self.indexer_n_heads * self.indexer_head_dim)
            + h * (self.indexer_kv_heads * self.indexer_head_dim)
            + h * self.indexer_n_heads
            + self.indexer_head_dim
        )
        qsa_params = n_qsa * qsa_per_layer

        # GDN linear attention layers.
        lin_k_dim = self.linear_num_key_heads * self.linear_key_head_dim
        lin_v_dim = self.linear_num_value_heads * self.linear_value_head_dim
        lin_qkv_dim = 2 * lin_k_dim + lin_v_dim
        lin_per_layer = (
            h * lin_qkv_dim
            + h * lin_v_dim
            + 2 * h * self.linear_num_value_heads
            + lin_qkv_dim * self.linear_conv_kernel_dim
            + lin_v_dim * h
            + 2 * self.linear_num_value_heads
            + self.linear_value_head_dim
        )
        lin_params = n_lin * lin_per_layer

        # PLE non-table projections (kept on GPU/core) vs N-gram embedding table (offloaded to CPU).
        ple_dim = self.resolved_ple_embed_dim
        n_ple = len(self.ple_layer_ids)
        ple_proj_params = n_ple * (ple_dim * h + ple_dim * self.ple_conv_kernel_size + 2 * ple_dim)
        ple_table_params = n_ple * self.ngram_vocab_size_base * ple_dim

        core_params = (
            embed_params
            + lm_head_params
            + final_norm_params
            + hc_params
            + moe_params
            + qsa_params
            + lin_params
            + ple_proj_params
        )
        return int(core_params), int(ple_table_params)

    def to_dict(self) -> dict[str, Any]:
        """Serialize backbone specification to a JSON-compatible dictionary."""
        return {
            "model_type": self.model_type,
            "text_model_type": self.text_model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "full_attention_interval": self.full_attention_interval,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "indexer_n_heads": self.indexer_n_heads,
            "indexer_kv_heads": self.indexer_kv_heads,
            "indexer_head_dim": self.indexer_head_dim,
            "indexer_budget": self.indexer_budget,
            "indexer_compress_ratio": self.indexer_compress_ratio,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "backbone_gdn_output_gate_type": self.backbone_gdn_output_gate_type,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "ple_layer_ids": list(self.ple_layer_ids),
            "ple_embed_dim": self.ple_embed_dim,
            "ple_conv_kernel_size": self.ple_conv_kernel_size,
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "make_ngram_vocab_size_divisible_by": self.make_ngram_vocab_size_divisible_by,
            "split_ngram_parts": self.split_ngram_parts,
            "ple_seed": self.ple_seed,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "norm_topk_prob": self.norm_topk_prob,
            "router_aux_loss_coef": self.router_aux_loss_coef,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "partial_rotary_factor": self.partial_rotary_factor,
            "mrope_section": list(self.mrope_section),
            "mrope_interleaved": self.mrope_interleaved,
            "rms_norm_eps": self.rms_norm_eps,
            "hidden_act": self.hidden_act,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": list(self.eos_token_id),
            "attn_implementation": self.attn_implementation,
            "layer_types": None if self.layer_types is None else list(self.layer_types),
            "quantization_method": self.quantization_method,
            "quantization_block_size": (
                None if self.quantization_block_size is None else list(self.quantization_block_size)
            ),
            "mtp_num_hidden_layers": self.mtp_num_hidden_layers,
        }

    def to_hf_text_config_dict(self) -> dict[str, Any]:
        """Emit kwargs compatible with Hugging Face transformers Qwen4MoeTextConfig."""
        return {
            "model_type": self.text_model_type,
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "full_attention_interval": self.full_attention_interval,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "indexer_n_heads": self.indexer_n_heads,
            "indexer_kv_heads": self.indexer_kv_heads,
            "indexer_head_dim": self.indexer_head_dim,
            "indexer_budget": self.indexer_budget,
            "indexer_compress_ratio": self.indexer_compress_ratio,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "output_gate_type": self.backbone_gdn_output_gate_type,
            "hc_count": self.hc_count,
            "hc_lowrank": self.hc_lowrank,
            "ple_layer_ids": list(self.ple_layer_ids),
            "ple_embed_dim": self.resolved_ple_embed_dim,
            "ple_conv_kernel_size": self.ple_conv_kernel_size,
            "ngram_size": self.ngram_size,
            "heads_per_ngram": self.heads_per_ngram,
            "ngram_vocab_size_base": self.ngram_vocab_size_base,
            "make_ngram_vocab_size_divisible_by": self.make_ngram_vocab_size_divisible_by,
            "split_ngram_parts": self.split_ngram_parts,
            "seed": self.ple_seed,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "norm_topk_prob": self.norm_topk_prob,
            "router_aux_loss_coef": self.router_aux_loss_coef,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
                "mrope_section": list(self.mrope_section),
                "mrope_interleaved": self.mrope_interleaved,
            },
            "rms_norm_eps": self.rms_norm_eps,
            "hidden_act": self.hidden_act,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": list(self.eos_token_id),
            "layer_types": list(self.resolved_layer_types),
            "mtp_num_hidden_layers": self.mtp_num_hidden_layers,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Qwen4BackboneSpec:
        """Deserialize Qwen4BackboneSpec from a canonical or HF-aliased dictionary."""
        if not isinstance(data, Mapping):
            raise ConfigValidationError(
                f"backbone config must be a mapping, got {type(data).__name__}"
            )
        valid_fields = {f.name for f in fields(cls)}
        raw = dict(data)

        # Support explicit Hugging Face Qwen4MoeTextConfig aliases cleanly.
        if raw.get("model_type") == "qwen4_moe_text":
            if "text_model_type" in raw and raw["text_model_type"] != "qwen4_moe_text":
                raise ConfigValidationError(
                    f"Conflicting backbone.model_type='qwen4_moe_text' and "
                    f"backbone.text_model_type={raw['text_model_type']!r}"
                )
            raw["text_model_type"] = "qwen4_moe_text"
            raw["model_type"] = "qwen4_moe"
        if "output_gate_type" in raw:
            if "backbone_gdn_output_gate_type" in raw:
                raise ConfigValidationError(
                    "Provide either 'backbone_gdn_output_gate_type' or HF alias "
                    "'output_gate_type', not both"
                )
            raw["backbone_gdn_output_gate_type"] = raw.pop("output_gate_type")
        if "seed" in raw:
            if "ple_seed" in raw:
                raise ConfigValidationError(
                    "Provide either 'ple_seed' or HF alias 'seed', not both"
                )
            raw["ple_seed"] = raw.pop("seed")
        if "rope_parameters" in raw:
            rope_params = raw.pop("rope_parameters")
            if rope_params is not None:
                if not isinstance(rope_params, Mapping):
                    raise ConfigValidationError(
                        f"backbone.rope_parameters must be a mapping, got {rope_params!r}"
                    )
                for rope_key in (
                    "rope_theta",
                    "partial_rotary_factor",
                    "mrope_section",
                    "mrope_interleaved",
                ):
                    if rope_key in rope_params:
                        if rope_key in raw:
                            if not _rope_param_values_equal(
                                rope_key, raw[rope_key], rope_params[rope_key]
                            ):
                                raise ConfigValidationError(
                                    f"Conflicting values for backbone.{rope_key}: top-level "
                                    f"{raw[rope_key]!r} vs rope_parameters[{rope_key!r}]="
                                    f"{rope_params[rope_key]!r}"
                                )
                        else:
                            raw[rope_key] = rope_params[rope_key]

        unknown = sorted(set(raw.keys()) - valid_fields)
        if unknown:
            raise ConfigValidationError(f"Unknown backbone configuration keys: {unknown}")

        kwargs: dict[str, Any] = dict(raw)
        if "ple_layer_ids" in kwargs:
            if kwargs["ple_layer_ids"] is None:
                kwargs["ple_layer_ids"] = ()
            else:
                kwargs["ple_layer_ids"] = _coerce_int_tuple(
                    kwargs["ple_layer_ids"], "backbone.ple_layer_ids"
                )
        if "mrope_section" in kwargs:
            kwargs["mrope_section"] = _coerce_int_tuple(
                kwargs["mrope_section"], "backbone.mrope_section"
            )
        elif "head_dim" in kwargs or "partial_rotary_factor" in kwargs:
            hd = kwargs.get("head_dim", 256)
            prf = kwargs.get("partial_rotary_factor", 0.25)
            if (
                not isinstance(hd, bool)
                and isinstance(hd, int)
                and hd > 0
                and not isinstance(prf, bool)
                and isinstance(prf, (int, float))
                and math.isfinite(float(prf))
                and 0.0 < float(prf) <= 1.0
            ):
                half_rot = _compute_rotary_dim(hd, float(prf)) // 2
                if half_rot != sum(cls.mrope_section):
                    if half_rot >= 3:
                        base_part = half_rot // 3
                        rem = half_rot - 3 * base_part
                        kwargs["mrope_section"] = (
                            base_part + (1 if rem >= 1 else 0),
                            base_part + (1 if rem >= 2 else 0),
                            base_part,
                        )
                    else:
                        kwargs["mrope_section"] = ()
        if "eos_token_id" in kwargs:
            kwargs["eos_token_id"] = _coerce_int_tuple(
                kwargs["eos_token_id"], "backbone.eos_token_id", allow_scalar=True
            )
        if "layer_types" in kwargs and kwargs["layer_types"] is not None:
            kwargs["layer_types"] = _coerce_str_tuple(kwargs["layer_types"], "backbone.layer_types")
        if "quantization_block_size" in kwargs and kwargs["quantization_block_size"] is not None:
            qbs = _coerce_int_tuple(
                kwargs["quantization_block_size"], "backbone.quantization_block_size"
            )
            if len(qbs) != 2:
                raise ConfigValidationError(
                    f"backbone.quantization_block_size must have length 2, got {qbs!r}"
                )
            kwargs["quantization_block_size"] = (qbs[0], qbs[1])
        return cls(**kwargs)


@dataclass
class StrataQMemoryConfig:
    """StrataQ / MemT-1.0 parametric memory hyperparameters (100% v1/v2 backward-compatible)."""

    memory_layer_indices: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    num_heads: int = 16
    head_dim: int = 256
    gate_rank: int = 256
    gdn_version: str = "stable_gdn2"
    stable_gdn2_sqrt_erase_gate: bool = True
    output_gate_type: str = "silu"
    output_gate_softcap_limit: float = 2.0
    wy_tile_tokens: int = 64
    chunk_tokens: int = 2048
    num_memory_experts: int = 1
    linear_attention_state_policy: str = "reset_per_chunk"
    half_life_min: float = 2048.0
    half_life_max: float = 32768.0
    window_steps: int = 1
    # MemT-v2 optional dual-tier extensions (default off -> 100% bit-identical to MemT-1.0 v1)
    memory_architecture: str = "gdn2_v1"
    enable_energy_gate: bool = False
    enable_salience_write: bool = False
    hopfield_kv_heads: int = 2
    hopfield_salient_per_chunk: int = 48
    hopfield_proto_per_chunk: int = 16
    hopfield_max_slots: int = 8192
    hopfield_active_read_slots: int = 4096

    @property
    def is_dual_tier_v2(self) -> bool:
        return self.memory_architecture == "dual_tier_v2"

    def to_dict(self) -> dict[str, Any]:
        """Serialize MemT configuration to a JSON-compatible dictionary."""
        out: dict[str, Any] = {
            "memory_layer_indices": list(self.memory_layer_indices),
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
            "gate_rank": self.gate_rank,
            "gdn_version": self.gdn_version,
            "stable_gdn2_sqrt_erase_gate": self.stable_gdn2_sqrt_erase_gate,
            "output_gate_type": self.output_gate_type,
            "output_gate_softcap_limit": self.output_gate_softcap_limit,
            "wy_tile_tokens": self.wy_tile_tokens,
            "chunk_tokens": self.chunk_tokens,
            "num_memory_experts": self.num_memory_experts,
            "linear_attention_state_policy": self.linear_attention_state_policy,
            "half_life_min": self.half_life_min,
            "half_life_max": self.half_life_max,
            "window_steps": self.window_steps,
        }
        if (
            self.memory_architecture != "gdn2_v1"
            or self.enable_energy_gate
            or self.enable_salience_write
        ):
            out.update(
                {
                    "memory_architecture": self.memory_architecture,
                    "enable_energy_gate": self.enable_energy_gate,
                    "enable_salience_write": self.enable_salience_write,
                    "hopfield_kv_heads": self.hopfield_kv_heads,
                    "hopfield_salient_per_chunk": self.hopfield_salient_per_chunk,
                    "hopfield_proto_per_chunk": self.hopfield_proto_per_chunk,
                    "hopfield_max_slots": self.hopfield_max_slots,
                    "hopfield_active_read_slots": self.hopfield_active_read_slots,
                }
            )
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StrataQMemoryConfig:
        """Deserialize StrataQMemoryConfig from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise ConfigValidationError(f"strataq config must be a mapping, got {type(data).__name__}")
        valid_fields = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ConfigValidationError(f"Unknown strataq/memt configuration keys: {unknown}")
        kwargs: dict[str, Any] = dict(data)
        if "memory_layer_indices" in kwargs:
            kwargs["memory_layer_indices"] = _coerce_int_tuple(
                kwargs["memory_layer_indices"], "strataq.memory_layer_indices"
            )
        return cls(**kwargs)


MemTConfig = StrataQMemoryConfig


@dataclass(init=False)
class StrataQConfig:
    """Combined configuration for StrataQ-adapted Qwen4-35B-A3B models (100% MemT-1.0 compat)."""

    backbone: Qwen4BackboneSpec = field(default_factory=Qwen4BackboneSpec)
    strataq: StrataQMemoryConfig = field(default_factory=StrataQMemoryConfig)
    model_type: str = "strataq_qwen4_moe"
    architectures: tuple[str, ...] = ("StrataQQwen4MoeForCausalLM",)
    backbone_repo_id: str = "Qwen/Qwen4-35B-A3B"
    backbone_precision: str = "bf16"
    ple_device: str = "cpu"
    ple_precision: str = "bf16"
    sharded_ple_loader: bool = True

    def __init__(
        self,
        backbone: Qwen4BackboneSpec | None = None,
        strataq: StrataQMemoryConfig | None = None,
        *,
        memt: StrataQMemoryConfig | None = None,
        model_type: str = "strataq_qwen4_moe",
        architectures: tuple[str, ...] = ("StrataQQwen4MoeForCausalLM",),
        backbone_repo_id: str = "Qwen/Qwen4-35B-A3B",
        backbone_precision: str = "bf16",
        ple_device: str = "cpu",
        ple_precision: str = "bf16",
        sharded_ple_loader: bool = True,
    ) -> None:
        if strataq is not None and memt is not None and strataq is not memt:
            raise ConfigValidationError(
                "Cannot pass both 'strataq' and legacy 'memt' with different values"
            )
        self.backbone = Qwen4BackboneSpec() if backbone is None else backbone
        resolved_sq = strataq if strataq is not None else memt
        self.strataq = StrataQMemoryConfig() if resolved_sq is None else resolved_sq
        self.model_type = model_type
        self.architectures = architectures
        self.backbone_repo_id = backbone_repo_id
        self.backbone_precision = backbone_precision
        self.ple_device = ple_device
        self.ple_precision = ple_precision
        self.sharded_ple_loader = sharded_ple_loader

    @property
    def memt(self) -> StrataQMemoryConfig:
        """Backward-compatibility alias for ``self.strataq``."""
        return self.strataq

    @memt.setter
    def memt(self, value: StrataQMemoryConfig) -> None:
        self.strataq = value

    normalize_layer_types = staticmethod(normalize_layer_types)

    def memory_param_count(self) -> int:
        """Exact trainable parameter count across all attached Qwen4MemoryBlock layers."""
        hd = self.memt.num_heads * self.memt.head_dim
        per_expert = (
            self.backbone.hidden_size * (5 * hd + 2 * self.memt.gate_rank)
            + 2 * self.memt.gate_rank * hd
            + self.memt.num_heads
            + hd
            + self.memt.head_dim
        )
        if self.memt.enable_energy_gate or self.memt.is_dual_tier_v2:
            per_expert += 2 * self.memt.num_heads
        if self.memt.enable_salience_write or self.memt.is_dual_tier_v2:
            per_expert += self.backbone.hidden_size + 1
        experts = self.memt.num_memory_experts
        router_per_layer = (self.backbone.hidden_size * experts) if experts > 1 else 0
        hop_per_layer = 0
        if self.memt.is_dual_tier_v2:
            kv_w = self.memt.hopfield_kv_heads * self.memt.head_dim
            eff_proto = max(1, int(self.memt.hopfield_proto_per_chunk))
            hop_per_layer = (
                self.backbone.hidden_size * hd
                + 2 * self.backbone.hidden_size * kv_w
                + self.backbone.hidden_size * self.memt.gate_rank
                + self.memt.gate_rank * hd
                + self.backbone.hidden_size + 1
                + eff_proto * kv_w
                + self.backbone.hidden_size * self.memt.num_heads + self.memt.num_heads
                + self.memt.num_heads
                + 1
                + 32 * kv_w
                + 3
                + kv_w
            )
        return len(self.memt.memory_layer_indices) * (
            experts * per_expert + router_per_layer + hop_per_layer
        )

    def adapter_bytes_bf16(self) -> int:
        """Exact BF16 byte size of trainable adapter weights (2 bytes/param)."""
        return self.memory_param_count() * 2

    def state_bytes_fp32(self) -> int:
        """Exact FP32 dynamic local memory state bytes per session (4 bytes/float)."""
        return (
            len(self.memt.memory_layer_indices)
            * self.memt.num_memory_experts
            * self.memt.num_heads
            * self.memt.head_dim
            * self.memt.head_dim
            * 4
        )

    def validate(self, *, strict: bool = False) -> list[str]:
        """Validate all architectural, mathematical, and safety invariants.

        Raises ConfigValidationError immediately on any structural/safety impossibility.
        Returns a list of descriptive warnings for non-fatal hazards (such as Hugging Face
        Qwen4MoeTextConfig class-default traps or unsharded BF16 PLE). When strict=True,
        any warning is promoted to ConfigValidationError.
        """
        b = self.backbone
        m = self.memt
        warnings: list[str] = []

        # 1. Top-level identity (accepts canonical 'strataq_qwen4_moe' and legacy 'memt_qwen4_moe')
        if self.model_type not in ALLOWED_MODEL_TYPES:
            raise ConfigValidationError(
                f"model_type must be in {sorted(ALLOWED_MODEL_TYPES)}, got {self.model_type!r}"
            )
        if b.model_type != "qwen4_moe":
            raise ConfigValidationError(
                f"backbone.model_type must be 'qwen4_moe', got {b.model_type!r}"
            )
        if b.text_model_type != "qwen4_moe_text":
            raise ConfigValidationError(
                f"backbone.text_model_type must be 'qwen4_moe_text', got {b.text_model_type!r}"
            )
        if (
            isinstance(self.architectures, (str, bytes))
            or not isinstance(self.architectures, Sequence)
            or len(self.architectures) == 0
            or not all(isinstance(a, str) and a.strip() != "" for a in self.architectures)
        ):
            raise ConfigValidationError(
                f"architectures must be a non-empty sequence of non-empty strings, "
                f"got {self.architectures!r}"
            )
        if not isinstance(self.backbone_repo_id, str) or self.backbone_repo_id.strip() == "":
            raise ConfigValidationError(
                f"backbone_repo_id must be a non-empty string, got {self.backbone_repo_id!r}"
            )

        # 2. Precision, PLE placement, and loader flags
        if self.backbone_precision not in ALLOWED_BACKBONE_PRECISIONS:
            raise ConfigValidationError(
                f"backbone_precision must be in {sorted(ALLOWED_BACKBONE_PRECISIONS)}, "
                f"got {self.backbone_precision!r}"
            )
        if self.ple_precision not in ALLOWED_PLE_PRECISIONS:
            raise ConfigValidationError(
                f"ple_precision must be in {sorted(ALLOWED_PLE_PRECISIONS)}, "
                f"got {self.ple_precision!r}"
            )
        if self.ple_device not in ALLOWED_PLE_DEVICES:
            raise ConfigValidationError(
                f"ple_device must be in {sorted(ALLOWED_PLE_DEVICES)}, got {self.ple_device!r}"
            )
        if not isinstance(self.sharded_ple_loader, bool):
            raise ConfigValidationError(
                f"sharded_ple_loader must be a bool, got {self.sharded_ple_loader!r}"
            )

        # 3. Attention implementation guard (Qwen4MoePreTrainedModel._supports_flash_attn = False)
        if b.attn_implementation not in ALLOWED_ATTN_IMPLEMENTATIONS:
            raise ConfigValidationError(
                f"backbone.attn_implementation={b.attn_implementation!r} is unsupported for "
                f"Qwen4Moe (flash_attention_2/flex_attention are unsupported); "
                f"use one of {sorted(ALLOWED_ATTN_IMPLEMENTATIONS)}"
            )

        # 4. Strict output_gate_type separation (backbone GDN 'sigmoid' vs MemT 'silu')
        if b.backbone_gdn_output_gate_type != "sigmoid":
            raise ConfigValidationError(
                f"backbone.backbone_gdn_output_gate_type must be 'sigmoid' for Qwen4 GDN layers "
                f"(never conflate with MemT 'silu'), got {b.backbone_gdn_output_gate_type!r}"
            )
        if m.output_gate_type != "silu":
            raise ConfigValidationError(
                f"memt.output_gate_type must be 'silu' (SoftCapSiLU) and never collide with "
                f"backbone GDN 'sigmoid', got {m.output_gate_type!r}"
            )

        # 5. Positive integer & finite float dimensions
        _require_pos_int(b.vocab_size, "backbone.vocab_size")
        _require_pos_int(b.hidden_size, "backbone.hidden_size")
        _require_pos_int(b.num_hidden_layers, "backbone.num_hidden_layers")
        _require_pos_int(b.full_attention_interval, "backbone.full_attention_interval")
        _require_pos_int(b.num_attention_heads, "backbone.num_attention_heads")
        _require_pos_int(b.num_key_value_heads, "backbone.num_key_value_heads")
        _require_pos_int(b.head_dim, "backbone.head_dim")
        _require_pos_int(b.linear_num_key_heads, "backbone.linear_num_key_heads")
        _require_pos_int(b.linear_num_value_heads, "backbone.linear_num_value_heads")
        _require_pos_int(b.linear_key_head_dim, "backbone.linear_key_head_dim")
        _require_pos_int(b.linear_value_head_dim, "backbone.linear_value_head_dim")
        _require_pos_int(b.linear_conv_kernel_dim, "backbone.linear_conv_kernel_dim")
        _require_pos_int(b.max_position_embeddings, "backbone.max_position_embeddings")
        _require_pos_int(b.hc_lowrank, "backbone.hc_lowrank")
        _require_pos_int(b.moe_intermediate_size, "backbone.moe_intermediate_size")
        _require_pos_int(
            b.shared_expert_intermediate_size, "backbone.shared_expert_intermediate_size"
        )
        _require_nonneg_int(b.mtp_num_hidden_layers, "backbone.mtp_num_hidden_layers")
        bos_id = _require_nonneg_int(b.bos_token_id, "backbone.bos_token_id")
        pad_id = _require_nonneg_int(b.pad_token_id, "backbone.pad_token_id")
        if bos_id >= b.vocab_size:
            raise ConfigValidationError(
                f"backbone.bos_token_id ({bos_id}) out of range [0, {b.vocab_size})"
            )
        if pad_id >= b.vocab_size:
            raise ConfigValidationError(
                f"backbone.pad_token_id ({pad_id}) out of range [0, {b.vocab_size})"
            )
        if not isinstance(b.hidden_act, str) or b.hidden_act.strip() == "":
            raise ConfigValidationError(
                f"backbone.hidden_act must be a non-empty string, got {b.hidden_act!r}"
            )
        if b.quantization_method is not None and (
            not isinstance(b.quantization_method, str) or b.quantization_method.strip() == ""
        ):
            raise ConfigValidationError(
                f"backbone.quantization_method must be None or a non-empty string, "
                f"got {b.quantization_method!r}"
            )

        if b.num_attention_heads % b.num_key_value_heads != 0:
            raise ConfigValidationError(
                f"backbone.num_attention_heads ({b.num_attention_heads}) must be divisible by "
                f"backbone.num_key_value_heads ({b.num_key_value_heads})"
            )
        if b.linear_num_value_heads % b.linear_num_key_heads != 0:
            raise ConfigValidationError(
                f"backbone.linear_num_value_heads ({b.linear_num_value_heads}) must be divisible "
                f"by backbone.linear_num_key_heads ({b.linear_num_key_heads})"
            )

        _require_finite_float(b.rope_theta, "backbone.rope_theta", strictly_positive=True)
        _require_finite_float(b.rms_norm_eps, "backbone.rms_norm_eps", strictly_positive=True)
        partial_rot = _require_finite_float(
            b.partial_rotary_factor, "backbone.partial_rotary_factor", strictly_positive=True
        )
        if partial_rot > 1.0:
            raise ConfigValidationError(
                f"backbone.partial_rotary_factor must be in (0, 1], got {b.partial_rotary_factor!r}"
            )
        _require_finite_float(
            b.router_aux_loss_coef, "backbone.router_aux_loss_coef", non_negative=True
        )

        for bool_field_name, bool_val in (
            ("backbone.norm_topk_prob", b.norm_topk_prob),
            ("backbone.mrope_interleaved", b.mrope_interleaved),
            ("backbone.tie_word_embeddings", b.tie_word_embeddings),
        ):
            if not isinstance(bool_val, bool):
                raise ConfigValidationError(f"{bool_field_name} must be a bool, got {bool_val!r}")

        # 6. Layer types normalization & length match
        resolved_layers = b.resolved_layer_types
        if len(resolved_layers) != b.num_hidden_layers:
            raise ConfigValidationError(
                f"len(backbone.layer_types) ({len(resolved_layers)}) must equal "
                f"backbone.num_hidden_layers ({b.num_hidden_layers})"
            )

        # 7. Hyper-Connections (hc_count >= 2)
        hc_count = _require_pos_int(b.hc_count, "backbone.hc_count")
        if hc_count < 2:
            raise ConfigValidationError(
                f"backbone.hc_count must be >= 2 for Qwen4 Hyper-Connections, got {hc_count}"
            )

        # 8. MoE counts
        num_experts = _require_pos_int(b.num_experts, "backbone.num_experts")
        top_k = _require_pos_int(b.num_experts_per_tok, "backbone.num_experts_per_tok")
        if top_k > num_experts:
            raise ConfigValidationError(
                f"backbone.num_experts_per_tok ({top_k}) cannot exceed "
                f"backbone.num_experts ({num_experts})"
            )

        # 9. QSA Indexer & RoPE invariants
        _require_pos_int(b.indexer_n_heads, "backbone.indexer_n_heads")
        indexer_kv_heads = _require_pos_int(b.indexer_kv_heads, "backbone.indexer_kv_heads")
        if indexer_kv_heads != 1:
            raise ConfigValidationError(
                f"backbone.indexer_kv_heads must be 1 for Qwen4 QSA indexer, got {indexer_kv_heads}"
            )
        indexer_head_dim = _require_pos_int(b.indexer_head_dim, "backbone.indexer_head_dim")
        indexer_budget = _require_pos_int(b.indexer_budget, "backbone.indexer_budget")
        indexer_compress_ratio = _require_pos_int(
            b.indexer_compress_ratio, "backbone.indexer_compress_ratio"
        )
        if indexer_budget % indexer_compress_ratio != 0:
            raise ConfigValidationError(
                f"backbone.indexer_budget ({indexer_budget}) must be divisible by "
                f"backbone.indexer_compress_ratio ({indexer_compress_ratio})"
            )
        rotary_dim = _compute_rotary_dim(b.head_dim, partial_rot)
        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ConfigValidationError(
                f"backbone.rotary_dim ({rotary_dim}) must be a positive even integer"
            )
        if rotary_dim > indexer_head_dim:
            raise ConfigValidationError(
                f"backbone.rotary_dim ({rotary_dim}) cannot exceed "
                f"backbone.indexer_head_dim ({indexer_head_dim})"
            )
        mrope_section = _coerce_int_tuple(b.mrope_section, "backbone.mrope_section")
        if len(mrope_section) > 0:
            if any(x <= 0 for x in mrope_section):
                raise ConfigValidationError(
                    f"backbone.mrope_section entries must be positive, got {mrope_section!r}"
                )
            if sum(mrope_section) != rotary_dim // 2:
                raise ConfigValidationError(
                    f"sum(backbone.mrope_section) ({sum(mrope_section)}) must equal "
                    f"rotary_dim // 2 ({rotary_dim // 2})"
                )

        # 10. PLE invariants (always validate all PLE integer fields even when ple_layer_ids=())
        ple_ids = _coerce_int_tuple(b.ple_layer_ids, "backbone.ple_layer_ids")
        eos_ids = _coerce_int_tuple(b.eos_token_id, "backbone.eos_token_id", allow_scalar=True)
        for tok_id in eos_ids:
            if tok_id < 0 or tok_id >= b.vocab_size:
                raise ConfigValidationError(
                    f"backbone.eos_token_id value {tok_id} out of range [0, {b.vocab_size})"
                )
        if b.ple_embed_dim is not None:
            _require_pos_int(b.ple_embed_dim, "backbone.ple_embed_dim")
        _require_pos_int(b.ple_conv_kernel_size, "backbone.ple_conv_kernel_size")
        ngram_size = _require_pos_int(b.ngram_size, "backbone.ngram_size")
        heads_per_ngram = _require_pos_int(b.heads_per_ngram, "backbone.heads_per_ngram")
        _require_pos_int(b.ngram_vocab_size_base, "backbone.ngram_vocab_size_base")
        _require_pos_int(
            b.make_ngram_vocab_size_divisible_by,
            "backbone.make_ngram_vocab_size_divisible_by",
        )
        _require_pos_int(b.split_ngram_parts, "backbone.split_ngram_parts")
        _require_nonneg_int(b.ple_seed, "backbone.ple_seed")

        if len(ple_ids) > 0:
            if ngram_size < 2:
                raise ConfigValidationError(
                    f"backbone.ngram_size must be >= 2 when PLE is enabled, got {ngram_size}"
                )
            ple_embed_dim = _require_pos_int(b.resolved_ple_embed_dim, "backbone.ple_embed_dim")
            ngram_heads = (ngram_size - 1) * heads_per_ngram
            if ple_embed_dim % ngram_heads != 0:
                raise ConfigValidationError(
                    f"backbone.ple_embed_dim ({ple_embed_dim}) must be divisible by "
                    f"(ngram_size - 1) * heads_per_ngram ({ngram_heads})"
                )
            if len(set(ple_ids)) != len(ple_ids):
                raise ConfigValidationError(
                    f"backbone.ple_layer_ids must not contain duplicates, got {ple_ids!r}"
                )
            for lid in ple_ids:
                if lid < 1 or lid > b.num_hidden_layers:
                    raise ConfigValidationError(
                        f"backbone.ple_layer_ids entry {lid} out of 1-indexed range "
                        f"[1, {b.num_hidden_layers}]"
                    )
                if resolved_layers[lid - 1] != "linear_attention":
                    raise ConfigValidationError(
                        f"PLE layer id {lid} (0-indexed layer {lid - 1}) must target a "
                        f"'linear_attention' layer, got {resolved_layers[lid - 1]!r}"
                    )
            if len(eos_ids) == 0:
                raise ConfigValidationError(
                    "backbone.eos_token_id must be non-empty when PLE is enabled"
                )

        # 11. Quantization block size validation
        if b.quantization_block_size is not None:
            if (
                isinstance(b.quantization_block_size, (str, bytes))
                or not isinstance(b.quantization_block_size, Sequence)
                or len(b.quantization_block_size) != 2
            ):
                raise ConfigValidationError(
                    f"backbone.quantization_block_size must be a 2-tuple of positive ints, "
                    f"got {b.quantization_block_size!r}"
                )
            _require_pos_int(b.quantization_block_size[0], "backbone.quantization_block_size[0]")
            _require_pos_int(b.quantization_block_size[1], "backbone.quantization_block_size[1]")

        # 12. MemT core & pre-o_proj geometry
        if m.gdn_version not in ALLOWED_GDN_VERSIONS:
            raise ConfigValidationError(
                f"memt.gdn_version must be in {sorted(ALLOWED_GDN_VERSIONS)}, "
                f"got {m.gdn_version!r}"
            )
        if m.stable_gdn2_sqrt_erase_gate is not True:
            raise ConfigValidationError(
                "memt.stable_gdn2_sqrt_erase_gate must be True to preserve Stable GDN-2 "
                "spectral non-expansiveness"
            )
        _require_finite_float(
            m.output_gate_softcap_limit, "memt.output_gate_softcap_limit", strictly_positive=True
        )
        if m.linear_attention_state_policy not in ALLOWED_LINEAR_STATE_POLICIES:
            raise ConfigValidationError(
                f"memt.linear_attention_state_policy must be in "
                f"{sorted(ALLOWED_LINEAR_STATE_POLICIES)}, "
                f"got {m.linear_attention_state_policy!r}"
            )

        memt_heads = _require_pos_int(m.num_heads, "memt.num_heads")
        memt_head_dim = _require_pos_int(m.head_dim, "memt.head_dim")
        _require_pos_int(m.gate_rank, "memt.gate_rank")
        wy_tile = _require_pos_int(m.wy_tile_tokens, "memt.wy_tile_tokens")
        chunk_tokens = _require_pos_int(m.chunk_tokens, "memt.chunk_tokens")
        _require_pos_int(m.num_memory_experts, "memt.num_memory_experts")
        _require_pos_int(m.window_steps, "memt.window_steps")

        if memt_heads != b.num_attention_heads:
            raise ConfigValidationError(
                f"memt.num_heads ({memt_heads}) must match backbone.num_attention_heads "
                f"({b.num_attention_heads}) for pre-o_proj readout alignment"
            )
        if memt_head_dim != b.head_dim:
            raise ConfigValidationError(
                f"memt.head_dim ({memt_head_dim}) must match backbone.head_dim "
                f"({b.head_dim}) for pre-o_proj readout alignment"
            )
        if chunk_tokens % wy_tile != 0:
            raise ConfigValidationError(
                f"memt.chunk_tokens ({chunk_tokens}) must be divisible by "
                f"memt.wy_tile_tokens ({wy_tile})"
            )
        hl_min = _require_finite_float(m.half_life_min, "memt.half_life_min", strictly_positive=True)
        hl_max = _require_finite_float(m.half_life_max, "memt.half_life_max", strictly_positive=True)
        if hl_min > hl_max:
            raise ConfigValidationError(
                f"memt.half_life_min ({hl_min}) cannot exceed memt.half_life_max ({hl_max})"
            )

        # 13. MemT layer attachment binding
        mem_layers = _coerce_int_tuple(m.memory_layer_indices, "memt.memory_layer_indices")
        if len(mem_layers) == 0:
            raise ConfigValidationError("memt.memory_layer_indices must be non-empty")
        if len(set(mem_layers)) != len(mem_layers):
            raise ConfigValidationError(
                f"memt.memory_layer_indices must not contain duplicates, got {mem_layers!r}"
            )
        if tuple(sorted(mem_layers)) != mem_layers:
            raise ConfigValidationError(
                f"memt.memory_layer_indices must be sorted in ascending order, got {mem_layers!r}"
            )
        for layer_idx in mem_layers:
            if layer_idx < 0 or layer_idx >= b.num_hidden_layers:
                raise ConfigValidationError(
                    f"memt.memory_layer_indices entry {layer_idx} out of range "
                    f"[0, {b.num_hidden_layers - 1}]"
                )
            if resolved_layers[layer_idx] != "indexed_attention":
                raise ConfigValidationError(
                    f"memt.memory_layer_indices entry {layer_idx} targets a "
                    f"'{resolved_layers[layer_idx]}' layer; MemT memory blocks attach only to "
                    f"QSA ('indexed_attention') layers"
                )

        # ---- Non-fatal Warnings (promoted to errors when strict=True) ----

        # 14. Hugging Face Qwen4MoeTextConfig class-default trap detection (40-layer 35B scale)
        if b.num_hidden_layers == 40 and b.hidden_size == 2048:
            if b.num_experts == 512:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.num_experts=512 (verified Qwen/Qwen4-35B-A3B release value is 256)"
                )
            if b.num_experts_per_tok == 10:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.num_experts_per_tok=10 (verified Qwen/Qwen4-35B-A3B release value is 8)"
                )
            if b.hc_lowrank == 320:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.hc_lowrank=320 (verified Qwen/Qwen4-35B-A3B release value is 256)"
                )
            if b.indexer_head_dim == 256:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.indexer_head_dim=256 (verified Qwen/Qwen4-35B-A3B release value is 128)"
                )
            if len(ple_ids) == 0:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.ple_layer_ids is empty (verified Qwen/Qwen4-35B-A3B release value is [2])"
                )
            if b.ngram_vocab_size_base == 20_000_000:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.ngram_vocab_size_base=20000000 "
                    "(verified Qwen/Qwen4-35B-A3B release value is 10000000)"
                )
            if b.split_ngram_parts == 512:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.split_ngram_parts=512 (verified Qwen/Qwen4-35B-A3B release value is 128)"
                )
            if b.max_position_embeddings == 32_768:
                warnings.append(
                    "transformers Qwen4MoeTextConfig default trap detected: "
                    "backbone.max_position_embeddings=32768 "
                    "(verified Qwen/Qwen4-35B-A3B release value is 1048576)"
                )

        # 15. Partial QSA attachment check
        qsa_indices = b.qsa_layer_indices
        if mem_layers != qsa_indices:
            warnings.append(
                f"Partial QSA attachment: memt.memory_layer_indices={mem_layers} does not cover "
                f"all backbone QSA layers {qsa_indices}"
            )

        # 16. Parameter/state float64 representability & PLE host-RAM spike / VRAM warnings
        core_params, ple_table_params = b.estimate_core_and_ple_params()
        mem_params = self.memory_param_count()
        state_bytes = self.state_bytes_fp32()
        try:
            core_bf16_gb = core_params * 2.0 / 1e9
            ple_bf16_gb = ple_table_params * 2.0 / 1e9
            ple_active_gb = ple_table_params * _PLE_BYTES_PER_PARAM[self.ple_precision] / 1e9
            mem_opt_gb = mem_params * 16.0 / 1e9
            state_gb = state_bytes / 1e9
        except OverflowError as exc:
            raise ConfigValidationError(
                "Model parameter or state footprint overflows float64 finite range; "
                "check backbone and memt dimensions."
            ) from exc
        if not all(
            math.isfinite(val)
            for val in (core_bf16_gb, ple_bf16_gb, ple_active_gb, mem_opt_gb, state_gb)
        ):
            raise ConfigValidationError(
                "Model parameter or state footprint produced non-finite float64 values; "
                "check backbone and memt dimensions."
            )
        if len(ple_ids) > 0 and self.ple_precision == "bf16" and not self.sharded_ple_loader:
            if ple_bf16_gb >= 20.0:
                warnings.append(
                    f"Unsharded BF16 PLE loader enabled (sharded_ple_loader=False) on "
                    f"{ple_bf16_gb:.1f} GB PLE table: naive 128-shard concat spikes host RAM to "
                    f"~{2.0 * ple_bf16_gb:.0f} GB (~82 GB on Qwen4-35B-A3B)"
                )
        if len(ple_ids) > 0 and self.ple_device == "cuda" and ple_active_gb >= 10.0:
            warnings.append(
                f"GPU-resident PLE (ple_device='cuda') allocates ~{ple_active_gb:.1f} GB VRAM; "
                f"keep ple_device='cpu' for Colab GPUs"
            )

        # 17. Precision vs checkpoint quantization metadata consistency
        if self.backbone_precision == "fp8" and b.quantization_method != "fp8":
            warnings.append(
                f"backbone_precision='fp8' but backbone.quantization_method="
                f"{b.quantization_method!r} (expected 'fp8')"
            )
        if self.backbone_precision == "bf16" and b.quantization_method is not None:
            warnings.append(
                f"backbone_precision='bf16' but backbone.quantization_method="
                f"{b.quantization_method!r} (expected None)"
            )

        if strict and warnings:
            raise ConfigValidationError(
                "Strict validation failed with warnings:\n- " + "\n- ".join(warnings)
            )
        return warnings

    def to_dict(self) -> dict[str, Any]:
        """Serialize full StrataQConfig to a JSON-compatible dictionary."""
        return {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "backbone_repo_id": self.backbone_repo_id,
            "backbone_precision": self.backbone_precision,
            "ple_device": self.ple_device,
            "ple_precision": self.ple_precision,
            "sharded_ple_loader": self.sharded_ple_loader,
            "backbone": self.backbone.to_dict(),
            "strataq": self.strataq.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StrataQConfig:
        """Deserialize StrataQConfig from a mapping (accepting both 'strataq' and legacy 'memt')."""
        if not isinstance(data, Mapping):
            raise ConfigValidationError(
                f"StrataQConfig root must be a mapping, got {type(data).__name__}"
            )
        valid_fields = {f.name for f in fields(cls)} | {"memt"}
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ConfigValidationError(f"Unknown top-level configuration keys: {unknown}")
        if "strataq" in data and "memt" in data:
            raise ConfigValidationError(
                "Configuration cannot contain both 'strataq' and legacy 'memt' sections"
            )

        kwargs: dict[str, Any] = dict(data)
        if "backbone" in kwargs:
            kwargs["backbone"] = Qwen4BackboneSpec.from_dict(kwargs["backbone"])
        if "strataq" in kwargs:
            kwargs["strataq"] = StrataQMemoryConfig.from_dict(kwargs["strataq"])
        elif "memt" in kwargs:
            kwargs["strataq"] = StrataQMemoryConfig.from_dict(kwargs.pop("memt"))
        if "architectures" in kwargs:
            kwargs["architectures"] = _coerce_str_tuple(kwargs["architectures"], "architectures")
        return cls(**kwargs)

    @classmethod
    def from_json_file(cls, path: str | Path) -> StrataQConfig:
        """Load StrataQConfig from a JSON file, wrapping I/O and parse errors."""
        file_path = Path(path)
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigValidationError(
                f"Cannot read config file '{file_path}': {exc}"
            ) from exc
        try:
            parsed = json.loads(
                raw_text,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except ConfigValidationError:
            raise
        except (json.JSONDecodeError, ValueError) as exc:
            raise ConfigValidationError(
                f"Invalid JSON in config file '{file_path}': {exc}"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise ConfigValidationError(
                f"Config file '{file_path}' must contain a JSON object at top level, "
                f"got {type(parsed).__name__}"
            )
        return cls.from_dict(parsed)

    def to_json_file(self, path: str | Path) -> None:
        """Write canonical formatted JSON configuration to disk."""
        try:
            payload = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        except (TypeError, ValueError) as exc:
            raise ConfigValidationError(
                f"Cannot serialize MemTQwen4Config to strict JSON: {exc}"
            ) from exc
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(payload, encoding="utf-8")


MemTQwen4Config = StrataQConfig


@dataclass(frozen=True)
class ColabGPUSpec:
    """Hardware and Colab compute-unit specification for a Colab GPU SKU."""

    sku: str
    vram_gb: float
    host_ram_gb: float
    disk_gb: float
    est_cu_per_hour: float
    native_fp8: bool
    architecture: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "vram_gb": self.vram_gb,
            "host_ram_gb": self.host_ram_gb,
            "disk_gb": self.disk_gb,
            "est_cu_per_hour": self.est_cu_per_hour,
            "native_fp8": self.native_fp8,
            "architecture": self.architecture,
        }


COLAB_GPU_SPECS: Final[dict[str, ColabGPUSpec]] = {
    "T4": ColabGPUSpec(
        sku="T4",
        vram_gb=16.0,
        host_ram_gb=12.7,
        disk_gb=112.0,
        est_cu_per_hour=1.5,
        native_fp8=False,
        architecture="Turing (sm_75)",
    ),
    "L4": ColabGPUSpec(
        sku="L4",
        vram_gb=24.0,
        host_ram_gb=53.0,
        disk_gb=201.0,
        est_cu_per_hour=2.0,
        native_fp8=True,
        architecture="Ada Lovelace (sm_89)",
    ),
    "A100_40GB": ColabGPUSpec(
        sku="A100_40GB",
        vram_gb=40.0,
        host_ram_gb=83.5,
        disk_gb=201.0,
        est_cu_per_hour=5.4,
        native_fp8=False,
        architecture="Ampere (sm_80)",
    ),
    "A100_80GB": ColabGPUSpec(
        sku="A100_80GB",
        vram_gb=80.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        est_cu_per_hour=7.5,
        native_fp8=False,
        architecture="Ampere (sm_80)",
    ),
    "G4_96GB": ColabGPUSpec(
        sku="G4_96GB",
        vram_gb=96.0,
        host_ram_gb=176.0,
        disk_gb=235.0,
        est_cu_per_hour=8.7,
        native_fp8=True,
        architecture="Blackwell (sm_120)",
    ),
    "H100_80GB": ColabGPUSpec(
        sku="H100_80GB",
        vram_gb=80.0,
        host_ram_gb=167.0,
        disk_gb=235.0,
        est_cu_per_hour=18.0,
        native_fp8=True,
        architecture="Hopper (sm_90)",
    ),
}

_SKU_ALIAS_MAP: Final[dict[str, str]] = {
    "T4": "T4",
    "NVIDIA_T4": "T4",
    "T4_16GB": "T4",
    "L4": "L4",
    "NVIDIA_L4": "L4",
    "L4_24GB": "L4",
    "A100_40GB": "A100_40GB",
    "A100_40": "A100_40GB",
    "A100_80GB": "A100_80GB",
    "A100_80": "A100_80GB",
    "A100": "A100_80GB",
    "G4_96GB": "G4_96GB",
    "G4": "G4_96GB",
    "RTX_PRO_6000": "G4_96GB",
    "H100_80GB": "H100_80GB",
    "H100_80": "H100_80GB",
    "H100": "H100_80GB",
}


def _resolve_gpu_sku(gpu_sku: str) -> ColabGPUSpec:
    if not isinstance(gpu_sku, str) or gpu_sku.strip() == "":
        raise ConfigValidationError(
            f"gpu_sku must be a non-empty string; supported SKUs: {list(COLAB_GPU_SPECS)}"
        )
    normalized = gpu_sku.strip().upper().replace("-", "_").replace(" ", "_")
    canonical = _SKU_ALIAS_MAP.get(normalized)
    if canonical is None:
        raise ConfigValidationError(
            f"Unknown Colab GPU SKU {gpu_sku!r}; supported SKUs: {list(COLAB_GPU_SPECS)}"
        )
    return COLAB_GPU_SPECS[canonical]


@dataclass(frozen=True)
class ResourcePlan:
    """Structured VRAM, host RAM, disk, and feasibility plan for a Colab GPU SKU."""

    gpu_sku: str
    gpu_spec: ColabGPUSpec
    mode: str
    seq_len: int
    feasible: bool
    backbone_precision: str
    ple_device: str
    ple_precision: str
    sharded_ple_loader: bool
    backbone_core_params: int
    ple_table_params: int
    memory_params: int
    memory_state_bytes_fp32: int
    memory_state_mib_fp32: float
    backbone_core_vram_gb: float
    ple_vram_gb: float
    memory_weights_vram_gb: float
    memory_optimizer_vram_gb: float
    memory_state_vram_gb: float
    activations_vram_gb: float
    cuda_overhead_vram_gb: float
    estimated_vram_gb: float
    vram_headroom_gb: float
    ple_host_ram_gb: float
    peak_host_ram_gb: float
    host_ram_headroom_gb: float
    estimated_disk_gb: float
    disk_headroom_gb: float
    ple_concat_spike_risk: bool
    recommended_backbone_precision: str
    recommended_ple_device: str
    recommended_ple_precision: str
    recommended_window_steps: int
    warnings: tuple[str, ...]
    recommendations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize ResourcePlan to a JSON-compatible dictionary."""
        return {
            "gpu_sku": self.gpu_sku,
            "gpu_spec": self.gpu_spec.to_dict(),
            "mode": self.mode,
            "seq_len": self.seq_len,
            "feasible": self.feasible,
            "backbone_precision": self.backbone_precision,
            "ple_device": self.ple_device,
            "ple_precision": self.ple_precision,
            "sharded_ple_loader": self.sharded_ple_loader,
            "backbone_core_params": self.backbone_core_params,
            "ple_table_params": self.ple_table_params,
            "memory_params": self.memory_params,
            "memory_state_bytes_fp32": self.memory_state_bytes_fp32,
            "memory_state_mib_fp32": round(self.memory_state_mib_fp32, 4),
            "backbone_core_vram_gb": round(self.backbone_core_vram_gb, 4),
            "ple_vram_gb": round(self.ple_vram_gb, 4),
            "memory_weights_vram_gb": round(self.memory_weights_vram_gb, 4),
            "memory_optimizer_vram_gb": round(self.memory_optimizer_vram_gb, 4),
            "memory_state_vram_gb": round(self.memory_state_vram_gb, 4),
            "activations_vram_gb": round(self.activations_vram_gb, 4),
            "cuda_overhead_vram_gb": round(self.cuda_overhead_vram_gb, 4),
            "estimated_vram_gb": round(self.estimated_vram_gb, 4),
            "vram_headroom_gb": round(self.vram_headroom_gb, 4),
            "ple_host_ram_gb": round(self.ple_host_ram_gb, 4),
            "peak_host_ram_gb": round(self.peak_host_ram_gb, 4),
            "host_ram_headroom_gb": round(self.host_ram_headroom_gb, 4),
            "estimated_disk_gb": round(self.estimated_disk_gb, 4),
            "disk_headroom_gb": round(self.disk_headroom_gb, 4),
            "ple_concat_spike_risk": self.ple_concat_spike_risk,
            "recommended_backbone_precision": self.recommended_backbone_precision,
            "recommended_ple_device": self.recommended_ple_device,
            "recommended_ple_precision": self.recommended_ple_precision,
            "recommended_window_steps": self.recommended_window_steps,
            "warnings": list(self.warnings),
            "recommendations": list(self.recommendations),
        }


def plan_colab_resources(
    config: MemTQwen4Config,
    gpu_sku: str,
    mode: str = "train",
    seq_len: int = 2048,
) -> ResourcePlan:
    """Compute exact VRAM, host RAM, disk budget, hazards, and recommendations for a Colab GPU."""
    if not isinstance(config, MemTQwen4Config):
        raise ConfigValidationError(
            f"config must be a MemTQwen4Config instance, got {type(config).__name__}"
        )
    # Fail early on structurally broken configs while allowing non-fatal warnings so the
    # planner can diagnose issues like unsharded BF16 PLE.
    config.validate(strict=False)

    sku = _resolve_gpu_sku(gpu_sku)
    if mode not in ("train", "infer"):
        raise ConfigValidationError(f"mode must be 'train' or 'infer', got {mode!r}")
    seq_len_int = _require_pos_int(seq_len, "seq_len")
    if seq_len_int > config.backbone.max_position_embeddings:
        raise ConfigValidationError(
            f"seq_len ({seq_len_int}) exceeds backbone.max_position_embeddings "
            f"({config.backbone.max_position_embeddings})"
        )
    seq_len_f = _require_finite_float(seq_len_int, "seq_len", strictly_positive=True)

    b = config.backbone
    m = config.memt
    core_params, ple_params = b.estimate_core_and_ple_params()
    mem_params = config.memory_param_count()
    state_bytes = config.state_bytes_fp32()

    layer_types = b.resolved_layer_types
    n_qsa = sum(1 for lt in layer_types if lt == "indexed_attention")
    n_lin = sum(1 for lt in layer_types if lt == "linear_attention")

    try:
        state_mib = state_bytes / (1024.0 * 1024.0)
        backbone_core_gb = core_params * _BACKBONE_BYTES_PER_PARAM[config.backbone_precision] / 1e9
        ple_gb = ple_params * _PLE_BYTES_PER_PARAM[config.ple_precision] / 1e9
        ple_bf16_gb = ple_params * 2.0 / 1e9
        mem_weights_gb = mem_params * 2.0 / 1e9
        state_gb = state_bytes / 1e9

        kv_gb = (
            n_qsa * 2 * b.num_key_value_heads * b.head_dim * 2 * seq_len_f
            + n_qsa
            * (seq_len_f / b.indexer_compress_ratio)
            * b.indexer_kv_heads
            * b.indexer_head_dim
            * 2
        ) / 1e9
        gdn_cache_gb = (
            n_lin * b.linear_num_value_heads * b.linear_key_head_dim * b.linear_value_head_dim * 4
        ) / 1e9

        is_large_model = core_params >= 1_000_000_000

        if mode == "train":
            mem_opt_gb = mem_params * 16.0 / 1e9  # FP32 master(4) + grads(4) + AdamW m,v(8)
            act_scale = (
                (b.hidden_size / 2048.0)
                * (b.num_hidden_layers / 40.0)
                * (seq_len_f / 2048.0)
                * (0.75 + 0.25 * m.window_steps)
            )
            activations_gb = 7.5 * act_scale + 0.5 * kv_gb
            cuda_overhead_gb = 1.5 if is_large_model else 0.35
        else:
            mem_opt_gb = 0.0
            act_scale = (b.hidden_size / 2048.0) * min(seq_len_f / 2048.0, 4.0)
            activations_gb = 1.2 * act_scale + kv_gb + gdn_cache_gb
            cuda_overhead_gb = 1.0 if is_large_model else 0.25

        ple_vram_gb = ple_gb if config.ple_device == "cuda" else 0.0
        estimated_vram_gb = (
            backbone_core_gb
            + ple_vram_gb
            + mem_weights_gb
            + mem_opt_gb
            + state_gb
            + activations_gb
            + cuda_overhead_gb
        )

        base_host_gb = 4.0 if is_large_model else 1.0
        ple_host_ram_gb = 0.0 if config.ple_device == "cuda" else ple_gb
        if ple_params > 0 and config.ple_device != "cuda":
            if not config.sharded_ple_loader:
                peak_ple_host_gb = 2.0 * ple_gb
            else:
                peak_ple_host_gb = ple_host_ram_gb + (ple_gb / max(b.split_ngram_parts, 1))
        else:
            peak_ple_host_gb = 0.0
        peak_host_ram_gb = base_host_gb + peak_ple_host_gb

        vis_mtp_gb = (4.5 if config.backbone_precision == "bf16" else 2.5) if is_large_model else 0.0
        workspace_gb = 5.0 if is_large_model else 0.2
        estimated_disk_gb = backbone_core_gb + ple_gb + vis_mtp_gb + mem_weights_gb + workspace_gb
    except OverflowError as exc:
        raise ConfigValidationError(
            "Resource budget calculation overflowed float64 finite range; "
            "check seq_len and model dimensions."
        ) from exc

    if not all(
        math.isfinite(val)
        for val in (
            state_mib,
            backbone_core_gb,
            ple_gb,
            ple_bf16_gb,
            mem_weights_gb,
            state_gb,
            kv_gb,
            gdn_cache_gb,
            mem_opt_gb,
            activations_gb,
            estimated_vram_gb,
            peak_host_ram_gb,
            estimated_disk_gb,
        )
    ):
        raise ConfigValidationError(
            "Resource budget calculation produced non-finite values; "
            "check seq_len and model dimensions."
        )

    vram_ok = estimated_vram_gb <= sku.vram_gb * 0.96
    ram_ok = peak_host_ram_gb <= sku.host_ram_gb * 0.96
    disk_ok = estimated_disk_gb <= sku.disk_gb * 0.95
    feasible = vram_ok and ram_ok and disk_ok

    ple_concat_spike_risk = (
        (ple_bf16_gb >= 20.0)
        and (config.ple_precision == "bf16")
        and ((not config.sharded_ple_loader) or (sku.host_ram_gb <= 85.0))
    )

    warnings: list[str] = []
    recommendations: list[str] = []

    if ple_concat_spike_risk:
        warnings.append(
            f"BF16 PLE host-RAM spike hazard (~82 GB peak during naive 128-shard concat vs "
            f"{sku.host_ram_gb:.1f} GB host RAM on {sku.sku}): enforce sharded_ple_loader=True "
            f"and prefer ple_precision='fp8' (~21.3 GB) on <=85 GB host RAM VMs."
        )
        recommendations.append(
            "Enable sharded_ple_loader=True and consider ple_precision='fp8' to avoid ~82 GB "
            "128-shard BF16 PLE concatenation spikes."
        )

    if sku.sku == "H100_80GB":
        warnings.append(
            f"High compute-unit burn rate on H100_80GB (~{sku.est_cu_per_hour:.1f} CU/hr): "
            "always run inside the quota-safe subprocess controller with unconditional "
            "google.colab.runtime.unassign() in finally:."
        )
    elif sku.sku == "G4_96GB":
        warnings.append(
            "G4_96GB uses Blackwell (sm_120): verify PyTorch CUDA wheels support sm_120 kernels "
            "before launching long training runs."
        )

    # Determine recommended precision & overrides
    fixed_vram_excl_core_ple = (
        mem_weights_gb + mem_opt_gb + state_gb + activations_gb + cuda_overhead_gb
    )
    rec_backbone_precision = config.backbone_precision
    rec_ple_device = "cpu" if (ple_params > 0 and ple_gb >= 10.0) else config.ple_device
    rec_ple_precision = "fp8" if (ple_concat_spike_risk or not ram_ok) else config.ple_precision
    rec_window_steps = m.window_steps

    if not vram_ok:
        if config.ple_device == "cuda" and ple_vram_gb > 0.0:
            rec_ple_device = "cpu"
        # Probe candidate precisions at or below current precision (never recommend upgrading
        # precision on OOM or switching from precision P to P).
        current_rank = _PRECISION_RANK[config.backbone_precision]
        chosen: str | None = None
        for cand in ("bf16", "fp8", "int4"):
            if _PRECISION_RANK[cand] > current_rank:
                continue
            cand_core_gb = core_params * _BACKBONE_BYTES_PER_PARAM[cand] / 1e9
            if cand_core_gb + fixed_vram_excl_core_ple <= sku.vram_gb * 0.96:
                chosen = cand
                break
        if chosen is not None:
            rec_backbone_precision = chosen
            if chosen != config.backbone_precision and _PRECISION_RANK[chosen] < current_rank:
                recommendations.append(
                    f"Switch backbone_precision from '{config.backbone_precision}' to '{chosen}' "
                    f"to fit {mode} mode within {sku.sku} ({sku.vram_gb:.0f} GB VRAM)."
                )
        else:
            rec_backbone_precision = "int4"
            if mode == "train" and seq_len_int > m.chunk_tokens:
                rec_window_steps = 1
                recommendations.append(
                    f"seq_len={seq_len_int} exceeds chunk_tokens={m.chunk_tokens}: train with "
                    f"chunked {m.chunk_tokens}-token steps and window_steps=1 gradient checkpointing."
                )
            else:
                if sku.vram_gb < 80.0:
                    oom_advice = "upgrade to A100_80GB or G4_96GB"
                elif sku.vram_gb < 96.0:
                    oom_advice = (
                        "upgrade to G4_96GB or reduce window_steps, "
                        "num_memory_experts, or seq_len"
                    )
                else:
                    oom_advice = (
                        "reduce window_steps, num_memory_experts, or seq_len, "
                        "or use multi-GPU / activation offloading"
                    )
                recommendations.append(
                    f"Workload ({estimated_vram_gb:.1f} GB VRAM) exceeds {sku.sku} "
                    f"({sku.vram_gb:.0f} GB VRAM) even at INT4; {oom_advice}."
                )
        warnings.append(
            f"Estimated VRAM ({estimated_vram_gb:.2f} GB) exceeds 96% budget of {sku.sku} "
            f"({sku.vram_gb * 0.96:.2f} GB)."
        )

    if not ram_ok:
        warnings.append(
            f"Peak host RAM ({peak_host_ram_gb:.2f} GB) exceeds 96% budget of {sku.sku} "
            f"({sku.host_ram_gb * 0.96:.2f} GB)."
        )
        recommendations.append(
            "Use sharded_ple_loader=True with ple_precision='fp8' or switch to a high-RAM SKU "
            "(A100_80GB / G4_96GB / H100_80GB)."
        )

    if not disk_ok:
        warnings.append(
            f"Estimated disk footprint ({estimated_disk_gb:.2f} GB) exceeds 95% budget of "
            f"{sku.sku} ({sku.disk_gb * 0.95:.2f} GB)."
        )
        recommendations.append(
            "Use FP8 weights or stream checkpoints directly from HF Hub / Google Drive."
        )

    if mode == "train" and seq_len_int > m.chunk_tokens and rec_window_steps != 1:
        rec_window_steps = 1
        recommendations.append(
            f"Use chunked training (chunk_tokens={m.chunk_tokens}, window_steps=1) for long "
            f"sequences (seq_len={seq_len_int})."
        )

    if config.ple_device == "cuda" and ple_params > 0 and (ple_gb >= 10.0 or not vram_ok):
        recommendations.append("Keep ple_device='cpu' to free PLE VRAM for activations and state.")

    return ResourcePlan(
        gpu_sku=sku.sku,
        gpu_spec=sku,
        mode=mode,
        seq_len=seq_len_int,
        feasible=feasible,
        backbone_precision=config.backbone_precision,
        ple_device=config.ple_device,
        ple_precision=config.ple_precision,
        sharded_ple_loader=config.sharded_ple_loader,
        backbone_core_params=core_params,
        ple_table_params=ple_params,
        memory_params=mem_params,
        memory_state_bytes_fp32=state_bytes,
        memory_state_mib_fp32=state_mib,
        backbone_core_vram_gb=backbone_core_gb,
        ple_vram_gb=ple_vram_gb,
        memory_weights_vram_gb=mem_weights_gb,
        memory_optimizer_vram_gb=mem_opt_gb,
        memory_state_vram_gb=state_gb,
        activations_vram_gb=activations_gb,
        cuda_overhead_vram_gb=cuda_overhead_gb,
        estimated_vram_gb=estimated_vram_gb,
        vram_headroom_gb=sku.vram_gb - estimated_vram_gb,
        ple_host_ram_gb=ple_host_ram_gb,
        peak_host_ram_gb=peak_host_ram_gb,
        host_ram_headroom_gb=sku.host_ram_gb - peak_host_ram_gb,
        estimated_disk_gb=estimated_disk_gb,
        disk_headroom_gb=sku.disk_gb - estimated_disk_gb,
        ple_concat_spike_risk=ple_concat_spike_risk,
        recommended_backbone_precision=rec_backbone_precision,
        recommended_ple_device=rec_ple_device,
        recommended_ple_precision=rec_ple_precision,
        recommended_window_steps=rec_window_steps,
        warnings=tuple(warnings),
        recommendations=tuple(recommendations),
    )
