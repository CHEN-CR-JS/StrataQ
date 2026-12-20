"""Synthetic ~5M-parameter Qwen4MoeForCausalLM proxy factory with 100% architectural fidelity.

Clean-room MIT implementation producing a compact Qwen4 config matching
`configs/qwen4_tiny_synthetic_memt.json` verbatim (3:1 GDN+QSA, 4-stream Hyper-Connections,
Layer-2 PLE, 8-expert MoE, 3-state hybrid cache) for zero-CU unit and smoke verification.
Pure Python 3.11+ stdlib at import time; lazy PyTorch/transformers import only in model builder.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from strataq.backbone.adapter import (
    MIN_TRANSFORMERS_VERSION,
    MemTQwen4MoeForCausalLM,
    require_transformers,
    validate_attn_implementation,
)
from strataq.config import (
    ConfigValidationError,
    MemTConfig,
    MemTQwen4Config,
    Qwen4BackboneSpec,
)

__all__ = [
    "SYNTHETIC_BACKBONE_REPO_ID",
    "build_synthetic_qwen4_config",
    "build_synthetic_qwen4_model",
    "compute_default_mrope_section",
    "to_hf_qwen4_text_config_dict",
]

SYNTHETIC_BACKBONE_REPO_ID: Final[str] = "synthetic/qwen4-tiny-5m"


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def compute_default_mrope_section(rotary_dim: int) -> tuple[int, int, int]:
    """Split rotary_dim // 2 into 3 strictly positive balanced M-RoPE sections.

    Examples:
    - rotary_dim=16 -> (3, 3, 2) (synthetic 5M proxy default)
    - rotary_dim=64 -> (11, 11, 10) (canonical Qwen4-35B-A3B)
    """
    if not _is_strict_int(rotary_dim) or rotary_dim < 6 or (rotary_dim % 2) != 0:
        raise ConfigValidationError(
            f"rotary_dim must be an even integer >= 6 for 3-way M-RoPE split, got {rotary_dim!r}"
        )
    half = rotary_dim // 2
    q, rem = divmod(half, 3)
    return (q + (1 if rem >= 1 else 0), q + (1 if rem >= 2 else 0), q)


def build_synthetic_qwen4_config(
    *,
    vocab_size: int = 1024,
    hidden_size: int = 256,
    num_hidden_layers: int = 4,
    full_attention_interval: int = 4,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 64,
    linear_num_key_heads: int = 4,
    linear_num_value_heads: int = 8,
    linear_key_head_dim: int = 32,
    linear_value_head_dim: int = 32,
    linear_conv_kernel_dim: int = 4,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 128,
    shared_expert_intermediate_size: int = 128,
    hc_count: int = 4,
    hc_lowrank: int = 64,
    indexer_n_heads: int = 4,
    indexer_kv_heads: int = 1,
    indexer_head_dim: int = 64,
    indexer_budget: int = 32,
    indexer_compress_ratio: int = 4,
    ple_layer_ids: Sequence[int] = (2,),
    ple_embed_dim: int | None = None,
    ple_conv_kernel_size: int = 4,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 1024,
    make_ngram_vocab_size_divisible_by: int = 128,
    split_ngram_parts: int = 4,
    ple_seed: int = 1234,
    max_position_embeddings: int = 4096,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    mrope_section: Sequence[int] | None = None,
    mrope_interleaved: bool = True,
    rms_norm_eps: float = 1e-6,
    output_gate_type: str = "sigmoid",
    bos_token_id: int = 1,
    pad_token_id: int = 1,
    eos_token_id: Sequence[int] = (1, 2),
    attn_implementation: str = "sdpa",
    memory_layer_indices: Sequence[int] | None = None,
    gate_rank: int = 64,
    wy_tile_tokens: int = 64,
    chunk_tokens: int = 256,
    num_memory_experts: int = 1,
    window_steps: int = 1,
    backbone_precision: str = "bf16",
    ple_device: str = "cpu",
    ple_precision: str = "bf16",
    sharded_ple_loader: bool = True,
    strict: bool = True,
) -> MemTQwen4Config:
    """Build a validated synthetic ~5M-param Qwen4+MemT config matching qwen4_tiny_synthetic_memt.json."""
    validate_attn_implementation(attn_implementation)
    if not _is_strict_int(num_hidden_layers) or num_hidden_layers < 1:
        raise ConfigValidationError(
            f"num_hidden_layers must be a positive integer, got {num_hidden_layers!r}"
        )
    if not _is_strict_int(full_attention_interval) or full_attention_interval < 1:
        raise ConfigValidationError(
            f"full_attention_interval must be a positive integer, got {full_attention_interval!r}"
        )

    resolved_ple_embed_dim = hidden_size if ple_embed_dim is None else ple_embed_dim
    if mrope_section is None:
        rotary_dim = int(round(head_dim * partial_rotary_factor))
        resolved_mrope_section: tuple[int, ...] = compute_default_mrope_section(rotary_dim)
    else:
        resolved_mrope_section = tuple(int(x) for x in mrope_section)

    resolved_layer_types = tuple(
        "linear_attention"
        if (idx + 1) % full_attention_interval != 0
        else "indexed_attention"
        for idx in range(num_hidden_layers)
    )

    backbone = Qwen4BackboneSpec(
        model_type="qwen4_moe",
        text_model_type="qwen4_moe_text",
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        full_attention_interval=full_attention_interval,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=indexer_kv_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        backbone_gdn_output_gate_type=output_gate_type,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        ple_layer_ids=tuple(int(x) for x in ple_layer_ids),
        ple_embed_dim=resolved_ple_embed_dim,
        ple_conv_kernel_size=ple_conv_kernel_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=make_ngram_vocab_size_divisible_by,
        split_ngram_parts=split_ngram_parts,
        ple_seed=ple_seed,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        norm_topk_prob=True,
        router_aux_loss_coef=0.001,
        max_position_embeddings=max_position_embeddings,
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary_factor,
        mrope_section=resolved_mrope_section,
        mrope_interleaved=mrope_interleaved,
        rms_norm_eps=rms_norm_eps,
        hidden_act="silu",
        tie_word_embeddings=False,
        bos_token_id=bos_token_id,
        pad_token_id=pad_token_id,
        eos_token_id=tuple(int(x) for x in eos_token_id),
        attn_implementation=attn_implementation,
        layer_types=resolved_layer_types,
        quantization_method=None,
        quantization_block_size=None,
        mtp_num_hidden_layers=0,
    )

    resolved_mem_layers = (
        backbone.qsa_layer_indices
        if memory_layer_indices is None
        else tuple(int(x) for x in memory_layer_indices)
    )
    memt = MemTConfig(
        memory_layer_indices=resolved_mem_layers,
        num_heads=num_attention_heads,
        head_dim=head_dim,
        gate_rank=gate_rank,
        gdn_version="stable_gdn2",
        stable_gdn2_sqrt_erase_gate=True,
        output_gate_type="silu",
        output_gate_softcap_limit=2.0,
        wy_tile_tokens=wy_tile_tokens,
        chunk_tokens=chunk_tokens,
        num_memory_experts=num_memory_experts,
        linear_attention_state_policy="reset_per_chunk",
        half_life_min=2048.0,
        half_life_max=32768.0,
        window_steps=window_steps,
    )

    cfg = MemTQwen4Config(
        backbone=backbone,
        strataq=memt,
        model_type="strataq_qwen4_moe",
        architectures=("StrataQQwen4MoeForCausalLM",),
        backbone_repo_id=SYNTHETIC_BACKBONE_REPO_ID,
        backbone_precision=backbone_precision,
        ple_device=ple_device,
        ple_precision=ple_precision,
        sharded_ple_loader=sharded_ple_loader,
    )
    cfg.validate(strict=strict)
    return cfg


def to_hf_qwen4_text_config_dict(config: MemTQwen4Config | None = None) -> dict[str, Any]:
    """Emit a pure-Python dict ready for transformers.Qwen4MoeTextConfig(**d).

    Guarantees Python `list`s (not tuples) for `eos_token_id`, `ple_layer_ids`, `layer_types`,
    and `rope_parameters["mrope_section"]` plus `"rope_type": "default"`.
    """
    cfg = build_synthetic_qwen4_config() if config is None else config
    if not isinstance(cfg, MemTQwen4Config):
        raise ConfigValidationError(
            f"config must be MemTQwen4Config or None, got {type(cfg).__name__}"
        )
    cfg.validate(strict=False)
    attn_impl = validate_attn_implementation(cfg.backbone.attn_implementation)

    hf_dict = cfg.backbone.to_hf_text_config_dict()
    hf_dict["attn_implementation"] = attn_impl
    hf_dict["num_mtp_layers"] = cfg.backbone.mtp_num_hidden_layers
    hf_dict["eos_token_id"] = list(cfg.backbone.eos_token_id)
    hf_dict["ple_layer_ids"] = list(cfg.backbone.ple_layer_ids)
    hf_dict["layer_types"] = list(cfg.backbone.resolved_layer_types)

    rope_params = dict(hf_dict.get("rope_parameters", {}))
    rope_params["rope_type"] = "default"
    rope_params["mrope_section"] = list(cfg.backbone.mrope_section)
    hf_dict["rope_parameters"] = rope_params
    return hf_dict


def build_synthetic_qwen4_model(
    config: MemTQwen4Config | None = None,
    *,
    wrap_memt: bool = True,
    init_from_backbone: bool = True,
    seed: int = 42,
    dtype: Any = None,
    device: str | Any = "cpu",
    memory_dtype: Any = None,
    freeze_backbone: bool = True,
) -> Any:
    """Instantiate a full-mechanism synthetic ~5M Qwen4MoeForCausalLM (optionally MemT-wrapped)."""
    cfg = build_synthetic_qwen4_config() if config is None else config
    if not isinstance(cfg, MemTQwen4Config):
        raise ConfigValidationError(
            f"config must be MemTQwen4Config or None, got {type(cfg).__name__}"
        )
    cfg.validate(strict=False)

    from strataq.memory.gdn2 import require_torch

    t = require_torch()
    transformers = require_transformers(MIN_TRANSFORMERS_VERSION)
    t.manual_seed(int(seed))

    hf_dict = to_hf_qwen4_text_config_dict(cfg)
    hf_cfg = transformers.Qwen4MoeTextConfig(**hf_dict)
    hf_cfg._attn_implementation = cfg.backbone.attn_implementation

    backbone = transformers.Qwen4MoeForCausalLM(hf_cfg)
    move_kwargs: dict[str, Any] = {}
    if device is not None:
        move_kwargs["device"] = device
    if dtype is not None:
        move_kwargs["dtype"] = dtype
    if move_kwargs:
        backbone = backbone.to(**move_kwargs)

    if not wrap_memt:
        return backbone

    return MemTQwen4MoeForCausalLM.from_backbone_model(
        backbone=backbone,
        memt_config=cfg,
        init_from_backbone=init_from_backbone,
        init_seed=seed,
        memory_dtype=memory_dtype,
        memory_device=device,
        freeze_backbone=freeze_backbone,
    )
