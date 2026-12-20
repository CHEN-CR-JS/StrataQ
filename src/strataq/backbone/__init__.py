"""Qwen4-35B-A3B backbone adapter, Layer-2 PLE offload, 3-state cache policy, and synthetic proxy.

Uses PEP 562 lazy attribute loading so importing `strataq.backbone` never eagerly imports
torch, transformers, accelerate, bitsandbytes, numpy, or safetensors.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from strataq.backbone.adapter import (
        DEFAULT_BNB_4BIT_SKIP_MODULES,
        FORBIDDEN_ATTN_IMPLEMENTATIONS,
        IGNORED_CHECKPOINT_KEY_PATTERNS,
        IGNORED_CHECKPOINT_KEY_PREFIXES,
        MIN_TRANSFORMERS_VERSION,
        PLE_NO_PLACEMENT_PARAM,
        BackboneAdapterError,
        BackboneHookPlan,
        HookAttachmentSpec,
        HookContractError,
        MemTHookController,
        MemTQwen4MoeForCausalLM,
        PretrainedLoadPlan,
        StrataQHookController,
        StrataQQwen4MoeForCausalLM,
        build_hook_plan,
        build_pretrained_load_plan,
        filter_text_only_state_dict_keys,
        has_accelerate,
        has_bitsandbytes,
        has_transformers,
        is_ignored_text_only_key,
        normalize_text_only_hf_config_dict,
        parse_version_tuple,
        require_transformers,
        strip_non_text_keys,
        validate_attn_implementation,
        validate_pre_oproj_input_shape,
        validate_self_attn_input_shape,
    )
    from strataq.backbone.cache_policy import (
        CONV_STATE_GDN_IDX,
        CONV_STATE_PLE_CONV_IDX,
        CONV_STATE_PLE_NGRAM_IDX,
        DEFAULT_COMPRESSED_STREAM_NAME,
        RECURRENT_STATE_GDN_IDX,
        CachePolicyError,
        CompressedAttentionCacheSlot,
        HybridCacheInspection,
        HybridCacheLayoutSpec,
        HybridCachePolicyController,
        LinearAttentionCacheSlot,
        LinearLayerCacheSpec,
        PurePythonHybridCache,
        QSALayerCacheSpec,
        build_hybrid_cache_layout,
        create_fresh_hybrid_cache,
        inspect_hybrid_cache,
        reset_cache_for_chunk,
        reset_hybrid_cache,
    )
    from strataq.backbone.ple_offload import (
        PLE_BYTES_PER_ELEM,
        PLE_MERGED_KEY_RE,
        PLE_NGRAM_PARAM_SUFFIX,
        PLE_SAFETENSORS_DTYPES,
        PLE_SHARD_KEY_RE,
        PLEOffloadError,
        PLEShardEntry,
        PLEShardLoadPlan,
        PLETableSpec,
        build_ple_device_map,
        compute_ple_layer_multipliers,
        compute_ple_shard_row_ranges,
        compute_ple_table_specs,
        find_consecutive_primes,
        get_no_placement_params,
        get_ple_zero_based_layer_indices,
        load_ple_index_map,
        plan_sharded_ple_load,
        prepare_ple_forward_kwargs,
        stream_load_ple_shards_into_tensor,
        stream_read_ple_shards_raw,
    )
    from strataq.backbone.synthetic import (
        SYNTHETIC_BACKBONE_REPO_ID,
        build_synthetic_qwen4_config,
        build_synthetic_qwen4_model,
        compute_default_mrope_section,
        to_hf_qwen4_text_config_dict,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # adapter.py
    "DEFAULT_BNB_4BIT_SKIP_MODULES": (
        "strataq.backbone.adapter",
        "DEFAULT_BNB_4BIT_SKIP_MODULES",
    ),
    "FORBIDDEN_ATTN_IMPLEMENTATIONS": (
        "strataq.backbone.adapter",
        "FORBIDDEN_ATTN_IMPLEMENTATIONS",
    ),
    "IGNORED_CHECKPOINT_KEY_PATTERNS": (
        "strataq.backbone.adapter",
        "IGNORED_CHECKPOINT_KEY_PATTERNS",
    ),
    "IGNORED_CHECKPOINT_KEY_PREFIXES": (
        "strataq.backbone.adapter",
        "IGNORED_CHECKPOINT_KEY_PREFIXES",
    ),
    "MIN_TRANSFORMERS_VERSION": ("strataq.backbone.adapter", "MIN_TRANSFORMERS_VERSION"),
    "PLE_NO_PLACEMENT_PARAM": ("strataq.backbone.adapter", "PLE_NO_PLACEMENT_PARAM"),
    "BackboneAdapterError": ("strataq.backbone.adapter", "BackboneAdapterError"),
    "BackboneHookPlan": ("strataq.backbone.adapter", "BackboneHookPlan"),
    "HookAttachmentSpec": ("strataq.backbone.adapter", "HookAttachmentSpec"),
    "HookContractError": ("strataq.backbone.adapter", "HookContractError"),
    "MemTHookController": ("strataq.backbone.adapter", "MemTHookController"),
    "MemTQwen4MoeForCausalLM": ("strataq.backbone.adapter", "MemTQwen4MoeForCausalLM"),
    "PretrainedLoadPlan": ("strataq.backbone.adapter", "PretrainedLoadPlan"),
    "StrataQHookController": ("strataq.backbone.adapter", "StrataQHookController"),
    "StrataQQwen4MoeForCausalLM": ("strataq.backbone.adapter", "StrataQQwen4MoeForCausalLM"),
    "build_hook_plan": ("strataq.backbone.adapter", "build_hook_plan"),
    "build_pretrained_load_plan": ("strataq.backbone.adapter", "build_pretrained_load_plan"),
    "filter_text_only_state_dict_keys": (
        "strataq.backbone.adapter",
        "filter_text_only_state_dict_keys",
    ),
    "has_accelerate": ("strataq.backbone.adapter", "has_accelerate"),
    "has_bitsandbytes": ("strataq.backbone.adapter", "has_bitsandbytes"),
    "has_transformers": ("strataq.backbone.adapter", "has_transformers"),
    "is_ignored_text_only_key": ("strataq.backbone.adapter", "is_ignored_text_only_key"),
    "normalize_text_only_hf_config_dict": (
        "strataq.backbone.adapter",
        "normalize_text_only_hf_config_dict",
    ),
    "parse_version_tuple": ("strataq.backbone.adapter", "parse_version_tuple"),
    "require_transformers": ("strataq.backbone.adapter", "require_transformers"),
    "strip_non_text_keys": ("strataq.backbone.adapter", "strip_non_text_keys"),
    "validate_attn_implementation": (
        "strataq.backbone.adapter",
        "validate_attn_implementation",
    ),
    "validate_pre_oproj_input_shape": (
        "strataq.backbone.adapter",
        "validate_pre_oproj_input_shape",
    ),
    "validate_self_attn_input_shape": (
        "strataq.backbone.adapter",
        "validate_self_attn_input_shape",
    ),
    # ple_offload.py
    "PLE_BYTES_PER_ELEM": ("strataq.backbone.ple_offload", "PLE_BYTES_PER_ELEM"),
    "PLE_MERGED_KEY_RE": ("strataq.backbone.ple_offload", "PLE_MERGED_KEY_RE"),
    "PLE_NGRAM_PARAM_SUFFIX": ("strataq.backbone.ple_offload", "PLE_NGRAM_PARAM_SUFFIX"),
    "PLE_SAFETENSORS_DTYPES": ("strataq.backbone.ple_offload", "PLE_SAFETENSORS_DTYPES"),
    "PLE_SHARD_KEY_RE": ("strataq.backbone.ple_offload", "PLE_SHARD_KEY_RE"),
    "PLEOffloadError": ("strataq.backbone.ple_offload", "PLEOffloadError"),
    "PLEShardEntry": ("strataq.backbone.ple_offload", "PLEShardEntry"),
    "PLEShardLoadPlan": ("strataq.backbone.ple_offload", "PLEShardLoadPlan"),
    "PLETableSpec": ("strataq.backbone.ple_offload", "PLETableSpec"),
    "build_ple_device_map": ("strataq.backbone.ple_offload", "build_ple_device_map"),
    "compute_ple_layer_multipliers": (
        "strataq.backbone.ple_offload",
        "compute_ple_layer_multipliers",
    ),
    "compute_ple_shard_row_ranges": (
        "strataq.backbone.ple_offload",
        "compute_ple_shard_row_ranges",
    ),
    "compute_ple_table_specs": ("strataq.backbone.ple_offload", "compute_ple_table_specs"),
    "find_consecutive_primes": ("strataq.backbone.ple_offload", "find_consecutive_primes"),
    "get_no_placement_params": ("strataq.backbone.ple_offload", "get_no_placement_params"),
    "get_ple_zero_based_layer_indices": (
        "strataq.backbone.ple_offload",
        "get_ple_zero_based_layer_indices",
    ),
    "load_ple_index_map": ("strataq.backbone.ple_offload", "load_ple_index_map"),
    "plan_sharded_ple_load": ("strataq.backbone.ple_offload", "plan_sharded_ple_load"),
    "prepare_ple_forward_kwargs": (
        "strataq.backbone.ple_offload",
        "prepare_ple_forward_kwargs",
    ),
    "stream_load_ple_shards_into_tensor": (
        "strataq.backbone.ple_offload",
        "stream_load_ple_shards_into_tensor",
    ),
    "stream_read_ple_shards_raw": (
        "strataq.backbone.ple_offload",
        "stream_read_ple_shards_raw",
    ),
    # cache_policy.py
    "CONV_STATE_GDN_IDX": ("strataq.backbone.cache_policy", "CONV_STATE_GDN_IDX"),
    "CONV_STATE_PLE_CONV_IDX": ("strataq.backbone.cache_policy", "CONV_STATE_PLE_CONV_IDX"),
    "CONV_STATE_PLE_NGRAM_IDX": ("strataq.backbone.cache_policy", "CONV_STATE_PLE_NGRAM_IDX"),
    "DEFAULT_COMPRESSED_STREAM_NAME": (
        "strataq.backbone.cache_policy",
        "DEFAULT_COMPRESSED_STREAM_NAME",
    ),
    "RECURRENT_STATE_GDN_IDX": ("strataq.backbone.cache_policy", "RECURRENT_STATE_GDN_IDX"),
    "CachePolicyError": ("strataq.backbone.cache_policy", "CachePolicyError"),
    "CompressedAttentionCacheSlot": (
        "strataq.backbone.cache_policy",
        "CompressedAttentionCacheSlot",
    ),
    "HybridCacheInspection": ("strataq.backbone.cache_policy", "HybridCacheInspection"),
    "HybridCacheLayoutSpec": ("strataq.backbone.cache_policy", "HybridCacheLayoutSpec"),
    "HybridCachePolicyController": (
        "strataq.backbone.cache_policy",
        "HybridCachePolicyController",
    ),
    "LinearAttentionCacheSlot": (
        "strataq.backbone.cache_policy",
        "LinearAttentionCacheSlot",
    ),
    "LinearLayerCacheSpec": ("strataq.backbone.cache_policy", "LinearLayerCacheSpec"),
    "PurePythonHybridCache": ("strataq.backbone.cache_policy", "PurePythonHybridCache"),
    "QSALayerCacheSpec": ("strataq.backbone.cache_policy", "QSALayerCacheSpec"),
    "build_hybrid_cache_layout": (
        "strataq.backbone.cache_policy",
        "build_hybrid_cache_layout",
    ),
    "create_fresh_hybrid_cache": (
        "strataq.backbone.cache_policy",
        "create_fresh_hybrid_cache",
    ),
    "inspect_hybrid_cache": ("strataq.backbone.cache_policy", "inspect_hybrid_cache"),
    "reset_cache_for_chunk": ("strataq.backbone.cache_policy", "reset_cache_for_chunk"),
    "reset_hybrid_cache": ("strataq.backbone.cache_policy", "reset_hybrid_cache"),
    # synthetic.py
    "SYNTHETIC_BACKBONE_REPO_ID": (
        "strataq.backbone.synthetic",
        "SYNTHETIC_BACKBONE_REPO_ID",
    ),
    "build_synthetic_qwen4_config": (
        "strataq.backbone.synthetic",
        "build_synthetic_qwen4_config",
    ),
    "build_synthetic_qwen4_model": (
        "strataq.backbone.synthetic",
        "build_synthetic_qwen4_model",
    ),
    "compute_default_mrope_section": (
        "strataq.backbone.synthetic",
        "compute_default_mrope_section",
    ),
    "to_hf_qwen4_text_config_dict": (
        "strataq.backbone.synthetic",
        "to_hf_qwen4_text_config_dict",
    ),
}

__all__ = [
    # adapter.py
    "DEFAULT_BNB_4BIT_SKIP_MODULES",
    "FORBIDDEN_ATTN_IMPLEMENTATIONS",
    "IGNORED_CHECKPOINT_KEY_PATTERNS",
    "IGNORED_CHECKPOINT_KEY_PREFIXES",
    "MIN_TRANSFORMERS_VERSION",
    "PLE_NO_PLACEMENT_PARAM",
    "BackboneAdapterError",
    "BackboneHookPlan",
    "HookAttachmentSpec",
    "HookContractError",
    "MemTHookController",
    "MemTQwen4MoeForCausalLM",
    "PretrainedLoadPlan",
    "StrataQHookController",
    "StrataQQwen4MoeForCausalLM",
    "build_hook_plan",
    "build_pretrained_load_plan",
    "filter_text_only_state_dict_keys",
    "has_accelerate",
    "has_bitsandbytes",
    "has_transformers",
    "is_ignored_text_only_key",
    "normalize_text_only_hf_config_dict",
    "parse_version_tuple",
    "require_transformers",
    "strip_non_text_keys",
    "validate_attn_implementation",
    "validate_pre_oproj_input_shape",
    "validate_self_attn_input_shape",
    # ple_offload.py
    "PLE_BYTES_PER_ELEM",
    "PLE_MERGED_KEY_RE",
    "PLE_NGRAM_PARAM_SUFFIX",
    "PLE_SAFETENSORS_DTYPES",
    "PLE_SHARD_KEY_RE",
    "PLEOffloadError",
    "PLEShardEntry",
    "PLEShardLoadPlan",
    "PLETableSpec",
    "build_ple_device_map",
    "compute_ple_layer_multipliers",
    "compute_ple_shard_row_ranges",
    "compute_ple_table_specs",
    "find_consecutive_primes",
    "get_no_placement_params",
    "get_ple_zero_based_layer_indices",
    "load_ple_index_map",
    "plan_sharded_ple_load",
    "prepare_ple_forward_kwargs",
    "stream_load_ple_shards_into_tensor",
    "stream_read_ple_shards_raw",
    # cache_policy.py
    "CONV_STATE_GDN_IDX",
    "CONV_STATE_PLE_CONV_IDX",
    "CONV_STATE_PLE_NGRAM_IDX",
    "DEFAULT_COMPRESSED_STREAM_NAME",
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
    # synthetic.py
    "SYNTHETIC_BACKBONE_REPO_ID",
    "build_synthetic_qwen4_config",
    "build_synthetic_qwen4_model",
    "compute_default_mrope_section",
    "to_hf_qwen4_text_config_dict",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(mod_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
