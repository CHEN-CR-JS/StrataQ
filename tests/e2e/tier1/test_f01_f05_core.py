"""Tier 1 E2E tests: happy-path feature coverage for F1-F5 (Core & Memory Engine).

Derived strictly from ``PROJECT.md`` and ``TEST_INFRA.md``.
Zero top-level imports of ``strataq``, ``memt_qwen4``, ``torch``, ``transformers``,
``sglang``, ``numpy``, or ``safetensors`` are permitted in this module.
"""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import math
import re
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_EOS_TOKEN_IDS,
    CANONICAL_MEMORY_LAYERS,
    CANONICAL_MEMT_PARAMS,
    CANONICAL_STATE_BYTES_FP32,
    build_tiny_config_dict,
    extract_field,
    make_deterministic_state_tensors,
    read_safetensors_header,
    require_torch,
)

_VRAM_FIELDS = ("estimated_vram_gb", "vram_gb", "peak_vram_gb", "total_vram_gb", "required_vram_gb", "gpu_vram_required_gb")
_RAM_FIELDS = ("estimated_ram_gb", "host_ram_gb", "ram_gb", "peak_ram_gb", "required_ram_gb", "system_ram_gb", "peak_host_ram_gb")
_DISK_FIELDS = ("estimated_disk_gb", "disk_gb", "required_disk_gb", "storage_gb")
_FEASIBLE_FIELDS = ("feasible", "is_feasible", "fits", "can_run")
_WARNING_FIELDS = ("warnings", "notes", "hazards")


# --- Pure-Python opaque-box contract helpers (zero mocks, lazy imports) ---


def _make_canonical_config(**top_overrides: Any) -> Any:
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    return StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(), **top_overrides)


def _resolve_normalize_layer_types(cfg: Any, config_mod: Any) -> Callable[..., Any]:
    for owner in (cfg, type(cfg), config_mod):
        fn = getattr(owner, "normalize_layer_types", None)
        if callable(fn):
            return fn
    raise AssertionError("normalize_layer_types not found on StrataQConfig or config")


def _flatten_floats(data: Any) -> list[float]:
    if callable(getattr(data, "tolist", None)):
        data = data.tolist()
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return [float(data)]
    if isinstance(data, (list, tuple)):
        return [x for item in data for x in _flatten_floats(item)]
    raise TypeError(f"Unsupported numeric structure element: {type(data).__name__}")


def _max_abs_diff(a: Any, b: Any) -> float:
    fa, fb = _flatten_floats(a), _flatten_floats(b)
    assert len(fa) == len(fb), f"Length mismatch: {len(fa)} != {len(fb)}"
    return max((abs(x - y) for x, y in zip(fa, fb, strict=True)), default=0.0)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _logsigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))


def _eval_softcap_silu(fn: Callable[..., Any], val: float, tau: float = 2.0) -> float:
    calls = (lambda: fn(val, tau=tau), lambda: fn(val, tau), lambda: fn([val], tau=tau), lambda: fn([val], tau))
    last_exc: TypeError | None = None
    for call in calls:
        try:
            out = call()
            break
        except TypeError as exc:
            last_exc = exc
    else:
        assert last_exc is not None
        raise last_exc
    out = out.tolist() if callable(getattr(out, "tolist", None)) else out
    if isinstance(out, (list, tuple)):
        assert len(out) == 1
        return float(out[0])
    return float(out)


def _ref_gdn2_step(
    state: Sequence[Sequence[float]], k: Sequence[float], v: Sequence[float],
    erase_logits: float | Sequence[float], write_logits: float | Sequence[float], log_decay: float | Sequence[float],
) -> list[list[float]]:
    k_dim, v_dim = len(k), len(v)
    k_norm = math.sqrt(sum(x * x for x in k))
    k_hat = [x / k_norm for x in k]
    e_vec = [float(erase_logits)] * k_dim if isinstance(erase_logits, (int, float)) else [float(x) for x in erase_logits]
    w_vec = [float(write_logits)] * v_dim if isinstance(write_logits, (int, float)) else [float(x) for x in write_logits]
    d_vec = [float(log_decay)] * k_dim if isinstance(log_decay, (int, float)) else [float(x) for x in log_decay]
    u = [math.exp(0.5 * _logsigmoid(e_vec[i])) * k_hat[i] for i in range(k_dim)]
    w = [_sigmoid(w_vec[j]) for j in range(v_dim)]
    dm = [[math.exp(d_vec[i]) * state[i][j] for j in range(v_dim)] for i in range(k_dim)]
    return [
        [dm[i][j] - u[i] * sum(u[m] * dm[m][j] for m in range(k_dim)) + u[i] * (w[j] * v[j]) for j in range(v_dim)]
        for i in range(k_dim)
    ]


def _unwrap_state_matrix(out: Any) -> list[list[float]]:
    if isinstance(out, tuple) and out:
        first = out[0].tolist() if callable(getattr(out[0], "tolist", None)) else out[0]
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
            return [[float(x) for x in row] for row in first]
    mat = out.tolist() if callable(getattr(out, "tolist", None)) else out
    return [[float(x) for x in row] for row in mat]


def _call_gdn2_step(
    step_fn: Callable[..., Any], state: list[list[float]], k: list[float], v: list[float],
    erase_val: float, write_val: float, decay_val: float,
) -> tuple[list[list[float]], float | list[float], float | list[float], float | list[float]]:
    k_dim, v_dim = len(k), len(v)
    candidates: tuple[tuple[float | list[float], float | list[float], float | list[float]], ...] = (
        ([erase_val] * k_dim, [write_val] * v_dim, [decay_val] * k_dim),
        (erase_val, write_val, [decay_val] * k_dim),
        (erase_val, write_val, decay_val),
    )
    last_exc: TypeError | None = None
    for e_arg, w_arg, d_arg in candidates:
        try:
            return _unwrap_state_matrix(step_fn(copy.deepcopy(state), k, v, e_arg, w_arg, d_arg)), e_arg, w_arg, d_arg
        except TypeError as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _call_gdn2_chunk_wy(
    chunk_fn: Callable[..., Any], state: list[list[float]], ks: list[list[float]], vs: list[list[float]],
    e_s: list[float], w_s: list[float], d_s: list[float], **kwargs: Any,
) -> list[list[float]]:
    k_dim, v_dim = len(ks[0]), len(vs[0])
    e_2d, w_2d, d_2d = [[e] * k_dim for e in e_s], [[w] * v_dim for w in w_s], [[d] * k_dim for d in d_s]
    last_exc: TypeError | None = None
    for e_arg, w_arg, d_arg in ((e_2d, w_2d, d_2d), (list(e_s), list(w_s), d_2d), (list(e_s), list(w_s), list(d_s))):
        try:
            return _unwrap_state_matrix(chunk_fn(copy.deepcopy(state), ks, vs, e_arg, w_arg, d_arg, **kwargs))
        except TypeError as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


def _interpret_spectral_check(result: Any) -> bool:
    if isinstance(result, bool):
        return result
    if isinstance(result, (int, float)):
        return float(result) <= 1.0 + 1e-6
    if isinstance(result, tuple) and result:
        return result[0] if isinstance(result[0], bool) else float(result[0]) <= 1.0 + 1e-6
    is_stable = extract_field(result, "stable", "is_stable", "valid", "ok", "passed", default=None)
    if isinstance(is_stable, bool):
        return is_stable
    return float(extract_field(result, "spectral_norm", "norm", "max_singular_value", "bound")) <= 1.0 + 1e-6


def _call_unpack_fp32(unpack_fn: Callable[..., Any], shape: tuple[int, ...], raw_bytes: bytes) -> Any:
    params = list(inspect.signature(unpack_fn).parameters.values())
    if len(params) >= 2:
        first_name = params[0].name.lower()
        if any(tok in first_name for tok in ("byte", "data", "raw", "buf", "payload")):
            return unpack_fn(raw_bytes, shape)
        if "shape" in first_name:
            return unpack_fn(shape, raw_bytes)
    try:
        return unpack_fn(shape, raw_bytes)
    except TypeError:
        return unpack_fn(raw_bytes, shape)


def _accepts_arity(fn: Callable[..., Any], min_pos: int, min_total: int, *, is_method: bool = False) -> bool:
    pk = inspect.Parameter
    params = list(inspect.signature(fn).parameters.values())
    if is_method and params and params[0].name in ("self", "cls"):
        params = params[1:]
    has_vp = any(p.kind == pk.VAR_POSITIONAL for p in params)
    has_vk = any(p.kind == pk.VAR_KEYWORD for p in params)
    pos = sum(p.kind in (pk.POSITIONAL_ONLY, pk.POSITIONAL_OR_KEYWORD) for p in params)
    tot = pos + sum(p.kind == pk.KEYWORD_ONLY for p in params)
    return (has_vp or pos >= min_pos) and (has_vp or has_vk or tot >= min_total)


def _build_tiny_memt_cfg(
    hidden_size: int, num_heads: int, head_dim: int, gate_rank: int, layers: tuple[int, ...] = (3, 7)
) -> Any:
    from strataq.config import StrataQConfig

    lin_heads = max(2, min(num_heads, hidden_size // 2))
    lin_dim = max(2, hidden_size // lin_heads)
    rotary_dim = max(2, (int(head_dim * 0.25) // 2) * 2)
    partial_rotary_factor = min(1.0, rotary_dim / head_dim)
    if int(head_dim * partial_rotary_factor) < rotary_dim:
        partial_rotary_factor = math.nextafter(partial_rotary_factor, 1.0)
    indexer_head_dim = max(4, head_dim, rotary_dim)
    raw = build_tiny_config_dict(
        backbone={
            "hidden_size": hidden_size, "num_attention_heads": num_heads,
            "num_key_value_heads": min(2, num_heads), "head_dim": head_dim,
            "partial_rotary_factor": partial_rotary_factor,
            "indexer_head_dim": indexer_head_dim, "linear_num_key_heads": lin_heads,
            "linear_num_value_heads": lin_heads, "linear_key_head_dim": lin_dim,
            "linear_value_head_dim": lin_dim, "hc_lowrank": max(4, gate_rank),
            "moe_intermediate_size": hidden_size, "shared_expert_intermediate_size": hidden_size,
        },
        strataq={
            "memory_layer_indices": list(layers), "num_heads": num_heads,
            "head_dim": head_dim, "gate_rank": gate_rank, "wy_tile_tokens": 4, "chunk_tokens": 16,
        },
    )
    return StrataQConfig.from_dict(raw)


def _instantiate_tiny_memory_block(
    block_cls: type[Any], hidden_size: int, num_heads: int, head_dim: int, gate_rank: int
) -> Any:
    tiny_cfg = _build_tiny_memt_cfg(hidden_size, num_heads, head_dim, gate_rank)
    params = {k: v for k, v in inspect.signature(block_cls.__init__).parameters.items() if k != "self"}
    if {"hidden_size", "num_heads", "head_dim", "gate_rank"}.issubset(params):
        return block_cls(hidden_size=hidden_size, num_heads=num_heads, head_dim=head_dim, gate_rank=gate_rank)
    for cfg_kw in ("strataq_config", "memt_config", "config"):
        if cfg_kw in params:
            pair = (tiny_cfg.strataq, tiny_cfg) if "hidden_size" in params else (tiny_cfg, tiny_cfg.strataq)
            base_kw: dict[str, Any] = {"hidden_size": hidden_size} if "hidden_size" in params else {}
            try:
                return block_cls(**base_kw, **{cfg_kw: pair[0]})
            except (TypeError, AttributeError):
                return block_cls(**base_kw, **{cfg_kw: pair[1]})
    return block_cls(hidden_size, num_heads, head_dim, gate_rank)


# --- F1: Exact Qwen/Qwen4-35B-A3B & -FP8 Config Schema & Trap Guards (6 tests) ---


@pytest.mark.tier1
def test_f01_canonical_qwen4_spec_and_memt_defaults() -> None:
    """Verify every canonical Qwen4-35B-A3B and MemT-1.0 default from PROJECT.md."""
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    spec, memt = Qwen4BackboneSpec(), StrataQMemoryConfig()
    cfg = StrataQConfig(backbone=spec, strataq=memt)

    expected_backbone: dict[str, Any] = {
        "model_type": "qwen4_moe", "text_model_type": "qwen4_moe_text", "vocab_size": 248320,
        "hidden_size": 2048, "num_hidden_layers": 40, "full_attention_interval": 4,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
        "indexer_budget": 2048, "indexer_compress_ratio": 4,
        "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
        "backbone_gdn_output_gate_type": "sigmoid", "hc_count": 4, "hc_lowrank": 256,
        "ngram_vocab_size_base": 10_000_000, "split_ngram_parts": 128,
        "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "max_position_embeddings": 1048576, "attn_implementation": "sdpa",
    }
    for field, expected in expected_backbone.items():
        assert getattr(spec, field) == expected, f"backbone.{field} != {expected!r}"
    assert tuple(spec.ple_layer_ids) == (2,) and tuple(spec.eos_token_id) == CANONICAL_EOS_TOKEN_IDS
    assert math.isclose(spec.rope_theta, 10_000_000.0, rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(spec.partial_rotary_factor, 0.25, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(spec.rms_norm_eps, 1e-6, rel_tol=1e-9, abs_tol=0.0)

    expected_memt: dict[str, Any] = {
        "num_heads": 16, "head_dim": 256, "gate_rank": 256, "gdn_version": "stable_gdn2",
        "stable_gdn2_sqrt_erase_gate": True, "output_gate_type": "silu",
        "wy_tile_tokens": 64, "chunk_tokens": 2048, "num_memory_experts": 1,
        "linear_attention_state_policy": "reset_per_chunk", "window_steps": 1,
    }
    for field, expected in expected_memt.items():
        assert getattr(memt, field) == expected, f"memt.{field} != {expected!r}"
    assert tuple(memt.memory_layer_indices) == CANONICAL_MEMORY_LAYERS
    assert math.isclose(memt.output_gate_softcap_limit, 2.0, abs_tol=1e-9)
    assert math.isclose(memt.half_life_min, 2048.0, abs_tol=1e-9) and math.isclose(memt.half_life_max, 32768.0, abs_tol=1e-9)
    assert (cfg.model_type, tuple(cfg.architectures), cfg.backbone_precision) == ("strataq_qwen4_moe", ("StrataQQwen4MoeForCausalLM",), "bf16")
    assert (cfg.ple_device, cfg.ple_precision, cfg.sharded_ple_loader) == ("cpu", "bf16", True)


@pytest.mark.tier1
def test_f01_load_shipped_configs_bf16_fp8_tiny(configs_dir: Path) -> None:
    """Load and verify all three shipped JSON configs under ``configs/``."""
    from strataq.config import StrataQConfig

    paths = [configs_dir / f for f in ("qwen4_35b_a3b_strataq.json", "qwen4_35b_a3b_fp8_strataq.json", "qwen4_tiny_synthetic_strataq.json")]
    for path in paths:
        assert path.is_file(), f"Missing shipped config file: {path}"

    bf16 = StrataQConfig.from_json_file(paths[0])
    assert bf16.backbone_precision == "bf16" and bf16.backbone.attn_implementation == "sdpa"
    assert (bf16.backbone.num_hidden_layers, bf16.backbone.num_experts, bf16.backbone.num_experts_per_tok) == (40, 256, 8)
    assert (bf16.backbone.hc_count, bf16.backbone.hc_lowrank, bf16.backbone.indexer_head_dim) == (4, 256, 128)
    assert tuple(bf16.backbone.ple_layer_ids) == (2,) and tuple(bf16.backbone.eos_token_id) == CANONICAL_EOS_TOKEN_IDS
    assert (bf16.backbone.ngram_vocab_size_base, bf16.backbone.split_ngram_parts, bf16.backbone.max_position_embeddings) == (10_000_000, 128, 1048576)
    assert tuple(bf16.strataq.memory_layer_indices) == CANONICAL_MEMORY_LAYERS and isinstance(bf16.validate(), list)

    fp8 = StrataQConfig.from_json_file(paths[1])
    assert fp8.backbone_precision == "fp8" and fp8.ple_precision in ("fp8", "bf16")
    assert (fp8.backbone.num_hidden_layers, fp8.backbone.hidden_size, fp8.backbone.num_experts) == (40, 2048, 256)
    assert tuple(fp8.strataq.memory_layer_indices) == CANONICAL_MEMORY_LAYERS and isinstance(fp8.validate(), list)

    tiny = StrataQConfig.from_json_file(paths[2])
    assert tiny.backbone.hc_count == 4 and 2 in tuple(tiny.backbone.ple_layer_ids)
    assert 4 <= tiny.backbone.num_hidden_layers < 40 and tiny.backbone.num_hidden_layers % tiny.backbone.full_attention_interval == 0
    assert tiny.backbone.num_experts >= tiny.backbone.num_experts_per_tok >= 1 and len(tiny.strataq.memory_layer_indices) >= 1
    assert all(0 <= i < tiny.backbone.num_hidden_layers for i in tiny.strataq.memory_layer_indices)
    assert 0 < tiny.memory_param_count() < CANONICAL_MEMT_PARAMS and isinstance(tiny.validate(), list)


@pytest.mark.tier1
def test_f01_config_to_dict_from_dict_lossless_roundtrip() -> None:
    """Round-trip canonical BF16 and custom FP8 configs through JSON dicts."""
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    bf16_cfg = _make_canonical_config()
    fp8_cfg = StrataQConfig(
        backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(window_steps=4),
        backbone_precision="fp8", ple_precision="fp8", sharded_ple_loader=True,
    )
    top_fields = ("model_type", "backbone_precision", "ple_device", "ple_precision", "sharded_ple_loader")
    bb_fields = (
        "num_experts", "hc_count", "hc_lowrank", "indexer_head_dim", "ngram_vocab_size_base",
        "split_ngram_parts", "backbone_gdn_output_gate_type", "attn_implementation", "max_position_embeddings",
    )
    memt_fields = ("num_heads", "head_dim", "gate_rank", "output_gate_type", "window_steps")

    for orig in (bf16_cfg, fp8_cfg):
        reloaded = StrataQConfig.from_dict(json.loads(json.dumps(orig.to_dict())))
        assert tuple(reloaded.architectures) == tuple(orig.architectures)
        for f in top_fields:
            assert getattr(reloaded, f) == getattr(orig, f)
        for f in bb_fields:
            assert getattr(reloaded.backbone, f) == getattr(orig.backbone, f)
        assert tuple(reloaded.backbone.ple_layer_ids) == tuple(orig.backbone.ple_layer_ids)
        assert tuple(reloaded.backbone.eos_token_id) == tuple(orig.backbone.eos_token_id)
        for f in memt_fields:
            assert getattr(reloaded.strataq, f) == getattr(orig.strataq, f)
        assert tuple(reloaded.strataq.memory_layer_indices) == tuple(orig.strataq.memory_layer_indices)
        assert math.isclose(reloaded.strataq.output_gate_softcap_limit, orig.strataq.output_gate_softcap_limit, abs_tol=1e-9)
        assert math.isclose(reloaded.strataq.half_life_min, orig.strataq.half_life_min, abs_tol=1e-9)
        assert math.isclose(reloaded.strataq.half_life_max, orig.strataq.half_life_max, abs_tol=1e-9)
        assert reloaded.memory_param_count() == orig.memory_param_count()
        assert reloaded.state_bytes_fp32() == orig.state_bytes_fp32()


@pytest.mark.tier1
def test_f01_normalize_layer_types_full_and_indexed_attention() -> None:
    """Normalize ``full_attention``, ``indexed_attention``, and mixed 40-layer lists."""
    import strataq.config as config_mod

    cfg = _make_canonical_config()
    normalize = _resolve_normalize_layer_types(cfg, config_mod)

    qsa_set = set(CANONICAL_MEMORY_LAYERS)
    raw_full = ["full_attention" if i in qsa_set else "linear_attention" for i in range(40)]
    raw_indexed = ["indexed_attention" if i in qsa_set else "linear_attention" for i in range(40)]
    raw_mixed = [
        ("full_attention" if (i // 4) % 2 == 0 else "indexed_attention") if i in qsa_set else "linear_attention"
        for i in range(40)
    ]

    norm_full, norm_indexed, norm_mixed = tuple(normalize(raw_full)), tuple(normalize(raw_indexed)), tuple(normalize(raw_mixed))
    assert len(norm_full) == 40
    assert norm_full == norm_indexed == norm_mixed
    linear_entries = [norm_full[i] for i in range(40) if i not in qsa_set]
    qsa_entries = [norm_full[i] for i in CANONICAL_MEMORY_LAYERS]
    assert len(linear_entries) == 30 and all(e == "linear_attention" for e in linear_entries)
    assert len(qsa_entries) == 10 and len(set(qsa_entries)) == 1
    assert qsa_entries[0] in {"full_attention", "indexed_attention"}


@pytest.mark.tier1
def test_f01_validate_canonical_bf16_fp8_tiny_returns_warnings_without_error(configs_dir: Path) -> None:
    """Validate canonical BF16, FP8, tiny, and eager configs return ``list[str]``."""
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    candidates = [
        StrataQConfig.from_json_file(configs_dir / "qwen4_35b_a3b_strataq.json"),
        StrataQConfig.from_json_file(configs_dir / "qwen4_35b_a3b_fp8_strataq.json"),
        StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json"),
        StrataQConfig(backbone=Qwen4BackboneSpec(attn_implementation="eager"), strataq=StrataQMemoryConfig()),
    ]
    for cfg in candidates:
        warnings = cfg.validate()
        assert isinstance(warnings, list) and all(isinstance(msg, str) for msg in warnings)


@pytest.mark.tier1
def test_f01_output_gate_type_separation_and_softcap_limit(configs_dir: Path) -> None:
    """Enforce separation between backbone GDN ``sigmoid`` and MemT ``silu`` gates."""
    from strataq.config import StrataQConfig

    for filename in ("qwen4_35b_a3b_strataq.json", "qwen4_35b_a3b_fp8_strataq.json", "qwen4_tiny_synthetic_strataq.json"):
        cfg = StrataQConfig.from_json_file(configs_dir / filename)
        for instance in (cfg, StrataQConfig.from_dict(cfg.to_dict())):
            assert instance.backbone.backbone_gdn_output_gate_type == "sigmoid"
            assert instance.strataq.output_gate_type == "silu"
            assert instance.backbone.backbone_gdn_output_gate_type != instance.strataq.output_gate_type
            assert math.isclose(instance.strataq.output_gate_softcap_limit, 2.0, abs_tol=1e-9)


# --- F2: Colab GPU/RAM Resource Budget & SKU Auto-Planner (5 tests) ---


@pytest.mark.tier1
def test_f02_canonical_memory_param_count_and_fp32_state_bytes() -> None:
    """Verify exact 450,931,360 param count, 40 MiB FP32 state, and linear scaling."""
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    canonical = _make_canonical_config()
    per_layer_params, per_layer_state = 45_093_136, 1 * 16 * 256 * 256 * 4
    assert canonical.memory_param_count() == CANONICAL_MEMT_PARAMS == 10 * per_layer_params
    assert canonical.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32 == 40 * 1024 * 1024

    two_layer = StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(memory_layer_indices=(3, 7)))
    assert two_layer.memory_param_count() == 2 * per_layer_params
    assert two_layer.state_bytes_fp32() == 2 * per_layer_state


@pytest.mark.tier1
def test_f02_plan_colab_resources_all_skus_and_feasibility_monotonicity() -> None:
    """Verify resource planner outputs and GPU feasibility across all 6 Colab SKUs."""
    from strataq.config import plan_colab_resources

    bf16_cfg = _make_canonical_config()
    fp8_cfg = _make_canonical_config(backbone_precision="fp8", ple_precision="fp8", sharded_ple_loader=True)

    bf16_plans: dict[str, Any] = {}
    for sku in ("T4", "L4", "A100_40GB", "A100_80GB", "G4_96GB", "H100_80GB"):
        plan = plan_colab_resources(bf16_cfg, sku, mode="train")
        bf16_plans[sku] = plan
        feasible, vram_gb = extract_field(plan, *_FEASIBLE_FIELDS), float(extract_field(plan, *_VRAM_FIELDS))
        ram_gb, disk_gb = extract_field(plan, *_RAM_FIELDS, default=None), extract_field(plan, *_DISK_FIELDS, default=None)
        assert isinstance(feasible, bool) and math.isfinite(vram_gb) and vram_gb > 0.0
        if ram_gb is not None:
            assert math.isfinite(float(ram_gb)) and float(ram_gb) > 0.0
        if disk_gb is not None:
            assert math.isfinite(float(disk_gb)) and float(disk_gb) > 0.0
        assert isinstance(extract_field(plan, *_WARNING_FIELDS, default=[]), (list, tuple))

    assert extract_field(bf16_plans["T4"], *_FEASIBLE_FIELDS) is False
    assert extract_field(bf16_plans["L4"], *_FEASIBLE_FIELDS) is False
    assert extract_field(bf16_plans["G4_96GB"], *_FEASIBLE_FIELDS) is True
    for sku in ("A100_80GB", "H100_80GB", "G4_96GB"):
        assert extract_field(plan_colab_resources(fp8_cfg, sku, mode="train"), *_FEASIBLE_FIELDS) is True


@pytest.mark.tier1
def test_f02_plan_colab_resources_train_requires_more_vram_than_infer() -> None:
    """Training VRAM must exceed inference VRAM for both BF16/G4 and FP8/A100-80GB."""
    from strataq.config import plan_colab_resources

    bf16_cfg = _make_canonical_config()
    fp8_cfg = _make_canonical_config(backbone_precision="fp8", ple_precision="fp8")
    for cfg, sku in ((bf16_cfg, "G4_96GB"), (fp8_cfg, "A100_80GB")):
        train_vram = float(extract_field(plan_colab_resources(cfg, sku, mode="train"), *_VRAM_FIELDS))
        infer_vram = float(extract_field(plan_colab_resources(cfg, sku, mode="infer"), *_VRAM_FIELDS))
        assert train_vram > infer_vram > 0.0


@pytest.mark.tier1
def test_f02_plan_colab_resources_quantized_precision_reduces_vram() -> None:
    """Backbone quantization must strictly reduce VRAM: bf16 > fp8 > int4 > 0."""
    from strataq.config import plan_colab_resources

    bf16_cfg = _make_canonical_config(backbone_precision="bf16", ple_precision="bf16")
    fp8_cfg = _make_canonical_config(backbone_precision="fp8", ple_precision="fp8")
    int4_cfg = _make_canonical_config(backbone_precision="int4", ple_precision="fp8")
    for sku, mode in (("A100_80GB", "train"), ("A100_40GB", "infer")):
        p_bf16, p_fp8, p_int4 = (plan_colab_resources(c, sku, mode=mode) for c in (bf16_cfg, fp8_cfg, int4_cfg))
        v_bf16, v_fp8, v_int4 = (float(extract_field(p, *_VRAM_FIELDS)) for p in (p_bf16, p_fp8, p_int4))
        assert v_bf16 > v_fp8 > v_int4 > 0.0
        if sku == "A100_80GB":
            assert extract_field(p_fp8, *_FEASIBLE_FIELDS) is True and extract_field(p_int4, *_FEASIBLE_FIELDS) is True


@pytest.mark.tier1
def test_f02_tiny_synthetic_config_feasible_on_t4_for_zero_cu_smoke(configs_dir: Path) -> None:
    """Shipped tiny synthetic Qwen4 proxy config must fit easily on a 16 GB T4."""
    from strataq.config import StrataQConfig, plan_colab_resources

    tiny_cfg = StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    assert tiny_cfg.state_bytes_fp32() < CANONICAL_STATE_BYTES_FP32
    for mode in ("train", "infer"):
        plan = plan_colab_resources(tiny_cfg, "T4", mode=mode)
        assert extract_field(plan, *_FEASIBLE_FIELDS) is True and 0.0 < float(extract_field(plan, *_VRAM_FIELDS)) < 16.0


# --- F3: Core Stable GDN-2 Qwen4MemoryBlock (6 pure-Python + 1 torch = 7 tests) ---


@pytest.mark.tier1
def test_f03_l2norm_unit_norm_scale_invariance_and_direction() -> None:
    """Verify ``l2norm`` unit length, direction, scale invariance, and negation."""
    from strataq.memory.reference_math import l2norm

    y1, y_scaled, y_neg = list(l2norm([3.0, 4.0])), list(l2norm([30.0, 40.0])), list(l2norm([-3.0, -4.0]))
    y4 = list(l2norm([1.0, -2.0, 2.0, 0.0]))

    assert abs(math.sqrt(sum(v * v for v in y1)) - 1.0) <= 1e-5
    assert _max_abs_diff(y1, [0.6, 0.8]) <= 1e-5
    assert _max_abs_diff(y1, y_scaled) <= 1e-5
    assert _max_abs_diff(y_neg, [-0.6, -0.8]) <= 1e-5
    assert abs(math.sqrt(sum(v * v for v in y4)) - 1.0) <= 1e-5
    assert _max_abs_diff(y4, [1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0, 0.0]) <= 1e-5


@pytest.mark.tier1
def test_f03_softcap_silu_exact_formula_and_bounded_saturation() -> None:
    """Verify SoftCapSiLU exact smooth closed-form behavior and saturation bounds."""
    from strataq.memory.reference_math import softcap_silu

    xs = (-50.0, -2.0, -1.0, 0.0, 0.05, 0.5, 1.0, 2.0, 5.0, 20.0, 50.0)
    ys2 = {x: _eval_softcap_silu(softcap_silu, x, tau=2.0) for x in xs}
    ys4 = {x: _eval_softcap_silu(softcap_silu, x, tau=4.0) for x in xs}

    assert abs(ys2[0.0]) <= 1e-12 and ys2[-1.0] < 0.0 and abs(ys2[-50.0]) <= 1e-5
    assert 0.0 < ys2[0.5] < ys2[1.0] < ys2[2.0] < ys2[5.0] <= 2.0 + 1e-9
    assert abs(ys2[50.0] - 2.0) <= 1e-5 and abs(ys4[50.0] - 4.0) <= 1e-5
    assert all(abs(y) <= 2.0 + 1e-9 for y in ys2.values())
    assert all(abs(y) <= 4.0 + 1e-9 for y in ys4.values())
    assert abs(ys2[0.05] - (0.05 * _sigmoid(0.05))) <= 1e-3

    for tau, observed in ((2.0, ys2), (4.0, ys4)):
        err_a = max(abs(observed[x] - tau * math.tanh((x * _sigmoid(x)) / tau)) for x in xs)
        err_b = max(abs(observed[x] - tau * math.tanh(x / tau) * _sigmoid(x)) for x in xs)
        assert min(err_a, err_b) <= 1e-5, f"softcap_silu(tau={tau}) err_a={err_a:.3e}, err_b={err_b:.3e}"


@pytest.mark.tier1
def test_f03_rms_norm_gated_exact_numerical_and_scaling_properties() -> None:
    """Verify ``rms_norm_gated`` against exact formula, scale invariance, and gating."""
    from strataq.memory.reference_math import rms_norm_gated, softcap_silu

    r, g, weight = [1.0, -2.0, 0.5, 1.5], [0.25, -0.75, 1.5, 3.0], [1.0, 0.5, 2.0, 1.25]
    eps, tau = 1e-6, 2.0

    actual = list(rms_norm_gated(r, g, weight, eps, tau))
    rms = math.sqrt(sum(v * v for v in r) / len(r) + eps)
    expected = [(r[i] / rms) * weight[i] * _eval_softcap_silu(softcap_silu, g[i], tau) for i in range(4)]
    assert _max_abs_diff(actual, expected) <= 1e-5
    assert _max_abs_diff(list(rms_norm_gated([10.0 * v for v in r], g, weight, eps, tau)), actual) <= 1e-4
    assert _max_abs_diff(list(rms_norm_gated(r, g, [2.0 * w for w in weight], eps, tau)), [2.0 * v for v in actual]) <= 1e-5
    assert max(abs(v) for v in rms_norm_gated(r, [0.0] * 4, weight, eps, tau)) <= 1e-12


@pytest.mark.tier1
def test_f03_stable_gdn2_step_exact_recurrence_and_spectral_bound() -> None:
    """Verify single-step Stable GDN-2 recurrence oracle and spectral norm checker."""
    from strataq.memory.reference_math import l2norm, spectral_norm_bound_check, stable_gdn2_step

    state = [[0.10, -0.20, 0.30, -0.40], [0.50, 0.15, -0.25, 0.35], [-0.30, 0.45, 0.20, -0.10], [0.25, -0.35, 0.40, 0.05]]
    k, v, erase_val, write_val, decay_val = [1.0, -0.5, 0.25, 0.75], [0.5, 1.0, -1.5, 0.25], 0.4, -0.2, -0.05
    actual_state, actual_e, actual_w, actual_d = _call_gdn2_step(stable_gdn2_step, state, k, v, erase_val, write_val, decay_val)
    expected_state = _ref_gdn2_step(state, k, v, actual_e, actual_w, actual_d)
    assert len(actual_state) == 4 and all(len(row) == 4 for row in actual_state)
    assert all(math.isfinite(x) for x in _flatten_floats(actual_state))
    assert _max_abs_diff(actual_state, expected_state) <= 1e-5

    erase_sqrt = math.exp(0.5 * _logsigmoid(erase_val))
    u_valid = [erase_sqrt * ki for ki in l2norm(k)]
    assert _interpret_spectral_check(spectral_norm_bound_check(u_valid)) is True
    assert _interpret_spectral_check(spectral_norm_bound_check([2.0, 0.0, 0.0, 0.0])) is False


@pytest.mark.tier1
def test_f03_stable_gdn2_chunk_wy_matches_sequential_step_parity() -> None:
    """Chunked WY (2 full 64-token tiles) must match token-level GDN-2 within 1e-5."""
    from strataq.memory.reference_math import stable_gdn2_chunk_wy, stable_gdn2_step

    m0 = [[0.2, -0.1, 0.3, -0.2], [-0.3, 0.4, -0.1, 0.2], [0.1, 0.2, 0.5, -0.3], [-0.2, -0.3, 0.1, 0.4]]
    num_tokens = 128  # 2 full WY_TILE_TOKENS=64 tiles
    ks = [[math.sin(0.13 * (t + 1)), math.cos(0.091 * (t + 1)), math.sin(0.169 * (t + 1) + 0.5), math.cos(0.052 * (t + 1) - 0.3)] for t in range(num_tokens)]
    vs = [[math.cos(0.117 * (t + 1)), math.sin(0.143 * (t + 1)), -math.cos(0.065 * (t + 1)), math.sin(0.039 * (t + 1) + 0.2)] for t in range(num_tokens)]
    e_s = [-0.4 + 0.8 * math.sin(0.11 * t) for t in range(num_tokens)]
    w_s = [0.3 * math.cos(0.17 * t) for t in range(num_tokens)]
    d_s = [-0.02 - 0.03 * (1.0 + math.sin(0.09 * t)) for t in range(num_tokens)]

    m_seq, m_ref = copy.deepcopy(m0), copy.deepcopy(m0)
    for t in range(num_tokens):
        m_seq, ae, aw, ad = _call_gdn2_step(stable_gdn2_step, m_seq, ks[t], vs[t], e_s[t], w_s[t], d_s[t])
        m_ref = _ref_gdn2_step(m_ref, ks[t], vs[t], ae, aw, ad)

    m_wy = _call_gdn2_chunk_wy(stable_gdn2_chunk_wy, m0, ks, vs, e_s, w_s, d_s)
    assert all(math.isfinite(x) for x in _flatten_floats(m_wy))
    assert _max_abs_diff(m_wy, m0) > 1e-3
    assert _max_abs_diff(m_wy, m_seq) <= 1e-5
    assert _max_abs_diff(m_wy, m_ref) <= 1e-5

    sig_params = inspect.signature(stable_gdn2_chunk_wy).parameters
    tile_kw = next((n for n in ("wy_tile_tokens", "tile_tokens", "tile_size") if n in sig_params), None)
    if tile_kw is not None:
        m_seq_12, m_ref_12 = copy.deepcopy(m0), copy.deepcopy(m0)
        for t in range(12):
            m_seq_12, ae, aw, ad = _call_gdn2_step(stable_gdn2_step, m_seq_12, ks[t], vs[t], e_s[t], w_s[t], d_s[t])
            m_ref_12 = _ref_gdn2_step(m_ref_12, ks[t], vs[t], ae, aw, ad)
        m_wy_12 = _call_gdn2_chunk_wy(
            stable_gdn2_chunk_wy, m0, ks[:12], vs[:12], e_s[:12], w_s[:12], d_s[:12], **{tile_kw: 4}
        )
        assert _max_abs_diff(m_wy_12, m_seq_12) <= 1e-5
        assert _max_abs_diff(m_wy_12, m_ref_12) <= 1e-5


@pytest.mark.tier1
def test_f03_memory_read_snapshot_exact_formula_and_directional_recall() -> None:
    """Verify snapshot read formula, state immutability, and rank-1 recall fidelity."""
    from strataq.memory.reference_math import l2norm, memory_read_snapshot, rms_norm_gated

    state = [[0.4, -0.2, 0.7, -0.5], [-0.3, 0.8, -0.1, 0.2], [0.6, 0.1, -0.4, 0.9], [-0.5, 0.3, 0.2, -0.6]]
    state_copy = copy.deepcopy(state)
    q, g, w = [0.5, -1.0, 1.5, 0.25], [0.8, 1.2, -0.4, 2.0], [1.0, 0.75, 1.25, 1.5]

    actual = list(memory_read_snapshot(state, q, g, w, 1e-6, 2.0))
    q_unit = list(l2norm(q))
    raw_read = [sum(q_unit[i] * state[i][j] for i in range(4)) / math.sqrt(4.0) for j in range(4)]
    expected = list(rms_norm_gated(raw_read, g, w, 1e-6, 2.0))
    assert _max_abs_diff(actual, expected) <= 1e-5
    assert state == state_copy

    k_unit = list(l2norm([1.0, -2.0, 0.5, 1.5]))
    v_target = [1.0, -0.5, 2.0, -1.0]
    rank1_state = [[ki * vj for vj in v_target] for ki in k_unit]
    recalled = list(memory_read_snapshot(rank1_state, k_unit, [2.0] * 4, [1.0] * 4, 1e-6, 2.0))
    cos = sum(a * b for a, b in zip(recalled, v_target, strict=True)) / (
        math.sqrt(sum(a * a for a in recalled)) * math.sqrt(sum(b * b for b in v_target))
    )
    assert cos > 0.99


@pytest.mark.tier1
@pytest.mark.torch
def test_f03_torch_qwen4_memory_block_forward_read_commit_and_grad() -> None:
    """Verify PyTorch Qwen4MemoryBlock read/commit shapes, finiteness, and autograd."""
    torch = require_torch()
    from strataq.memory.block import Qwen4MemoryBlock

    torch.manual_seed(42)
    block = _instantiate_tiny_memory_block(Qwen4MemoryBlock, hidden_size=32, num_heads=2, head_dim=4, gate_rank=8)
    for attr in ("in_proj", "f_down", "g_down", "decay_scale_log", "decay_bias", "o_norm"):
        assert hasattr(block, attr), f"Missing contracted Qwen4MemoryBlock attr: {attr}"

    zero_state = torch.zeros(1, 2, 4, 4, dtype=torch.float32)
    x = torch.randn(1, 6, 32, dtype=torch.float32, requires_grad=True)

    zero_read = block.forward_read(x, zero_state)
    assert tuple(zero_read.shape) == (1, 6, 8) and zero_read.abs().max().item() <= 1e-6

    commit_out = block.forward_commit(x, zero_state)
    new_state = commit_out[0] if isinstance(commit_out, tuple) else commit_out
    assert tuple(new_state.shape) == (1, 2, 4, 4) and new_state.dtype == torch.float32
    assert torch.isfinite(new_state).all() and new_state.abs().sum().item() > 0.0

    readout = block.forward_read(x, new_state)
    assert tuple(readout.shape) == (1, 6, 8) and torch.isfinite(readout).all() and readout.abs().sum().item() > 0.0

    readout.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0.0
    grad_norm = sum(p.grad.abs().sum().item() for p in block.parameters() if p.grad is not None)
    assert math.isfinite(grad_norm) and grad_norm > 0.0


# --- F4: Appendix B.1-B.2 Memory Init & Adapter Serialization (3 CPU + 2 torch) ---


@pytest.mark.tier1
def test_f04_compute_decay_bias_init_log_uniform_half_life_bounds() -> None:
    """Verify Appendix B.2 decay_bias init maps to log-uniform [2048, 32768]."""
    from strataq.memory.reference_math import compute_decay_bias_init

    vals = _flatten_floats(compute_decay_bias_init(16, 256, half_life_min=2048.0, half_life_max=32768.0, seed=42))
    assert len(vals) == 16 * 256
    taus: list[float] = []
    for b in vals:
        assert math.isfinite(b) and b < 0.0
        tau_hat = math.log(2.0) / math.log1p(math.exp(b))
        assert 2048.0 * 0.99 <= tau_hat <= 32768.0 * 1.01
        taus.append(tau_hat)
    taus.sort()
    assert taus[-1] / taus[0] > 2.0
    assert 4000.0 <= taus[len(taus) // 2] <= 13500.0  # log-uniform median 8192 vs linear 17408


@pytest.mark.tier1
def test_f04_compute_decay_bias_init_seed_determinism() -> None:
    """Verify bit-for-bit seed determinism and custom half-life range support."""
    from strataq.memory.reference_math import compute_decay_bias_init

    assert compute_decay_bias_init(16, 256, 2048.0, 32768.0, seed=42) == compute_decay_bias_init(
        16, 256, 2048.0, 32768.0, seed=42
    )
    c1 = compute_decay_bias_init(4, 8, 100.0, 1000.0, seed=7)
    assert c1 == compute_decay_bias_init(4, 8, 100.0, 1000.0, seed=7)
    c_vals = _flatten_floats(c1)
    assert len(c_vals) == 32
    assert all(99.0 <= math.log(2.0) / math.log1p(math.exp(b)) <= 1010.0 for b in c_vals)


@pytest.mark.tier1
def test_f04_adapter_footprint_scaling_and_cpu_block_contract() -> None:
    """Verify BF16 adapter footprint scaling and CPU-side ``memory.block`` API contract."""
    import strataq.memory.block as block_mod
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    cfg = _make_canonical_config()
    bf16_bytes = cfg.memory_param_count() * 2
    assert bf16_bytes == 901_862_720 and bf16_bytes > cfg.state_bytes_fp32()

    five_layer = StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(memory_layer_indices=(3, 7, 11, 15, 19)))
    assert five_layer.memory_param_count() * 2 == 450_931_360 == bf16_bytes // 2
    low_rank = StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(gate_rank=128))
    assert 0 < low_rank.memory_param_count() * 2 < bf16_bytes

    block_cls = getattr(block_mod, "Qwen4MemoryBlock", None)
    assert isinstance(block_cls, type), "Qwen4MemoryBlock must be a class on memt_qwen4.memory.block"
    method_specs = (
        ("forward_read", 2, 2), ("forward_commit", 2, 3),
        ("init_from_qwen4_attention", 3, 4), ("parameter_groups", 0, 1),
    )
    for mname, min_pos, min_total in method_specs:
        method = getattr(block_cls, mname, None)
        assert callable(method), f"Missing callable Qwen4MemoryBlock.{mname}"
        assert _accepts_arity(method, min_pos, min_total, is_method=True), (
            f"Incompatible signature on Qwen4MemoryBlock.{mname}: {inspect.signature(method)}"
        )

    save_fn, load_fn = getattr(block_mod, "save_strataq_adapter", None), getattr(block_mod, "load_strataq_adapter", None)
    assert callable(save_fn) and _accepts_arity(save_fn, 3, 3), "save_strataq_adapter must accept >= 3 args"
    assert callable(load_fn) and _accepts_arity(load_fn, 2, 2), "load_strataq_adapter must accept >= 2 args"

    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError):
            _instantiate_tiny_memory_block(block_cls, 32, 2, 4, 8)


@pytest.mark.tier1
@pytest.mark.torch
def test_f04_torch_init_from_qwen4_attention_and_parameter_groups() -> None:
    """Verify Appendix B.1 Q/KV 2->16 init, zero f_down/scale, and wd=0 param groups."""
    torch = require_torch()
    from strataq.memory.block import Qwen4MemoryBlock

    torch.manual_seed(11)
    hidden_size, num_heads, head_dim, gate_rank = 32, 16, 4, 8
    d_mem = num_heads * head_dim  # 64
    block = _instantiate_tiny_memory_block(Qwen4MemoryBlock, hidden_size, num_heads, head_dim, gate_rank)

    q_proj = torch.randn(2 * d_mem, hidden_size) + 0.5
    k_proj = torch.randn(2 * head_dim, hidden_size) - 0.3
    v_proj = torch.randn(2 * head_dim, hidden_size) + 0.7
    block.init_from_qwen4_attention(q_proj, k_proj, v_proj, seed=42)

    in_w = block.in_proj.weight.detach()
    q_inter = q_proj.view(num_heads, 2, head_dim, hidden_size)[:, 0].reshape(d_mem, hidden_size)
    assert torch.allclose(in_w[:d_mem], q_proj[:d_mem], atol=1e-5) or torch.allclose(in_w[:d_mem], q_inter, atol=1e-5)

    k_inter = k_proj.view(2, head_dim, hidden_size).repeat_interleave(num_heads // 2, dim=0).reshape(d_mem, hidden_size)
    v_inter = v_proj.view(2, head_dim, hidden_size).repeat_interleave(num_heads // 2, dim=0).reshape(d_mem, hidden_size)
    assert torch.allclose(in_w[d_mem : 2 * d_mem], k_inter, atol=1e-5) or torch.allclose(
        in_w[d_mem : 2 * d_mem], k_proj.repeat(num_heads // 2, 1), atol=1e-5
    )
    assert torch.allclose(in_w[2 * d_mem : 3 * d_mem], v_inter, atol=1e-5) or torch.allclose(
        in_w[2 * d_mem : 3 * d_mem], v_proj.repeat(num_heads // 2, 1), atol=1e-5
    )

    assert all(p.detach().abs().max().item() == 0.0 for p in block.f_down.parameters())
    assert block.decay_scale_log.detach().abs().max().item() == 0.0
    g_params = [p.detach() for p in block.g_down.parameters()]
    assert g_params and all(torch.isfinite(p).all() for p in g_params)
    max_std = max(float(p.float().std(unbiased=False).item()) for p in g_params)
    assert 1e-5 < max_std < 0.05, f"Expected g_down std in (1e-5, 0.05) for N(0, 0.001^2), got {max_std}"
    assert all(
        2048.0 * 0.99 <= math.log(2.0) / math.log1p(math.exp(b)) <= 32768.0 * 1.01
        for b in block.decay_bias.detach().flatten().tolist()
    )

    groups = block.parameter_groups(weight_decay=0.01)
    seen_ids: list[int] = []
    wd_by_id: dict[int, float] = {}
    for group in groups:
        for p in group["params"]:
            seen_ids.append(id(p))
            wd_by_id[id(p)] = float(group["weight_decay"])
    assert len(seen_ids) == len(set(seen_ids)) and set(seen_ids) == {id(p) for p in block.parameters()}
    assert wd_by_id[id(block.decay_bias)] == 0.0 and wd_by_id[id(block.decay_scale_log)] == 0.0
    assert math.isclose(wd_by_id[id(block.in_proj.weight)], 0.01, abs_tol=1e-9)


@pytest.mark.tier1
@pytest.mark.torch
def test_f04_torch_save_and_load_strataq_adapter_roundtrip(tmp_path: Path) -> None:
    """Save and reload a 2-layer MemT adapter verifying exact key pattern and parity."""
    torch = require_torch()
    from strataq.memory.block import Qwen4MemoryBlock, load_strataq_adapter, save_strataq_adapter

    torch.manual_seed(101)
    b3 = _instantiate_tiny_memory_block(Qwen4MemoryBlock, 32, 2, 4, 8)
    b7 = _instantiate_tiny_memory_block(Qwen4MemoryBlock, 32, 2, 4, 8)
    with torch.no_grad():
        for idx, blk in ((3, b3), (7, b7)):
            for p_i, p in enumerate(blk.parameters()):
                p.copy_(torch.randn_like(p) * 0.1 + 0.01 * (idx + p_i + 1))

    tiny_cfg = _build_tiny_memt_cfg(32, 2, 4, 8, layers=(3, 7))
    adapter_path = tmp_path / "memt_block.safetensors"
    save_strataq_adapter({3: b3, 7: b7}, tiny_cfg, adapter_path)
    assert adapter_path.is_file() and adapter_path.stat().st_size > 0

    _, header, payload_len = read_safetensors_header(adapter_path)
    tensor_keys = [k for k in header if k != "__metadata__"]
    assert payload_len > 0 and len(tensor_keys) >= 12
    for k in tensor_keys:
        assert header[k]["dtype"] in {"BF16", "F32"}, f"Unexpected adapter dtype for {k!r}: {header[k]['dtype']!r}"
    for layer_idx in (3, 7):
        prefix = f"model.language_model.layers.{layer_idx}.self_attn.strataq."
        layer_keys = [k for k in tensor_keys if k.startswith(prefix)]
        assert layer_keys, f"No adapter keys found with prefix {prefix}"
        for pname in ("in_proj", "f_down", "g_down", "decay_scale_log", "decay_bias", "o_norm"):
            assert any(k == f"{prefix}{pname}" or k.startswith(f"{prefix}{pname}.") for k in layer_keys)

    f3 = _instantiate_tiny_memory_block(Qwen4MemoryBlock, 32, 2, 4, 8)
    f7 = _instantiate_tiny_memory_block(Qwen4MemoryBlock, 32, 2, 4, 8)
    with torch.no_grad():
        for blk in (f3, f7):
            for p in blk.parameters():
                p.zero_()

    load_strataq_adapter({3: f3, 7: f7}, adapter_path)
    for layer_idx, orig, loaded in ((3, b3, f3), (7, b7, f7)):
        prefix = f"model.language_model.layers.{layer_idx}.self_attn.strataq."
        orig_map, loaded_map = dict(orig.named_parameters()), dict(loaded.named_parameters())
        assert set(orig_map) == set(loaded_map)
        for name, orig_p in orig_map.items():
            full_key = f"{prefix}{name}"
            key = full_key if full_key in header else next(
                (k for k in tensor_keys if k == f"{prefix}{name.split('.')[0]}" or k.startswith(full_key)), ""
            )
            assert key in header, f"No saved safetensors tensor matched parameter {full_key!r}"
            orig_f = orig_p.detach().to(torch.bfloat16).float() if header[key]["dtype"] == "BF16" else orig_p.detach().float()
            assert torch.allclose(orig_f, loaded_map[name].detach().float(), atol=1e-6, rtol=0.0)


# --- F5: memt-memory-v1 .safetensors Snapshot Codec & Identity (5 tests) ---


@pytest.mark.tier1
def test_f05_snapshot_constants_and_identity_determinism_and_sensitivity() -> None:
    """Verify snapshot format constants, SHA-256 hex digest determinism & sensitivity."""
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec
    from strataq.snapshot import SNAPSHOT_CODEC, SNAPSHOT_FORMAT, compute_snapshot_identity

    assert (SNAPSHOT_FORMAT, SNAPSHOT_CODEC) == ("strataq-memory-v1", "qwen4-text-raw-v1")
    cfg = _make_canonical_config()
    id1 = compute_snapshot_identity(cfg, tokenizer_template_sha256="a" * 64)
    assert re.fullmatch(r"[0-9a-f]{64}", id1) is not None
    assert id1 == compute_snapshot_identity(cfg, tokenizer_template_sha256="a" * 64)
    assert compute_snapshot_identity(cfg, tokenizer_template_sha256="b" * 64) != id1

    cfg_layers = StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(memory_layer_indices=(3, 7)))
    assert compute_snapshot_identity(cfg_layers, tokenizer_template_sha256="a" * 64) != id1
    cfg_dim = StrataQConfig(backbone=Qwen4BackboneSpec(head_dim=128), strataq=StrataQMemoryConfig(head_dim=128))
    assert compute_snapshot_identity(cfg_dim, tokenizer_template_sha256="a" * 64) != id1


@pytest.mark.tier1
def test_f05_full_10_layer_fp32_snapshot_save_and_load_roundtrip(tmp_path: Path) -> None:
    """Save and reload a 10-layer FP32 snapshot verifying shapes, bytes, and meta."""
    import strataq.snapshot as snap

    identity = snap.compute_snapshot_identity(_make_canonical_config())
    states = make_deterministic_state_tensors(CANONICAL_MEMORY_LAYERS, num_heads=2, head_dim=4, seed=42)
    snap_path = tmp_path / "snap.safetensors"
    snap.save_memory_snapshot(snap_path, states, identity)
    loaded_states, meta = snap.load_memory_snapshot(snap_path, expected_identity=identity)

    assert set(loaded_states.keys()) == set(CANONICAL_MEMORY_LAYERS)
    for layer_idx in CANONICAL_MEMORY_LAYERS:
        shape, raw_bytes = loaded_states[layer_idx]
        assert tuple(shape) == (1, 2, 4, 4) and isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) == 128
    assert (meta["format"], meta["identity"], meta["codec"]) == (snap.SNAPSHOT_FORMAT, identity, snap.SNAPSHOT_CODEC)


@pytest.mark.tier1
def test_f05_empty_zero_memory_snapshot_roundtrip(tmp_path: Path) -> None:
    """Empty zero-memory snapshot must serialize and reload cleanly with 0 payload."""
    import strataq.snapshot as snap

    identity = snap.compute_snapshot_identity(_make_canonical_config())
    snap_path = tmp_path / "empty.safetensors"
    snap.save_memory_snapshot(snap_path, {}, identity)
    assert snap_path.is_file()

    loaded_states, meta = snap.load_memory_snapshot(snap_path, expected_identity=identity)
    assert loaded_states == {}
    assert (meta["format"], meta["identity"], meta["codec"]) == (snap.SNAPSHOT_FORMAT, identity, snap.SNAPSHOT_CODEC)
    _, header, payload_len = read_safetensors_header(snap_path)
    assert payload_len == 0 and header["__metadata__"]["format"] == snap.SNAPSHOT_FORMAT
    assert header["__metadata__"]["identity"] == identity


@pytest.mark.tier1
def test_f05_safetensors_binary_wire_header_layout_verification(tmp_path: Path) -> None:
    """Inspect raw binary framing, metadata, F32 dtypes, and non-overlapping spans."""
    import strataq.snapshot as snap

    identity = snap.compute_snapshot_identity(_make_canonical_config())
    states = make_deterministic_state_tensors((3, 7, 11), num_heads=2, head_dim=4, seed=9)
    snap_path = tmp_path / "wire.safetensors"
    snap.save_memory_snapshot(snap_path, states, identity)

    raw_file = snap_path.read_bytes()
    header_len, header, payload_len = read_safetensors_header(snap_path)
    assert struct.unpack("<Q", raw_file[:8])[0] == header_len
    assert len(raw_file) == 8 + header_len + payload_len and payload_len == 3 * 128
    meta = header["__metadata__"]
    assert (meta["format"], meta["identity"], meta["codec"]) == (snap.SNAPSHOT_FORMAT, identity, snap.SNAPSHOT_CODEC)

    tensor_keys = {k for k in header if k != "__metadata__"}
    assert tensor_keys == {"memory.3", "memory.7", "memory.11"}
    spans: list[tuple[int, int]] = []
    for key in sorted(tensor_keys):
        desc = header[key]
        assert desc["dtype"] == "F32" and desc["shape"] == [1, 2, 4, 4]
        start, end = desc["data_offsets"]
        assert end - start == 128 and 0 <= start < end <= payload_len
        spans.append((start, end))
    spans.sort()
    assert all(prev[1] <= curr[0] for prev, curr in zip(spans, spans[1:], strict=False))
    assert sum(end - start for start, end in spans) == payload_len


@pytest.mark.tier1
def test_f05_unpack_fp32_tensor_numerical_exactness(tmp_path: Path) -> None:
    """Verify ``unpack_fp32_tensor`` exactness across all 10 layers vs struct.unpack."""
    import strataq.snapshot as snap

    identity = snap.compute_snapshot_identity(_make_canonical_config())
    states = make_deterministic_state_tensors(CANONICAL_MEMORY_LAYERS, num_heads=2, head_dim=4, seed=123)
    states[3][0][0][0] = [0.0, -0.5, 0.25, -1.75]
    snap_path = tmp_path / "exact.safetensors"
    snap.save_memory_snapshot(snap_path, states, identity)
    loaded, _ = snap.load_memory_snapshot(snap_path, expected_identity=identity)

    total_checked = 0
    for layer_idx in CANONICAL_MEMORY_LAYERS:
        shape, raw_bytes = loaded[layer_idx]
        unpacked = _call_unpack_fp32(snap.unpack_fp32_tensor, tuple(shape), raw_bytes)
        if callable(getattr(unpacked, "tolist", None)):
            unpacked = unpacked.tolist()
        assert len(unpacked) == 1 and len(unpacked[0]) == 2
        assert all(len(mat) == 4 and all(len(row) == 4 for row in mat) for mat in unpacked[0])
        assert _max_abs_diff(unpacked, states[layer_idx]) <= 1e-6
        flat_unpacked = _flatten_floats(unpacked)
        assert flat_unpacked == list(struct.unpack("<32f", raw_bytes))
        total_checked += len(flat_unpacked)
    assert total_checked == 10 * 32
