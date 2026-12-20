"""Tier 2 E2E edges for F1-F5 (F1:6, F2:5, F3:6+1t, F4:4+2t, F5:6; zero heavy top-level imports)."""

from __future__ import annotations

import copy
import importlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_MEMORY_LAYERS,
    CANONICAL_MEMT_PARAMS,
    CANONICAL_STATE_BYTES_FP32,
    SRC_DIR,
    build_canonical_config_dict,
    build_tiny_config_dict,
    corrupt_safetensors_header_length,
    extract_field,
    make_deterministic_state_tensors,
    read_safetensors_header,
    require_torch,
    rewrite_safetensors_header,
    truncate_file,
)

# --- Pure-Python Shared Helpers & Independent Math Oracles (Stdlib Only) ---
_VRAM_GB_FIELDS = ("estimated_vram_gb", "vram_gb", "peak_vram_gb", "total_vram_gb", "required_vram_gb", "gpu_vram_gb", "vram_gib", "peak_vram_gib", "estimated_vram_gib")
_VRAM_BYTE_FIELDS = ("estimated_vram_bytes", "vram_bytes", "peak_vram_bytes", "total_vram_bytes")
_RAM_GB_FIELDS = ("estimated_host_ram_gb", "host_ram_gb", "peak_host_ram_gb", "ram_gb", "cpu_ram_gb", "estimated_ram_gb", "peak_ram_gb", "host_ram_gib", "ram_gib")
_RAM_BYTE_FIELDS = ("estimated_host_ram_bytes", "host_ram_bytes", "peak_host_ram_bytes", "ram_bytes")
_STATE_GB_FIELDS = ("memory_state_gb", "state_gb", "state_gib", "memory_state_gib")
_STATE_BYTE_FIELDS = ("memory_state_bytes", "state_bytes", "state_bytes_fp32")
_FEASIBLE_FIELDS = ("feasible", "is_feasible", "fits", "supported")
_WARNING_FIELDS = ("warnings", "warning_messages", "hazards")
_SPECTRAL_BOOL_FIELDS = ("passed", "ok", "valid", "stable", "within_bound", "is_non_expansive", "non_expansive", "is_stable", "is_valid", "bounded", "is_bounded", "is_contractive")
_SPECTRAL_NORM_FIELDS = ("spectral_norm", "erase_operator_norm", "operator_norm", "exact_step_operator_norm", "max_singular_value", "norm", "contraction_upper_bound")


def _validate_cfg(cfg: Any, *, strict_if_supported: bool = False) -> list[str]:
    res = cfg.validate(strict=True) if (strict_if_supported and "strict" in inspect.signature(cfg.validate).parameters) else cfg.validate()
    assert isinstance(res, list)
    return res


def _assert_configs_rejected(cases: Sequence[tuple[str, dict[str, Any]]], *, strict_if_supported: bool = False) -> None:
    from strataq.config import ConfigValidationError, StrataQConfig

    for label, payload in cases:
        with pytest.raises(ConfigValidationError) as exc_info:
            cfg = StrataQConfig.from_dict(payload)
            _validate_cfg(cfg, strict_if_supported=True) if strict_if_supported else cfg.validate()
        assert str(exc_info.value).strip(), f"Empty ConfigValidationError message for {label}"


def _as_finite_float(val: Any, label: str = "number") -> float:
    assert not isinstance(val, bool) and isinstance(val, (int, float)), f"Bad {label}: {val!r}"
    out = float(val)
    assert math.isfinite(out), f"Non-finite {label}: {out!r}"
    return out


def _extract_gb(plan: Any, gb_names: Sequence[str], byte_names: Sequence[str], *, required: bool = False) -> float | None:
    if (raw_gb := extract_field(plan, *gb_names, default=None)) is not None:
        return _as_finite_float(raw_gb, "GB estimate")
    if (raw_bytes := extract_field(plan, *byte_names, default=None)) is not None:
        return _as_finite_float(raw_bytes, "byte estimate") / float(1024**3)
    if required:
        raise AssertionError(f"Missing fields {tuple(gb_names) + tuple(byte_names)!r} on {plan!r}")
    return None


def _extract_feasible(plan: Any) -> bool:
    val = extract_field(plan, *_FEASIBLE_FIELDS)
    assert isinstance(val, bool)
    return val


def _extract_warnings(plan: Any) -> list[str]:
    raw = extract_field(plan, *_WARNING_FIELDS, default=())
    assert isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))
    items = list(raw)
    assert all(isinstance(item, str) for item in items)
    return items


def _oracle_logsigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))


def _oracle_sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else (ex := math.exp(x)) / (1.0 + ex)


def _oracle_softplus(x: float) -> float:
    return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))


def _oracle_softcap_silu(x: float, tau: float = 2.0) -> float:
    return tau * math.tanh((x * _oracle_sigmoid(x)) / tau)


def _oracle_l2norm(vec: Sequence[float], eps: float = 1e-12) -> list[float]:
    norm = math.hypot(*vec)
    return [0.0] * len(vec) if norm == 0.0 else [float(v) / max(norm, eps) for v in vec]


def _oracle_gdn2_step(
    state: Sequence[Sequence[float]], k: Sequence[float], v: Sequence[float],
    erase_logit: float, write_logit: float, log_decay_vec: Sequence[float],
) -> list[list[float]]:
    rows, cols = len(state), len(state[0])
    u = [math.exp(0.5 * _oracle_logsigmoid(erase_logit)) * ki for ki in _oracle_l2norm(k)]
    w = _oracle_sigmoid(write_logit)
    dm = [[math.exp(log_decay_vec[r]) * state[r][c] for c in range(cols)] for r in range(rows)]
    proj = [sum(u[r] * dm[r][c] for r in range(rows)) for c in range(cols)]
    return [[dm[r][c] + u[r] * (w * v[c] - proj[c]) for c in range(cols)] for r in range(rows)]


def _oracle_memory_read_snapshot(
    state: Sequence[Sequence[float]], q: Sequence[float], g: Sequence[float],
    o_norm_weight: Sequence[float], eps: float = 1e-6, tau: float = 2.0,
) -> list[float]:
    rows, cols = len(q), len(state[0])
    scale = 1.0 / math.sqrt(float(rows))
    read_vec = [sum(q[r] * state[r][c] for r in range(rows)) * scale for c in range(cols)]
    inv_rms = 1.0 / math.sqrt(sum(x * x for x in read_vec) / float(cols) + eps)
    return [(read_vec[c] * inv_rms) * o_norm_weight[c] * _oracle_softcap_silu(g[c], tau) for c in range(cols)]


def _theoretical_decay_bias(tau_half: float) -> float:
    return math.log(math.expm1(math.log(2.0) / tau_half))


def _max_abs_diff_2d(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    assert len(a) == len(b)
    return max(abs(float(x) - float(y)) for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))


def _unwrap_1d_vector(obj: Any, expected_len: int) -> list[float]:
    cur = obj[0] if (isinstance(obj, tuple) and obj and (hasattr(obj[0], "tolist") or isinstance(obj[0], (list, tuple)))) else obj
    cur = cur.tolist() if hasattr(cur, "tolist") else cur
    while isinstance(cur, (list, tuple)) and len(cur) == 1 and isinstance(cur[0], (list, tuple)):
        cur = cur[0]
    assert isinstance(cur, (list, tuple)) and len(cur) == expected_len
    return [_as_finite_float(val, "vector element") for val in cur]


def _unwrap_2d_matrix(obj: Any, rows: int, cols: int) -> list[list[float]]:
    cur = obj[0] if (isinstance(obj, tuple) and obj and (hasattr(obj[0], "tolist") or (isinstance(obj[0], (list, tuple)) and obj[0] and isinstance(obj[0][0], (list, tuple))))) else obj
    cur = cur.tolist() if hasattr(cur, "tolist") else cur
    while isinstance(cur, (list, tuple)) and len(cur) == 1 and isinstance(cur[0], (list, tuple)) and cur[0] and isinstance(cur[0][0], (list, tuple)):
        cur = cur[0]
    assert isinstance(cur, (list, tuple)) and len(cur) == rows
    out: list[list[float]] = []
    for row in cur:
        assert isinstance(row, (list, tuple)) and len(row) == cols
        out.append([_as_finite_float(v, "matrix element") for v in row])
    return out


def _try_layouts(fn: Callable[..., Any], candidates: Sequence[tuple[tuple[Any, ...], dict[str, Any]]], post: Callable[[Any], Any]) -> Any:
    """Probe equivalent rank/broadcast layouts for one positive-oracle math callable; never suppresses all-fail."""
    last_exc: Exception | None = None
    for args, kwargs in candidates:
        try:
            raw = fn(*copy.deepcopy(args), **kwargs)
        except (TypeError, IndexError, ValueError) as exc:
            last_exc = exc
            continue
        return post(raw)
    raise TypeError(f"Could not invoke {fn.__name__} with compatible layout") from last_exc


def _call_gdn2_step(
    fn: Callable[..., Any], state_kv: Sequence[Sequence[float]], k: Sequence[float],
    v: Sequence[float], erase_logit: float, write_logit: float, decay_val: float,
) -> list[list[float]]:
    rows, cols = len(state_kv), len(state_kv[0])
    d_vec, kl, vl, e_vec, w_vec = [decay_val] * rows, list(k), list(v), [erase_logit] * rows, [write_logit] * cols
    cands = [
        ((state_kv, kl, vl, erase_logit, write_logit, d_vec), {}),
        ((state_kv, kl, vl, e_vec, w_vec, d_vec), {}),
        ((state_kv, kl, vl, [erase_logit], [write_logit], d_vec), {}),
        ((state_kv, kl, vl, erase_logit, write_logit, decay_val), {}),
        ((state_kv, kl, vl, e_vec, w_vec, decay_val), {}),
        (([state_kv], [kl], [vl], [erase_logit], [write_logit], [d_vec]), {}),
        (([state_kv], [kl], [vl], [e_vec], [w_vec], [d_vec]), {}),
        (([[state_kv]], [[kl]], [[vl]], [[erase_logit]], [[write_logit]], [[d_vec]]), {}),
    ]
    return _try_layouts(fn, cands, lambda raw: _unwrap_2d_matrix(raw, rows, cols))


def _call_chunk_wy(
    fn: Callable[..., Any], state_kv: Sequence[Sequence[float]], ks: Sequence[Sequence[float]],
    vs: Sequence[Sequence[float]], erase_seq: Sequence[float], write_seq: Sequence[float],
    decay_vals: Sequence[float], tile_size: int,
) -> list[list[float]]:
    rows, cols = len(state_kv), len(state_kv[0])
    params = inspect.signature(fn).parameters
    tile_kw = next(
        ({kw: tile_size} for kw in ("wy_tile_tokens", "tile_tokens", "tile_size", "block_size", "chunk_size") if kw in params),
        {},
    )
    d_mat, e_seq, w_seq = [[d] * rows for d in decay_vals], list(erase_seq), list(write_seq)
    e_mat, w_mat = [[e] * rows for e in e_seq], [[w] * cols for w in w_seq]
    cands = [
        ((state_kv, ks, vs, e_seq, w_seq, d_mat), tile_kw),
        ((state_kv, ks, vs, e_mat, w_mat, d_mat), tile_kw),
        ((state_kv, ks, vs, [[e] for e in e_seq], [[w] for w in w_seq], d_mat), tile_kw),
        ((state_kv, ks, vs, e_seq, w_seq, list(decay_vals)), tile_kw),
        ((state_kv, ks, vs, e_mat, w_mat, list(decay_vals)), tile_kw),
        (([state_kv], [ks], [vs], [e_seq], [w_seq], [d_mat]), tile_kw),
        (([state_kv], [ks], [vs], [e_mat], [w_mat], [d_mat]), tile_kw),
        (([[state_kv]], [[ks]], [[vs]], [[e_seq]], [[w_seq]], [[d_mat]]), tile_kw),
    ]
    return _try_layouts(fn, cands, lambda raw: _unwrap_2d_matrix(raw, rows, cols))


def _call_softcap_silu(fn: Callable[..., Any], x: float, tau: float) -> float:
    params = inspect.signature(fn).parameters
    kw_name = next((k for k in ("tau", "limit", "softcap_limit", "output_gate_softcap_limit") if k in params), None)
    kw = {kw_name: tau} if kw_name else {}
    try:
        raw = fn(x, **kw) if kw else fn(x, tau)
    except TypeError:
        raw = fn([x], **kw) if kw else fn([x], tau)
        return _unwrap_1d_vector(raw, 1)[0]
    return _unwrap_1d_vector(raw, 1)[0] if isinstance(raw, (list, tuple)) else _as_finite_float(raw, "silu")


def _call_memory_read_snapshot(
    fn: Callable[..., Any], state_kv: Sequence[Sequence[float]], q: Sequence[float],
    g: Sequence[float], o_norm_weight: Sequence[float], eps: float = 1e-6, tau: float = 2.0,
) -> list[float]:
    cols = len(state_kv[0])
    params = inspect.signature(fn).parameters
    opt_kw = {
        **next(({k: eps} for k in ("eps", "rms_norm_eps") if k in params), {}),
        **next(({k: tau} for k in ("tau", "softcap_limit", "output_gate_softcap_limit") if k in params), {}),
    }
    ql, gl, wl = list(q), list(g), list(o_norm_weight)
    cands = [
        ((state_kv, ql, gl, wl, eps, tau), {}),
        ((state_kv, ql, gl, wl), opt_kw),
        (([state_kv], [ql], [gl], wl, eps, tau), {}),
        (([state_kv], [ql], [gl], wl), opt_kw),
        (([state_kv], [ql], [gl], [wl]), opt_kw),
        (([[state_kv]], [[ql]], [[gl]], wl, eps, tau), {}),
    ]
    return _try_layouts(fn, cands, lambda raw: _unwrap_1d_vector(raw, cols))


def _parse_spectral_check(result: Any) -> tuple[bool, float | None]:
    if isinstance(result, bool):
        return result, None
    if isinstance(result, (int, float)):
        val = _as_finite_float(result, "spectral norm")
        return val <= 1.0 + 1e-6, val
    if result is not None and not isinstance(result, (str, bytes)):
        passed = extract_field(result, *_SPECTRAL_BOOL_FIELDS, default=None)
        norm = extract_field(result, *_SPECTRAL_NORM_FIELDS, default=None)
        nval = _as_finite_float(norm, "spectral norm") if norm is not None else None
        if passed is not None:
            assert isinstance(passed, bool)
            return passed, nval
        if nval is not None:
            return nval <= 1.0 + 1e-6, nval
    if isinstance(result, tuple) and len(result) >= 2:
        a, b = result[0], result[1]
        if isinstance(a, bool) and not isinstance(b, bool) and isinstance(b, (int, float)):
            return a, _as_finite_float(b, "spectral norm")
        if isinstance(b, bool) and not isinstance(a, bool) and isinstance(a, (int, float)):
            return b, _as_finite_float(a, "spectral norm")
    raise AssertionError(f"Unrecognized spectral_norm_bound_check return: {result!r}")


def _flatten_decay_bias(raw: Any, heads: int, head_dim: int) -> list[float]:
    raw = raw.tolist() if hasattr(raw, "tolist") else raw
    assert isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))
    flat: list[float] = []
    if len(raw) == heads and raw and isinstance(raw[0], Sequence) and not isinstance(raw[0], (str, bytes)):
        for row in raw:
            assert isinstance(row, Sequence) and len(row) == head_dim
            flat.extend(_as_finite_float(v, "decay_bias") for v in row)
    else:
        stack: list[Any] = [raw]
        while stack:
            item = stack.pop()
            if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                stack.extend(reversed(item))
            else:
                flat.append(_as_finite_float(item, "decay_bias"))
    assert len(flat) == heads * head_dim
    return flat


def _instantiate_memory_block(block_cls: type[Any], cfg: Any) -> Any:
    """Unified constructor for Qwen4MemoryBlock; catches strictly (TypeError, AttributeError)."""
    params = [p for n, p in inspect.signature(block_cls.__init__).parameters.items() if n != "self"]
    kk = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    p_by_name = {p.name: p for p in params if p.kind in kk}
    acc, req = set(p_by_name), {n for n, p in p_by_name.items() if p.default is inspect.Parameter.empty}
    varargs_only = not acc and (not params or any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params))
    dims = {
        "hidden_size": cfg.backbone.hidden_size, "num_heads": cfg.strataq.num_heads, "head_dim": cfg.strataq.head_dim,
        "gate_rank": cfg.strataq.gate_rank, "output_gate_softcap_limit": cfg.strataq.output_gate_softcap_limit,
        "softcap_limit": cfg.strataq.output_gate_softcap_limit, "tau": cfg.strataq.output_gate_softcap_limit,
        "wy_tile_tokens": cfg.strataq.wy_tile_tokens, "rms_norm_eps": cfg.backbone.rms_norm_eps,
        "eps": cfg.backbone.rms_norm_eps, "num_memory_experts": cfg.strataq.num_memory_experts,
        "stable_gdn2_sqrt_erase_gate": cfg.strataq.stable_gdn2_sqrt_erase_gate,
    }
    filt = {k: v for k, v in dims.items() if k in acc}
    hf = {k: v for k, v in filt.items() if k in req or isinstance(p_by_name[k].default, (int, float, bool))}
    hf_h = {**hf, "hidden_size": cfg.backbone.hidden_size} if "hidden_size" in acc else hf
    cfg_ann = str(p_by_name["config"].annotation).lower() if "config" in p_by_name else ""
    bk, mc = next((k for k in ("backbone", "backbone_spec", "backbone_config") if k in acc), None), next((k for k in ("memt_config", "memt") if k in acc), None)
    cands: list[tuple[tuple[Any, ...], dict[str, Any]]] = ([((), {})] if not params else [((cfg,), {})]) if varargs_only else ([((), {"config": cfg}), ((), {})] if all(p.kind is inspect.Parameter.VAR_KEYWORD for p in params) else [])
    if not varargs_only:
        if filt and req.issubset(filt) and not ({"memt_config", "config"} & acc):
            cands.append(((), filt))
        if not (bk and mc):
            cfg_order = (cfg, cfg.strataq) if ("memtqwen4" in cfg_ann or ("hidden_size" not in acc and "memtconfig" not in cfg_ann)) else (cfg.strataq, cfg)
            if "config" in acc and cfg_order[0] is cfg:
                cands.extend(((), {**(hf if c is cfg else hf_h), "config": c}) for c in cfg_order)
            if "memt_config" in acc:
                cands.append(((), {**hf_h, "memt_config": cfg.strataq}))
            if "config" in acc and cfg_order[0] is not cfg:
                cands.extend(((), {**(hf if c is cfg else hf_h), "config": c}) for c in cfg_order)
        if bk and mc:
            cands.append(((), {**hf, bk: cfg.backbone, mc: cfg.strataq}))
        cands.append(((cfg,), {}))
    cands.extend(([((), filt)] if filt and ((), filt) not in cands else []) + [((cfg.backbone, cfg.strataq), {}), ((cfg.strataq,), {"hidden_size": cfg.backbone.hidden_size}), ((cfg.strataq,), {})])
    last_exc: Exception | None = None
    for args, kwargs in cands:
        try:
            return block_cls(*args, **kwargs)
        except (TypeError, AttributeError) as exc:
            last_exc = exc
    raise TypeError(f"Could not instantiate {block_cls.__name__} with {cfg!r}") from last_exc


def _save_valid_tiny_snapshot(
    path: Path, layers: Sequence[int] = (3, 7), num_heads: int = 2, head_dim: int = 4, seed: int = 42
) -> tuple[Any, str, dict[int, list[Any]]]:
    from strataq.config import StrataQConfig
    from strataq.snapshot import SnapshotError, compute_snapshot_identity, save_memory_snapshot

    assert issubclass(SnapshotError, Exception) and SnapshotError is not Exception
    cfg = StrataQConfig.from_dict(build_tiny_config_dict())
    identity = compute_snapshot_identity(cfg, tokenizer_template_sha256="a" * 64)
    states = make_deterministic_state_tensors(layers, num_heads=num_heads, head_dim=head_dim, seed=seed)
    save_memory_snapshot(path, states, identity)
    return cfg, identity, states


# --- Feature F1: Exact Qwen/Qwen4-35B-A3B & -FP8 Config Schema & Trap Guards ---


@pytest.mark.tier2
def test_f01_rejects_transformers_qwen4_class_default_traps() -> None:
    """All 7 Qwen4MoeTextConfig transformers class-default traps MUST be rejected."""
    from strataq.config import StrataQConfig

    control = StrataQConfig.from_dict(build_canonical_config_dict())
    _validate_cfg(control, strict_if_supported=False)
    _validate_cfg(control, strict_if_supported=True)

    traps: list[tuple[str, dict[str, Any]]] = [
        ("num_experts=512", {"num_experts": 512}), ("num_experts_per_tok=10", {"num_experts_per_tok": 10}),
        ("hc_lowrank=320", {"hc_lowrank": 320}), ("indexer_head_dim=256", {"indexer_head_dim": 256}),
        ("ngram_vocab_size_base=20M", {"ngram_vocab_size_base": 20_000_000}),
        ("split_ngram_parts=512", {"split_ngram_parts": 512}), ("ple_layer_ids=[]", {"ple_layer_ids": []}),
    ]
    combined = {k: v for _, ov in traps for k, v in ov.items()}
    _assert_configs_rejected([(lbl, build_canonical_config_dict(backbone=ov)) for lbl, ov in [*traps, ("all_7", combined)]], strict_if_supported=True)


@pytest.mark.tier2
def test_f01_rejects_flash_attention_2_and_unsupported_attn_impl() -> None:
    """flash_attention_2 and unknown attention backends MUST be rejected on all scales."""
    from strataq.config import StrataQConfig

    for allowed in ("sdpa", "eager"):
        assert isinstance(StrataQConfig.from_dict(build_canonical_config_dict(backbone={"attn_implementation": allowed})).validate(), list)
    _assert_configs_rejected([
        ("canonical_fa2", build_canonical_config_dict(backbone={"attn_implementation": "flash_attention_2"})),
        ("tiny_fa2", build_tiny_config_dict(backbone={"attn_implementation": "flash_attention_2"})),
        ("canonical_unknown", build_canonical_config_dict(backbone={"attn_implementation": "unsupported_attn_impl"})),
    ])


@pytest.mark.tier2
def test_f01_rejects_output_gate_type_collision_between_memt_and_backbone() -> None:
    """Backbone GDN 'sigmoid' and MemT memory block 'silu' MUST NEVER collide."""
    from strataq.config import StrataQConfig

    assert isinstance(StrataQConfig.from_dict(build_canonical_config_dict()).validate(), list)
    _assert_configs_rejected([
        ("canonical_memt_sigmoid", build_canonical_config_dict(memt={"output_gate_type": "sigmoid"})),
        ("tiny_memt_sigmoid", build_tiny_config_dict(memt={"output_gate_type": "sigmoid"})),
        ("canonical_memt_gelu", build_canonical_config_dict(memt={"output_gate_type": "gelu"})),
        ("canonical_memt_empty", build_canonical_config_dict(memt={"output_gate_type": ""})),
        ("canonical_backbone_silu", build_canonical_config_dict(backbone={"backbone_gdn_output_gate_type": "silu"})),
        ("swapped_pair", build_canonical_config_dict(
            backbone={"backbone_gdn_output_gate_type": "silu"}, memt={"output_gate_type": "sigmoid"}
        )),
    ])


@pytest.mark.tier2
def test_f01_rejects_non_qsa_out_of_range_duplicate_and_empty_memory_layers() -> None:
    """Memory layers MUST be unique, non-empty, in-bounds QSA indices only."""
    from strataq.config import StrataQConfig

    for valid in (build_canonical_config_dict(memt={"memory_layer_indices": list(CANONICAL_MEMORY_LAYERS)}), build_tiny_config_dict()):
        assert isinstance(StrataQConfig.from_dict(valid).validate(), list)
    _assert_configs_rejected([
        ("gdn_0", build_canonical_config_dict(memt={"memory_layer_indices": [0, 7, 11, 15, 19, 23, 27, 31, 35, 39]})),
        ("ple_2", build_canonical_config_dict(memt={"memory_layer_indices": [2, 7, 11, 15, 19, 23, 27, 31, 35, 39]})),
        ("oob_40", build_canonical_config_dict(memt={"memory_layer_indices": [3, 7, 11, 15, 19, 23, 27, 31, 35, 40]})),
        ("neg_1", build_canonical_config_dict(memt={"memory_layer_indices": [-1, 3, 7, 11, 15, 19, 23, 27, 31, 35]})),
        ("dup_3", build_canonical_config_dict(memt={"memory_layer_indices": [3, 3, 7, 11, 15, 19, 23, 27, 31, 35]})),
        ("empty", build_canonical_config_dict(memt={"memory_layer_indices": []})),
        ("tiny_gdn_1", build_tiny_config_dict(memt={"memory_layer_indices": [1, 7]})),
    ])


@pytest.mark.tier2
def test_f01_rejects_invalid_moe_expert_counts_and_top_k_exceeding_experts() -> None:
    """num_experts and num_experts_per_tok MUST satisfy 0 < top_k <= num_experts."""
    from strataq.config import StrataQConfig

    assert isinstance(StrataQConfig.from_dict(build_tiny_config_dict()).validate(), list)
    _assert_configs_rejected([
        ("tiny_9_of_8", build_tiny_config_dict(backbone={"num_experts": 8, "num_experts_per_tok": 9})),
        ("tiny_8_of_4", build_tiny_config_dict(backbone={"num_experts": 4, "num_experts_per_tok": 8})),
        ("canon_257", build_canonical_config_dict(backbone={"num_experts": 256, "num_experts_per_tok": 257})),
        ("tiny_top_k_0", build_tiny_config_dict(backbone={"num_experts_per_tok": 0})),
        ("tiny_top_k_neg", build_tiny_config_dict(backbone={"num_experts_per_tok": -1})),
        ("tiny_exp_0", build_tiny_config_dict(backbone={"num_experts": 0})),
        ("tiny_exp_neg", build_tiny_config_dict(backbone={"num_experts": -4})),
    ])


@pytest.mark.tier2
def test_f01_from_json_file_rejects_malformed_non_object_empty_and_missing_files(e2e_workspace: Path) -> None:
    """from_json_file MUST accept valid JSON and reject corrupt/non-object/missing files."""
    from strataq.config import ConfigValidationError, StrataQConfig

    valid_path = e2e_workspace / "valid_tiny.json"
    valid_path.write_text(json.dumps(build_tiny_config_dict()), encoding="utf-8")
    assert isinstance(StrataQConfig.from_json_file(valid_path).validate(), list)

    for fname, raw_text, exc_types in (
        ("truncated.json", '{"backbone": {"hidden_size": 2048, ', (json.JSONDecodeError, ConfigValidationError, ValueError)),
        ("empty.json", "", (json.JSONDecodeError, ConfigValidationError, ValueError)),
        ("array.json", "[1, 2, 3]", (ConfigValidationError, ValueError, TypeError)),
        ("scalar.json", '"not_an_object"', (ConfigValidationError, ValueError, TypeError)),
    ):
        p = e2e_workspace / fname
        p.write_text(raw_text, encoding="utf-8")
        with pytest.raises(exc_types):
            StrataQConfig.from_json_file(p)

    missing_path = e2e_workspace / "missing_qwen4_cfg.json"
    assert not missing_path.exists()
    with pytest.raises((FileNotFoundError, ConfigValidationError, OSError)):
        StrataQConfig.from_json_file(missing_path)


# --- Feature F2: Colab GPU/RAM Resource Budget & SKU Auto-Planner Edges ---


@pytest.mark.tier2
def test_f02_unsharded_bf16_ple_concat_spike_warning_on_a100_40gb_and_l4() -> None:
    """Unsharded BF16 PLE MUST flag the ~82 GB concat spike on A100_40GB and L4."""
    from strataq.config import StrataQConfig, plan_colab_resources

    unsharded = StrataQConfig.from_dict(build_canonical_config_dict(ple_precision="bf16", sharded_ple_loader=False))
    sharded = StrataQConfig.from_dict(build_canonical_config_dict(ple_precision="bf16", sharded_ple_loader=True))
    ple_tokens = ("ple", "concat", "82", "shard")

    for sku in ("A100_40GB", "L4"):
        plan_u = plan_colab_resources(unsharded, sku, mode="train", seq_len=2048)
        warns_u = _extract_warnings(plan_u)
        assert warns_u and any(any(t in w.lower() for t in ple_tokens) for w in warns_u)
        if sku == "L4":
            assert _extract_feasible(plan_u) is False

    a100_u, a100_s = plan_colab_resources(unsharded, "A100_40GB", mode="train", seq_len=2048), plan_colab_resources(sharded, "A100_40GB", mode="train", seq_len=2048)
    ram_u, ram_s = _extract_gb(a100_u, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS), _extract_gb(a100_s, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS)
    if ram_u is not None and ram_s is not None:
        assert ram_u > ram_s and ram_u >= 70.0
    u_ple = [w for w in _extract_warnings(a100_u) if any(t in w.lower() for t in ple_tokens)]
    s_ple = [w for w in _extract_warnings(a100_s) if any(t in w.lower() for t in ple_tokens)]
    assert (ram_u is not None and ram_s is not None and ram_u > ram_s) or len(u_ple) > len(s_ple) or bool(set(u_ple) - set(s_ple))


@pytest.mark.tier2
def test_f02_plan_colab_resources_rejects_unknown_gpu_sku() -> None:
    """Unknown or blank GPU SKU strings MUST raise instead of falling back silently."""
    from strataq.config import ConfigValidationError, StrataQConfig, plan_colab_resources

    cfg = StrataQConfig.from_dict(build_canonical_config_dict())
    assert isinstance(_extract_feasible(plan_colab_resources(cfg, "A100_80GB", mode="train", seq_len=2048)), bool)
    for bad_sku in ("UNKNOWN_GPU_999", "", "   ", "RTX_9999_FAKE"):
        with pytest.raises((ValueError, KeyError, ConfigValidationError)) as exc_info:
            plan_colab_resources(cfg, bad_sku, mode="train", seq_len=2048)
        assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f02_plan_colab_resources_rejects_invalid_mode() -> None:
    """Only documented modes ('train', 'infer') are valid; arbitrary modes MUST raise."""
    from strataq.config import ConfigValidationError, StrataQConfig, plan_colab_resources

    cfg = StrataQConfig.from_dict(build_canonical_config_dict())
    for valid_mode in ("train", "infer"):
        assert isinstance(_extract_feasible(plan_colab_resources(cfg, "A100_80GB", mode=valid_mode, seq_len=2048)), bool)
    for bad_mode in ("finetune_invalid", "", "evaluate_bogus", "TRAIN_INVALID"):
        with pytest.raises((ValueError, ConfigValidationError)) as exc_info:
            plan_colab_resources(cfg, "A100_80GB", mode=bad_mode, seq_len=2048)
        assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f02_plan_colab_resources_rejects_nonpositive_seq_len_and_handles_1m_context() -> None:
    """Non-positive seq_len MUST raise; 1M context MUST stay finite and reflect resource pressure."""
    from strataq.config import ConfigValidationError, StrataQConfig, plan_colab_resources

    cfg = StrataQConfig.from_dict(build_canonical_config_dict())
    for bad_seq in (0, -1, -128):
        with pytest.raises((ValueError, ConfigValidationError)) as exc_info:
            plan_colab_resources(cfg, "A100_80GB", mode="train", seq_len=bad_seq)
        assert str(exc_info.value).strip()

    ctx_tokens = ("seq", "context", "chunk", "window", "vram", "memory", "oom")
    observed = False
    for sku in ("G4_96GB", "A100_80GB"):
        p2k, p1m = plan_colab_resources(cfg, sku, mode="train", seq_len=2048), plan_colab_resources(cfg, sku, mode="train", seq_len=1_048_576)
        v2k, v1m = _extract_gb(p2k, _VRAM_GB_FIELDS, _VRAM_BYTE_FIELDS, required=True), _extract_gb(p1m, _VRAM_GB_FIELDS, _VRAM_BYTE_FIELDS, required=True)
        assert v2k is not None and v1m is not None and v2k > 0.0 and v1m >= v2k
        f2k, f1m, w2k, w1m = _extract_feasible(p2k), _extract_feasible(p1m), set(_extract_warnings(p2k)), _extract_warnings(p1m)
        if (v1m > v2k and (not f1m or bool(w1m))) or (f2k and not f1m) or any(any(t in w.lower() for t in ctx_tokens) for w in w1m if w not in w2k):
            observed = True
    assert observed, "1M seq_len had zero measurable VRAM/feasibility/warning impact"


@pytest.mark.tier2
def test_f02_mos_num_memory_experts_scales_state_bytes_and_resource_plan() -> None:
    """Mixture-of-States num_memory_experts E scales FP32 state linearly and rejects E <= 0."""
    from strataq.config import ConfigValidationError, StrataQConfig, plan_colab_resources

    cfgs, plans = {}, {}
    for experts in (1, 2, 4, 8):
        cfg = StrataQConfig.from_dict(build_canonical_config_dict(memt={"num_memory_experts": experts}))
        assert isinstance(cfg.validate(), list)
        assert cfg.state_bytes_fp32() == experts * CANONICAL_STATE_BYTES_FP32
        cfgs[experts], plans[experts] = cfg, plan_colab_resources(cfg, "G4_96GB", mode="train", seq_len=2048)

    assert cfgs[1].memory_param_count() == CANONICAL_MEMT_PARAMS
    assert cfgs[8].memory_param_count() >= cfgs[4].memory_param_count() >= cfgs[2].memory_param_count() >= cfgs[1].memory_param_count()
    v1, v4, v8 = (_extract_gb(plans[e], _VRAM_GB_FIELDS, _VRAM_BYTE_FIELDS, required=True) for e in (1, 4, 8))
    assert v1 is not None and v4 is not None and v8 is not None and v8 >= v4 >= v1
    s1, s8 = (_extract_gb(plans[e], _STATE_GB_FIELDS, _STATE_BYTE_FIELDS) for e in (1, 8))
    assert v8 > v1 or (s1 is not None and s8 is not None and s8 > s1)

    for bad_e in (0, -1):
        with pytest.raises(ConfigValidationError):
            StrataQConfig.from_dict(build_canonical_config_dict(memt={"num_memory_experts": bad_e})).validate()


# --- Feature F3: Core Stable GDN-2 Qwen4MemoryBlock (Reference + PyTorch) ---


@pytest.mark.tier2
def test_f03_l2norm_zero_vector_and_scale_extremes_remain_finite() -> None:
    """l2norm MUST handle zero, underflow-scale, and large vectors cleanly without NaN/div0."""
    from strataq.memory.reference_math import l2norm

    assert math.hypot(*_unwrap_1d_vector(l2norm([0.0, 0.0, 0.0, 0.0]), 4)) <= 1e-6
    assert math.hypot(*_unwrap_1d_vector(l2norm([1e-20, -1e-20, 0.0, 0.0]), 4)) <= 1.0 + 1e-6
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for vec, expected in (([1e20, 1e20, 0.0, 0.0], [inv_sqrt2, inv_sqrt2, 0.0, 0.0]), ([3.0, 4.0, 0.0, 0.0], [0.6, 0.8, 0.0, 0.0])):
        assert all(abs(a - b) <= 1e-5 for a, b in zip(_unwrap_1d_vector(l2norm(vec), 4), expected, strict=True))


@pytest.mark.tier2
def test_f03_stable_gdn2_step_extreme_logits_and_spectral_norm_bound() -> None:
    """Extreme erase/write/decay logits MUST stay finite, exact, and spectrally bounded <= 1."""
    from strataq.memory.reference_math import spectral_norm_bound_check, stable_gdn2_step

    state = [
        [0.25, -0.40, 0.15, 0.80], [-0.30, 0.55, -0.20, 0.10],
        [0.60, -0.10, 0.35, -0.45], [-0.05, 0.20, -0.70, 0.50],
    ]
    k, v = [1.5, -0.5, 2.0, -1.0], [0.4, -1.2, 0.8, 0.3]
    k_norm = _oracle_l2norm(k)
    for e_log, w_log, d_log in (
        (100.0, 100.0, 0.0), (50.0, -50.0, -50.0), (-50.0, 50.0, -0.01),
        (-100.0, -100.0, -100.0), (-100.0, -100.0, 0.0), (100.0, 100.0, -100.0),
    ):
        erase_sqrt = math.exp(0.5 * _oracle_logsigmoid(e_log))
        assert 0.0 < erase_sqrt <= 1.0
        passed, spec = _parse_spectral_check(spectral_norm_bound_check([erase_sqrt * ki for ki in k_norm]))
        assert passed is True and (spec is None or 0.0 <= spec <= 1.0 + 1e-6)
        got = _call_gdn2_step(stable_gdn2_step, state, k, v, e_log, w_log, d_log)
        assert _max_abs_diff_2d(got, _oracle_gdn2_step(state, k, v, e_log, w_log, [d_log] * 4)) <= 1e-5
        if (e_log, w_log, d_log) == (-100.0, -100.0, 0.0):
            assert _max_abs_diff_2d(got, state) <= 1e-6
        elif (e_log, w_log, d_log) == (100.0, 100.0, -100.0):
            assert _max_abs_diff_2d(got, [[k_norm[r] * v[c] for c in range(4)] for r in range(4)]) <= 1e-5

    bad_passed, bad_norm = _parse_spectral_check(spectral_norm_bound_check([2.0, 0.0, 0.0, 0.0]))
    assert bad_passed is False and (bad_norm is None or abs(bad_norm - 3.0) <= 1e-4)


@pytest.mark.tier2
def test_f03_softcap_silu_extreme_negative_and_positive_saturation_bounds() -> None:
    """SoftCapSiLU MUST saturate cleanly to +tau / 0 without overflow and retain negative dip."""
    from strataq.memory.reference_math import softcap_silu

    for tau in (0.5, 1.5, 2.0):
        for x in (-1000.0, -50.0, -1.2784645, 0.0, 1.0, 50.0, 1000.0):
            got = _call_softcap_silu(softcap_silu, x, tau)
            assert abs(got) <= tau + 1e-6 and abs(got - _oracle_softcap_silu(x, tau)) <= 1e-5
        assert abs(_call_softcap_silu(softcap_silu, 1000.0, tau) - tau) <= 1e-5
        assert abs(_call_softcap_silu(softcap_silu, -1000.0, tau)) <= 1e-5
        assert abs(_call_softcap_silu(softcap_silu, 0.0, tau)) <= 1e-12
    assert -0.30 < _call_softcap_silu(softcap_silu, -1.2784645, 2.0) < -0.25


@pytest.mark.tier2
def test_f03_memory_read_snapshot_zero_state_avoids_rmsnorm_div_by_zero() -> None:
    """Zero-state snapshot read MUST return exact finite zeros; non-zero control matches oracle."""
    from strataq.memory.reference_math import memory_read_snapshot

    q, g, weight = [100.0, -100.0, 50.0, -50.0], [-1000.0, 0.0, 50.0, 1000.0], [1.0, 1.2, 0.8, 1.5]
    assert max(abs(x) for x in _call_memory_read_snapshot(memory_read_snapshot, [[0.0] * 4 for _ in range(4)], q, g, weight)) <= 1e-12
    nonzero = [[0.4, -0.2, 0.7, -0.5], [-0.3, 0.9, -0.1, 0.2], [0.5, 0.1, -0.8, 0.6], [-0.6, 0.3, 0.2, -0.4]]
    ctrl = _call_memory_read_snapshot(memory_read_snapshot, nonzero, q, g, weight)
    oracle = _oracle_memory_read_snapshot(nonzero, q, g, weight)
    assert max(abs(x) for x in ctrl) > 1e-3 and all(abs(a - b) <= 1e-5 for a, b in zip(ctrl, oracle, strict=True))


@pytest.mark.tier2
def test_f03_stable_gdn2_chunk_wy_non_divisible_tails_match_sequential_step() -> None:
    """Chunked WY with non-divisible tails (including T=67 > 64) MUST match sequential steps."""
    from strataq.memory.reference_math import stable_gdn2_chunk_wy, stable_gdn2_step

    init_state = [
        [0.12, -0.24, 0.31, -0.08], [-0.19, 0.42, -0.15, 0.27],
        [0.33, -0.11, 0.22, -0.35], [-0.28, 0.09, -0.37, 0.18],
    ]
    outputs: dict[int, list[list[float]]] = {}
    for seq_len, tile_size in ((5, 3), (7, 4), (4, 4), (1, 4), (64, 64), (67, 64)):
        ks = [[math.sin(0.7 * t + 0.3 * j + 0.2) for j in range(4)] for t in range(seq_len)]
        vs = [[math.cos(0.5 * t - 0.4 * j + 0.1) for j in range(4)] for t in range(seq_len)]
        erases = [-1.2 + 0.25 * math.sin(0.6 * t) for t in range(seq_len)]
        writes = [0.4 + 0.35 * math.cos(0.4 * t) for t in range(seq_len)]
        decays = [-0.02 - 0.03 * (t % 5) for t in range(seq_len)]
        wy = _call_chunk_wy(stable_gdn2_chunk_wy, init_state, ks, vs, erases, writes, decays, tile_size)
        s_lib, s_orc = copy.deepcopy(init_state), copy.deepcopy(init_state)
        for t in range(seq_len):
            s_lib = _call_gdn2_step(stable_gdn2_step, s_lib, ks[t], vs[t], erases[t], writes[t], decays[t])
            s_orc = _oracle_gdn2_step(s_orc, ks[t], vs[t], erases[t], writes[t], [decays[t]] * 4)
        assert _max_abs_diff_2d(wy, s_lib) <= 1e-5 and _max_abs_diff_2d(wy, s_orc) <= 1e-5
        assert max(abs(x) for row in wy for x in row) > 1e-3
        outputs[seq_len] = wy

    assert _max_abs_diff_2d(outputs[7], outputs[4]) > 1e-3
    assert _max_abs_diff_2d(outputs[67], outputs[64]) > 1e-3


@pytest.mark.tier2
def test_f03_memory_block_clean_import_and_missing_torch_guard() -> None:
    """Memory modules MUST import cleanly without torch and raise ImportError on instantiation."""
    from strataq.config import StrataQConfig

    importlib.import_module("strataq.memory")
    block_mod = importlib.import_module("strataq.memory.block")
    importlib.import_module("strataq.memory.gdn2")
    importlib.import_module("strataq.memory.state")

    block_cls = block_mod.Qwen4MemoryBlock
    assert callable(block_mod.save_strataq_adapter) and callable(block_mod.load_strataq_adapter)
    for method in ("forward_read", "forward_commit", "init_from_qwen4_attention", "parameter_groups"):
        assert callable(getattr(block_cls, method, None)), f"Missing callable {method!r}"

    tiny_dict = build_tiny_config_dict()
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(ImportError) as exc_info:
            _instantiate_memory_block(block_cls, StrataQConfig.from_dict(tiny_dict))
        assert "torch" in str(exc_info.value).lower()
    else:
        child = (
            "import importlib.util,inspect,json,sys\n"
            "for m in [k for k in sys.modules if k=='torch' or k.startswith('torch.')]: sys.modules.pop(m,None)\n"
            "class _B:\n"
            " def __init__(self,d): self._d=d\n"
            " def find_spec(self,n,p=None,t=None):\n"
            "  if n=='torch' or n.startswith('torch.'): return None\n"
            "  for f in self._d:\n"
            "   if not hasattr(f,'find_spec') or not callable(f.find_spec): continue\n"
            "   try: s=f.find_spec(n,p,t)\n"
            "   except TypeError: s=f.find_spec(n,p)\n"
            "   if s is not None: return s\n"
            "  return None\n"
            "sys.meta_path[:]=[_B(list(sys.meta_path))]; assert importlib.util.find_spec('torch') is None\n"
            "import strataq.memory,strataq.memory.gdn2,strataq.memory.state\n"
            "from strataq.config import StrataQConfig; from strataq.memory.block import Qwen4MemoryBlock as B\n"
            "cfg=StrataQConfig.from_dict(json.loads(sys.argv[1]))\n"
            "ps=[p for n,p in inspect.signature(B.__init__).parameters.items() if n!='self']\n"
            "kk=(inspect.Parameter.POSITIONAL_OR_KEYWORD,inspect.Parameter.KEYWORD_ONLY)\n"
            "pm={p.name:p for p in ps if p.kind in kk}; acc=set(pm); req={n for n,p in pm.items() if p.default is inspect.Parameter.empty}\n"
            "dims={'hidden_size':cfg.backbone.hidden_size,'num_heads':cfg.strataq.num_heads,'head_dim':cfg.strataq.head_dim,'gate_rank':cfg.strataq.gate_rank,'output_gate_softcap_limit':cfg.strataq.output_gate_softcap_limit,'softcap_limit':cfg.strataq.output_gate_softcap_limit,'tau':cfg.strataq.output_gate_softcap_limit,'wy_tile_tokens':cfg.strataq.wy_tile_tokens,'rms_norm_eps':cfg.backbone.rms_norm_eps,'eps':cfg.backbone.rms_norm_eps,'num_memory_experts':cfg.strataq.num_memory_experts,'stable_gdn2_sqrt_erase_gate':cfg.strataq.stable_gdn2_sqrt_erase_gate}\n"
            "filt={k:v for k,v in dims.items() if k in acc}; hf={k:v for k,v in filt.items() if k in req or isinstance(pm[k].default,(int,float,bool))}; hf_h={**hf,'hidden_size':cfg.backbone.hidden_size} if 'hidden_size' in acc else hf; ca=str(pm['config'].annotation).lower() if 'config' in pm else ''; raised=None\n"
            "vo=not acc and (not ps or any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in ps)); bk,mc=next((k for k in ('backbone','backbone_spec','backbone_config') if k in acc),None),next((k for k in ('memt_config','memt') if k in acc),None); co=(cfg,cfg.strataq) if ('memtqwen4' in ca or ('hidden_size' not in acc and 'memtconfig' not in ca)) else (cfg.strataq,cfg)\n"
            "cands=([((),{})] if not ps else [((cfg,),{})]) if vo else (([((),{'config':cfg}),((),{})] if all(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps) else [])+([((),filt)] if filt and req.issubset(filt) and not ({'memt_config','config'}&acc) else [])+([] if bk and mc else ([((),{**(hf if c is cfg else hf_h),'config':c}) for c in co] if 'config' in acc and co[0] is cfg else [])+([((),{**hf_h,'memt_config':cfg.strataq})] if 'memt_config' in acc else [])+([((),{**(hf if c is cfg else hf_h),'config':c}) for c in co] if 'config' in acc and co[0] is not cfg else []))+([((),{**hf,bk:cfg.backbone,mc:cfg.strataq})] if bk and mc else [])+[((cfg,),{})]); cands.extend(([((),filt)] if filt and ((),filt) not in cands else [])+[((cfg.backbone,cfg.strataq),{}),((cfg.strataq,),{'hidden_size':cfg.backbone.hidden_size}),((cfg.strataq,),{})])\n"
            "for a,kw in cands:\n"
            " try: B(*a,**kw)\n"
            " except ImportError as e: raised=e; break\n"
            " except (TypeError,AttributeError): continue\n"
            " else: raise AssertionError('Qwen4MemoryBlock instantiated without torch')\n"
            "assert raised is not None and 'torch' in str(raised).lower()\n"
        )
        pp_parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        child_pp = os.pathsep.join(pp_parts if str(SRC_DIR) in pp_parts else [*pp_parts, str(SRC_DIR)])
        proc = subprocess.run([sys.executable, "-c", child, json.dumps(tiny_dict)], env={**os.environ, "PYTHONPATH": child_pp}, capture_output=True, text=True, check=False, timeout=30.0)
        assert proc.returncode == 0, f"Child failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"


@pytest.mark.tier2
@pytest.mark.torch
def test_f03_torch_memory_block_invalid_input_and_state_shape_guards() -> None:
    """PyTorch Qwen4MemoryBlock MUST validate hidden_size, tensor rank, and state shape."""
    torch = require_torch()
    from strataq.config import StrataQConfig
    from strataq.memory.block import Qwen4MemoryBlock

    torch.manual_seed(42)
    block = _instantiate_memory_block(Qwen4MemoryBlock, StrataQConfig.from_dict(build_tiny_config_dict()))
    state, valid_x = torch.zeros(1, 4, 32, 32, dtype=torch.float32), torch.randn(1, 4, 64, dtype=torch.float32)
    out = block.forward_read(valid_x, state)
    t_out = out[0] if isinstance(out, tuple) else out
    assert tuple(t_out.shape) == (1, 4, 128) and torch.isfinite(t_out).all()
    for bad_call in (
        lambda: block.forward_read(torch.randn(1, 4, 71, dtype=torch.float32), state),
        lambda: block.forward_commit(torch.randn(1, 4, 71, dtype=torch.float32), state),
        lambda: block.forward_read(torch.randn(64, dtype=torch.float32), state),
        lambda: block.forward_read(torch.randn(1, 1, 4, 64, dtype=torch.float32), state),
        lambda: block.forward_read(torch.randn(4, 64, dtype=torch.float32), torch.zeros(2, 4, 32, 32, dtype=torch.float32)),
        lambda: block.forward_read(valid_x, torch.zeros(1, 4, 16, 32, dtype=torch.float32)),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            bad_call()


# --- Feature F4: Appendix B.1-B.2 Memory Init & Adapter Serialization Edges ---


@pytest.mark.tier2
def test_f04_decay_bias_inverted_half_life_bounds_rejected() -> None:
    """Inverted half-life intervals (min > max) MUST raise in both math and config layers."""
    from strataq.config import ConfigValidationError, StrataQConfig
    from strataq.memory.reference_math import compute_decay_bias_init

    ctrl = _flatten_decay_bias(compute_decay_bias_init(4, 8, 2048.0, 32768.0, seed=42), 4, 8)
    assert len(ctrl) == 32 and all(v < 0.0 for v in ctrl) and isinstance(StrataQConfig.from_dict(build_canonical_config_dict()).validate(), list)
    for lo, hi in ((32768.0, 2048.0), (2048.001, 2048.0)):
        with pytest.raises(ValueError):
            compute_decay_bias_init(num_heads=4, head_dim=8, half_life_min=lo, half_life_max=hi, seed=42)
    with pytest.raises((ConfigValidationError, ValueError)):
        StrataQConfig.from_dict(build_canonical_config_dict(memt={"half_life_min": 32768.0, "half_life_max": 2048.0})).validate()


@pytest.mark.tier2
def test_f04_decay_bias_zero_negative_bounds_and_dims_rejected() -> None:
    """Zero/negative half-life bounds or head dimensions MUST raise ValueError."""
    from strataq.config import ConfigValidationError, StrataQConfig
    from strataq.memory.reference_math import compute_decay_bias_init

    ctrl = _flatten_decay_bias(compute_decay_bias_init(4, 8, 2048.0, 32768.0, seed=42), 4, 8)
    assert len(ctrl) == 32 and all(v < 0.0 for v in ctrl) and isinstance(StrataQConfig.from_dict(build_canonical_config_dict()).validate(), list)
    for lo, hi in ((0.0, 32768.0), (-10.0, 32768.0), (2048.0, -1.0), (-100.0, -1.0), (0.0, 0.0)):
        with pytest.raises(ValueError):
            compute_decay_bias_init(num_heads=4, head_dim=8, half_life_min=lo, half_life_max=hi, seed=42)
    for bad_h, bad_d in ((0, 8), (-2, 8), (4, 0), (4, -4)):
        with pytest.raises(ValueError):
            compute_decay_bias_init(num_heads=bad_h, head_dim=bad_d, half_life_min=2048.0, half_life_max=32768.0, seed=42)
    for ov in ({"half_life_min": 0.0}, {"half_life_min": -10.0, "half_life_max": -1.0}):
        with pytest.raises((ConfigValidationError, ValueError)):
            StrataQConfig.from_dict(build_canonical_config_dict(memt=ov)).validate()


@pytest.mark.tier2
def test_f04_decay_bias_seed_divergence_and_theoretical_interval() -> None:
    """Decay bias init MUST be seed-deterministic, diverge across seeds, and stay in exact bounds."""
    from strataq.memory.reference_math import compute_decay_bias_init

    f42_a = _flatten_decay_bias(compute_decay_bias_init(16, 8, 2048.0, 32768.0, seed=42), 16, 8)
    f42_b = _flatten_decay_bias(compute_decay_bias_init(16, 8, 2048.0, 32768.0, seed=42), 16, 8)
    f99 = _flatten_decay_bias(compute_decay_bias_init(16, 8, 2048.0, 32768.0, seed=99), 16, 8)
    f1234 = _flatten_decay_bias(compute_decay_bias_init(16, 8, 2048.0, 32768.0, seed=1234), 16, 8)

    assert f42_a == f42_b and f42_a != f99 and f42_a != f1234 and f99 != f1234
    for left, right in ((f42_a, f99), (f42_a, f1234), (f99, f1234)):
        assert sum(1 for a, b in zip(left, right, strict=True) if abs(a - b) > 1e-6) >= 64
    assert max(f42_a) - min(f42_a) > 0.5

    b_low, b_high = _theoretical_decay_bias(32768.0), _theoretical_decay_bias(2048.0)
    assert b_low < b_high < 0.0
    for val in f42_a + f99 + f1234:
        assert b_low - 1e-4 <= val <= b_high + 1e-4
        assert 2048.0 * (1.0 - 1e-3) <= math.log(2.0) / _oracle_softplus(val) <= 32768.0 * (1.0 + 1e-3)


@pytest.mark.tier2
def test_f04_decay_bias_degenerate_narrow_half_life_exact_value() -> None:
    """Degenerate half_life_min == half_life_max MUST collapse to exact closed-form b(tau)."""
    from strataq.memory.reference_math import compute_decay_bias_init

    f42 = _flatten_decay_bias(compute_decay_bias_init(8, 16, 4096.0, 4096.0, seed=42), 8, 16)
    f99 = _flatten_decay_bias(compute_decay_bias_init(8, 16, 4096.0, 4096.0, seed=99), 8, 16)
    assert max(f42) - min(f42) < 1e-6
    assert max(abs(a - b) for a, b in zip(f42, f99, strict=True)) < 1e-6
    assert all(abs(v - _theoretical_decay_bias(4096.0)) < 1e-4 for v in f42)
    assert math.isclose(math.exp(-_oracle_softplus(f42[0])) ** 4096.0, 0.5, rel_tol=0.0, abs_tol=1e-3)

    f2048 = _flatten_decay_bias(compute_decay_bias_init(4, 8, 2048.0, 2048.0, seed=7), 4, 8)
    assert max(f2048) - min(f2048) < 1e-6 and all(abs(v - _theoretical_decay_bias(2048.0)) < 1e-4 for v in f2048)
    assert f42[0] < f2048[0] and math.isclose(f2048[0] - f42[0], math.log(2.0), rel_tol=0.0, abs_tol=1e-3)


@pytest.mark.tier2
@pytest.mark.torch
def test_f04_torch_init_from_qwen4_attention_rejects_wrong_shapes() -> None:
    """init_from_qwen4_attention MUST accept valid Qwen4 projections and reject bad shapes."""
    torch = require_torch()
    from strataq.config import StrataQConfig
    from strataq.memory.block import Qwen4MemoryBlock

    block = _instantiate_memory_block(Qwen4MemoryBlock, StrataQConfig.from_dict(build_tiny_config_dict()))
    gen = torch.Generator().manual_seed(42)
    vq, vk, vv = torch.randn((2 * 4 * 32, 64), generator=gen), torch.randn((2 * 32, 64), generator=gen), torch.randn((2 * 32, 64), generator=gen)
    block.init_from_qwen4_attention(vq, vk, vv, seed=42)

    for bq, bk, bv in (
        (torch.randn(256, 32), vk, vv), (torch.randn(150, 64), vk, vv),
        (vq, torch.randn(70, 64), vv), (vq, torch.randn(96, 64), vv),
        (vq, vk, torch.randn(64, 33)), (vq, vk, torch.randn(64)),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            block.init_from_qwen4_attention(bq, bk, bv, seed=42)


@pytest.mark.tier2
@pytest.mark.torch
def test_f04_torch_load_strataq_adapter_rejects_corrupt_files(e2e_workspace: Path) -> None:
    """load_strataq_adapter MUST reject truncated, garbage, mismatched-key, and missing files."""
    torch = require_torch()
    from strataq.config import StrataQConfig
    from strataq.memory.block import Qwen4MemoryBlock, load_strataq_adapter, save_strataq_adapter
    from strataq.snapshot import SnapshotError

    errs: list[type[BaseException]] = [ValueError, RuntimeError, SnapshotError, KeyError, OSError]
    if importlib.util.find_spec("safetensors") is not None:
        st_err = getattr(importlib.import_module("safetensors"), "SafetensorError", None)
        if isinstance(st_err, type) and issubclass(st_err, BaseException):
            errs.append(st_err)
    expected_exc = tuple(errs)

    torch.manual_seed(42)
    cfg = StrataQConfig.from_dict(build_tiny_config_dict())
    blocks = {i: _instantiate_memory_block(Qwen4MemoryBlock, cfg) for i in (3, 7)}
    valid_path = e2e_workspace / "memt_block.safetensors"
    save_strataq_adapter(blocks, cfg, valid_path)
    assert valid_path.is_file() and valid_path.stat().st_size > 8
    assert any(k != "__metadata__" for k in read_safetensors_header(valid_path)[1])
    load_strataq_adapter(blocks, valid_path)

    trunc, garbage, wrong_keys = (e2e_workspace / n for n in ("truncated_adapter.safetensors", "garbage_adapter.safetensors", "wrong_keys_adapter.safetensors"))
    shutil.copyfile(valid_path, trunc)
    truncate_file(trunc, min(16, max(1, valid_path.stat().st_size // 4)))
    garbage.write_bytes(b"\xff\xfeCORRUPT_ADAPTER\x00\x01")
    shutil.copyfile(valid_path, wrong_keys)

    def _rename_keys(hdr: dict[str, Any]) -> dict[str, Any]:
        out, n = {}, 0
        for key, entry in hdr.items():
            out[key if key == "__metadata__" else f"wrong.prefix.layers.{99 + n}.unknown_param"] = entry
            n += int(key != "__metadata__")
        assert n > 0
        return out

    rewrite_safetensors_header(wrong_keys, _rename_keys)
    for bad_path in (trunc, garbage, wrong_keys, e2e_workspace / "nonexistent_adapter.safetensors"):
        with pytest.raises(expected_exc):
            load_strataq_adapter(blocks, bad_path)


# --- Feature F5: memt-memory-v1 .safetensors Snapshot Codec & Identity Edges ---


@pytest.mark.tier2
def test_f05_snapshot_identity_mismatch_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Identity verification MUST bind tokenizer hash, memory layers, and (H, K) dims."""
    from strataq.config import StrataQConfig
    from strataq.snapshot import (
        SnapshotError,
        compute_snapshot_identity,
        load_memory_snapshot,
        save_memory_snapshot,
    )

    assert issubclass(SnapshotError, Exception) and SnapshotError is not Exception
    cfg_a = StrataQConfig.from_dict(build_tiny_config_dict())
    id_a = compute_snapshot_identity(cfg_a, tokenizer_template_sha256="a" * 64)
    snap_path = e2e_workspace / "snap_id.safetensors"
    save_memory_snapshot(snap_path, make_deterministic_state_tensors((3, 7), num_heads=4, head_dim=8, seed=42), id_a)
    loaded, meta = load_memory_snapshot(snap_path, expected_identity=id_a)
    assert meta["identity"] == id_a and set(loaded.keys()) == {3, 7}

    id_tok = compute_snapshot_identity(cfg_a, tokenizer_template_sha256="b" * 64)
    id_layers = compute_snapshot_identity(StrataQConfig.from_dict(build_tiny_config_dict(backbone={"num_hidden_layers": 12}, memt={"memory_layer_indices": [3, 7, 11]})), tokenizer_template_sha256="a" * 64)
    id_dims = compute_snapshot_identity(StrataQConfig.from_dict(build_tiny_config_dict(backbone={"num_attention_heads": 8, "head_dim": 16}, memt={"num_heads": 8, "head_dim": 16})), tokenizer_template_sha256="a" * 64)
    for wrong_id in (id_tok, id_layers, id_dims, "0" * 64):
        assert wrong_id != id_a
        with pytest.raises(SnapshotError):
            load_memory_snapshot(snap_path, expected_identity=wrong_id)


@pytest.mark.tier2
def test_f05_snapshot_truncated_payload_and_short_header_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Truncations across payload, off-by-1 tail, header, prefix, and 0-byte MUST raise SnapshotError."""
    from strataq.snapshot import SnapshotError, load_memory_snapshot

    base = e2e_workspace / "base_trunc.safetensors"
    _, identity, _ = _save_valid_tiny_snapshot(base, (3, 7), num_heads=2, head_dim=4, seed=42)
    hdr_len, _, pay_len = read_safetensors_header(base)
    assert pay_len == 256 and set(load_memory_snapshot(base, expected_identity=identity)[0].keys()) == {3, 7}
    for name, keep in (
        ("mid_payload", 8 + hdr_len + pay_len // 2), ("off_by_one_payload", 8 + hdr_len + pay_len - 1),
        ("mid_header", 8 + max(1, hdr_len // 2)), ("short_prefix", 4), ("empty_file", 0),
    ):
        target = e2e_workspace / f"{name}.safetensors"
        shutil.copyfile(base, target)
        truncate_file(target, keep)
        with pytest.raises(SnapshotError):
            load_memory_snapshot(target, expected_identity=identity)


@pytest.mark.tier2
def test_f05_snapshot_corrupt_header_length_and_invalid_json_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Corrupt <Q header length, invalid JSON, bad UTF-8, and non-dict root MUST raise SnapshotError."""
    from strataq.snapshot import SnapshotError, load_memory_snapshot

    base = e2e_workspace / "base_hdr.safetensors"
    _save_valid_tiny_snapshot(base, (3,), num_heads=2, head_dim=4, seed=42)
    hdr_len, _, pay_len = read_safetensors_header(base)
    assert pay_len == 128 and set(load_memory_snapshot(base)[0].keys()) == {3}
    for name, bad_len in (("huge_len", 10**9), ("zero_len", 0), ("off_by_one_len", max(1, hdr_len - 1))):
        target = e2e_workspace / f"{name}.safetensors"
        shutil.copyfile(base, target)
        corrupt_safetensors_header_length(target, bad_len)
        with pytest.raises(SnapshotError):
            load_memory_snapshot(target)
    for name, hdr_bytes, payload_bytes in (
        ("broken_json", b"{broken_json: [1, 2,", b"\x00" * pay_len),
        ("non_utf8", b"\x80\xff\xfe\xfd" * 8, b"\x00" * pay_len),
        ("non_object_root", b"[]", b""),
    ):
        target = e2e_workspace / f"{name}.safetensors"
        target.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload_bytes)
        with pytest.raises(SnapshotError):
            load_memory_snapshot(target)


@pytest.mark.tier2
def test_f05_snapshot_wrong_or_missing_format_metadata_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Wrong format version, missing format key, or missing __metadata__ MUST raise SnapshotError."""
    from strataq.snapshot import SNAPSHOT_FORMAT, SnapshotError, load_memory_snapshot

    assert SNAPSHOT_FORMAT == "strataq-memory-v1"
    base = e2e_workspace / "base_fmt.safetensors"
    _save_valid_tiny_snapshot(base, (3, 7), num_heads=2, head_dim=4, seed=42)
    assert read_safetensors_header(base)[1]["__metadata__"]["format"] == "strataq-memory-v1"
    assert set(load_memory_snapshot(base)[0].keys()) == {3, 7}
    mutators: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any]]]] = [
        ("wrong_format", lambda h: {**h, "__metadata__": {**h["__metadata__"], "format": "strataq-memory-v0"}}),
        ("missing_format", lambda h: {**h, "__metadata__": {k: v for k, v in h["__metadata__"].items() if k != "format"}}),
        ("missing_metadata", lambda h: {k: v for k, v in h.items() if k != "__metadata__"}),
    ]
    for name, mutator in mutators:
        target = e2e_workspace / f"{name}.safetensors"
        shutil.copyfile(base, target)
        rewrite_safetensors_header(target, mutator)
        with pytest.raises(SnapshotError):
            load_memory_snapshot(target)


@pytest.mark.tier2
def test_f05_snapshot_non_fp32_dtype_rejected_with_consistent_payload(e2e_workspace: Path) -> None:
    """Non-F32 dtypes (BF16, F16, and same-width I32) MUST be rejected by dtype validation."""
    from strataq.snapshot import SnapshotError, load_memory_snapshot

    base = e2e_workspace / "base_dtype.safetensors"
    _save_valid_tiny_snapshot(base, (3,), num_heads=2, head_dim=4, seed=42)
    _, orig_hdr, orig_pay = read_safetensors_header(base)
    assert orig_hdr["memory.3"]["dtype"] == "F32" and orig_pay == 128 and set(load_memory_snapshot(base)[0].keys()) == {3}
    for bad_dtype, consistent_bytes in (("BF16", 64), ("F16", 64), ("I32", 128)):
        mut = e2e_workspace / f"dtype_{bad_dtype}.safetensors"
        shutil.copyfile(base, mut)
        rewrite_safetensors_header(mut, lambda h, dt=bad_dtype, nb=consistent_bytes: {**h, "memory.3": {**h["memory.3"], "dtype": dt, "data_offsets": [0, nb]}})
        new_hdr_len, _, _ = read_safetensors_header(mut)
        truncate_file(mut, 8 + new_hdr_len + consistent_bytes)
        _, mut_hdr, mut_pay = read_safetensors_header(mut)
        assert mut_hdr["memory.3"]["dtype"] == bad_dtype and mut_hdr["memory.3"]["data_offsets"] == [0, consistent_bytes]
        assert mut_pay == consistent_bytes
        with pytest.raises(SnapshotError):
            load_memory_snapshot(mut)


@pytest.mark.tier2
def test_f05_snapshot_missing_file_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Missing paths (Path, str, nested) and directory targets MUST raise SnapshotError."""
    from strataq.snapshot import SnapshotError, load_memory_snapshot

    assert issubclass(SnapshotError, Exception) and SnapshotError is not Exception
    missing = e2e_workspace / "nonexistent_snapshot.safetensors"
    assert not missing.exists()
    with pytest.raises(SnapshotError):
        load_memory_snapshot(missing)
    assert not missing.exists()
    for target in (str(missing), e2e_workspace / "no_such_dir" / "missing.safetensors", e2e_workspace):
        with pytest.raises(SnapshotError):
            load_memory_snapshot(target)
