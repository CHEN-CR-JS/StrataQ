"""Tier 1 E2E tests: happy-path feature coverage for F6-F9 (Backbone, PLE, Chat, Session).

Derived strictly from ``PROJECT.md`` and ``TEST_INFRA.md``.
Zero top-level imports of ``strataq``, ``memt_qwen4``, ``torch``, ``transformers``,
``sglang``, ``numpy``, or ``safetensors`` are permitted in this module.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_EOS_TOKEN_IDS,
    CANONICAL_MEMORY_LAYERS,
    build_tiny_config_dict,
    extract_field,
    read_safetensors_header,
    require_torch,
)

_RAM_FIELDS = ("peak_host_ram_gb", "host_ram_gb", "cpu_ram_gb", "system_ram_gb", "ram_gb", "ple_peak_ram_gb", "total_host_ram_gb", "estimated_ram_gb", "required_ram_gb")
_VRAM_FIELDS = ("estimated_vram_gb", "vram_gb", "peak_vram_gb", "total_vram_gb", "required_vram_gb", "gpu_vram_required_gb")
_FEASIBLE_FIELDS = ("feasible", "is_feasible", "fits", "can_run")
_WARNING_FIELDS = ("warnings", "notes", "hazards")
_SKIP_PROBE: Any = object()
_CFG_PARAM_TOKS = ("config", "cfg", "spec", "strataq", "memt", "policy")
_NON_CFG_PARAM_TOKS = ("dir", "path", "file", "ckpt", "checkpoint", "model", "module", "cache")
_CACHE_POLICY_CANDIDATES = (
    "build_cache_policy", "create_cache_policy", "get_cache_policy", "describe_cache_policy", "make_cache_policy",
    "default_cache_policy", "HybridCachePolicy", "Qwen4CachePolicy", "CachePolicy", "ThreeStateCachePolicy",
    "ThreeStateDynamicCache", "HybridCacheState", "ChunkCacheManager",
)
_RESET_FN_NAMES = ("reset_cache_for_chunk", "reset_hybrid_cache", "reset_chunk_cache", "reset_linear_attention_states", "reset_per_chunk_cache")
_RESET_METHOD_NAMES = (*_RESET_FN_NAMES, "reset_for_chunk", "reset_chunk", "reset_cache", "reset")


# --- Opaque-box contract helpers (zero mocks, lazy imports only) ---


def _make_canonical_config(**top_overrides: Any) -> Any:
    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    return StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(), **top_overrides)


def _make_tiny_config(**overrides: Any) -> Any:
    from strataq.config import StrataQConfig

    return StrataQConfig.from_dict(build_tiny_config_dict(**overrides))


def _call_with_config_sig(fn: Callable[..., Any], cfg: Any, *, allow_skip: bool = False) -> Any:
    pk = inspect.Parameter
    kinds = (pk.POSITIONAL_ONLY, pk.POSITIONAL_OR_KEYWORD, pk.KEYWORD_ONLY)
    try:
        params = [p for p in inspect.signature(fn).parameters.values() if p.name not in ("self", "cls") and p.kind in kinds]
    except (TypeError, ValueError):
        if allow_skip:
            return _SKIP_PROBE
        raise
    required = [p for p in params if p.default is pk.empty]
    if len(required) > 1:
        if allow_skip:
            return _SKIP_PROBE
        raise TypeError(f"{fn!r} requires {len(required)} arguments")
    target = required[0] if required else next((p for p in params if any(t in p.name.lower() for t in _CFG_PARAM_TOKS) or p.name.lower() == "backbone"), None)
    last_exc: Exception | None = None
    if target is not None:
        name = target.name.lower()
        if allow_skip and required and any(t in name for t in _NON_CFG_PARAM_TOKS) and not any(t in name for t in _CFG_PARAM_TOKS):
            return _SKIP_PROBE
        cands: tuple[Any, ...] = (
            (cfg.strataq.linear_attention_state_policy, cfg.strataq, cfg, cfg.backbone) if "policy" in name
            else ((cfg.backbone, cfg, cfg.strataq) if any(t in name for t in ("backbone", "spec")) and "memt" not in name and "strataq" not in name else (cfg, cfg.strataq, cfg.backbone))
        )
        for arg in cands:
            try:
                return fn(arg) if target.kind == pk.POSITIONAL_ONLY else fn(**{target.name: arg})
            except (TypeError, AttributeError) as exc:
                last_exc = exc
    if not required:
        try:
            return fn()
        except (TypeError, AttributeError):
            if not allow_skip:
                raise
    if allow_skip:
        return _SKIP_PROBE
    raise TypeError(f"Could not invoke {fn!r} with config") from last_exc


def _build_synthetic_backbone(synthetic_mod: Any, tiny_cfg: Any) -> Any:
    candidates = (
        "build_synthetic_qwen4_model", "build_synthetic_qwen4_backbone", "build_synthetic_qwen4_moe",
        "build_synthetic_qwen4_causal_lm", "build_synthetic_qwen4", "create_synthetic_qwen4_model",
        "create_synthetic_qwen4_backbone", "create_synthetic_qwen4", "SyntheticQwen4MoeForCausalLM",
    )
    factory = next((getattr(synthetic_mod, n) for n in candidates if callable(getattr(synthetic_mod, n, None))), None)
    assert callable(factory), f"No synthetic Qwen4 builder in synthetic: {[a for a in dir(synthetic_mod) if not a.startswith('_')]}"
    model = _call_with_config_sig(factory, tiny_cfg)
    assert hasattr(model, "parameters") and sum(p.numel() for p in model.parameters()) > 0
    return model


def _wrap_backbone(adapter_cls: type[Any], backbone: Any, tiny_cfg: Any) -> Any:
    try:
        return adapter_cls.from_backbone_model(backbone, tiny_cfg, init_from_backbone=True)
    except (TypeError, AttributeError):
        return adapter_cls.from_backbone_model(backbone, tiny_cfg.strataq, init_from_backbone=True)


def _zero_torch_states(torch: Any, tiny_cfg: Any) -> dict[int, Any]:
    h, d = tiny_cfg.strataq.num_heads, tiny_cfg.strataq.head_dim
    return {idx: torch.zeros(1, h, d, d, dtype=torch.float32) for idx in tiny_cfg.strataq.memory_layer_indices}


def _extract_logits(output: Any) -> Any:
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, dict) and "logits" in output:
        return output["logits"]
    if isinstance(output, tuple) and output:
        return output[0]
    if hasattr(output, "shape"):
        return output
    raise AssertionError(f"Could not extract logits tensor from {type(output).__name__}")


def _extract_layer_tensor(states: Any, layer_idx: int) -> Any:
    if isinstance(states, dict) and (layer_idx in states or f"memory.{layer_idx}" in states):
        return states[layer_idx] if layer_idx in states else states[f"memory.{layer_idx}"]
    if hasattr(states, "as_dict") and callable(states.as_dict):
        return _extract_layer_tensor(states.as_dict(), layer_idx)
    if hasattr(states, "states"):
        return _extract_layer_tensor(states.states, layer_idx)
    if hasattr(states, "get") and callable(states.get) and states.get(layer_idx) is not None:
        return states.get(layer_idx)
    raise AssertionError(f"Missing layer {layer_idx} in memory states container")


def _forward_with_states(model: Any, input_ids: Any, states: Any) -> Any:
    params = inspect.signature(model.forward).parameters
    if "memory_states" in params or "states" in params:
        return model(input_ids=input_ids, **({"memory_states": states} if "memory_states" in params else {"states": states}))
    if hasattr(model, "set_memory_states") and callable(model.set_memory_states):
        model.set_memory_states(states)
    return model(input_ids=input_ids)


def _create_session(session_cls: type[Any], tiny_cfg: Any) -> Any:
    params = inspect.signature(session_cls.__init__).parameters
    attempts: list[Callable[[], Any]] = []
    if "config" in params:
        attempts.append(lambda: session_cls(config=tiny_cfg))
    if hasattr(session_cls, "from_config") and callable(session_cls.from_config):
        attempts.append(lambda: session_cls.from_config(tiny_cfg))
    if "strataq_config" in params:
        attempts.append(lambda: session_cls(strataq_config=tiny_cfg))
    if "memt_config" in params:
        attempts.append(lambda: session_cls(memt_config=tiny_cfg))
    attempts.append(lambda: session_cls(tiny_cfg))
    for i, fn in enumerate(attempts):
        try:
            return fn()
        except TypeError:
            if i == len(attempts) - 1:
                raise
    raise AssertionError("unreachable")


def _flatten_numbers(nested: Any) -> list[float]:
    if hasattr(nested, "tolist") and callable(nested.tolist):
        nested = nested.tolist()
    if isinstance(nested, (int, float)) and not isinstance(nested, bool):
        return [float(nested)]
    if isinstance(nested, (list, tuple)):
        return [x for item in nested for x in _flatten_numbers(item)]
    raise TypeError(f"Unexpected numeric element: {type(nested).__name__}")


def _call_unpack_fp32(unpack_fn: Callable[..., Any], shape: tuple[int, ...], raw_bytes: bytes) -> Any:
    params = list(inspect.signature(unpack_fn).parameters.values())
    if len(params) >= 2 and any(t in params[0].name.lower() for t in ("byte", "data", "raw", "buf", "payload")):
        return unpack_fn(raw_bytes, shape)
    try:
        return unpack_fn(shape, raw_bytes)
    except TypeError:
        return unpack_fn(raw_bytes, shape)


def _snapshot_l2_norm_and_bytes(
    path: Path, expected_layers: tuple[int, ...], expected_shape: tuple[int, ...]
) -> tuple[float, dict[int, bytes], dict[str, str]]:
    from strataq.snapshot import load_memory_snapshot, unpack_fp32_tensor

    loaded, meta = load_memory_snapshot(path)
    assert set(loaded.keys()) == set(expected_layers)
    sq_sum, raw_map = 0.0, {}
    for layer_idx in expected_layers:
        shape, raw_bytes = loaded[layer_idx]
        assert tuple(shape) == expected_shape
        raw_map[layer_idx] = bytes(raw_bytes)
        vals = _flatten_numbers(_call_unpack_fp32(unpack_fp32_tensor, tuple(shape), raw_bytes))
        assert all(math.isfinite(v) for v in vals)
        sq_sum += sum(v * v for v in vals)
    return math.sqrt(sq_sum), raw_map, meta


def _extract_ram_gb(plan: Any) -> float:
    val = extract_field(plan, *_RAM_FIELDS, default=None)
    is_bytes = val is None
    if is_bytes:
        val = extract_field(plan, "peak_host_ram_bytes", "host_ram_bytes", "ple_peak_ram_bytes", "ram_bytes")
    assert isinstance(val, (int, float)) and not isinstance(val, bool), f"Expected numeric RAM, got {val!r}"
    ram_gb = float(val) / 1e9 if is_bytes else float(val)
    assert math.isfinite(ram_gb) and ram_gb > 0.0
    return ram_gb


def _extract_tool_call(tc: Any) -> tuple[str, dict[str, Any]]:
    src = tc["function"] if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
    raw_name = extract_field(src, "name", "function_name")
    assert isinstance(raw_name, str) and bool(raw_name.strip()), f"Invalid tool call name: {raw_name!r}"
    args = extract_field(src, "arguments", "args", default={})
    if isinstance(args, str):
        args = json.loads(args)
    assert isinstance(args, dict)
    return raw_name, args


def _extract_resolved_path(res: Any) -> tuple[Path, bool | None]:
    if isinstance(res, (Path, str)):
        path_val, trust = res, None
    elif isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (Path, str)):
        path_val, trust = res
    else:
        path_val = extract_field(res, "path", "tokenizer_path", "source", "tokenizer_dir")
        trust = extract_field(res, "trust_remote_code", "allow_remote_code", default=None)
    assert isinstance(path_val, (Path, str)) and str(path_val).strip()
    if trust is not None:
        assert isinstance(trust, bool), f"trust_remote_code must be bool, got {trust!r}"
    return Path(path_val), trust


def _extract_epoch(stats: dict[str, Any]) -> int:
    val = extract_field(stats, "epoch", "session_epoch", "state_epoch", "lease_epoch", "revision", "version")
    assert isinstance(val, int) and not isinstance(val, bool)
    return val


def _extract_commit_counter(stats: dict[str, Any]) -> int:
    val = extract_field(
        stats, "commits", "num_commits", "commit_count", "committed_chunks",
        "committed_tokens", "tokens_committed", "total_tokens", "turn_count", "turns",
    )
    assert isinstance(val, int) and not isinstance(val, bool)
    return val


def _extract_reply_text(reply: Any) -> str:
    return reply if isinstance(reply, str) else str(extract_field(reply, "content", "text", "response", "reply"))


def _probe_reset_fn_clears_dict(reset_fn: Callable[..., Any]) -> bool:
    probe: dict[str, Any] = {"gdn_conv": [1.0, 2.0], "ple_conv": [3.0], "ple_ngram": [4.0]}
    try:
        res = reset_fn(probe)
    except (TypeError, AttributeError, KeyError, ValueError):
        return False
    target = probe if res is None else res
    return isinstance(target, dict) and (
        not target
        or all(v is None or v == [] or (isinstance(v, (list, tuple)) and all(x == 0 for x in v)) for v in target.values())
    )


def _resolve_cache_reset_callable(cache_policy_mod: Any, cfg: Any) -> Callable[[Any], Any] | None:
    for name in _RESET_FN_NAMES:
        fn = getattr(cache_policy_mod, name, None)
        if callable(fn):
            return fn
    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    for attr in _CACHE_POLICY_CANDIDATES:
        obj = getattr(cache_policy_mod, attr, None)
        if not callable(obj):
            continue
        inst = _call_with_config_sig(obj, cfg, allow_skip=True)
        if inst is _SKIP_PROBE:
            continue
        for mname in _RESET_METHOD_NAMES:
            method = getattr(inst, mname, None)
            if callable(method) and any(p.kind in pos_kinds for p in inspect.signature(method).parameters.values()):
                return method
    return None


def _assert_ple_patterns(patterns: Any) -> bool:
    if not (isinstance(patterns, (list, tuple, set, frozenset)) and patterns):
        return False
    assert any(tok in " ".join(str(p).lower() for p in patterns) for tok in ("ple", "ngram", "embed", "per_layer"))
    return True


def _tiny_state_geom(cfg: Any) -> tuple[tuple[int, ...], tuple[int, int, int, int]]:
    return tuple(cfg.strataq.memory_layer_indices), (1, cfg.strataq.num_heads, cfg.strataq.head_dim, cfg.strataq.head_dim)


# --- F6: StrataQQwen4MoeForCausalLM Backbone Wrapper & Hooks (2 CPU + 3 torch) ---


@pytest.mark.tier1
def test_f06_adapter_cpu_import_and_public_api_contract() -> None:
    """Adapter module imports cleanly on CPU and exposes all 6 contracted methods."""
    import strataq.backbone as backbone_pkg
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    assert hasattr(backbone_pkg, "__path__") and isinstance(StrataQQwen4MoeForCausalLM, type)
    min_arities = {
        "from_pretrained_qwen4": 2, "from_backbone_model": 2, "set_memory_read": 2,
        "commit_memory_states": 3, "save_strataq_adapter": 2, "load_strataq_adapter": 2,
    }
    for method_name, min_args in min_arities.items():
        method = getattr(StrataQQwen4MoeForCausalLM, method_name, None)
        assert callable(method), f"Missing contracted method: {method_name}"
        assert len(inspect.signature(method).parameters) >= min_args
    sig_bb = inspect.signature(StrataQQwen4MoeForCausalLM.from_backbone_model)
    if "init_from_backbone" in sig_bb.parameters:
        assert sig_bb.parameters["init_from_backbone"].default is True


@pytest.mark.tier1
def test_f06_qsa_hook_geometry_and_attention_contract() -> None:
    """Verify F6 adapter class contract, multi-geometry QSA hooks, and attention/precision modes."""
    import strataq.backbone.adapter as adapter_mod
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    assert adapter_mod.StrataQQwen4MoeForCausalLM is StrataQQwen4MoeForCausalLM and isinstance(StrataQQwen4MoeForCausalLM, type)
    for factory_name in ("from_pretrained_qwen4", "from_backbone_model"):
        f_params = list(inspect.signature(getattr(StrataQQwen4MoeForCausalLM, factory_name)).parameters.values())
        assert any(
            p.kind == inspect.Parameter.VAR_KEYWORD or any(t in p.name.lower() for t in ("config", "strataq", "memt", "cfg"))
            for p in f_params
        ), f"{factory_name} must accept a memt_config/config parameter"

    from strataq.config import StrataQMemoryConfig, StrataQConfig, Qwen4BackboneSpec

    canonical_cfg, tiny_cfg = _make_canonical_config(), _make_tiny_config()
    subset_cfg = StrataQConfig(backbone=Qwen4BackboneSpec(), strataq=StrataQMemoryConfig(memory_layer_indices=(3, 19, 39)))
    for geo_cfg, expected_layers in ((canonical_cfg, CANONICAL_MEMORY_LAYERS), (tiny_cfg, (3, 7)), (subset_cfg, (3, 19, 39))):
        assert isinstance(geo_cfg.validate(), list)
        layers = tuple(geo_cfg.strataq.memory_layer_indices)
        assert layers == expected_layers
        assert all(0 <= i < geo_cfg.backbone.num_hidden_layers and (i + 1) % geo_cfg.backbone.full_attention_interval == 0 for i in layers)
        assert geo_cfg.strataq.num_heads * geo_cfg.strataq.head_dim == geo_cfg.backbone.num_attention_heads * geo_cfg.backbone.head_dim
        assert tuple(geo_cfg.architectures) == (StrataQQwen4MoeForCausalLM.__name__,)
    assert subset_cfg.memory_param_count() * 10 == canonical_cfg.memory_param_count() * 3
    assert subset_cfg.state_bytes_fp32() * 10 == canonical_cfg.state_bytes_fp32() * 3
    for attn_impl in ("sdpa", "eager"):
        attn_cfg = StrataQConfig(backbone=Qwen4BackboneSpec(attn_implementation=attn_impl), strataq=StrataQMemoryConfig())
        assert isinstance(attn_cfg.validate(), list) and attn_cfg.backbone.attn_implementation == attn_impl
    for precision in ("bf16", "fp8", "int4"):
        prec_cfg = _make_canonical_config(backbone_precision=precision)
        assert isinstance(prec_cfg.validate(), list) and prec_cfg.backbone_precision == precision
    if importlib.util.find_spec("torch") is None:
        with pytest.raises((ImportError, RuntimeError)) as exc_info:
            try:
                StrataQQwen4MoeForCausalLM.from_pretrained_qwen4("Qwen/Qwen4-35B-A3B", canonical_cfg)
            except (TypeError, AttributeError):
                StrataQQwen4MoeForCausalLM.from_pretrained_qwen4("Qwen/Qwen4-35B-A3B", canonical_cfg.strataq)
        if not isinstance(exc_info.value, ImportError):
            assert any(tok in str(exc_info.value).lower() for tok in ("torch", "pytorch", "transformers"))


@pytest.mark.tier1
@pytest.mark.torch
def test_f06_from_backbone_model_freezes_backbone_and_trains_memory() -> None:
    """Wrapped backbone params remain frozen while memory blocks receive finite grads."""
    torch = require_torch()
    import strataq.backbone.synthetic as synthetic_mod
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    torch.manual_seed(7)
    tiny_cfg = _make_tiny_config()
    backbone = _build_synthetic_backbone(synthetic_mod, tiny_cfg)
    backbone_params = list(backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    assert len(backbone_ids) > 0

    model = _wrap_backbone(StrataQQwen4MoeForCausalLM, backbone, tiny_cfg)
    assert all(p.requires_grad is False for p in backbone_params)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(id(p) not in backbone_ids for p in trainable)
    assert sum(p.numel() for p in trainable) == tiny_cfg.memory_param_count()

    # Commit non-zero memory states first so Q @ M readout has non-zero gradients
    vocab_mod = min(tiny_cfg.backbone.vocab_size, 1024)
    prefix_ids = torch.arange(1, 11, dtype=torch.long).unsqueeze(0) % vocab_mod
    query_ids = torch.arange(11, 19, dtype=torch.long).unsqueeze(0) % vocab_mod
    committed = model.commit_memory_states(prefix_ids, _zero_torch_states(torch, tiny_cfg))
    model.set_memory_read(True)

    logits = _extract_logits(_forward_with_states(model, query_ids, committed))
    logits.float().pow(2).mean().backward()

    assert all(p.grad is None for p in backbone_params)
    nonzero_grads = 0
    for p in trainable:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            if p.grad.abs().max().item() > 0.0:
                nonzero_grads += 1
    assert nonzero_grads >= len(tiny_cfg.strataq.memory_layer_indices)


@pytest.mark.tier1
@pytest.mark.torch
def test_f06_set_memory_read_toggles_readout_vs_base_backbone() -> None:
    """``set_memory_read(False)`` matches base backbone; ``True`` shifts logits."""
    torch = require_torch()
    import strataq.backbone.synthetic as synthetic_mod
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    torch.manual_seed(19)
    tiny_cfg = _make_tiny_config()
    backbone = _build_synthetic_backbone(synthetic_mod, tiny_cfg)
    backbone.eval()

    vocab_mod = min(tiny_cfg.backbone.vocab_size, 1024)
    prefix_ids = torch.arange(2, 14, dtype=torch.long).unsqueeze(0) % vocab_mod
    query_ids = torch.arange(14, 22, dtype=torch.long).unsqueeze(0) % vocab_mod
    with torch.no_grad():
        base_logits = _extract_logits(backbone(input_ids=query_ids)).detach().clone()

    model = _wrap_backbone(StrataQQwen4MoeForCausalLM, backbone, tiny_cfg)
    model.eval()
    with torch.no_grad():
        committed = model.commit_memory_states(prefix_ids, _zero_torch_states(torch, tiny_cfg))
        model.set_memory_read(False)
        logits_off = _extract_logits(_forward_with_states(model, query_ids, committed))
        assert torch.allclose(logits_off.float(), base_logits.float(), atol=1e-4, rtol=1e-4)

        model.set_memory_read(True)
        logits_on = _extract_logits(_forward_with_states(model, query_ids, committed))
        assert tuple(logits_on.shape) == tuple(base_logits.shape) and torch.isfinite(logits_on).all()
        assert (logits_on.float() - logits_off.float()).abs().max().item() > 0.0


@pytest.mark.tier1
@pytest.mark.torch
def test_f06_commit_memory_states_and_adapter_roundtrip(tmp_path: Path) -> None:
    """Committed FP32 states have exact shapes and adapter save/load restores logits."""
    torch = require_torch()
    import strataq.backbone.synthetic as synthetic_mod
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    torch.manual_seed(23)
    tiny_cfg = _make_tiny_config()
    backbone = _build_synthetic_backbone(synthetic_mod, tiny_cfg)
    model = _wrap_backbone(StrataQQwen4MoeForCausalLM, backbone, tiny_cfg)
    model.eval()

    vocab_mod = min(tiny_cfg.backbone.vocab_size, 1024)
    prefix_ids = torch.arange(3, 15, dtype=torch.long).unsqueeze(0) % vocab_mod
    query_ids = torch.arange(15, 23, dtype=torch.long).unsqueeze(0) % vocab_mod

    with torch.no_grad():
        committed = model.commit_memory_states(prefix_ids, _zero_torch_states(torch, tiny_cfg))
        expected_shape = (1, tiny_cfg.strataq.num_heads, tiny_cfg.strataq.head_dim, tiny_cfg.strataq.head_dim)
        for layer_idx in tiny_cfg.strataq.memory_layer_indices:
            t = _extract_layer_tensor(committed, layer_idx)
            assert tuple(t.shape) == expected_shape and t.dtype == torch.float32
            assert torch.isfinite(t).all() and t.abs().sum().item() > 0.0

        model.set_memory_read(True)
        logits_before = _extract_logits(_forward_with_states(model, query_ids, committed)).clone()

        adapter_path = tmp_path / "memt_adapter.safetensors"
        model.save_strataq_adapter(adapter_path)
        assert adapter_path.is_file() and adapter_path.stat().st_size > 0
        _, hdr, payload_len = read_safetensors_header(adapter_path)
        entries = {k: v for k, v in hdr.items() if k != "__metadata__" and isinstance(v, dict)}
        dtypes = {str(v.get("dtype", "")).upper() for v in entries.values()}
        assert len(entries) > 0 and payload_len > 0 and dtypes.issubset({"F32", "BF16", "F16"})

        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.25)
        logits_perturbed = _extract_logits(_forward_with_states(model, query_ids, committed))
        diff_perturbed = (logits_perturbed.float() - logits_before.float()).abs().max().item()
        assert diff_perturbed > 1e-4

        model.load_strataq_adapter(adapter_path)
        logits_after = _extract_logits(_forward_with_states(model, query_ids, committed))
        if dtypes == {"F32"}:
            assert torch.allclose(logits_after.float(), logits_before.float(), atol=1e-5, rtol=1e-5)
        else:
            diff_after = (logits_after.float() - logits_before.float()).abs().max().item()
            assert torch.allclose(logits_after.float(), logits_before.float(), atol=5e-2, rtol=5e-2)
            assert diff_after < diff_perturbed
            adapter_path_2 = tmp_path / "memt_adapter_round2.safetensors"
            model.save_strataq_adapter(adapter_path_2)
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.25)
            model.load_strataq_adapter(adapter_path_2)
            logits_after_2 = _extract_logits(_forward_with_states(model, query_ids, committed))
            assert torch.allclose(logits_after_2.float(), logits_after.float(), atol=1e-5, rtol=1e-5)


# --- F7: Layer-2 PLE CPU Offload & 3-State Hybrid Cache Isolation (4 CPU + 1 torch) ---


@pytest.mark.tier1
def test_f07_ple_offload_and_cache_policy_cpu_import_and_canonical_defaults() -> None:
    """PLE offload & cache policy modules import cleanly on CPU with real symbols."""
    import strataq.backbone.cache_policy as cache_policy_mod
    import strataq.backbone.ple_offload as ple_offload_mod

    for mod in (ple_offload_mod, cache_policy_mod):
        own_symbols = [
            name for name in dir(mod)
            if not name.startswith("_")
            and getattr(getattr(mod, name), "__module__", None) == mod.__name__
            and (inspect.isfunction(getattr(mod, name)) or inspect.isclass(getattr(mod, name)))
        ]
        assert len(own_symbols) >= 1, f"{mod.__name__} defines no public functions/classes"

    cfg = _make_canonical_config()
    assert tuple(cfg.backbone.ple_layer_ids) == (2,)
    assert (cfg.ple_device, cfg.ple_precision, cfg.sharded_ple_loader) == ("cpu", "bf16", True)
    assert (cfg.backbone.ngram_vocab_size_base, cfg.backbone.split_ngram_parts) == (10_000_000, 128)
    assert cfg.strataq.linear_attention_state_policy == "reset_per_chunk"
    assert 2 not in tuple(cfg.strataq.memory_layer_indices)
    assert (2 + 1) % cfg.backbone.full_attention_interval != 0


@pytest.mark.tier1
def test_f07_ple_offload_cpu_placement_and_sharded_peak_ram_avoidance() -> None:
    """Verify 20.48B PLE footprint, sharded RAM savings, and ple_offload CPU contract."""
    from strataq.config import plan_colab_resources

    cfg_sharded = _make_canonical_config(ple_device="cpu", ple_precision="bf16", sharded_ple_loader=True)
    cfg_unsharded = _make_canonical_config(ple_device="cpu", ple_precision="bf16", sharded_ple_loader=False)

    ple_params = cfg_sharded.backbone.ngram_vocab_size_base * cfg_sharded.backbone.hidden_size
    assert ple_params == 20_480_000_000 and ple_params * 2 == 40_960_000_000 and ple_params * 4 == 81_920_000_000

    plan_s = plan_colab_resources(cfg_sharded, "A100_40GB", mode="train")
    plan_u = plan_colab_resources(cfg_unsharded, "A100_40GB", mode="train")
    ram_s, ram_u = _extract_ram_gb(plan_s), _extract_ram_gb(plan_u)
    assert ram_u - ram_s >= 20.0 and ram_u >= 70.0
    raw_vram_s, raw_vram_u = extract_field(plan_s, *_VRAM_FIELDS), extract_field(plan_u, *_VRAM_FIELDS)
    assert not isinstance(raw_vram_s, bool) and not isinstance(raw_vram_u, bool)
    vram_s, vram_u = float(raw_vram_s), float(raw_vram_u)
    assert math.isfinite(vram_s) and 0.0 < vram_s <= 96.0 and math.isclose(vram_s, vram_u, rel_tol=0.05)

    import strataq.backbone.ple_offload as ple_offload_mod

    verified = 0
    for attr in ("NO_PLACEMENT_PARAMS", "PLE_NO_PLACEMENT_PARAMS", "DEFAULT_NO_PLACEMENT_PARAMS", "no_placement_params", "get_no_placement_params", "ple_no_placement_params"):
        obj = getattr(ple_offload_mod, attr, None)
        if obj is None:
            continue
        patterns = _call_with_config_sig(obj, cfg_sharded, allow_skip=True) if callable(obj) else obj
        if patterns is not _SKIP_PROBE and _assert_ple_patterns(patterns):
            verified += 1
            break

    unit_pairs = (
        (("sharded_peak_bytes", "peak_ram_bytes", "sharded_bytes"), ("naive_peak_bytes", "concat_peak_bytes", "unsharded_peak_bytes", "naive_bytes")),
        (("sharded_peak_gb", "peak_ram_gb", "estimated_ram_gb", "sharded_ram_gb"), ("naive_peak_gb", "concat_peak_gb", "unsharded_peak_gb", "naive_ram_gb")),
    )
    for attr in (
        "plan_ple_offload", "build_ple_offload_plan", "create_ple_offload_plan", "estimate_ple_memory", "estimate_ple_ram",
        "estimate_ple_ram_gb", "estimate_ple_memory_bytes", "describe_ple_offload", "offload_ple_to_cpu",
        "PLEOffloadPlan", "PLEOffloadConfig", "PLEOffloadManager", "ShardedPLELoader",
    ):
        obj = getattr(ple_offload_mod, attr, None)
        if obj is None or not callable(obj):
            continue
        checked_domain_prop = inspect.isclass(obj) and _assert_ple_patterns(extract_field(obj, "_no_placement_params", "no_placement_params", default=None))
        result = _call_with_config_sig(obj, cfg_sharded, allow_skip=True)
        if result is not _SKIP_PROBE:
            device = extract_field(result, "device", "ple_device", "placement", "target_device", default=None)
            if device is not None:
                assert str(device).lower() == "cpu"
                checked_domain_prop = True
            for s_keys, n_keys in unit_pairs:
                s_val, n_val = extract_field(result, *s_keys, default=None), extract_field(result, *n_keys, default=None)
                if s_val is not None and n_val is not None:
                    assert not isinstance(s_val, bool) and not isinstance(n_val, bool) and 0.0 < float(s_val) < float(n_val)
                    checked_domain_prop = True
            if _assert_ple_patterns(extract_field(result, "_no_placement_params", "no_placement_params", default=None)):
                checked_domain_prop = True
        if checked_domain_prop:
            verified += 1
            break

    assert verified >= 1, "ple_offload must expose a concrete CPU placement or sharded PLE offload contract"


@pytest.mark.tier1
def test_f07_three_state_hybrid_cache_policy_contract() -> None:
    """Verify 3-state linear-attention + QSA compressed cache reset_per_chunk contract."""
    import strataq.backbone.cache_policy as cache_policy_mod

    cfg = _make_canonical_config()
    assert cfg.strataq.linear_attention_state_policy == "reset_per_chunk"
    assert (cfg.backbone.linear_conv_kernel_dim, cfg.backbone.indexer_compress_ratio, cfg.backbone.indexer_budget) == (4, 4, 2048)
    assert cfg.backbone.indexer_budget % cfg.backbone.indexer_compress_ratio == 0

    verified = 0
    for attr in ("DEFAULT_CACHE_POLICY", "LINEAR_ATTENTION_STATE_POLICY", "CACHE_POLICY", "STATE_POLICY"):
        val = getattr(cache_policy_mod, attr, None)
        if isinstance(val, str):
            assert val == "reset_per_chunk"
            verified += 1
            break
    for attr in ("NUMBER_OF_STATES", "NUM_LINEAR_STATES", "LINEAR_ATTENTION_NUM_STATES", "NUM_CACHE_STATES"):
        val = getattr(cache_policy_mod, attr, None)
        if isinstance(val, int) and not isinstance(val, bool):
            assert val == 3
            verified += 1
            break
    for attr in _CACHE_POLICY_CANDIDATES:
        obj = getattr(cache_policy_mod, attr, None)
        if obj is None or not callable(obj):
            continue
        policy_obj = _call_with_config_sig(obj, cfg, allow_skip=True)
        if policy_obj is _SKIP_PROBE:
            continue
        checked_domain_prop = False
        policy_name = extract_field(policy_obj, "policy", "state_policy", "linear_attention_state_policy", default=None)
        if policy_name is not None:
            assert str(policy_name) == "reset_per_chunk"
            checked_domain_prop = True
        num_states = extract_field(policy_obj, "number_of_states", "num_linear_states", "linear_state_count", "num_states", default=None)
        if num_states is not None:
            assert isinstance(num_states, int) and not isinstance(num_states, bool) and num_states == 3
            checked_domain_prop = True
        state_names = extract_field(policy_obj, "state_names", "linear_states", "states_to_reset", default=None)
        if isinstance(state_names, (list, tuple, set, frozenset)) and len(state_names) == 3:
            assert any(tok in " ".join(str(s).lower() for s in state_names) for tok in ("gdn", "conv", "ple", "ngram"))
            checked_domain_prop = True
        if checked_domain_prop:
            verified += 1
            break
    for reset_name in _RESET_FN_NAMES:
        reset_fn = getattr(cache_policy_mod, reset_name, None)
        if callable(reset_fn):
            assert len(inspect.signature(reset_fn).parameters) >= 1
            if _probe_reset_fn_clears_dict(reset_fn):
                verified += 1
            break
    assert verified >= 1, "cache_policy must expose a concrete 3-state policy or functional chunk reset API"


@pytest.mark.tier1
def test_f07_fp8_vs_bf16_and_sharded_ple_host_ram_budget() -> None:
    """Compare BF16 vs FP8 and sharded vs unsharded PLE host RAM across Colab SKUs."""
    from strataq.config import plan_colab_resources

    cfg_bf16_u = _make_canonical_config(ple_precision="bf16", sharded_ple_loader=False)
    cfg_bf16_s = _make_canonical_config(ple_precision="bf16", sharded_ple_loader=True)
    cfg_fp8_u = _make_canonical_config(backbone_precision="fp8", ple_precision="fp8", sharded_ple_loader=False)
    cfg_fp8_s = _make_canonical_config(backbone_precision="fp8", ple_precision="fp8", sharded_ple_loader=True)
    for cfg in (cfg_bf16_u, cfg_bf16_s, cfg_fp8_u, cfg_fp8_s):
        assert isinstance(cfg.validate(), list)

    for sku in ("A100_80GB", "A100_40GB"):
        p_bf16_u = plan_colab_resources(cfg_bf16_u, sku, mode="train")
        ram_bf16_u = _extract_ram_gb(p_bf16_u)
        ram_bf16_s = _extract_ram_gb(plan_colab_resources(cfg_bf16_s, sku, mode="train"))
        ram_fp8_u = _extract_ram_gb(plan_colab_resources(cfg_fp8_u, sku, mode="train"))
        ram_fp8_s = _extract_ram_gb(plan_colab_resources(cfg_fp8_s, sku, mode="train"))

        assert ram_bf16_s - ram_fp8_s >= 15.0
        assert ram_bf16_s < ram_bf16_u and ram_fp8_s < ram_fp8_u

        if sku == "A100_40GB":
            feasible_u = extract_field(p_bf16_u, *_FEASIBLE_FIELDS)
            joined_w = " ".join(str(w).lower() for w in extract_field(p_bf16_u, *_WARNING_FIELDS, default=[]))
            assert (feasible_u is False) or any(tok in joined_w for tok in ("ple", "ram", "concat", "82"))
            assert ram_fp8_s < 83.5


@pytest.mark.tier1
@pytest.mark.torch
def test_f07_torch_chunk_cache_reset_isolates_chunks_without_leak() -> None:
    """Resetting hybrid 3-state cache eliminates chunk-1 state leakage into chunk 2."""
    torch = require_torch()
    import strataq.backbone.cache_policy as cache_policy_mod
    import strataq.backbone.synthetic as synthetic_mod

    torch.manual_seed(31)
    tiny_cfg = _make_tiny_config()
    backbone = _build_synthetic_backbone(synthetic_mod, tiny_cfg)
    backbone.eval()

    reset_fn = _resolve_cache_reset_callable(cache_policy_mod, tiny_cfg)
    assert reset_fn is not None, "cache_policy must expose a chunk reset function or policy reset method"

    vocab_mod = min(tiny_cfg.backbone.vocab_size, 1024)
    chunk1 = torch.arange(1, 13, dtype=torch.long).unsqueeze(0) % vocab_mod
    chunk2 = torch.arange(20, 32, dtype=torch.long).unsqueeze(0) % vocab_mod

    with torch.no_grad():
        logits_fresh = _extract_logits(backbone(input_ids=chunk2, use_cache=True)).clone()
        out_c1 = backbone(input_ids=chunk1, use_cache=True)
        cache_c1 = extract_field(out_c1, "past_key_values", default=None)
        assert cache_c1 is not None, "Synthetic backbone must return past_key_values"

        # Non-vacuous control: unreset cache from chunk 1 must perturb chunk 2 logits
        logits_unreset = _extract_logits(backbone(input_ids=chunk2, past_key_values=cache_c1, use_cache=True))
        assert not torch.allclose(logits_unreset.float(), logits_fresh.float(), atol=1e-5, rtol=1e-5)

        out_c1_b = backbone(input_ids=chunk1, use_cache=True)
        cache_b = extract_field(out_c1_b, "past_key_values", default=None)
        assert cache_b is not None
        reset_res = reset_fn(cache_b)
        reset_cache = cache_b if reset_res is None else reset_res
        logits_after_reset = _extract_logits(backbone(input_ids=chunk2, past_key_values=reset_cache, use_cache=True))
        assert torch.allclose(logits_after_reset.float(), logits_fresh.float(), atol=1e-4, rtol=1e-4)


# --- F8: Dual Qwen4 Tokenizer, Chat Formatting & Response Parser (5 tests) ---


@pytest.mark.tier1
def test_f08_format_messages_reasoning_efforts_and_generation_prompt() -> None:
    """All 4 reasoning effort levels produce distinct prompts and generation suffix."""
    from strataq.tokenizer import Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    messages = [
        {"role": "system", "content": "You are a Qwen4 memory engine."},
        {"role": "user", "content": "Remember that my kitten is named memmy."},
    ]

    formatted: dict[str, str] = {}
    for effort in ("xhigh", "high", "low", "off"):
        prompt = adapter.format_messages(messages, reasoning_effort=effort, preserve_thinking=True, add_generation_prompt=True)
        assert isinstance(prompt, str) and len(prompt) > 0
        assert 0 <= prompt.find("You are a Qwen4 memory engine.") < prompt.find("Remember that my kitten is named memmy.")
        formatted[effort] = prompt
    assert len(set(formatted.values())) == 4

    with_gen = formatted["high"]
    without_gen = adapter.format_messages(messages, reasoning_effort="high", preserve_thinking=True, add_generation_prompt=False)
    assert len(with_gen) > len(without_gen) and with_gen != without_gen
    user_marker = "Remember that my kitten is named memmy."
    suffix = with_gen[len(without_gen) :] if with_gen.startswith(without_gen) else with_gen[with_gen.rfind(user_marker) + len(user_marker) :]
    assert "assistant" in suffix.lower()


@pytest.mark.tier1
def test_f08_format_messages_preserve_thinking_true_vs_false() -> None:
    """``preserve_thinking`` retains vs strips historical ``<think>`` blocks cleanly."""
    from strataq.tokenizer import Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    messages = [
        {"role": "user", "content": "My kitten is named memmy."},
        {"role": "assistant", "content": "<think>Internal reasoning about memmy.</think>\nYour kitten is named memmy."},
        {"role": "user", "content": "What is my kitten's name?"},
    ]

    kept = adapter.format_messages(messages, reasoning_effort="high", preserve_thinking=True)
    stripped = adapter.format_messages(messages, reasoning_effort="high", preserve_thinking=False)

    assert "Internal reasoning about memmy." in kept and "<think>" in kept and "</think>" in kept
    assert "Your kitten is named memmy." in kept and "What is my kitten's name?" in kept
    assert "Internal reasoning about memmy." not in stripped
    assert "Your kitten is named memmy." in stripped and "My kitten is named memmy." in stripped
    assert "What is my kitten's name?" in stripped and len(kept) > len(stripped)


@pytest.mark.tier1
def test_f08_parse_response_thinking_and_plain_text() -> None:
    """Parse ``<think>`` + visible content and plain-text responses accurately."""
    from strataq.tokenizer import ParsedResponse, Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    parsed = adapter.parse_response("<think>Step 1: recall fact.\nStep 2: verify.</think>\nThe kitten is named memmy.")
    assert isinstance(parsed, ParsedResponse)
    assert parsed.thinking.strip() == "Step 1: recall fact.\nStep 2: verify."
    assert parsed.content.strip() == "The kitten is named memmy."
    assert "<think>" not in parsed.content and "</think>" not in parsed.content
    assert list(parsed.tool_calls) == []

    plain = adapter.parse_response("Direct answer only.")
    assert isinstance(plain, ParsedResponse) and plain.thinking in ("", None)
    assert plain.content.strip() == "Direct answer only." and list(plain.tool_calls) == []


@pytest.mark.tier1
def test_f08_parse_response_thinking_and_multiple_tool_calls() -> None:
    """Parse response containing reasoning, visible prose, and two JSON tool calls."""
    from strataq.tokenizer import ParsedResponse, Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    raw = (
        "<think>Need GPU plan and snapshot check.</think>\nChecking resources now.\n"
        '<tool_call>{"name": "plan_resources", "arguments": {"gpu": "G4_96GB", "mode": "train"}}</tool_call>\n'
        '<tool_call>{"name": "inspect_snapshot", "arguments": {"path": "/tmp/mem.safetensors"}}</tool_call>'
    )
    parsed = adapter.parse_response(raw)
    assert isinstance(parsed, ParsedResponse)
    assert parsed.thinking.strip() == "Need GPU plan and snapshot check."
    assert "Checking resources now." in parsed.content
    assert "<think>" not in parsed.content and "<tool_call>" not in parsed.content
    assert len(parsed.tool_calls) == 2

    assert _extract_tool_call(parsed.tool_calls[0]) == ("plan_resources", {"gpu": "G4_96GB", "mode": "train"})
    assert _extract_tool_call(parsed.tool_calls[1]) == ("inspect_snapshot", {"path": "/tmp/mem.safetensors"})


@pytest.mark.tier1
def test_f08_resolve_tokenizer_source_compat_vs_root(tmp_path: Path) -> None:
    """Auto-prefer ``tokenizer-compat/`` without remote code; root with remote code."""
    from strataq.tokenizer import Qwen4ChatAdapter

    model_dir = tmp_path / "qwen4_model"
    compat_dir = model_dir / "tokenizer-compat"
    compat_dir.mkdir(parents=True)
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}), encoding="utf-8")
    (model_dir / "tokenization_qwen4.py").write_text("# root tiktoken tokenizer\n", encoding="utf-8")
    (model_dir / "vocab.tiktoken").write_text("YQ== 0\n", encoding="utf-8")
    (compat_dir / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast"}), encoding="utf-8")
    (compat_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    adapter = Qwen4ChatAdapter()
    compat_path, compat_trust = _extract_resolved_path(adapter.resolve_tokenizer_source(model_dir, allow_remote_code=False))
    assert compat_path.resolve() == compat_dir.resolve()
    if compat_trust is not None:
        assert compat_trust is False

    root_path, root_trust = _extract_resolved_path(adapter.resolve_tokenizer_source(model_dir, allow_remote_code=True))
    assert root_path.resolve() == model_dir.resolve()
    if root_trust is not None:
        assert root_trust is True

    from strataq.config import Qwen4BackboneSpec

    assert tuple(Qwen4BackboneSpec().eos_token_id) == CANONICAL_EOS_TOKEN_IDS


# --- F9: Stateful StrataQSession Lifecycle API (5 tests) ---


@pytest.mark.tier1
def test_f09_session_chat_commit_and_state_stats(tmp_path: Path) -> None:
    """``chat(..., commit=True)`` returns text, advances stats, and writes state."""
    from strataq.session import StrataQSession

    tiny_cfg = _make_tiny_config()
    expected_layers, expected_shape = _tiny_state_geom(tiny_cfg)
    session = _create_session(StrataQSession, tiny_cfg)
    stats_before = session.get_state_stats()
    assert isinstance(stats_before, dict) and len(stats_before) > 0
    commits_before = _extract_commit_counter(stats_before)

    reply_text = _extract_reply_text(session.chat("Remember that the launch code is ALPHA-742.", commit=True))
    assert isinstance(reply_text, str) and len(reply_text.strip()) > 0
    stats_after = session.get_state_stats()
    _extract_epoch(stats_after)
    assert _extract_commit_counter(stats_after) > commits_before

    num_layers = extract_field(stats_after, "num_layers", "layer_count", "memory_layers", "layers", default=None)
    if isinstance(num_layers, int):
        assert num_layers == len(expected_layers)
    elif isinstance(num_layers, (list, tuple)):
        assert len(num_layers) == len(expected_layers)
    state_bytes = extract_field(stats_after, "state_bytes", "state_bytes_fp32", "total_bytes", "bytes", default=None)
    if state_bytes is not None:
        assert int(state_bytes) == tiny_cfg.state_bytes_fp32()

    snap_path = tmp_path / "chat_commit.safetensors"
    session.save_state(snap_path)
    l2_norm, _, _ = _snapshot_l2_norm_and_bytes(snap_path, expected_layers, expected_shape)
    assert l2_norm > 0.0


@pytest.mark.tier1
def test_f09_session_ingest_and_commit_history_advance_state(tmp_path: Path) -> None:
    """``ingest`` and ``commit_history`` write and genuinely mutate memory states."""
    from strataq.session import StrataQSession

    tiny_cfg = _make_tiny_config()
    expected_layers, expected_shape = _tiny_state_geom(tiny_cfg)
    session = _create_session(StrataQSession, tiny_cfg)
    c0 = _extract_commit_counter(session.get_state_stats())
    session.ingest("My kitten is named memmy.")
    session.ingest(["Chunk A: codename Orion.", "Chunk B: model Qwen4-35B-A3B."])
    c1 = _extract_commit_counter(session.get_state_stats())
    assert c1 > c0

    snap1 = tmp_path / "after_ingest.safetensors"
    session.save_state(snap1)
    norm1, bytes1, _ = _snapshot_l2_norm_and_bytes(snap1, expected_layers, expected_shape)
    assert norm1 > 0.0

    session.commit_history([
        {"role": "user", "content": "Deadline is Friday."},
        {"role": "assistant", "content": "<think>Save deadline.</think>\nRecorded Friday."},
    ])
    assert _extract_commit_counter(session.get_state_stats()) > c1
    snap2 = tmp_path / "after_history.safetensors"
    session.save_state(snap2)
    norm2, bytes2, _ = _snapshot_l2_norm_and_bytes(snap2, expected_layers, expected_shape)
    assert norm2 > 0.0 and bytes2 != bytes1


@pytest.mark.tier1
def test_f09_session_save_and_load_state_safetensors_roundtrip(tmp_path: Path) -> None:
    """Session snapshots satisfy ``memt-memory-v1`` wire format and reload bit-exact."""
    from strataq.session import StrataQSession

    tiny_cfg = _make_tiny_config()
    expected_layers, shape_tup = _tiny_state_geom(tiny_cfg)
    session_a = _create_session(StrataQSession, tiny_cfg)
    session_a.ingest("Persistent preference: respond in metric units.")
    snap_a = tmp_path / "session_a.safetensors"
    session_a.save_state(snap_a)

    from strataq.snapshot import SNAPSHOT_CODEC, SNAPSHOT_FORMAT, load_memory_snapshot

    header_len, header, payload_len = read_safetensors_header(snap_a)
    assert header_len > 0 and payload_len == tiny_cfg.state_bytes_fp32()
    meta_hdr = header["__metadata__"]
    assert (meta_hdr["format"], meta_hdr["codec"]) == (SNAPSHOT_FORMAT, SNAPSHOT_CODEC)
    assert re.fullmatch(r"[0-9a-f]{64}", meta_hdr["identity"]) is not None
    for layer_idx in expected_layers:
        assert header[f"memory.{layer_idx}"]["dtype"] == "F32" and header[f"memory.{layer_idx}"]["shape"] == list(shape_tup)

    tensors_a, meta_a = load_memory_snapshot(snap_a)
    session_b = _create_session(StrataQSession, tiny_cfg)
    session_b.load_state(snap_a)
    snap_b = tmp_path / "session_b.safetensors"
    session_b.save_state(snap_b)

    tensors_b, meta_b = load_memory_snapshot(snap_b, expected_identity=meta_a["identity"])
    assert meta_b["identity"] == meta_a["identity"] and set(tensors_b.keys()) == set(tensors_a.keys()) == set(expected_layers)
    for layer_idx in expected_layers:
        assert tuple(tensors_b[layer_idx][0]) == tuple(tensors_a[layer_idx][0])
        assert bytes(tensors_b[layer_idx][1]) == bytes(tensors_a[layer_idx][1])
    state_bytes_b = extract_field(session_b.get_state_stats(), "state_bytes", "state_bytes_fp32", "total_bytes", "bytes", default=None)
    if state_bytes_b is not None:
        assert int(state_bytes_b) == tiny_cfg.state_bytes_fp32()


@pytest.mark.tier1
def test_f09_session_set_memory_read_toggle(tmp_path: Path) -> None:
    """Toggling ``set_memory_read`` updates session flag without corrupting state."""
    from strataq.session import StrataQSession

    tiny_cfg = _make_tiny_config()
    expected_layers, expected_shape = _tiny_state_geom(tiny_cfg)
    session = _create_session(StrataQSession, tiny_cfg)
    session.ingest("My favorite color is cerulean.")
    snap_base = tmp_path / "base.safetensors"
    session.save_state(snap_base)
    _, bytes_base, _ = _snapshot_l2_norm_and_bytes(snap_base, expected_layers, expected_shape)

    for enabled in (False, True):
        session.set_memory_read(enabled)
        flag = extract_field(
            session.get_state_stats(), "memory_read", "memory_read_enabled", "read_enabled",
            default=getattr(session, "memory_read", getattr(session, "memory_read_enabled", None)),
        )
        assert flag is enabled
        assert len(_extract_reply_text(session.chat("What is my favorite color?", commit=False)).strip()) > 0

    snap_after = tmp_path / "after_toggle.safetensors"
    session.save_state(snap_after)
    _, bytes_after, _ = _snapshot_l2_norm_and_bytes(snap_after, expected_layers, expected_shape)
    assert bytes_after == bytes_base


@pytest.mark.tier1
def test_f09_session_reset_clears_state_and_advances_epoch(tmp_path: Path) -> None:
    """``reset()`` zeroes/clears memory states and strictly advances epoch."""
    from strataq.session import StrataQSession

    tiny_cfg = _make_tiny_config()
    expected_layers, expected_shape = _tiny_state_geom(tiny_cfg)
    session = _create_session(StrataQSession, tiny_cfg)
    epoch_0 = _extract_epoch(session.get_state_stats())
    session.ingest("Secret token DELTA-9000.")
    session.commit_history([{"role": "user", "content": "Store DELTA-9000."}])
    pre_path = tmp_path / "pre_reset.safetensors"
    session.save_state(pre_path)
    pre_norm, _, _ = _snapshot_l2_norm_and_bytes(pre_path, expected_layers, expected_shape)
    assert pre_norm > 0.0

    session.reset()
    epoch_1 = _extract_epoch(session.get_state_stats())
    assert epoch_1 > epoch_0
    post_path = tmp_path / "post_reset.safetensors"
    session.save_state(post_path)

    from strataq.snapshot import load_memory_snapshot, unpack_fp32_tensor

    tensors_post, _ = load_memory_snapshot(post_path)
    if tensors_post:
        sq_sum = sum(
            v * v
            for shape, raw_bytes in tensors_post.values()
            for v in _flatten_numbers(_call_unpack_fp32(unpack_fp32_tensor, tuple(shape), raw_bytes))
        )
        assert math.sqrt(sq_sum) == 0.0 < pre_norm
    else:
        assert tensors_post == {}
    session.reset()
    assert _extract_epoch(session.get_state_stats()) > epoch_1
