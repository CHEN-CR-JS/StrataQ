"""Tier 2 E2E edges for F6-F9 (F6:3+2t, F7:4+1t, F8:5, F9:5; zero heavy top-level imports)."""

from __future__ import annotations

import copy
import enum
import importlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    SRC_DIR,
    build_canonical_config_dict,
    build_tiny_config_dict,
    corrupt_safetensors_header_length,
    extract_field,
    require_torch,
    rewrite_safetensors_header,
    truncate_file,
)

# --- Pure-Python Shared Helpers (Stdlib Only at Top Level) ---
_RAM_GB_FIELDS = ("peak_host_ram_gb", "estimated_host_ram_gb", "host_ram_gb", "ram_gb", "cpu_ram_gb", "estimated_ram_gb", "peak_ram_gb", "host_ram_gib", "ram_gib", "peak_ram_gib")
_RAM_BYTE_FIELDS = ("peak_host_ram_bytes", "estimated_host_ram_bytes", "host_ram_bytes", "ram_bytes", "peak_ram_bytes", "cpu_ram_bytes")
_HOST_RAM_PARAM_NAMES = ("host_ram_gb", "available_ram_gb", "ram_gb", "cpu_ram_gb", "system_ram_gb", "max_host_ram_gb")
_WARNING_FIELDS = ("warnings", "warning_messages", "hazards")
_ADAPTER_RUNTIME_METHODS = frozenset({"from_backbone_model", "from_pretrained_qwen4", "set_memory_read", "commit_memory_states", "save_strataq_adapter", "load_strataq_adapter"})
_UNSATISFIABLE_PARAM_NAMES = frozenset({"model", "backbone_model", "path", "file", "file_path", "model_dir", "model_id", "model_id_or_path", "input_ids", "ple_input_ids", "hidden_states", "cache", "past_key_values",
    "states", "state", "tensor", "weights", "blocks", "ram_gb", "host_ram_gb", "available_ram_gb", "cpu_ram_gb", "system_ram_gb", "max_host_ram_gb", "bytes", "num_bytes", "layer_idx", "ple_layer_ids", "eos_token_id", "memory_layer_indices", "seq_len", "batch_size"})
_PATH_PARAM_SUFFIXES = ("_path", "_dir", "_file", "_folder", "_root")
_PATH_PARAM_SUBSTRS = ("checkpoint", "ckpt")
_SCALAR_ANN_TYPES = (bool, int, float, bytes, Path)
_SCALAR_ANN_NAMES = frozenset({"bool", "int", "float", "bytes", "path", "pathlib.path", "os.pathlike", "builtins.bool", "builtins.int", "builtins.float", "builtins.bytes"})
_PATH_ANN_NAMES = frozenset({"path", "purepath", "pathlib.path", "pathlib.purepath", "os.pathlike", "pathlike"})
_COLLECTION_ANN_NAMES = frozenset({"tuple", "list", "set", "frozenset", "dict", "sequence", "mapping", "iterable"})
_STR_ANN_NAMES = frozenset({"str", "builtins.str"})
_STR_NAME_TOKENS = ("policy", "state_policy")
_GENERIC_STR_NAME_TOKENS = ("mode", "strategy")
_VALIDATOR_VERBS = ("validate", "check", "verify", "guard", "assert")
_RISK_FLAGS = ("oom_risk", "has_oom_risk", "exceeds_ram", "is_oom_risk", "ram_oom_risk")
_SAFETY_FLAGS = ("feasible", "is_feasible", "safe", "is_safe", "fits_host_ram", "fits_ram")


def _as_finite_float(val: Any, label: str = "number") -> float:
    assert not isinstance(val, bool) and isinstance(val, (int, float)), f"Bad {label}: {val!r}"
    out = float(val)
    assert math.isfinite(out), f"Non-finite {label}: {out!r}"
    return out


def _extract_gb(obj: Any, gb_names: Sequence[str], byte_names: Sequence[str], *, required: bool = False) -> float | None:
    if (raw_gb := extract_field(obj, *gb_names, default=None)) is not None:
        return _as_finite_float(raw_gb, "GB estimate")
    if (raw_bytes := extract_field(obj, *byte_names, default=None)) is not None:
        return _as_finite_float(raw_bytes, "byte estimate") / float(1024**3)
    if required:
        raise AssertionError(f"Missing fields {tuple(gb_names) + tuple(byte_names)!r} on {obj!r}")
    return None


def _extract_warnings(obj: Any) -> list[str]:
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        return [str(item) for item in obj] if all(isinstance(item, str) for item in obj) else []
    raw = extract_field(obj, *_WARNING_FIELDS, default=())
    if raw is None:
        return []
    assert isinstance(raw, Sequence) and not isinstance(raw, (str, bytes))
    return [str(item) for item in raw]


def _make_mutated_config(base_dict: dict[str, Any], section: str | None, **updates: Any) -> Any:
    from strataq.config import StrataQConfig

    cfg = StrataQConfig.from_dict(copy.deepcopy(base_dict))
    assert isinstance(cfg.validate(), list)
    target = cfg if section is None else getattr(cfg, section)
    for k, v in updates.items():
        assert hasattr(target, k), f"{type(target).__name__} missing expected config attribute {k!r}"
        cur = getattr(target, k)
        val: Any = tuple(v) if isinstance(cur, tuple) and isinstance(v, list) else (list(v) if isinstance(cur, list) and isinstance(v, tuple) else copy.deepcopy(v))
        object.__setattr__(target, k, val)
    return cfg


def _discover_config_callables(mod: Any) -> list[tuple[str, Callable[..., Any]]]:
    exported = list(getattr(mod, "__all__", ()))
    items: list[tuple[str, Callable[..., Any]]] = []
    seen: set[int] = set()
    for name in exported or [n for n in dir(mod) if not n.startswith("_")]:
        obj = getattr(mod, name, None)
        if obj is None or not callable(obj):
            continue
        obj_mod = getattr(obj, "__module__", "")
        if obj_mod and obj_mod != mod.__name__ and name not in exported:
            continue
        if isinstance(obj, type) and issubclass(obj, BaseException):
            continue
        if not (isinstance(obj, type) and issubclass(obj, enum.Enum)) and id(obj) not in seen:
            seen.add(id(obj))
            items.append((f"{mod.__name__}.{name}", obj))
        if isinstance(obj, type):
            for attr in dir(obj):
                if not attr.startswith("_") and (attr == "from_config" or any(v in attr.lower() for v in _VALIDATOR_VERBS)):
                    raw = inspect.getattr_static(obj, attr, None)
                    if not isinstance(raw, (classmethod, staticmethod)):
                        continue
                    member = getattr(obj, attr, None)
                    if callable(member):
                        items.append((f"{mod.__name__}.{name}.{attr}", member))
    assert items, f"Module {mod.__name__} exposed zero public callables"
    return items


def _split_top_level(text: str, sep: str) -> list[str]:
    parts, start, depth = [], 0, 0
    for i, ch in enumerate(text):
        depth = depth + 1 if ch in "([" else (max(0, depth - 1) if ch in ")]" else depth)
        if ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return [*parts, text[start:]]


def _ann_tokens(ann: Any) -> set[str]:
    if ann is inspect.Parameter.empty:
        return set()
    pending, tokens = [ann.__name__ if isinstance(ann, type) else str(ann)], set()
    while pending:
        if not (cur := pending.pop().strip()):
            continue
        if len(pipe_parts := _split_top_level(cur, "|")) > 1:
            pending.extend(pipe_parts)
            continue
        for prefix in ("typing.Optional[", "Optional[", "typing.Union[", "Union["):
            if cur.startswith(prefix) and cur.endswith("]"):
                inner = cur[len(prefix):-1]
                pending.extend(_split_top_level(inner, ",") if "Union[" in prefix else [inner])
                break
        else:
            tokens.add(cur.lower())
    return tokens - {"none", "nonetype", "types.nonetype"}


def _is_non_config_ann(tok: str) -> bool:
    base = tok.split("[", 1)[0]
    norm = tok.removeprefix("typing.").removeprefix("collections.abc.").removeprefix("builtins.")
    return (
        tok in _SCALAR_ANN_NAMES or base in _PATH_ANN_NAMES or norm.split("[", 1)[0] in _COLLECTION_ANN_NAMES
        or norm.removeprefix("typing_extensions.").startswith("literal[") or any(m in tok for m in ("nn.module", "pretrainedmodel", "causallm", "tensor"))
    )


def _try_zero_arg_call(fn: Callable[..., Any]) -> Any | None:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return None
    if any(n not in ("self", "cls") and p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for n, p in sig.parameters.items()):
        return None
    try:
        return fn()
    except (TypeError, AttributeError):
        return None


def _try_call_or_zero_arg(fn: Callable[..., Any], cfg: Any) -> Any | None:
    try:
        ok, res, _ = _call_with_config_sig(fn, cfg)
        if ok and res is not None:
            return res
    except (TypeError, AttributeError):
        return _try_zero_arg_call(fn)
    return _try_zero_arg_call(fn)


def _call_with_config_sig(
    fn: Callable[..., Any], cfg: Any, *, extra_candidates: Sequence[Any] = (),
    extra_kwargs: Mapping[str, Any] | None = None, kwarg_aliases: Sequence[tuple[Sequence[str], Any]] = (),
    candidate_index: int | None = None,
) -> tuple[bool, Any, int]:
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False, None, -1
    params = [p for n, p in sig.parameters.items() if n not in ("self", "cls")]
    bound: dict[str, Any] = {k: v for k, v in (extra_kwargs or {}).items() if k in sig.parameters and sig.parameters[k].kind is not inspect.Parameter.POSITIONAL_ONLY}
    for names, val in kwarg_aliases:
        for alias in names:
            if alias in sig.parameters and alias not in bound and sig.parameters[alias].kind is not inspect.Parameter.POSITIONAL_ONLY:
                bound[alias] = val
                break
    pk = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    pos_params = [p for p in params if p.kind in pk and p.name not in bound]
    pos_req = [p for p in pos_params if p.default is inspect.Parameter.empty]
    kw_req = [p for p in params if p.default is inspect.Parameter.empty and p.kind is inspect.Parameter.KEYWORD_ONLY and p.name not in bound]
    if kw_req or len(pos_req) > 1 or not pos_params:
        return False, None, -1
    cands: tuple[Any, ...] = (cfg, cfg.backbone, cfg.strataq, *extra_candidates)
    if candidate_index is not None:
        order: tuple[int, ...] = (candidate_index,)
    else:
        p0, extra_idxs = pos_params[0], list(range(3, len(cands)))
        str_extra_idxs, other_extra_idxs = [i for i in extra_idxs if isinstance(cands[i], str)], [i for i in extra_idxs if not isinstance(cands[i], str)]
        str_extras, str_extras_low = {cands[i] for i in str_extra_idxs}, {cands[i].lower() for i in str_extra_idxs}
        p0_name, ann_toks, fn_leaf = p0.name.lower(), _ann_tokens(p0.annotation), getattr(fn, "__name__", "").lower()
        fn_ns = {**getattr(sys.modules.get(getattr(fn, "__module__", "")), "__dict__", {}), **(getattr(getattr(fn, "__func__", fn), "__globals__", None) or getattr(getattr(fn, "__init__", None), "__globals__", None) or {})}
        enum_pairs = [(k.lower(), v) for k, v in fn_ns.items() if isinstance(v, type) and issubclass(v, enum.Enum)] + [(v.__name__.lower(), v) for v in (p0.annotation, *getattr(p0.annotation, "__args__", ()), *((type(p0.default),) if isinstance(p0.default, enum.Enum) else ())) if isinstance(v, type) and issubclass(v, enum.Enum)]
        compat_enums = {v for _, v in enum_pairs if any(m in str_extras or (isinstance(m.value, str) and m.value in str_extras) or (not isinstance(m.value, str) and m.name.lower() in str_extras_low) for m in v)}
        enum_names, compat_enum_names, str_enum_names = {n for k, v in enum_pairs for n in (k, v.__name__.lower())}, {n for k, v in enum_pairs if v in compat_enums for n in (k, v.__name__.lower())}, {n for k, v in enum_pairs if issubclass(v, str) and v in compat_enums for n in (k, v.__name__.lower())}
        enum_toks, lit_toks = [b for t in ann_toks if (b := t.rsplit(".", 1)[-1]) in enum_names], [t for t in ann_toks if t.removeprefix("typing.").removeprefix("typing_extensions.").startswith("literal[")]
        matched_str_enum, matched_str_default, has_compat_enum, matched_lit = any(b in str_enum_names for b in enum_toks) or (len(pos_req) == 0 and isinstance(p0.default, enum.Enum) and type(p0.default).__name__.lower() in str_enum_names), len(pos_req) == 0 and isinstance(p0.default, str) and p0.default in str_extras, any(b in compat_enum_names for b in enum_toks), any(any(f"'{s}'" in t or f'"{s}"' in t for s in str_extras_low) for t in lit_toks)
        has_incompat_enum, has_incompat_lit = bool(enum_toks) and not (has_compat_enum or matched_lit), bool(lit_toks) and not (matched_lit or has_compat_enum)
        confirmed_generic, has_str_or_lit = matched_str_enum or (has_compat_enum and bool(ann_toks & _STR_ANN_NAMES)) or matched_lit or matched_str_default, bool(ann_toks & _STR_ANN_NAMES) or matched_lit or matched_str_enum
        has_policy_name, has_generic_p0 = any(t in p0_name or t in fn_leaf for t in _STR_NAME_TOKENS), any(t in p0_name.split("_") for t in _GENERIC_STR_NAME_TOKENS)
        has_str_name = has_policy_name or (confirmed_generic and (has_generic_p0 or any(t in fn_leaf.split("_") for t in _GENERIC_STR_NAME_TOKENS)))
        has_path_ann, has_cfg_ann = any(t.split("[", 1)[0] in _PATH_ANN_NAMES for t in ann_toks), any("config" in t or "spec" in t for t in ann_toks)
        only_non_config_or_str = bool(ann_toks) and all(_is_non_config_ann(t) or t in _STR_ANN_NAMES or t.rsplit(".", 1)[-1] in enum_names for t in ann_toks)
        if (
            p0_name in _UNSATISFIABLE_PARAM_NAMES or p0_name.endswith(_PATH_PARAM_SUFFIXES) or any(s in p0_name for s in _PATH_PARAM_SUBSTRS)
            or p0.annotation in _SCALAR_ANN_TYPES or (only_non_config_or_str and (has_path_ann or has_incompat_enum or has_incompat_lit or not has_str_or_lit))
            or (len(pos_req) == 0 and isinstance(p0.default, _SCALAR_ANN_TYPES))
            or (len(pos_req) == 0 and isinstance(p0.default, enum.Enum) and not has_cfg_ann and (type(p0.default).__name__.lower() not in compat_enum_names or (type(p0.default).__name__.lower() not in str_enum_names and not has_str_or_lit)))
            or (not has_cfg_ann and not has_policy_name and not confirmed_generic and ((len(pos_req) == 0 and isinstance(p0.default, str) and bool(p0.default)) or has_generic_p0))
        ):
            return False, None, -1
        if (len(pos_req) == 0 and isinstance(p0.default, str) and not has_cfg_ann) or only_non_config_or_str:
            if not (str_extra_idxs and has_str_name):
                return False, None, -1
            order = tuple(str_extra_idxs)
        elif any("memtqwen4" in t for t in ann_toks):
            order = (0, 1, 2, *extra_idxs)
        elif any("backbonespec" in t for t in ann_toks):
            order = (1, 0, 2, *extra_idxs)
        elif any("memtconfig" in t for t in ann_toks):
            order = (2, 0, 1, *extra_idxs)
        elif str_extra_idxs and (bool(ann_toks & _STR_ANN_NAMES) or any(t in p0_name for t in _STR_NAME_TOKENS)):
            order = (*str_extra_idxs, 0, 1, 2, *other_extra_idxs)
        elif not str_extra_idxs and p0_name in ("policy", "state_policy", "linear_attention_state_policy") and not has_cfg_ann:
            return False, None, -1
        elif "backbone" in p0_name or "spec" in p0_name:
            order = (1, 0, 2, *extra_idxs)
        elif "memt" in p0_name:
            order = (2, 0, 1, *extra_idxs)
        else:
            order = (0, 1, 2, *extra_idxs)
    last_exc: Exception | None = None
    for idx in order:
        if 0 <= idx < len(cands):
            try:
                return True, fn(cands[idx], **bound), idx
            except (TypeError, AttributeError) as exc:
                last_exc = exc
    if last_exc is not None:
        raise TypeError(f"No compatible candidate matched {fn!r}") from last_exc
    return False, None, -1


def _assert_modules_reject_invalid_config(
    modules: Sequence[Any], valid_cfg: Any, bad_cfgs: Sequence[Any], *,
    expected_exc: tuple[type[BaseException], ...], valid_extras: Sequence[Any] = (),
    bad_extras_per_cfg: Sequence[Sequence[Any]] = (), extra_kwargs: Mapping[str, Any] | None = None,
) -> int:
    baselines: list[tuple[str, Callable[..., Any], int]] = []
    for mod in modules:
        for name, fn in _discover_config_callables(mod):
            try:
                ok, _, win_idx = _call_with_config_sig(fn, valid_cfg, extra_candidates=valid_extras, extra_kwargs=extra_kwargs)
            except (TypeError, AttributeError):
                continue
            if ok and win_idx >= 0:
                baselines.append((name, fn, win_idx))
    assert baselines, f"Zero baseline callables passed on valid_cfg in {[m.__name__ for m in modules]}"
    total = 0
    for idx, bad_cfg in enumerate(bad_cfgs):
        b_ext = bad_extras_per_cfg[idx] if idx < len(bad_extras_per_cfg) else ()
        rejected = 0
        for name, fn, win_idx in baselines:
            try:
                _call_with_config_sig(fn, bad_cfg, extra_candidates=b_ext, extra_kwargs=extra_kwargs, candidate_index=win_idx)
            except expected_exc as exc:
                assert str(exc).strip(), f"Empty validation error from {name} on invalid config #{idx}"
                rejected += 1
                total += 1
            except (TypeError, AttributeError):
                continue
        assert rejected >= 1, f"Zero M2 callables rejected invalid config #{idx}"
    return total


def _load_tiny_torch_config(configs_dir: Path) -> Any:
    from strataq.config import StrataQConfig

    tiny = configs_dir / "qwen4_tiny_synthetic_strataq.json"
    cfg = StrataQConfig.from_json_file(tiny) if tiny.is_file() else StrataQConfig.from_dict(build_tiny_config_dict())
    assert isinstance(cfg.validate(), list)
    return cfg


def _build_synthetic_backbone(cfg: Any, torch_mod: Any) -> Any:
    synth = importlib.import_module("strataq.backbone.synthetic")
    pref = ("build_synthetic_qwen4", "build_synthetic_qwen4_model", "create_synthetic_qwen4", "make_synthetic_qwen4", "build_synthetic_backbone", "SyntheticQwen4MoeForCausalLM", "Qwen4MoeForCausalLM")
    cands = [getattr(synth, n) for n in pref if callable(getattr(synth, n, None))]
    mod_prefix = f"{synth.__name__}."
    for name, obj in _discover_config_callables(synth):
        qual = name.removeprefix(mod_prefix).lower()
        if obj not in cands and any(t in qual for t in ("synthetic", "qwen4", "backbone", "model")) and not any(v in qual.rsplit(".", 1)[-1] for v in _VALIDATOR_VERBS):
            cands.append(obj)
    last_exc: Exception | None = None
    for fn in cands:
        try:
            ok, res, _ = _call_with_config_sig(fn, cfg)
            if ok and isinstance(res, torch_mod.nn.Module):
                return res
        except (TypeError, AttributeError) as exc:
            last_exc = exc
        if isinstance(z_res := _try_zero_arg_call(fn), torch_mod.nn.Module):
            return z_res
    raise TypeError("Could not build synthetic torch.nn.Module backbone from synthetic.py") from last_exc


def _assert_adapter_rejects_configs(
    valid_cfg: Any, bad_cfgs: Sequence[Any], *, validator_tokens: tuple[str, ...] = _VALIDATOR_VERBS,
    exclude_only_tokens: tuple[str, ...] = (), keep_if_tokens: tuple[str, ...] = (), mutate_backbone_attn: str | None = None,
) -> None:
    from strataq.config import ConfigValidationError

    adapter_mod = importlib.import_module("strataq.backbone.adapter")
    cls = adapter_mod.StrataQQwen4MoeForCausalLM
    assert callable(getattr(cls, "from_backbone_model", None)) and callable(getattr(cls, "from_pretrained_qwen4", None))
    baselines: list[tuple[str, Callable[..., Any], int]] = []
    for name, fn in _discover_config_callables(adapter_mod):
        leaf = name.rsplit(".", 1)[-1].lower()
        if (
            leaf in _ADAPTER_RUNTIME_METHODS or not any(v in leaf for v in _VALIDATOR_VERBS) or not any(t in leaf for t in validator_tokens)
            or (exclude_only_tokens and any(t in leaf for t in exclude_only_tokens) and not any(t in leaf for t in keep_if_tokens))
        ):
            continue
        try:
            ok, _, win_idx = _call_with_config_sig(fn, valid_cfg)
        except (TypeError, AttributeError):
            continue
        if ok and win_idx >= 0:
            baselines.append((name, fn, win_idx))
    has_torch = importlib.util.find_spec("torch") is not None
    torch_mod = importlib.import_module("torch") if has_torch else None
    if has_torch:
        pos_wrapped = cls.from_backbone_model(_build_synthetic_backbone(valid_cfg, torch_mod), valid_cfg)
        assert isinstance(pos_wrapped, cls) and any(p.requires_grad for p in pos_wrapped.parameters())
    for idx, bad_cfg in enumerate(bad_cfgs):
        with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
            bad_cfg.validate()
        assert str(exc_info.value).strip()
        if baselines:
            rejected = 0
            for name, fn, win_idx in baselines:
                try:
                    _call_with_config_sig(fn, bad_cfg, candidate_index=win_idx)
                except (ConfigValidationError, ValueError) as exc:
                    assert str(exc).strip(), f"Empty validation error from {name} on invalid config #{idx}"
                    rejected += 1
                except (TypeError, AttributeError):
                    continue
            assert rejected >= 1, f"Zero adapter validators rejected invalid config #{idx}"
        if has_torch:
            neg_bb = _build_synthetic_backbone(valid_cfg, torch_mod)
            if mutate_backbone_attn and hasattr(getattr(neg_bb, "config", None), "attn_implementation"):
                neg_bb.config.attn_implementation = mutate_backbone_attn
            with pytest.raises((ConfigValidationError, ValueError)) as w_exc:
                cls.from_backbone_model(neg_bb, bad_cfg)
            assert str(w_exc.value).strip()


def _non_eos_token_ids(cfg: Any, count: int, offset: int = 0) -> list[int]:
    vocab_cap, eos_set = min(int(cfg.backbone.vocab_size), 512), set(cfg.backbone.eos_token_id)
    ids, cursor = [], 1 + offset
    while len(ids) < count:
        tok = (cursor % max(2, vocab_cap - 1)) + 1
        if tok not in eos_set:
            ids.append(tok)
        cursor += 1
    return ids


def _extract_logits(output: Any, torch_mod: Any) -> Any:
    if isinstance(output, torch_mod.Tensor):
        logits = output
    elif isinstance(output, Mapping) and "logits" in output:
        logits = output["logits"]
    elif hasattr(output, "logits"):
        logits = output.logits
    elif isinstance(output, tuple) and output:
        logits = output[0]
    else:
        raise AssertionError(f"Could not extract logits from {type(output).__name__}")
    assert isinstance(logits, torch_mod.Tensor) and logits.ndim == 3
    return logits


def _extract_resolved_path(result: Any) -> Path:
    if isinstance(result, (Path, str)):
        assert str(result).strip()
        return Path(result)
    if isinstance(result, (tuple, list)) and result:
        return _extract_resolved_path(result[0])
    return _extract_resolved_path(extract_field(result, "path", "tokenizer_path", "source_path", "model_dir", "directory", "source", "location"))


def _write_tokenizer_dir(root: Path, *, with_compat: bool = False) -> Path | None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}), encoding="utf-8")
    (root / "vocab.tiktoken").write_text("AA== 0\n", encoding="utf-8")
    if not with_compat:
        return None
    compat = root / "tokenizer-compat"
    compat.mkdir(parents=True, exist_ok=True)
    (compat / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2TokenizerFast"}), encoding="utf-8")
    (compat / "tokenizer.json").write_text("{}", encoding="utf-8")
    return compat


def _create_session(cfg: Any) -> Any:
    from strataq.session import StrataQSession

    params = {n: p for n, p in inspect.signature(StrataQSession.__init__).parameters.items() if n != "self"}
    kw: dict[str, Any] = {k: cfg for k in ("config", "memt_config") if k in params}
    if len(kw) > 1:
        kw = {"config": cfg}
    if "model" in params and params["model"].default is inspect.Parameter.empty:
        kw["model"] = None
    attempts: list[Callable[[], Any]] = ([lambda k=kw: StrataQSession(**k)] if kw else []) + [lambda: StrataQSession(cfg)]
    if hasattr(StrataQSession, "from_config"):
        attempts.append(lambda: StrataQSession.from_config(cfg))
    last_exc: Exception | None = None
    for call in attempts:
        try:
            session = call()
            assert isinstance(session, StrataQSession)
            return session
        except TypeError as exc:
            last_exc = exc
    raise TypeError(f"Could not instantiate StrataQSession with {cfg!r}") from last_exc


def _snapshot_state_and_meta(session: Any, path: Path) -> tuple[dict[int, tuple[tuple[int, ...], bytes]], dict[str, str]]:
    from strataq.snapshot import load_memory_snapshot

    session.save_state(path)
    assert path.is_file() and path.stat().st_size >= 8
    return load_memory_snapshot(path)


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, Mapping):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _assert_all_finite(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj))


def _iter_nested_floats(data: Any) -> list[float]:
    stack: list[Any] = [data.tolist() if hasattr(data, "tolist") else data]
    out: list[float] = []
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        else:
            out.append(_as_finite_float(item, "unpacked tensor value"))
    return out


def _assert_tensors_all_zero(tensors: dict[int, tuple[tuple[int, ...], bytes]]) -> None:
    from strataq.snapshot import unpack_fp32_tensor

    for idx, (shape, raw) in tensors.items():
        assert all(v == 0.0 for v in _iter_nested_floats(unpack_fp32_tensor(shape, raw))), f"Layer {idx} non-zero"


def _assert_tensors_has_nonzero(tensors: dict[int, tuple[tuple[int, ...], bytes]]) -> None:
    from strataq.snapshot import unpack_fp32_tensor

    assert tensors and any(any(abs(v) > 0.0 for v in _iter_nested_floats(unpack_fp32_tensor(s, r))) for s, r in tensors.values())


def _assert_nonempty_response(resp: Any) -> None:
    text = resp if isinstance(resp, str) else extract_field(resp, "content", "text", "response", "message", default=None)
    assert isinstance(text, str) and text.strip(), f"Expected non-empty response text, got {resp!r}"


# --- Feature F6: StrataQQwen4MoeForCausalLM Backbone Wrapper & Hooks ---


@pytest.mark.tier2
def test_f06_reject_flash_attention_2_backbone_config() -> None:
    """flash_attention_2 MUST be rejected by config and backbone adapter wrapper."""
    from strataq.config import StrataQConfig

    valid_dict = build_tiny_config_dict()
    valid_cfg = StrataQConfig.from_dict(valid_dict)
    assert isinstance(valid_cfg.validate(), list)
    bad_cfg = _make_mutated_config(valid_dict, "backbone", attn_implementation="flash_attention_2")
    _assert_adapter_rejects_configs(valid_cfg, [bad_cfg], exclude_only_tokens=("hook", "target", "layer", "memory"), keep_if_tokens=("attn", "attention", "config", "adapter", "backbone"), mutate_backbone_attn="flash_attention_2")


@pytest.mark.tier2
def test_f06_reject_non_qsa_memory_layer_hook_target() -> None:
    """Memory hooks targeting GDN/PLE, mixed, out-of-bounds, or empty layers MUST fail."""
    from strataq.config import StrataQConfig

    valid_dict = build_tiny_config_dict()
    valid_cfg = StrataQConfig.from_dict(valid_dict)
    assert isinstance(valid_cfg.validate(), list)
    bad_cfgs = [_make_mutated_config(valid_dict, "memt", memory_layer_indices=ls) for ls in ((0, 2), (2, 3), (3, 8), ())]
    _assert_adapter_rejects_configs(valid_cfg, bad_cfgs, exclude_only_tokens=("attn", "attention"), keep_if_tokens=("hook", "target", "layer", "memory", "config", "adapter", "backbone"))


@pytest.mark.tier2
def test_f06_missing_torch_clean_import_and_clear_error() -> None:
    """backbone.adapter MUST import cleanly without torch and raise clear ImportError/RuntimeError."""
    methods = ("from_pretrained_qwen4", "from_backbone_model", "set_memory_read", "commit_memory_states", "save_strataq_adapter", "load_strataq_adapter")
    tiny_dict = build_tiny_config_dict()
    if importlib.util.find_spec("torch") is None:
        from strataq.config import StrataQConfig

        valid_cfg = StrataQConfig.from_dict(tiny_dict)
        assert isinstance(valid_cfg.validate(), list)
        cls = importlib.import_module("strataq.backbone.adapter").StrataQQwen4MoeForCausalLM
        assert all(callable(getattr(cls, m, None)) for m in methods)
        for call in (lambda: cls.from_pretrained_qwen4("Qwen/Qwen4-35B-A3B", valid_cfg), lambda: cls.from_backbone_model(object(), valid_cfg)):
            with pytest.raises((ImportError, RuntimeError)) as exc_info:
                call()
            assert any(k in str(exc_info.value).lower() for k in ("torch", "transformers"))
    else:
        child = (
            "import importlib.util,json,sys\n"
            "for _k in [k for k in sys.modules if any(k==x or k.startswith(x+'.') for x in ('torch','transformers'))]: sys.modules.pop(_k,None)\n"
            "class _B:\n"
            " def __init__(self,d,b): self._d,self._b=d,b\n"
            " def find_spec(self,n,p=None,t=None):\n"
            "  if any(n==x or n.startswith(x+'.') for x in self._b): return None\n"
            "  for f in self._d:\n"
            "   if not hasattr(f,'find_spec') or not callable(f.find_spec): continue\n"
            "   try: s=f.find_spec(n,p,t)\n"
            "   except TypeError: s=f.find_spec(n,p)\n"
            "   if s is not None: return s\n"
            "  return None\n"
            "sys.meta_path[:]=[_B(list(sys.meta_path),('torch','transformers'))]\n"
            "assert importlib.util.find_spec('torch') is None and importlib.util.find_spec('transformers') is None\n"
            "from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM as C; from strataq.config import StrataQConfig\n"
            "assert all(callable(getattr(C,m,None)) for m in ('from_pretrained_qwen4','from_backbone_model','set_memory_read','commit_memory_states','save_strataq_adapter','load_strataq_adapter'))\n"
            "cfg=StrataQConfig.from_dict(json.loads(sys.argv[1])); assert isinstance(cfg.validate(),list)\n"
            "for fn in (lambda: C.from_pretrained_qwen4('Qwen/Qwen4-35B-A3B',cfg), lambda: C.from_backbone_model(object(),cfg)):\n"
            " try: fn()\n"
            " except (ImportError,RuntimeError) as e: assert any(k in str(e).lower() for k in ('torch','transformers'))\n"
            " else: raise AssertionError('Expected ImportError/RuntimeError')\n"
        )
        pp_parts = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        child_pp = os.pathsep.join(pp_parts if str(SRC_DIR) in pp_parts else [*pp_parts, str(SRC_DIR)])
        proc = subprocess.run([sys.executable, "-c", child, json.dumps(tiny_dict)], env={**os.environ, "PYTHONPATH": child_pp}, capture_output=True, text=True, check=False, timeout=30.0)
        assert proc.returncode == 0, f"Child failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"


@pytest.mark.tier2
@pytest.mark.torch
def test_f06_zero_read_parity_vs_base_backbone(configs_dir: Path) -> None:
    """Zero memory state and set_memory_read(False) MUST match base backbone logits exactly."""
    torch = require_torch()
    from strataq.backbone.adapter import StrataQQwen4MoeForCausalLM

    torch.manual_seed(42)
    cfg = _load_tiny_torch_config(configs_dir)
    base_bb = _build_synthetic_backbone(cfg, torch)
    base_bb.eval()
    prompt_ids = torch.tensor([_non_eos_token_ids(cfg, 8, offset=0)], dtype=torch.long)
    hist_ids = torch.tensor([_non_eos_token_ids(cfg, 8, offset=16)], dtype=torch.long)
    with torch.no_grad():
        base_logits = _extract_logits(base_bb(input_ids=prompt_ids), torch).detach().clone()
    assert torch.isfinite(base_logits).all()

    wrapped = StrataQQwen4MoeForCausalLM.from_backbone_model(base_bb, cfg, init_from_backbone=True)
    wrapped.eval()
    wrapped.set_memory_read(True)
    with torch.no_grad():
        logits_zero = _extract_logits(wrapped(input_ids=prompt_ids), torch)
    assert logits_zero.shape == base_logits.shape and torch.allclose(logits_zero, base_logits, atol=1e-5, rtol=1e-5)

    c_params = [p for n, p in inspect.signature(wrapped.commit_memory_states).parameters.items() if n != "self"]
    init_states = {idx: torch.zeros(1, cfg.strataq.num_heads, cfg.strataq.head_dim, cfg.strataq.head_dim, dtype=torch.float32) for idx in cfg.strataq.memory_layer_indices}
    pass_init = len(c_params) >= 2 and (c_params[1].default is inspect.Parameter.empty or any(t in c_params[1].name.lower() for t in ("state", "mem")))
    updated = wrapped.commit_memory_states(hist_ids, init_states) if pass_init else wrapped.commit_memory_states(hist_ids)
    effective_states = updated if updated is not None else (init_states if pass_init else None)
    state_map = effective_states if isinstance(effective_states, Mapping) else (extract_field(effective_states, "states", "layer_states", "memory_states", default=None) if effective_states is not None else None)
    if isinstance(state_map, Mapping) and state_map:
        tensors = [t for t in state_map.values() if isinstance(t, torch.Tensor)]
        assert tensors and all(torch.isfinite(t).all() for t in tensors)
        assert any(float(t.abs().max().item()) > 0.0 for t in tensors), "Committed memory states stayed all-zero"
    wrapped.set_memory_read(False)
    fwd_params, fwd_kw = inspect.signature(wrapped.forward).parameters, {"input_ids": prompt_ids}
    if effective_states is not None and (skw := next((k for k in ("memory_states", "states") if k in fwd_params), None)):
        fwd_kw[skw] = effective_states
    with torch.no_grad():
        logits_off = _extract_logits(wrapped(**fwd_kw), torch)
    assert logits_off.shape == base_logits.shape and torch.isfinite(logits_off).all()
    assert torch.allclose(logits_off, base_logits, atol=1e-5, rtol=1e-5)


@pytest.mark.tier2
@pytest.mark.torch
def test_f06_invalid_adapter_path_and_corrupt_file_rejected(e2e_workspace: Path, configs_dir: Path) -> None:
    """Missing, garbage, and truncated adapter files MUST raise and preserve live parameters."""
    torch = require_torch()
    from strataq.snapshot import SnapshotError

    cls = importlib.import_module("strataq.backbone.adapter").StrataQQwen4MoeForCausalLM
    errs: list[type[BaseException]] = [FileNotFoundError, OSError, SnapshotError, ValueError, RuntimeError, KeyError]
    if importlib.util.find_spec("safetensors") is not None:
        st_err = getattr(importlib.import_module("safetensors"), "SafetensorError", None)
        if isinstance(st_err, type) and issubclass(st_err, BaseException):
            errs.append(st_err)
    expected_exc = tuple(errs)

    torch.manual_seed(7)
    cfg = _load_tiny_torch_config(configs_dir)
    wrapped = cls.from_backbone_model(_build_synthetic_backbone(cfg, torch), cfg, init_from_backbone=True)
    pre = [p.detach().clone() for p in wrapped.parameters() if p.requires_grad]
    assert pre
    garbage, saved = e2e_workspace / "garbage_adapter.safetensors", e2e_workspace / "valid_adapter.safetensors"
    garbage.write_bytes(b"NOT_A_VALID_MEMT_ADAPTER")
    wrapped.save_strataq_adapter(saved)
    trunc = e2e_workspace / ("truncated_adapter.safetensors" if saved.is_file() else "truncated_adapter_dir")
    if saved.is_file():
        shutil.copyfile(saved, trunc)
        truncate_file(trunc, 12)
    else:
        assert saved.is_dir()
        shutil.copytree(saved, trunc)
        st_files = list(trunc.glob("*.safetensors"))
        assert st_files
        truncate_file(st_files[0], 12)
    for bad_target in (e2e_workspace / "nonexistent_dir" / "memt_block.safetensors", garbage, trunc):
        with pytest.raises(expected_exc):
            wrapped.load_strataq_adapter(bad_target)
    post = [p.detach() for p in wrapped.parameters() if p.requires_grad]
    assert len(post) == len(pre) and all(torch.isfinite(p).all() and torch.equal(p, prev) for p, prev in zip(post, pre, strict=True))


# --- Feature F7: Layer-2 PLE CPU Offload & 3-State Hybrid Cache Isolation ---


@pytest.mark.tier2
def test_f07_reject_ple_on_non_linear_attention_layer() -> None:
    """PLE placed on a QSA layer, mixed with QSA, or out-of-bounds MUST be rejected."""
    from strataq.config import ConfigValidationError, StrataQConfig

    base = build_canonical_config_dict()
    valid_cfg = StrataQConfig.from_dict(base)
    assert isinstance(valid_cfg.validate(), list)
    bad_cfgs = [_make_mutated_config(base, "backbone", ple_layer_ids=ids) for ids in ((4,), (2, 4), (41,))]
    for bad_cfg in bad_cfgs:
        with pytest.raises((ConfigValidationError, ValueError)):
            bad_cfg.validate()
    _assert_modules_reject_invalid_config([importlib.import_module("strataq.backbone.ple_offload")], valid_cfg, bad_cfgs, expected_exc=(ConfigValidationError, ValueError))


@pytest.mark.tier2
def test_f07_reject_empty_eos_token_id_with_ple() -> None:
    """Empty eos_token_id=() with active Layer-2 PLE MUST be rejected."""
    from strataq.config import ConfigValidationError, StrataQConfig

    base = build_canonical_config_dict()
    valid_cfg = StrataQConfig.from_dict(base)
    assert isinstance(valid_cfg.validate(), list)
    bad_cfg = _make_mutated_config(base, "backbone", ple_layer_ids=(2,), eos_token_id=())
    with pytest.raises((ConfigValidationError, ValueError)):
        bad_cfg.validate()
    _assert_modules_reject_invalid_config([importlib.import_module("strataq.backbone.ple_offload"), importlib.import_module("strataq.backbone.cache_policy")], valid_cfg, [bad_cfg], expected_exc=(ConfigValidationError, ValueError))


@pytest.mark.tier2
def test_f07_unsharded_bf16_ple_ram_oom_hazard_warning() -> None:
    """Unsharded BF16 PLE MUST flag host-RAM concat hazard in planner and ple_offload."""
    from strataq.config import ConfigValidationError, StrataQConfig, plan_colab_resources

    unsharded = StrataQConfig.from_dict(build_canonical_config_dict(sharded_ple_loader=False, ple_precision="bf16", ple_device="cpu"))
    sharded = StrataQConfig.from_dict(build_canonical_config_dict(sharded_ple_loader=True, ple_precision="bf16", ple_device="cpu"))
    tokens = ("ple", "concat", "82", "oom", "sharded", "shard", "ram")
    for sku in ("A100_40GB", "L4"):
        pu, ps = plan_colab_resources(unsharded, sku, mode="train", seq_len=2048), plan_colab_resources(sharded, sku, mode="train", seq_len=2048)
        u_ple = [w for w in _extract_warnings(pu) if any(t in w.lower() for t in tokens)]
        s_ple = [w for w in _extract_warnings(ps) if any(t in w.lower() for t in tokens)]
        assert u_ple and (len(u_ple) > len(s_ple) or bool(set(u_ple) - set(s_ple)))
        ru, rs = _extract_gb(pu, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS, required=True), _extract_gb(ps, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS, required=True)
        assert ru is not None and rs is not None and ru > rs
    ple_offload = importlib.import_module("strataq.backbone.ple_offload")
    ram_aliases = ((_HOST_RAM_PARAM_NAMES, 83.5),)
    distinguished = False
    for name, fn in _discover_config_callables(ple_offload):
        try:
            ok, s_res, win_idx = _call_with_config_sig(fn, sharded, kwarg_aliases=ram_aliases)
        except (TypeError, AttributeError):
            continue
        if not ok or win_idx < 0:
            continue
        try:
            _, u_res, _ = _call_with_config_sig(fn, unsharded, kwarg_aliases=ram_aliases, candidate_index=win_idx)
        except (ConfigValidationError, ValueError) as exc:
            assert str(exc).strip()
            distinguished = True
            break
        except (TypeError, AttributeError):
            continue
        u_ple = [w for w in _extract_warnings(u_res) if any(t in w.lower() for t in tokens)]
        s_ple = [w for w in _extract_warnings(s_res) if any(t in w.lower() for t in tokens)]
        warn_diff = bool(u_ple) and (len(u_ple) > len(s_ple) or bool(set(u_ple) - set(s_ple)))
        ru, rs = _extract_gb(u_res, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS), _extract_gb(s_res, _RAM_GB_FIELDS, _RAM_BYTE_FIELDS)
        leaf = name.rsplit(".", 1)[-1].lower()
        bare_ram = not isinstance(u_res, bool) and not isinstance(s_res, bool) and isinstance(u_res, (int, float)) and isinstance(s_res, (int, float)) and any(t in leaf for t in ("ram", "mem", "byte", "gb", "gib", "spike", "size", "budget", "peak")) and _as_finite_float(u_res, "unsharded RAM") > _as_finite_float(s_res, "sharded RAM")
        flag_diff = any(extract_field(u_res, k, default=None) is True and extract_field(s_res, k, default=None) is False for k in _RISK_FLAGS) or any(extract_field(u_res, k, default=None) is False and extract_field(s_res, k, default=None) is True for k in _SAFETY_FLAGS)
        bare_bool = isinstance(u_res, bool) and isinstance(s_res, bool) and (
            (u_res is True and s_res is False) if any(t in leaf for t in ("oom", "risk", "hazard", "exceed", "spike", "unsafe", "infeasible", "invalid"))
            else (u_res is False and s_res is True) if any(t in leaf for t in ("safe", "feasible", "fit", "ok", "valid")) else False
        )
        if warn_diff or (ru is not None and rs is not None and ru > rs) or bare_ram or flag_diff or bare_bool:
            distinguished = True
            break
    assert distinguished, "ple_offload did not distinguish unsharded vs sharded BF16 PLE at 83.5 GB RAM"


@pytest.mark.tier2
def test_f07_reject_invalid_linear_attention_state_policy() -> None:
    """Invalid or blank linear_attention_state_policy strings MUST be rejected."""
    from strataq.config import ConfigValidationError, StrataQConfig

    base = build_canonical_config_dict()
    valid_cfg = StrataQConfig.from_dict(base)
    assert isinstance(valid_cfg.validate(), list)
    bad_policies = ("keep_forever_invalid", "", "   ", "unbounded_leak")
    bad_cfgs = [_make_mutated_config(base, "memt", linear_attention_state_policy=p) for p in bad_policies]
    for bad_cfg in bad_cfgs:
        with pytest.raises((ConfigValidationError, ValueError)):
            bad_cfg.validate()
    _assert_modules_reject_invalid_config([importlib.import_module("strataq.backbone.cache_policy")], valid_cfg, bad_cfgs, expected_exc=(ConfigValidationError, ValueError), valid_extras=("reset_per_chunk",), bad_extras_per_cfg=[(p,) for p in bad_policies])


@pytest.mark.tier2
@pytest.mark.torch
def test_f07_torch_chunk_cache_isolation_and_ple_input_ids_guard(configs_dir: Path) -> None:
    """cache_policy reset MUST eliminate cross-chunk state leak and guard ple_input_ids shape."""
    torch = require_torch()
    cache_policy = importlib.import_module("strataq.backbone.cache_policy")

    torch.manual_seed(123)
    cfg = _load_tiny_torch_config(configs_dir)
    backbone = _build_synthetic_backbone(cfg, torch)
    backbone.eval()
    chunk_a = torch.tensor([_non_eos_token_ids(cfg, 8, offset=0)], dtype=torch.long)
    chunk_b = torch.tensor([_non_eos_token_ids(cfg, 8, offset=32)], dtype=torch.long)
    with torch.no_grad():
        logits_b_clean = _extract_logits(backbone(input_ids=chunk_b), torch).detach().clone()
    assert torch.isfinite(logits_b_clean).all()

    def _run_chunk_a_cache() -> Any:
        with torch.no_grad():
            out_a = backbone(input_ids=chunk_a, use_cache=True)
        cache = extract_field(out_a, "past_key_values", "cache", "kv_cache", default=None)
        if cache is None:
            for _, fn in _discover_config_callables(cache_policy):
                fn_name = getattr(fn, "__name__", "").lower()
                if any(t in fn_name for t in ("cache", "create", "init")) and not any(v in fn_name for v in (*_VALIDATOR_VERBS, "reset", "clear", "isolate")) and not fn_name.startswith(("is_", "has_", "get_", "should_", "can_")):
                    if (cand := _try_call_or_zero_arg(fn, cfg)) is not None and not isinstance(cand, (bool, int, float, str, bytes)):
                        with torch.no_grad():
                            out_a = backbone(input_ids=chunk_a, past_key_values=cand, use_cache=True)
                        cache = extract_field(out_a, "past_key_values", "cache", "kv_cache", default=cand)
                        break
        assert cache is not None
        return cache

    with torch.no_grad():
        logits_dirty = _extract_logits(backbone(input_ids=chunk_b, past_key_values=_run_chunk_a_cache(), use_cache=True), torch)
    assert not torch.allclose(logits_dirty, logits_b_clean, atol=1e-5)

    dirty_cache, reset_verbs = _run_chunk_a_cache(), ("reset", "clear", "isolate")
    skip_pfx = ("is_", "has_", "get_", "should_", "can_", "build_", "create_", "make_", "from_", "describe_", "format_")
    def _is_reset_name(attr_name: str) -> bool:
        low = attr_name.lower()
        return not attr_name.startswith("_") and any(v in low for v in reset_verbs) and not any(v in low for v in _VALIDATOR_VERBS) and not low.startswith(skip_pfx)
    def _pick_reset_cache(ret: Any) -> Any:
        cands = () if ret is None else (ret, *((ret[0],) if not isinstance(dirty_cache, tuple) and isinstance(ret, tuple) and ret else ()), extract_field(ret, "cache", "past_key_values", "kv_cache", default=None))
        for cand in cands:
            if cand is not None and (isinstance(cand, type(dirty_cache)) or (type(cand).__module__ != "builtins" and isinstance(dirty_cache, type(cand)))):
                return cand
        return dirty_cache
    reset_fns: list[Callable[..., Any]] = []
    for name, fn in _discover_config_callables(cache_policy):
        if isinstance(fn, type):
            if not isinstance(dirty_cache, fn) and (inst := _try_call_or_zero_arg(fn, cfg)) is not None:
                reset_fns.extend(getattr(inst, a) for a in dir(inst) if _is_reset_name(a) and not isinstance(inspect.getattr_static(inst, a, None), property) and callable(getattr(inst, a, None)))
            else:
                reset_fns.extend(getattr(fn, a) for a in dir(fn) if _is_reset_name(a) and isinstance(inspect.getattr_static(fn, a, None), (classmethod, staticmethod)) and callable(getattr(fn, a, None)))
        elif _is_reset_name(name.rsplit(".", 1)[-1]):
            reset_fns.append(fn)
    reset_fns.sort(key=lambda f: (0 if any(k in getattr(f, "__name__", "").lower() for k in ("per_chunk", "chunk", "linear")) else 1, 0 if "reset" in getattr(f, "__name__", "").lower() else 1))
    reset_invoked, reset_cache = 0, dirty_cache
    for fn in reset_fns:
        try:
            p0 = next((p for n, p in inspect.signature(fn).parameters.items() if n not in ("self", "cls") and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)), None)
        except (ValueError, TypeError):
            p0 = None
        if p0 is not None and (p0.name.lower() in ("config", "cfg", "memt_config", "backbone_spec", "spec", "policy", "state_policy", "mode") or ((t0 := _ann_tokens(p0.annotation)) and t0 <= {"str", "builtins.str", *_SCALAR_ANN_NAMES})):
            continue
        for args in ((dirty_cache,), (dirty_cache, cfg), (dirty_cache, cfg.backbone), (dirty_cache, cfg.strataq.linear_attention_state_policy)):
            try:
                ret = fn(*args)
            except (TypeError, AttributeError):
                continue
            reset_invoked, reset_cache = reset_invoked + 1, _pick_reset_cache(ret)
            break
        if reset_invoked >= 1:
            break
    if reset_invoked == 0:
        for meth_name, args in ((m, a) for m in ("reset_per_chunk", "reset_chunk", "reset_linear_attention", "reset_states", "reset", "clear") for a in ((), (cfg,), (cfg.backbone,))):
            if callable(meth := getattr(dirty_cache, meth_name, None)):
                try:
                    ret = meth(*args)
                except (TypeError, AttributeError):
                    continue
                reset_invoked, reset_cache = 1, _pick_reset_cache(ret)
                break
    assert reset_invoked >= 1, "No cache_policy reset callable or cache.reset*() method could be invoked"
    with torch.no_grad():
        logits_reset = _extract_logits(backbone(input_ids=chunk_b, past_key_values=reset_cache, use_cache=True), torch)
    assert logits_reset.shape == logits_b_clean.shape and torch.allclose(logits_reset, logits_b_clean, atol=1e-5, rtol=1e-5)
    if "ple_input_ids" in inspect.signature(backbone.forward).parameters:
        with torch.no_grad():
            assert torch.allclose(_extract_logits(backbone(input_ids=chunk_b, ple_input_ids=chunk_b), torch), logits_b_clean, atol=1e-5, rtol=1e-5)
        with pytest.raises((ValueError, RuntimeError)):
            backbone(input_ids=chunk_b, ple_input_ids=chunk_b[:, :2])


# --- Feature F8: Dual Qwen4 Tokenizer, Chat Formatting & Response Parser ---


@pytest.mark.tier2
def test_f08_invalid_reasoning_effort_raises_value_error() -> None:
    """reasoning_effort MUST enforce xhigh/high/low/off and reject unknown or blank strings."""
    from strataq.tokenizer import Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    messages = [{"role": "user", "content": "Explain Qwen4 Layer-2 PLE offload."}]
    baseline = adapter.format_messages(messages, reasoning_effort="high")
    assert isinstance(baseline, str) and "Explain Qwen4 Layer-2 PLE offload." in baseline
    for bad_effort in ("ultra_max", "", "medium", "   ", "infinite"):
        with pytest.raises(ValueError) as exc_info:
            adapter.format_messages(messages, reasoning_effort=bad_effort)
        assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f08_unclosed_and_nested_think_tags_handled_cleanly() -> None:
    """Unclosed, nested, and stray-closing <think> blocks MUST parse without crash or text loss."""
    from strataq.tokenizer import Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    pu = adapter.parse_response("<think>partial chain of thought without closing delimiter")
    th_u, ct_u, tc_u = extract_field(pu, "thinking"), extract_field(pu, "content"), extract_field(pu, "tool_calls")
    assert isinstance(th_u, str) and isinstance(ct_u, str) and isinstance(tc_u, (list, tuple)) and len(tc_u) == 0
    assert "partial chain of thought without closing delimiter" in f"{th_u}\n{ct_u}"
    if th_u.strip():
        assert "<think>" not in th_u and ct_u.strip() == ""

    pn = adapter.parse_response("<think>outer reasoning <think>inner step</think> trailing thought</think>Final verified response.")
    th_n, ct_n, tc_n = extract_field(pn, "thinking"), extract_field(pn, "content"), extract_field(pn, "tool_calls")
    assert isinstance(th_n, str) and isinstance(ct_n, str) and isinstance(tc_n, (list, tuple)) and len(tc_n) == 0
    assert "outer reasoning" in th_n and "inner step" in th_n and "trailing thought" in th_n
    assert "Final verified response." in ct_n and "Final verified response." not in th_n
    assert "outer reasoning" not in ct_n and "trailing thought" not in ct_n and "</think>" not in ct_n

    ps = adapter.parse_response("implicit reasoning prefix</think>Visible final answer.")
    th_s, ct_s, tc_s = extract_field(ps, "thinking"), extract_field(ps, "content"), extract_field(ps, "tool_calls")
    assert isinstance(th_s, str) and isinstance(ct_s, str) and isinstance(tc_s, (list, tuple)) and len(tc_s) == 0
    assert "Visible final answer." in ct_s and "implicit reasoning prefix" in f"{th_s}\n{ct_s}"


@pytest.mark.tier2
def test_f08_malformed_tool_call_block_handled_deterministically() -> None:
    """Malformed or unclosed <tool_call> blocks MUST fail with ValueError or degrade deterministically."""
    from strataq.tokenizer import Qwen4ChatAdapter

    adapter = Qwen4ChatAdapter()
    v_calls = extract_field(adapter.parse_response('Checking.<tool_call>{"name": "get_fact", "arguments": {"key": "pet"}}</tool_call>'), "tool_calls")
    assert isinstance(v_calls, (list, tuple)) and len(v_calls) == 1 and extract_field(v_calls[0], "name") == "get_fact"

    def _parse_or_value_error(text: str) -> Any | None:
        try:
            r1 = adapter.parse_response(text)
        except ValueError as exc:
            assert str(exc).strip()
            with pytest.raises(ValueError) as exc_info:
                adapter.parse_response(text)
            assert str(exc_info.value).strip()
            return None
        else:
            r2 = adapter.parse_response(text)
            assert r1 == r2
            return r1

    if (res := _parse_or_value_error('Before call.<tool_call>{"name": "lookup", "arguments": {bad json</tool_call> After call.')) is not None:
        ct, tc = extract_field(res, "content"), extract_field(res, "tool_calls")
        assert isinstance(ct, str) and "Before call." in ct and "After call." in ct
        assert isinstance(tc, (list, tuple)) and all(not isinstance(extract_field(c, "arguments", default=None), dict) for c in tc)
    if (res_u := _parse_or_value_error('Visible prefix.<tool_call>{"name": "search", "arguments": {"q": "memmy"}')) is not None:
        tc_u = extract_field(res_u, "tool_calls")
        assert isinstance(tc_u, (list, tuple)) and len(tc_u) == 0 and "Visible prefix." in extract_field(res_u, "content")
    if (res_m := _parse_or_value_error('Start.<tool_call>{"name": "get_fact", "arguments": {"key": "pet"}}</tool_call><tool_call>{broken</tool_call>')) is not None:
        tc_m = extract_field(res_m, "tool_calls")
        assert isinstance(tc_m, (list, tuple))
        valid_parsed = [c for c in tc_m if isinstance(extract_field(c, "arguments", default=None), dict)]
        assert len(valid_parsed) == 1 and extract_field(valid_parsed[0], "name") == "get_fact"


@pytest.mark.tier2
def test_f08_empty_messages_and_missing_tokenizer_compat_dir(e2e_workspace: Path) -> None:
    """Empty message lists and missing tokenizer-compat/ MUST behave deterministically and safely."""
    tok_mod = importlib.import_module("strataq.tokenizer")
    adapter = tok_mod.Qwen4ChatAdapter()
    assert "ping" in adapter.format_messages([{"role": "user", "content": "ping"}])
    for add_gen in (False, True):
        try:
            r1 = adapter.format_messages([], add_generation_prompt=add_gen)
        except ValueError as exc:
            assert str(exc).strip()
            with pytest.raises(ValueError) as exc_info:
                adapter.format_messages([], add_generation_prompt=add_gen)
            assert str(exc_info.value).strip()
        else:
            r2 = adapter.format_messages([], add_generation_prompt=add_gen)
            assert isinstance(r1, str) and r1 == r2 and (add_gen or "ping" not in r1)
    root_dir = e2e_workspace / "qwen4_root_only"
    _write_tokenizer_dir(root_dir, with_compat=False)
    resolve_fn = getattr(adapter, "resolve_tokenizer_source", None) or tok_mod.resolve_tokenizer_source
    assert callable(resolve_fn)
    compat_tokens = ("compat", "remote", "tokenizer", "not found", "missing", "trust", "dir", "path")
    try:
        res_missing = resolve_fn(root_dir, allow_remote_code=False)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        msg = str(exc).strip()
        assert msg and any(t in msg.lower() for t in compat_tokens), f"Non-diagnostic error: {msg!r}"
        with pytest.raises(type(exc)) as exc2:
            resolve_fn(root_dir, allow_remote_code=False)
        assert str(exc2.value).strip()
    else:
        resolved = _extract_resolved_path(res_missing).resolve()
        assert resolved == root_dir.resolve() and resolved != (root_dir / "tokenizer-compat").resolve()
        assert _extract_resolved_path(resolve_fn(root_dir, allow_remote_code=False)).resolve() == resolved
        if isinstance(used_compat := extract_field(res_missing, "used_compat", "is_compat", default=None), bool):
            assert used_compat is False
    compat_dir = _write_tokenizer_dir(root_dir, with_compat=True)
    assert compat_dir is not None and _extract_resolved_path(resolve_fn(root_dir, allow_remote_code=False)).resolve() == compat_dir.resolve()


@pytest.mark.tier2
def test_f08_allow_remote_code_true_resolves_root_dir(e2e_workspace: Path) -> None:
    """allow_remote_code=True MUST resolve root Qwen4Tokenizer dir even when tokenizer-compat/ exists."""
    tok_mod = importlib.import_module("strataq.tokenizer")
    dual_dir, root_only_dir = e2e_workspace / "qwen4_dual", e2e_workspace / "qwen4_root_only_true"
    compat_dir = _write_tokenizer_dir(dual_dir, with_compat=True)
    _write_tokenizer_dir(root_only_dir, with_compat=False)
    assert compat_dir is not None
    adapter = tok_mod.Qwen4ChatAdapter()
    resolve_fn = getattr(adapter, "resolve_tokenizer_source", None) or tok_mod.resolve_tokenizer_source
    res_compat = resolve_fn(dual_dir, allow_remote_code=False)
    res_root, res_root_only = resolve_fn(dual_dir, allow_remote_code=True), resolve_fn(root_only_dir, allow_remote_code=True)
    p_compat, p_root = _extract_resolved_path(res_compat).resolve(), _extract_resolved_path(res_root).resolve()
    assert p_compat == compat_dir.resolve() and p_root == dual_dir.resolve() and p_compat != p_root
    assert _extract_resolved_path(res_root_only).resolve() == root_only_dir.resolve()
    for res_obj, expected_flag in ((res_compat, False), (res_root, True), (res_root_only, True)):
        if isinstance(trc := extract_field(res_obj, "trust_remote_code", default=None), bool):
            assert trc is expected_flag


# --- Feature F9: Stateful StrataQSession Lifecycle API ---


@pytest.mark.tier2
def test_f09_load_state_identity_mismatch_raises_and_preserves_state(e2e_workspace: Path) -> None:
    """Loading a mismatched-config snapshot MUST raise SnapshotError and leave state intact."""
    from strataq.config import StrataQConfig
    from strataq.snapshot import SnapshotError, compute_snapshot_identity

    cfg_a = StrataQConfig.from_dict(build_tiny_config_dict())
    cfg_b = StrataQConfig.from_dict(build_tiny_config_dict(backbone={"num_hidden_layers": 12}, memt={"memory_layer_indices": [3, 7, 11]}))
    assert isinstance(cfg_a.validate(), list) and isinstance(cfg_b.validate(), list)
    assert compute_snapshot_identity(cfg_a) != compute_snapshot_identity(cfg_b)
    session_a, session_b = _create_session(cfg_a), _create_session(cfg_b)
    session_a.ingest("Session A vault code is 7741.")
    session_b.ingest("Session B vault code is 9999.")
    state_b = e2e_workspace / "state_b.safetensors"
    session_b.save_state(state_b)
    before_t, before_m = _snapshot_state_and_meta(session_a, e2e_workspace / "a_before.safetensors")
    _assert_tensors_has_nonzero(before_t)
    stats_before = copy.deepcopy(session_a.get_state_stats())
    with pytest.raises(SnapshotError):
        session_a.load_state(state_b)
    stats_after = copy.deepcopy(session_a.get_state_stats())
    after_t, after_m = _snapshot_state_and_meta(session_a, e2e_workspace / "a_after.safetensors")
    assert after_t == before_t and after_m["identity"] == before_m["identity"] and stats_after == stats_before


@pytest.mark.tier2
def test_f09_load_state_missing_and_corrupt_file_raises_snapshot_error(e2e_workspace: Path) -> None:
    """Missing, truncated, bad-length, and bad-format snapshots MUST fail without corrupting state."""
    from strataq.config import StrataQConfig
    from strataq.snapshot import SnapshotError

    session = _create_session(StrataQConfig.from_dict(build_tiny_config_dict()))
    session.ingest("Baseline memory before negative loads.")
    before_path = e2e_workspace / "before.safetensors"
    before_t, before_m = _snapshot_state_and_meta(session, before_path)
    with pytest.raises((SnapshotError, FileNotFoundError)):
        session.load_state(e2e_workspace / "does_not_exist.safetensors")
    trunc, bad_len, bad_fmt = (e2e_workspace / n for n in ("trunc.safetensors", "bad_len.safetensors", "bad_fmt.safetensors"))
    for p in (trunc, bad_len, bad_fmt):
        shutil.copyfile(before_path, p)
    truncate_file(trunc, 16)
    corrupt_safetensors_header_length(bad_len, 999_999_999)
    rewrite_safetensors_header(bad_fmt, lambda h: {**h, "__metadata__": {**h.get("__metadata__", {}), "format": "invalid-v99"}})
    for corrupt_path in (trunc, bad_len, bad_fmt):
        with pytest.raises(SnapshotError):
            session.load_state(corrupt_path)
    after_t, after_m = _snapshot_state_and_meta(session, e2e_workspace / "after.safetensors")
    assert after_t == before_t and after_m["identity"] == before_m["identity"]


@pytest.mark.tier2
def test_f09_empty_ingest_and_empty_commit_history_safe(e2e_workspace: Path) -> None:
    """Empty ingest/commit_history MUST be safe on empty sessions and non-destructive on active ones."""
    from strataq.config import StrataQConfig

    session = _create_session(StrataQConfig.from_dict(build_tiny_config_dict()))
    session.ingest("")
    session.ingest([])
    session.commit_history([])
    stats_empty = session.get_state_stats()
    assert isinstance(stats_empty, dict)
    _assert_all_finite(stats_empty)
    _assert_tensors_all_zero(_snapshot_state_and_meta(session, e2e_workspace / "empty.safetensors")[0])
    session.ingest("Critical host identifier: qwen4-memt-alpha.")
    before_t, before_m = _snapshot_state_and_meta(session, e2e_workspace / "pop_before.safetensors")
    _assert_tensors_has_nonzero(before_t)
    _assert_all_finite(session.get_state_stats())
    session.ingest("")
    session.ingest([])
    session.commit_history([])
    after_t, after_m = _snapshot_state_and_meta(session, e2e_workspace / "pop_after.safetensors")
    _assert_all_finite(session.get_state_stats())
    assert after_t == before_t and after_m["identity"] == before_m["identity"]


@pytest.mark.tier2
def test_f09_repeated_reset_idempotency_and_monotonic_epoch(e2e_workspace: Path) -> None:
    """Repeated reset() calls MUST stay idempotent, zero all tensors, and advance epoch/lease."""
    from strataq.config import StrataQConfig

    session = _create_session(StrataQConfig.from_dict(build_tiny_config_dict()))
    stats_init = copy.deepcopy(session.get_state_stats())
    session.commit_history([{"role": "user", "content": "My kitten is named memmy."}, {"role": "assistant", "content": "Remembered: kitten memmy."}])
    session.ingest("Additional memory record.")
    stats_pop = copy.deepcopy(session.get_state_stats())
    session.reset()
    stats_r1 = copy.deepcopy(session.get_state_stats())
    r1_t, r1_m = _snapshot_state_and_meta(session, e2e_workspace / "reset_1.safetensors")
    _assert_all_finite(stats_r1)
    _assert_tensors_all_zero(r1_t)
    session.reset()
    stats_r2 = copy.deepcopy(session.get_state_stats())
    r2_t, r2_m = _snapshot_state_and_meta(session, e2e_workspace / "reset_2.safetensors")
    _assert_all_finite(stats_r2)
    _assert_tensors_all_zero(r2_t)
    assert r2_t == r1_t and r2_m["identity"] == r1_m["identity"]
    session.reset()
    stats_r3 = copy.deepcopy(session.get_state_stats())
    _assert_all_finite(stats_r3)
    epochs = [extract_field(s, "epoch", "lease_epoch", "session_epoch", "reset_count", "generation", default=None) for s in (stats_init, stats_r1, stats_r2, stats_r3)]
    if epochs[0] is not None or epochs[1] is not None:
        assert all(isinstance(v, int) and not isinstance(v, bool) for v in epochs) and 0 <= epochs[0] < epochs[1] <= epochs[2] <= epochs[3]
    else:
        l_pop, l_r1 = extract_field(stats_pop, "lease", "lease_id", "session_id"), extract_field(stats_r1, "lease", "lease_id", "session_id")
        assert l_pop is not None and l_r1 is not None and l_pop != l_r1


@pytest.mark.tier2
def test_f09_state_stats_commit_false_vs_commit_true(e2e_workspace: Path) -> None:
    """commit=False MUST leave empty and populated states untouched; commit=True MUST advance both."""
    from strataq.config import StrataQConfig

    session = _create_session(StrataQConfig.from_dict(build_tiny_config_dict()))
    stats_0, t0 = copy.deepcopy(session.get_state_stats()), _snapshot_state_and_meta(session, e2e_workspace / "s0.safetensors")[0]
    commit_keys = ("commit_count", "num_commits", "commits", "committed_chunks", "committed_turns", "committed_tokens", "tokens_committed", "write_count")
    metric_keys = (*commit_keys, "state_norm", "total_norm", "l2_norm", "frobenius_norm", "max_abs", "nonzero_layers")

    _assert_nonempty_response(session.chat("Remember launch codename ORION-99.", commit=False))
    stats_f, tf = copy.deepcopy(session.get_state_stats()), _snapshot_state_and_meta(session, e2e_workspace / "s_false.safetensors")[0]
    assert tf == t0 and all(stats_f[k] == stats_0[k] for k in metric_keys if k in stats_0 and k in stats_f)

    _assert_nonempty_response(session.chat("Remember launch codename ORION-99.", commit=True))
    stats_t, tt = copy.deepcopy(session.get_state_stats()), _snapshot_state_and_meta(session, e2e_workspace / "s_true.safetensors")[0]
    _assert_all_finite(stats_t)
    assert stats_t != stats_f and tt != tf
    _assert_tensors_has_nonzero(tt)
    num_keys = [k for k in metric_keys if k in stats_t and k in stats_f and isinstance(stats_t[k], (int, float)) and not isinstance(stats_t[k], bool)]
    if num_keys:
        assert any(float(stats_t[k]) > float(stats_f[k]) for k in num_keys)

    _assert_nonempty_response(session.chat("Ephemeral question that must not mutate state.", commit=False))
    stats_f2, tf2 = copy.deepcopy(session.get_state_stats()), _snapshot_state_and_meta(session, e2e_workspace / "s_false2.safetensors")[0]
    assert tf2 == tt and all(stats_f2[k] == stats_t[k] for k in commit_keys if k in stats_t and k in stats_f2)
