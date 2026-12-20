"""Tier 1 E2E happy-path coverage for F10-F13 (zero top-level product/torch imports)."""

from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_EOS_TOKEN_IDS,
    CANONICAL_MEMORY_LAYERS,
    CANONICAL_MEMT_PARAMS,
    CANONICAL_STATE_BYTES_FP32,
    build_canonical_config_dict,
    build_tiny_config_dict,
    extract_field,
    require_torch,
)

_MISSING, _SKIP = object(), object()
_VRAM_GB = ("estimated_vram_gb", "vram_gb", "peak_vram_gb", "total_vram_gb",
            "required_vram_gb", "gpu_vram_required_gb", "estimated_vram_gib", "vram_gib")
_VRAM_B = ("estimated_vram_bytes", "vram_bytes", "peak_vram_bytes")
_RAM_GB = ("peak_host_ram_gb", "host_ram_gb", "cpu_ram_gb", "system_ram_gb", "ram_gb",
           "ple_peak_ram_gb", "total_host_ram_gb", "estimated_ram_gb", "required_ram_gb")
_RAM_B = ("peak_host_ram_bytes", "host_ram_bytes", "ram_bytes")
_FEAS = ("feasible", "is_feasible", "fits", "can_run")
_PARAM_KEYS = ("trainable_params", "memory_param_count", "num_trainable_params",
               "trainable_param_count", "param_count")
_SYNTH_NAMES = (
    "build_synthetic_qwen4_proxy", "create_synthetic_qwen4_proxy", "build_tiny_qwen4",
    "build_synthetic_qwen4_moe_for_causal_lm", "build_synthetic_qwen4_model",
    "build_synthetic_qwen4_backbone", "build_synthetic_qwen4_moe", "build_synthetic_qwen4",
    "build_synthetic_qwen4_causal_lm", "create_synthetic_qwen4_model", "SyntheticQwen4Proxy",
    "create_synthetic_qwen4_backbone", "create_synthetic_qwen4",
    "SyntheticQwen4MoeForCausalLM", "SyntheticQwen4Model",
)
_VAL_TOKS = ("validate", "check", "verify", "is_supported", "support",
             "require", "ensure", "compatible")
_SCALAR_ANNS = ("str", "int", "float", "bool", "str | none", "none | str", "optional[str]")
_CATS = frozenset({"fact_recall", "state_update", "rule_application", "abstention", "document_qa"})
_ABSTAIN_CUES = ("not", "don't", "do not", "cannot", "can't", "unknown", "no information",
                 "not mentioned", "not provided", "unmentioned", "unavailable", "abstain",
                 "insufficient")
_REQ_K = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _cfg(configs_dir: Path | None = None, *, tiny: bool = False) -> Any:
    from strataq.config import StrataQConfig

    if configs_dir is not None:
        path = configs_dir / "qwen4_tiny_synthetic_strataq.json"
        assert path.is_file(), f"Missing synthetic tiny config: {path}"
        return StrataQConfig.from_json_file(path)
    raw = build_tiny_config_dict() if tiny else build_canonical_config_dict()
    return StrataQConfig.from_dict(raw)


def _gb(plan: Any, gb_keys: tuple[str, ...], byte_keys: tuple[str, ...]) -> float:
    for keys, div in ((gb_keys, 1.0), (byte_keys, 1e9)):
        if (v := extract_field(plan, *keys, default=_MISSING)) is not _MISSING:
            assert _is_num(v) and float(v) > 0.0
            return float(v) / div
    raise AssertionError(f"Missing GB/byte metric on {plan!r}")


def _own_callables(mod: Any) -> list[tuple[str, Any]]:
    return [(n, o) for n, o in vars(mod).items() if not n.startswith("_")
            and callable(o) and getattr(o, "__module__", "") == mod.__name__]


def _is_missing_sglang_err(exc: BaseException) -> bool:
    return importlib.util.find_spec("sglang") is None and (isinstance(exc, ImportError) or (
        isinstance(exc, RuntimeError) and "sglang" in str(exc).lower()))


def _is_val_fn(n: str, excl: tuple[str, ...] = ("parse", "format", "get"),
               toks: tuple[str, ...] = _VAL_TOKS) -> bool:
    low = n.lower()
    return any(t in low for t in toks) and not any(
        (t in low.split("_") if t == "get" else t in low) for t in excl)


def _find_synth_factory(mod: Any) -> Any:
    if (fn := next((f for n in _SYNTH_NAMES if callable(f := getattr(mod, n, None))), None)):
        return fn
    cands = [o for n, o in _own_callables(mod)
             if not (isinstance(o, type) and issubclass(o, BaseException))
             and not any(t in n.lower() for t in ("config", "spec", "norm", "cache"))
             and any(t in n.lower() for t in ("synthetic", "proxy"))
             and len(_req(inspect.signature(o))) <= 1]
    return min(cands, key=lambda o: isinstance(o, type), default=None)


def _req(sig: inspect.Signature) -> list[inspect.Parameter]:
    return [p for p in sig.parameters.values()
            if p.default is inspect.Parameter.empty and p.kind in _REQ_K]


def _call_cfg(fn: Callable[..., Any], cfg: Any, *, allow_skip: bool = False) -> Any:
    sig = inspect.signature(fn)
    params, req = list(sig.parameters.values()), _req(sig)
    if len(req) > 1:
        if allow_skip:
            return _SKIP
        raise TypeError(f"{fn!r} requires {len(req)} args: {sig}")
    if not params:
        return fn()
    pn = (tgt := req[0] if req else params[0]).name.lower()
    if (not req or allow_skip) and not any(
            t in pn for t in ("config", "cfg", "backbone", "strataq", "memt", "spec")):
        return _SKIP if req else fn()
    cands = ((cfg.backbone, cfg, cfg.strataq) if ("backbone" in pn or "spec" in pn)
             else (cfg.strataq, cfg, cfg.backbone) if (("memt" in pn or "strataq" in pn) and "qwen" not in pn)
             else (cfg, cfg.backbone, cfg.strataq))
    calls: list[Callable[[], Any]] = (
        [lambda c=c: fn(**{tgt.name: c}) for c in cands] if tgt.kind is _REQ_K[2]
        else ([lambda c=c: fn(c) for c in cands] if tgt.kind in _REQ_K[:2] else [])
    ) + ([] if req else [fn])
    last_exc: Exception | None = None
    for call in calls:
        try:
            return call()
        except (TypeError, AttributeError) as exc:
            last_exc = exc
    if allow_skip:
        return _SKIP
    raise TypeError(f"Could not invoke {fn!r} ({sig})") from last_exc


def _sglang_payload(**overrides: Any) -> dict[str, Any]:
    return {
        "sglang_version": "1.0.0", "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForConditionalGeneration"], "quantization": None,
        "dtype": "bfloat16", "backbone_precision": "bf16", "num_hidden_layers": 40,
        "full_attention_interval": 4, "hidden_size": 2048, "num_attention_heads": 16,
        "head_dim": 256, "memory_layer_indices": list(CANONICAL_MEMORY_LAYERS),
        "attn_implementation": "sdpa", **overrides,
    }


def _accepted(res: Any, *, nonempty_list_is_error: bool = False) -> bool:
    if res is None or isinstance(res, bool):
        return True if res is None else res
    if isinstance(res, tuple) and res and isinstance(res[0], bool):
        return res[0]
    if isinstance(res, (list, tuple)):
        return not (nonempty_list_is_error and len(res) > 0)
    if isinstance(res, str):
        return bool(res.strip())
    flag = extract_field(res, "valid", "is_valid", "ok", "supported", "compatible", "passed",
                         default=_MISSING)
    if isinstance(flag, bool):
        return flag
    errs = extract_field(res, "errors", "violations", "issues", default=_MISSING)
    return (len(errs) == 0 if isinstance(errs, (list, tuple, set))
            else (len(res) > 0 if isinstance(res, Mapping) else True))


def _call_sglang_payload(fn: Callable[..., Any], payload: dict[str, Any],
                         *, target_keys: Sequence[str] = ()) -> Any:
    sig = inspect.signature(fn)
    params, req = list(sig.parameters.values()), _req(sig)
    mkw = {p.name: payload[p.name] for p in params if p.name in payload and p.kind in _REQ_K[1:]}
    attempts: list[Callable[[], Any]] = []
    if isinstance(fn, type) and callable(fd := getattr(fn, "from_dict", None)):
        attempts.append(lambda: fd(dict(payload)))
    if params and (p0 := params[0]).name not in payload and p0.kind in _REQ_K[:2]:
        oreq, pn0, a = [p for p in req if p is not p0], p0.name.lower(), p0.annotation
        r = (str(a).lower() if (ann := getattr(a, "__name__", str(a)).strip().lower()) in (
            w := ("optional", "union", "none")) else ann).translate(str.maketrans("[]|,", "    "))
        h = next((k for x in r.split() if (k := x.split(".")[-1]) not in w), "")
        if (any(t in pn0 for t in ("config", "payload", "cfg", "spec")) if isinstance(fn, type)
                else ann.replace("typing.", "") not in _SCALAR_ANNS
                and h not in ("sequence", "list", "tuple", "set", "frozenset", "iterable")
                and pn0 != "args" and not pn0.endswith(("flags", "layers", "indices"))):
            if mkw and all(p.name in mkw for p in oreq):
                attempts.append(lambda: fn(dict(payload), **mkw))
            if not oreq:
                attempts.append(lambda: fn(dict(payload)))
    if (mkw and all(p.name in mkw for p in req)
            and (not target_keys or any(k in mkw for k in target_keys))):
        attempts.append(lambda: fn(**mkw))
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params) and not req:
        attempts.append(lambda: fn(**dict(payload)))
    last_exc: Exception | None = None
    for attempt in attempts:
        try:
            obj = attempt()
            if callable(vfn := getattr(obj, "validate", None)) and not _req(inspect.signature(vfn)):
                vr = vfn()
                if vr is not None and (isinstance(vr, (bool, list, tuple)) or not _accepted(vr)):
                    return vr
            return obj
        except (TypeError, AttributeError) as exc:
            last_exc = exc
    raise TypeError(f"Cannot bind serving payload to {fn!r} ({sig})") from last_exc


def _probe_sglang(fn: Callable[..., Any], valid: Sequence[Any], bad: Any,
                  inv: Callable[[Callable[..., Any], Any], Any]) -> tuple[bool, list[Any]]:
    results: list[Any] = []
    for item in valid:
        try:
            res = inv(fn, item)
        except (TypeError, AttributeError):
            return False, []
        except (ImportError, RuntimeError) as exc:
            if isinstance(fn, type) and _is_missing_sglang_err(exc):
                return False, []
            raise
        assert _accepted(res) is True, f"{fn!r} rejected valid {item!r} -> {res!r}"
        results.append(res)
    all_empty = bool(results) and all(isinstance(r, (list, tuple)) and not r for r in results)
    try:
        bad_res = inv(fn, bad)
    except (ValueError, RuntimeError):
        return True, results
    if not _accepted(bad_res, nonempty_list_is_error=all_empty):
        return True, results
    raise AssertionError(f"{fn!r} accepted invalid input {bad!r} -> {bad_res!r}")


def _sglang_cfg_targets(own: Mapping[str, Any], *, norm: bool = False,
                        excl: tuple[str, ...] = ()) -> list[tuple[str, Any]]:
    toks = (*_VAL_TOKS, "normalize") if norm else _VAL_TOKS
    skip = ("parse", "format", "get", "build", "describe", "create", "hook", "flag", "arg",
            "layer", "stream", "sync", "indexer")
    cn = ("config", "cfg", "serving", "sglang", "qwen4", "model", "payload", "adapter")
    return [(n, o) for n, o in own.items() if not any(e in n.lower() for e in excl) and (
        (not issubclass(o, BaseException)
         and any(t in n.lower() for t in ("config", "adapter", "contract", "validator"))
         and (callable(getattr(o, "validate", None)) or (
             dataclasses.is_dataclass(o) and callable(getattr(o, "__post_init__", None)))))
        if isinstance(o, type) else _is_val_fn(n, skip, toks) and any(t in n.lower() for t in cn))]


def _sglang_contracts(mod: Any, cfg: Any) -> tuple[list[Any], list[tuple[Callable[..., Any], Any]]]:
    objs: list[Any] = [
        {n: v} for n, v in vars(mod).items()
        if not n.startswith("_") and not n.lower().endswith("doc") and (
            isinstance(v, (dict, list, tuple, set, frozenset, bool, str))
            or (dataclasses.is_dataclass(v) and not isinstance(v, type))
        )
    ]
    builders: list[tuple[Callable[..., Any], Any]] = []
    dmeths = ("get_hook_spec", "build_hook_plan", "hook_specs", "describe_contract",
              "get_contract", "describe_hooks", "to_dict", "as_dict")
    for name, obj in _own_callables(mod):
        if isinstance(obj, type) and not issubclass(obj, BaseException):
            try:
                if from_p := (inst := _call_cfg(obj, cfg, allow_skip=True)) is _SKIP:
                    inst = _call_sglang_payload(obj, _sglang_payload())
                else:
                    objs.append(inst)
                objs.extend(mr for mn in (dmeths[:-2] if from_p else dmeths)
                            if callable(m := getattr(inst, mn, None))
                            and (mr := _call_cfg(m, cfg, allow_skip=True)) is not _SKIP)
            except (TypeError, AttributeError):
                continue
            except (ImportError, RuntimeError) as exc:
                if not _is_missing_sglang_err(exc):
                    raise
                objs.extend({k: v} for k, v in vars(obj).items() if not k.startswith("_")
                            and isinstance(v, (dict, list, tuple, set, frozenset, bool, str)))
        elif ((low := name.lower()) and any(t in low for t in ("hook", "contract", "plan", "spec"))
              and not any(t in low for t in ("register", "attach", "patch", "apply", "install",
                                             "validate", "check", "verify", "ensure", "assert"))
              and (res := _call_cfg(obj, cfg, allow_skip=True)) is not _SKIP):
            objs.append(res)
            builders.append((obj, res))
    return objs, builders


def _walk_contract(obj: Any, strings: list[str], layers: list[tuple[int, ...]],
                   alt_flags: list[Any], *, seen: set[int] | None = None,
                   depth: int = 0) -> None:
    if isinstance(obj, str):
        strings.append(obj)
        return
    seen = set() if seen is None else seen
    if depth > 6 or obj is None or isinstance(obj, (int, float, bool, bytes)) or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple, set, frozenset)):
        if el_ly := [lv for el in obj if not isinstance(el, (str, bytes, int, float, bool, type))
                     and any(t in str(el).lower() for t in ("qkv", "o_proj", "hook", "strataq", "memt"))
                     and _is_int(lv := extract_field(el, "layer_idx", "layer_index", "layer_id",
                                                     "layer", default=_MISSING))]:
            layers.append(tuple(sorted(set(el_ly))))
        for elem in obj:
            _walk_contract(elem, strings, layers, alt_flags, seen=seen, depth=depth + 1)
        return
    lkeys = {"memory_layer_indices", "layer_indices", "hook_layers", "qsa_layers",
             "layers", "memory_layers", "target_layers", "hook_layer_indices"}
    akeys = {"alt_stream_sync", "sync_alt_stream", "require_alt_stream_sync",
             "alt_stream_sync_required", "indexer_alt_stream_sync", "alt_stream_guard",
             "stream_sync", "sync_streams", "alt_stream"}
    items = ([(str(k), v) for k, v in obj.items()] if isinstance(obj, Mapping)
             else [(f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj)]
             if dataclasses.is_dataclass(obj) and not isinstance(obj, type)
             else [(k, v) for k, v in vars(obj).items() if not k.startswith("_")]
             if not isinstance(obj, type) and not callable(obj)
             and isinstance(getattr(obj, "__dict__", None), dict) else [])
    for k, v in items:
        kl = k.lower()
        if "qkv_proj" in kl or "o_proj" in kl:
            strings.append(k)
        if kl in lkeys and isinstance(v, (list, tuple, set, frozenset)):
            if ints := tuple(sorted({int(x) for x in v if _is_int(x)})):
                layers.append(ints)
        if (kl in akeys or "alt_stream" in kl) and "disable" not in kl and "skip" not in kl:
            alt_flags.append(v)
        _walk_contract(v, strings, layers, alt_flags, seen=seen, depth=depth + 1)


def _sample_fields(sample: Any) -> tuple[str, Any, str, str]:
    cat = extract_field(sample, "category", "task_type", "kind", "task")
    hist = extract_field(sample, "history_chunks", "history", "context_chunks", "context", "turns")
    q = extract_field(sample, "query", "question", "prompt")
    resp = extract_field(sample, "teacher_response", "response", "answer",
                         "target", "expected_response")
    assert isinstance(cat, str) and cat.strip() and isinstance(q, str) and isinstance(resp, str)
    return cat, hist, q, resp


def _hist_text(history: Any) -> str:
    if isinstance(history, str):
        return history
    assert isinstance(history, Sequence) and not isinstance(history, (bytes, bytearray))
    out = [x if isinstance(x, str) else extract_field(x, "content", "text", "message")
           for x in history]
    assert all(isinstance(x, str) for x in out)
    return "\n".join(out)


def _oracle_topk_kl(t_logits: Sequence[Sequence[float]], s_logits: Sequence[Sequence[float]],
                    k: int = 64, temp: float = 1.0,
                    mask: Sequence[float | int | bool] | None = None) -> float:
    total_kl, total_w = 0.0, 0.0
    for idx, (tr, sr) in enumerate(zip(t_logits, s_logits, strict=True)):
        if (w := 1.0 if mask is None else float(mask[idx])) <= 0.0:
            continue
        top = sorted(range(len(tr)), key=lambda i: tr[i], reverse=True)[: min(k, len(tr))]
        ts, ss = [tr[i] / temp for i in top], [sr[i] / temp for i in top]
        t_lse = max(ts) + math.log(sum(math.exp(x - max(ts)) for x in ts))
        s_lse = max(ss) + math.log(sum(math.exp(x - max(ss)) for x in ss))
        lp, lq = [x - t_lse for x in ts], [x - s_lse for x in ss]
        kl = sum(math.exp(a) * (a - b) for a, b in zip(lp, lq, strict=True))
        total_kl, total_w = total_kl + w * (temp ** 2) * kl, total_w + w
    return 0.0 if total_w == 0.0 else total_kl / total_w


def _mk_trainer(mod: Any, cls: type[Any], cfg: Any, stage: str, out_dir: Path) -> Any:
    pairs = ((("config", "strataq_config", "memt_config", "model_config"), cfg),
             (("output_dir", "checkpoint_dir", "work_dir", "run_dir"), out_dir))

    def _bind(pnames: set[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"stage": stage} if "stage" in pnames else {}
        for names, val in pairs:
            if (k := next((n for n in names if n in pnames), None)) is not None:
                out[k] = val
        return out

    sig = inspect.signature(cls)
    pnames = set(sig.parameters)
    kw = _bind(pnames)
    if (tc_key := next((n for n in ("train_config", "training_config", "trainer_config")
                        if n in pnames), None)) and "stage" not in pnames:
        tcs = ("TrainConfig", "TrainingConfig", "TrainerConfig",
               "StrataQTrainConfig", "StrataQTrainerConfig", "StrataQTrainingConfig",
               "MemTTrainConfig", "MemTTrainingConfig")
        tc = next((c for n in tcs if isinstance(c := getattr(mod, n, None), type)), None)
        assert tc is not None
        kw[tc_key] = tc(**_bind(set(inspect.signature(tc).parameters)))
    last_exc: Exception | None = None
    for call in (lambda: cls(**kw), lambda: cls(cfg, stage=stage, output_dir=out_dir)):
        try:
            return call()
        except (TypeError, AttributeError) as exc:
            last_exc = exc
    raise TypeError(f"Cannot instantiate StrataQTrainer({sig})") from last_exc


def _check_dry_run(rep: Any, stages: tuple[str, ...]) -> None:
    assert str(extract_field(rep, "stage", "training_stage")).lower() in stages
    params = extract_field(rep, *_PARAM_KEYS)
    assert _is_int(params) and params == CANONICAL_MEMT_PARAMS
    fb = extract_field(rep, "frozen_backbone", "backbone_frozen", "freeze_backbone",
                       default=_MISSING)
    assert fb is _MISSING or fb is True
    found = 0
    for key in ("resource_plan", "vram_plan", "estimated_vram_gb", "peak_lr",
                "total_steps", "schedule", "lr_schedule", "wsd_schedule"):
        if (val := extract_field(rep, key, default=_MISSING)) in (_MISSING, None):
            continue
        assert not _is_num(val) or float(val) > 0.0
        found += int(_is_num(val) or (isinstance(val, Mapping) and bool(val))
                     or dataclasses.is_dataclass(val)
                     or isinstance(getattr(val, "__dict__", None), dict))
    assert found >= 1, f"Expected schedule or VRAM/resource plan in dry_run: {rep!r}"


# --- F10: Synthetic ~5M-Param Qwen4 Proxy Factory (5 Tests: 4 CPU + 1 torch) ---


@pytest.mark.tier1
def test_f10_tiny_synthetic_config_schema_and_architectural_invariants(configs_dir: Path) -> None:
    """Shipped tiny synthetic config preserves full Qwen4 architectural mechanisms."""
    from strataq.config import StrataQConfig

    cfg_path = configs_dir / "qwen4_tiny_synthetic_strataq.json"
    assert cfg_path.is_file() and isinstance(json.loads(cfg_path.read_text("utf-8")), dict)
    cfg = StrataQConfig.from_json_file(cfg_path)
    assert isinstance(cfg.validate(), list)
    rel = StrataQConfig.from_dict(cfg.to_dict())
    bb, mt = cfg.backbone, cfg.strataq
    assert (rel.memory_param_count(), rel.state_bytes_fp32(), rel.backbone.num_hidden_layers,
            rel.backbone.hc_count, rel.backbone.num_experts, tuple(rel.backbone.ple_layer_ids),
            tuple(rel.strataq.memory_layer_indices)) == (
        cfg.memory_param_count(), cfg.state_bytes_fp32(), bb.num_hidden_layers, bb.hc_count,
        bb.num_experts, tuple(bb.ple_layer_ids), tuple(mt.memory_layer_indices))
    layers = tuple(mt.memory_layer_indices)
    assert bb.full_attention_interval == 4 and 4 <= bb.num_hidden_layers < 40
    assert bb.num_hidden_layers % 4 == 0 and len(layers) == bb.num_hidden_layers // 4 >= 1
    assert all(0 <= i < bb.num_hidden_layers and (i + 1) % 4 == 0 for i in layers)
    norm = StrataQConfig.normalize_layer_types(["linear_attention"] * 3 + ["full_attention"])
    assert len(norm) == 4 and norm.count("linear_attention") == 3
    assert norm[3] in ("indexed_attention", "full_attention")
    assert bb.hc_count == 4 and bb.hc_lowrank > 0 and tuple(bb.ple_layer_ids) == (2,)
    assert 2 not in layers and 0 < bb.ngram_vocab_size_base < 10_000_000
    assert bb.split_ngram_parts >= 1 and bb.num_experts == 8 and 1 <= bb.num_experts_per_tok < 8
    assert bb.attn_implementation in ("sdpa", "eager")
    assert bb.backbone_gdn_output_gate_type == "sigmoid" and mt.output_gate_type == "silu"
    assert mt.output_gate_softcap_limit == 2.0 and mt.gdn_version == "stable_gdn2"
    assert mt.stable_gdn2_sqrt_erase_gate is True
    assert mt.linear_attention_state_policy == "reset_per_chunk"
    assert bb.indexer_budget > 0 and bb.indexer_compress_ratio > 0
    assert bb.indexer_budget % bb.indexer_compress_ratio == 0
    rot_dim = int(round(bb.head_dim * bb.partial_rotary_factor))
    assert rot_dim > 0 and rot_dim % 2 == 0 and rot_dim <= bb.indexer_head_dim
    assert mt.num_heads == bb.num_attention_heads and mt.head_dim == bb.head_dim
    assert bb.vocab_size > 0 and bb.eos_token_id
    assert all(_is_int(e) and e >= 0 for e in bb.eos_token_id)
    assert bb.vocab_size < 248320 or CANONICAL_EOS_TOKEN_IDS[0] in bb.eos_token_id


@pytest.mark.tier1
def test_f10_tiny_synthetic_zero_cu_t4_feasibility_plan(configs_dir: Path) -> None:
    """Synthetic proxy fits cleanly on free-tier T4 while canonical 35B is rejected."""
    from strataq.config import plan_colab_resources

    tiny_cfg, canon_cfg = _cfg(configs_dir), _cfg()
    seq_len = min(512, int(tiny_cfg.backbone.max_position_embeddings))
    vram_m, ram_m = {}, {}
    for mode in ("train", "infer"):
        plan = plan_colab_resources(tiny_cfg, "T4", mode=mode, seq_len=seq_len)
        assert extract_field(plan, *_FEAS) is True
        vram_m[mode], ram_m[mode] = _gb(plan, _VRAM_GB, _VRAM_B), _gb(plan, _RAM_GB, _RAM_B)
        assert 0.0 < vram_m[mode] < 15.0 and 0.0 < ram_m[mode] < 12.0
    plan_35b = plan_colab_resources(canon_cfg, "T4", mode="train")
    assert extract_field(plan_35b, *_FEAS) is False
    assert _gb(plan_35b, _VRAM_GB, _VRAM_B) > vram_m["train"]
    assert _gb(plan_35b, _RAM_GB, _RAM_B) > ram_m["train"]


@pytest.mark.tier1
def test_f10_synthetic_module_cpu_import_and_factory_contract(configs_dir: Path) -> None:
    """Synthetic module imports cleanly on CPU and guards torch dependency honestly."""
    import strataq.backbone.synthetic as synth_mod

    assert len(_own_callables(synth_mod)) >= 1
    factory = _find_synth_factory(synth_mod)
    assert factory is not None and len(_req(inspect.signature(factory))) <= 1
    tiny_cfg = _cfg(configs_dir)
    if importlib.util.find_spec("torch") is None:
        with pytest.raises((ImportError, RuntimeError)) as exc_info:
            _call_cfg(factory, tiny_cfg)
        if not isinstance(exc_info.value, ImportError):
            msg = str(exc_info.value).lower()
            assert any(t in msg for t in ("torch", "pytorch", "transformers"))
    else:
        model = _call_cfg(factory, tiny_cfg)
        pfn = getattr(model, "parameters", None)
        assert callable(pfn) and sum(p.numel() for p in pfn()) > 0


@pytest.mark.tier1
def test_f10_tiny_proxy_param_and_state_scale_vs_canonical_35b(configs_dir: Path) -> None:
    """Tiny proxy param/state counts follow closed-form scaling well below 35B."""
    from strataq.config import StrataQConfig

    tiny_cfg, canon_cfg = _cfg(configs_dir), _cfg()
    assert canon_cfg.memory_param_count() == CANONICAL_MEMT_PARAMS
    assert canon_cfg.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32
    layers = tuple(tiny_cfg.strataq.memory_layer_indices)
    n_l, n_e = len(layers), int(tiny_cfg.strataq.num_memory_experts)
    n_h, d_h = int(tiny_cfg.strataq.num_heads), int(tiny_cfg.strataq.head_dim)
    t_state, t_params = tiny_cfg.state_bytes_fp32(), tiny_cfg.memory_param_count()
    assert _is_int(t_params) and _is_int(t_state) and t_state == n_l * n_e * n_h * d_h * d_h * 4
    assert 0 < t_params < 10_000_000 and t_params * 100 < CANONICAL_MEMT_PARAMS
    assert 0 < t_state < 4 * 1024 * 1024 and t_state * 10 < CANONICAL_STATE_BYTES_FP32
    assert t_params > n_l * 3 * int(tiny_cfg.backbone.hidden_size) * (n_h * d_h)
    alt = tiny_cfg.to_dict()
    if n_l >= 2:
        alt["strataq"]["memory_layer_indices"] = [layers[0]]
    else:
        alt["backbone"].pop("layer_types", None)
        alt["backbone"]["num_hidden_layers"] = 8
        alt["strataq"]["memory_layer_indices"] = [3, 7]
    alt_cfg = StrataQConfig.from_dict(alt)
    alt_l = len(alt_cfg.strataq.memory_layer_indices)
    assert alt_cfg.memory_param_count() * n_l == t_params * alt_l
    assert alt_cfg.state_bytes_fp32() * n_l == t_state * alt_l


@pytest.mark.tier1
@pytest.mark.torch
def test_f10_torch_synthetic_proxy_instantiation_and_forward_pass(configs_dir: Path) -> None:
    """PyTorch synthetic Qwen4 proxy instantiates and runs deterministic forward pass."""
    torch = require_torch()
    import strataq.backbone.synthetic as synth_mod

    torch.manual_seed(42)
    tiny_cfg = _cfg(configs_dir)
    factory = _find_synth_factory(synth_mod)
    assert factory is not None
    model = _call_cfg(factory, tiny_cfg)
    assert 10_000 <= sum(p.numel() for p in model.parameters()) <= 50_000_000
    model.eval()
    vocab, bsz, seq = int(tiny_cfg.backbone.vocab_size), 2, 12
    ids = torch.arange(1, 1 + bsz * seq, dtype=torch.long).reshape(bsz, seq) % vocab
    kw = {"use_cache": True} if "use_cache" in inspect.signature(model.forward).parameters else {}

    def _lg(o: Any) -> Any:
        if (lg := getattr(o, "logits", None)) is not None:
            return lg
        return o["logits"] if isinstance(o, Mapping) and "logits" in o else (
            o[0] if isinstance(o, (tuple, list)) and o else o)

    with torch.no_grad():
        l1, l2 = _lg(model(input_ids=ids, **kw)), _lg(model(input_ids=ids, **kw))
        l_alt = _lg(model(input_ids=(ids + 7) % vocab, **kw))
    assert tuple(l1.shape) == (bsz, seq, vocab) and torch.isfinite(l1).all().item()
    assert torch.allclose(l1.float(), l2.float(), atol=1e-5, rtol=1e-5)
    assert (l_alt.float() - l1.float()).abs().max().item() > 0.0


# --- F11: SGLang >= 1.0.0 Serving Adapter Contract (5 CPU Tests) ---


@pytest.mark.tier1
def test_f11_sglang_adapter_cpu_import_and_public_surface_without_sglang() -> None:
    """SGLang adapter imports cleanly without sglang and exports Qwen4Exp contract."""
    import strataq.sglang_adapter as sglang_pkg
    import strataq.sglang_adapter.qwen4_exp as sglang_mod

    assert getattr(sglang_pkg, "__path__", None) is not None
    if importlib.util.find_spec("sglang") is None:
        assert "sglang" not in sys.modules
    own = _own_callables(sglang_mod)
    assert len(own) >= 2
    objs, _ = _sglang_contracts(sglang_mod, _cfg())
    strings = [n for n, _ in own]
    _walk_contract(objs, strings, [], [])
    low = " ".join(s.lower() for s in strings)
    assert "qwen4expforconditionalgeneration" in low or "qwen4_exp" in low


@pytest.mark.tier1
def test_f11_sglang_v1_0_0_plus_version_contract_acceptance() -> None:
    """Serving adapter accepts sglang >= 1.0.0 versions and rejects legacy 0.5.16."""
    import strataq.sglang_adapter.qwen4_exp as sglang_mod

    for cname in ("MIN_SGLANG_VERSION", "SGLANG_MIN_VERSION",
                  "MINIMUM_SGLANG_VERSION", "SUPPORTED_MIN_SGLANG_VERSION"):
        val = getattr(sglang_mod, cname, _MISSING)
        assert not isinstance(val, str) or val == "1.0.0"
        assert not isinstance(val, tuple) or val[:3] == (1, 0, 0)
    versions = ("1.0.0", "1.0.1", "1.2.0", "2.0.0")
    own = dict(_own_callables(sglang_mod))
    vfns = [own[n] for n in ("validate_sglang_version", "check_sglang_version",
            "is_supported_sglang_version", "verify_sglang_version") if n in own] + [
        o for n, o in own.items() if "version" in n.lower()
        and not isinstance(o, type) and _is_val_fn(n)]
    v_inv = partial(_call_sglang_payload, target_keys=("sglang_version",))
    verified = sum(int(_probe_sglang(fn, versions, "0.5.16", lambda f, v: f(v))[0])
                   for fn in dict.fromkeys(vfns)) or sum(
        int(_probe_sglang(o, [_sglang_payload(sglang_version=v) for v in versions],
                          _sglang_payload(sglang_version="0.5.16"), v_inv)[0])
        for _, o in _sglang_cfg_targets(
            own, excl=("quant", "precision", "model_type", "layer_type"))
    )
    assert verified >= 1, "No SGLang >= 1.0.0 version validator verified"


@pytest.mark.tier1
def test_f11_qwen4_moe_and_qwen4_exp_config_normalization() -> None:
    """Serving contract normalizes/accepts qwen4_moe & qwen4_exp and rejects llama."""
    import strataq.sglang_adapter.qwen4_exp as sglang_mod

    lt_f = (["linear_attention"] * 3 + ["full_attention"]) * 10
    lt_i = (["linear_attention"] * 3 + ["indexed_attention"]) * 10
    moe_p = _sglang_payload(model_type="qwen4_moe", layer_types=lt_f,
                            architectures=["Qwen4MoeForConditionalGeneration"])
    exp_p = _sglang_payload(model_type="qwen4_exp", layer_types=lt_i,
                            architectures=["Qwen4ExpForConditionalGeneration"])
    bad_p = _sglang_payload(model_type="llama_unsupported", layer_types=lt_f,
                            architectures=["LlamaForCausalLM"])
    own = dict(_own_callables(sglang_mod))
    pref = ("normalize_sglang_config", "normalize_qwen4_config", "normalize_model_config",
            "normalize_config", "normalize_model_type", "validate_sglang_config",
            "validate_serving_config", "validate_config")
    cands = [(n, own[n]) for n in pref if n in own] + [
        (n, o) for n, o in _sglang_cfg_targets(
            own, norm=True, excl=("version", "quant", "precision", "layer_type"))
        if n not in pref]
    m_inv = partial(_call_sglang_payload, target_keys=("model_type", "architectures"))
    verified = rejected = 0
    for name, fn in cands:
        low_n = name.lower()
        vals, bad, inv = ((("qwen4_moe", "qwen4_exp"), "llama_unsupported", lambda f, v: f(v))
                          if "model_type" in low_n else ((moe_p, exp_p), bad_p, m_inv))
        if "normalize" in low_n:
            try:
                results = [inv(fn, v) for v in vals]
            except (TypeError, AttributeError):
                continue
            assert all(_accepted(r) is True for r in results), f"{fn!r} rejected valid input"
            try:
                all_e = all(isinstance(r, (list, tuple)) and not r for r in results)
                rejected += int(not _accepted(inv(fn, bad), nonempty_list_is_error=all_e))
            except (ValueError, RuntimeError):
                rejected += 1
        elif not (pr := _probe_sglang(fn, vals, bad, inv))[0]:
            continue
        else:
            results, rejected = pr[1], rejected + 1
        ntypes = [r for r in results if isinstance(r, str)]
        for res in (r for r in results if not isinstance(r, (type(None), str, bool, list, tuple))):
            mt = extract_field(res, "model_type", "normalized_model_type", default=_MISSING)
            ntypes.extend([mt] if isinstance(mt, str) else [])
            ly = extract_field(res, "memory_layer_indices", "layer_indices", default=None)
            assert not isinstance(ly, (list, tuple)) or tuple(ly) in ((), CANONICAL_MEMORY_LAYERS)
        assert len(ntypes) != 2 or (set(ntypes) <= {"qwen4_exp", "qwen4_moe"}
                                    and ("normalize" not in low_n or ntypes[0] == ntypes[1]))
        verified += 1
    assert verified >= 1 and rejected >= 1, "No qwen4_moe/qwen4_exp normalizer/validator verified"


@pytest.mark.tier1
def test_f11_bf16_and_fp8_quantization_contract_acceptance() -> None:
    """Serving adapter accepts BF16 and FP8 quantizations and rejects unsupported schemes."""
    import strataq.sglang_adapter.qwen4_exp as sglang_mod

    for cname in ("SUPPORTED_QUANTIZATIONS", "ALLOWED_QUANTIZATIONS",
                  "VALID_QUANTIZATIONS", "SUPPORTED_PRECISIONS"):
        if isinstance((val := getattr(sglang_mod, cname, _MISSING)), (set, frozenset, list, tuple)):
            low = {str(x).lower() if x is not None else "none" for x in val}
            assert any(t in low for t in ("bf16", "bfloat16", "none"))
            assert any("fp8" in t for t in low)
    own = dict(_own_callables(sglang_mod))
    qfns = [own[n] for n in ("validate_quantization", "is_supported_quantization",
            "check_quantization") if n in own] + [
        o for n, o in own.items() if any(t in n.lower() for t in ("quant", "precision"))
        and not isinstance(o, type) and _is_val_fn(n, ("parse", "normalize", "format", "get"))]
    verified = 0
    for fn in dict.fromkeys(qfns):
        bf16_c: Any = _MISSING
        for cand in ("bf16", "bfloat16", None):
            try:
                if _accepted(fn(cand)):
                    bf16_c = cand
                    break
            except (ValueError, RuntimeError):
                continue
            except (TypeError, AttributeError):
                break
        if bf16_c is not _MISSING:
            verified += int(_probe_sglang(
                fn, (bf16_c, "fp8"), "int1_unsupported_quant", lambda f, v: f(v))[0])
    if verified == 0:
        bf16_p = _sglang_payload(quantization=None, dtype="bfloat16", backbone_precision="bf16")
        fp8_p = _sglang_payload(quantization="fp8", dtype="bfloat16", backbone_precision="fp8")
        bad_p = _sglang_payload(quantization="int1_unsupported_quant", dtype="bfloat16",
                                backbone_precision="int1_unsupported_quant")
        q_inv = partial(_call_sglang_payload,
                        target_keys=("quantization", "backbone_precision", "dtype"))
        verified = sum(int(_probe_sglang(o, (bf16_p, fp8_p), bad_p, q_inv)[0])
                       for _, o in _sglang_cfg_targets(
                           own, excl=("version", "model_type", "layer_type")))
    assert verified >= 1, "No BF16/FP8 quantization validator verified"


@pytest.mark.tier1
def test_f11_qkv_o_proj_hook_registration_and_alt_stream_sync_contract() -> None:
    """Serving contract declares qkv_proj/o_proj hooks on QSA layers and alt_stream sync."""
    import strataq.sglang_adapter.qwen4_exp as sglang_mod

    canon_cfg, tiny_cfg = _cfg(), _cfg(tiny=True)
    objs, builders = _sglang_contracts(sglang_mod, canon_cfg)
    strings, layers_seen, alt_flags = [], [], []
    _walk_contract(objs, strings, layers_seen, alt_flags)
    low_s = [s.lower() for s in strings]
    qkv_o_ok = any("qkv_proj" in s for s in low_s) and any("o_proj" in s for s in low_s)
    assert layers_seen and all(ly == CANONICAL_MEMORY_LAYERS and 2 not in ly for ly in layers_seen)
    for bfn, cres in builders:
        cl: list[tuple[int, ...]] = []
        _walk_contract(cres, [], cl, [])
        if CANONICAL_MEMORY_LAYERS in cl:
            if (tres := _call_cfg(bfn, tiny_cfg, allow_skip=True)) is not _SKIP:
                tl: list[tuple[int, ...]] = []
                _walk_contract(tres, [], tl, [])
                assert tuple(tiny_cfg.strataq.memory_layer_indices) in tl
    alt_fns = [o for n, o in _own_callables(sglang_mod)
               if "alt_stream" in n.lower() or "stream_sync" in n.lower()]
    for fn in alt_fns:
        inspect.signature(fn)
    alt_ok = bool(alt_fns) or any("alt_stream" in s for s in low_s) or any(
        fl is True or (isinstance(fl, str) and "alt_stream" in fl.lower())
        or (isinstance(fl, Mapping) and bool(fl)) for fl in alt_flags)
    assert not any(fl is False for fl in alt_flags)
    assert qkv_o_ok is True and alt_ok is True


# --- F12: Trajectory Data Pipeline & Packed-Sequence EOS Isolation (5 CPU) ---


@pytest.mark.tier1
def test_f12_chunk_token_sequence_2048_chunking_and_lossless_order() -> None:
    """chunk_token_sequence chunks cleanly at 2048 and preserves token order and EOS."""
    from strataq.data.chunking import chunk_token_sequence

    sig = inspect.signature(chunk_token_sequence).parameters
    if "chunk_tokens" in sig and sig["chunk_tokens"].default is not inspect.Parameter.empty:
        assert sig["chunk_tokens"].default == 2048
    if "eos_token_id" in sig and sig["eos_token_id"].default is not inspect.Parameter.empty:
        assert sig["eos_token_id"].default == CANONICAL_EOS_TOKEN_IDS[0]
    eos, tokens = CANONICAL_EOS_TOKEN_IDS[0], list(range(100, 5100))
    chunks = chunk_token_sequence(tokens, chunk_tokens=2048, eos_token_id=eos)
    assert isinstance(chunks, list) and len(chunks) == 3
    assert len(chunks[0]) == 2048 and len(chunks[1]) == 2048 and 1 <= len(chunks[2]) <= 2048
    assert all(_is_int(t) for c in chunks for t in c)
    assert [t for c in chunks for t in c if t != eos] == tokens
    small = list(range(1, 41))
    sc = chunk_token_sequence(small, chunk_tokens=16, eos_token_id=eos)
    assert len(sc) >= 3 and all(len(c) == 16 for c in sc[:-1]) and 1 <= len(sc[-1]) <= 16
    assert [t for c in sc for t in c if t != eos] == small
    ec = chunk_token_sequence([10, 11, 12, eos, 20, 21, 22], chunk_tokens=2048, eos_token_id=eos)
    assert ec and all(1 <= len(c) <= 2048 for c in ec)
    flat = [t for c in ec for t in c]
    assert [t for t in flat if t != eos] == [10, 11, 12, 20, 21, 22]
    assert eos in flat[flat.index(12) + 1 : flat.index(20)]


@pytest.mark.tier1
def test_f12_pack_trajectories_eos_248046_and_seq_idx_isolation() -> None:
    """pack_trajectories packs disjoint trajectories with EOS=248046 and seq_idx guards."""
    from strataq.data.chunking import pack_trajectories

    eos = CANONICAL_EOS_TOKEN_IDS[0]
    trajs = [[101, 102, 103, 104, 105], [201, 202, 203, 204, 205, 206],
             [301, 302, 303, 304], [401, 402, 403, 404, 405, 406, 407]]
    tok2traj = {tok: i for i, tr in enumerate(trajs) for tok in tr}
    packed = pack_trajectories(trajs, max_pack_tokens=16, eos_token_id=eos)
    assert isinstance(packed, list) and 2 <= len(packed) < len(trajs)
    recovered: dict[int, list[int]] = {i: [] for i in range(len(trajs))}
    for pack in packed:
        tids = list(extract_field(pack, "token_ids", "input_ids", "tokens"))
        sids = list(extract_field(pack, "seq_idx", "seq_ids", "sequence_ids", "segment_ids"))
        assert len(tids) == len(sids) and 0 < len(tids) <= 16
        assert all(_is_int(t) for t in tids) and all(_is_int(s) for s in sids)
        mask = extract_field(pack, "attention_mask", default=None)
        active = ([i for i, m in enumerate(mask) if int(m) != 0]
                  if mask is not None else list(range(len(tids))))
        t2s, s2t = {}, {}
        prev_pos, prev_t = None, None
        for pos in active:
            if (tok := tids[pos]) not in tok2traj:
                continue
            tid, sid = tok2traj[tok], sids[pos]
            assert t2s.setdefault(tid, sid) == sid and s2t.setdefault(sid, tid) == tid
            assert prev_t is None or prev_t == tid or eos in tids[prev_pos + 1 : pos]
            recovered[tid].append(tok)
            prev_pos, prev_t = pos, tid
    assert all(recovered[i] == tr for i, tr in enumerate(trajs))


@pytest.mark.tier1
def test_f12_generate_synthetic_memory_dataset_covers_all_five_categories() -> None:
    """Synthetic dataset generator covers all 5 memory categories and supports filtering."""
    from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset

    samples = generate_synthetic_memory_dataset(num_samples=40, seed=42)
    assert isinstance(samples, list) and len(samples) == 40
    counts = Counter(_sample_fields(s)[0] for s in samples)
    assert set(counts.keys()) == _CATS and all(c >= 2 for c in counts.values())
    cats = ("fact_recall", "abstention")
    try:
        sub = generate_synthetic_memory_dataset(num_samples=6, seed=42, categories=cats)
    except TypeError:
        sub = generate_synthetic_memory_dataset(num_samples=6, seed=42, categories=list(cats))
    assert len(sub) == 6 and {_sample_fields(s)[0] for s in sub} == {"fact_recall", "abstention"}


@pytest.mark.tier1
def test_f12_synthetic_dataset_deterministic_seed_reproducibility() -> None:
    """Identical seeds produce identical datasets; distinct seeds diverge with diversity."""
    from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset

    def _canon(items: Sequence[Any]) -> list[tuple[str, str, str, str]]:
        return [(c, _hist_text(h), q, r) for c, h, q, r in (_sample_fields(s) for s in items)]

    a = _canon(generate_synthetic_memory_dataset(num_samples=15, seed=42))
    b = _canon(generate_synthetic_memory_dataset(num_samples=15, seed=42))
    c = _canon(generate_synthetic_memory_dataset(num_samples=15, seed=99))
    assert a == b and a != c and len({q for _, _, q, _ in a}) >= 5


@pytest.mark.tier1
def test_f12_unified_history_query_response_sample_structure() -> None:
    """Every generated sample follows unified (history, query, response) semantics."""
    from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset

    samples = generate_synthetic_memory_dataset(num_samples=15, seed=7)
    assert len(samples) == 15
    for s in samples:
        cat, hist, q, resp = _sample_fields(s)
        ht = _hist_text(hist)
        assert q.strip() and resp.strip() and ht.strip() and q.strip() != resp.strip()
        if cat == "document_qa":
            assert len(ht) >= 60
        elif cat == "state_update":
            is_seq = isinstance(hist, Sequence) and not isinstance(hist, str)
            assert (is_seq and len(hist) >= 2) or len(ht) > len(resp)
        elif cat == "abstention":
            flag = extract_field(s, "should_abstain", "is_abstention", "abstain", default=None)
            assert flag is True or any(cue in resp.lower() for cue in _ABSTAIN_CUES)


# --- F13: Stage 1 CPT & Stage 2 Top-64 KL Distillation Trainer (6 Tests) ---


@pytest.mark.tier1
def test_f13_top_k_forward_kl_loss_ref_exact_math_and_mask_sensitivity() -> None:
    """Pure-Python Top-k Forward KL matches analytical formula, masking, and k=64 oracle."""
    from strataq.training.losses import top_k_forward_kl_loss_ref

    t0 = [0.0, 2.0, -5.0, 2.0 + math.log(3.0), -10.0]
    s0 = [100.0, 1.0, 50.0, 1.0, 99.0]
    exp_0 = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    t1, s1 = [10.0, 0.0, -5.0, -6.0, -7.0], [-10.0, 10.0, 0.0, 0.0, 0.0]
    same = top_k_forward_kl_loss_ref([t0, t1], [t0, t1], k=2, temperature=1.0, mask=[1, 1])
    assert _is_num(same) and abs(same) <= 1e-7
    rng = random.Random(42)
    v70 = [rng.uniform(-4.0, 4.0) for _ in range(70)]
    assert abs(top_k_forward_kl_loss_ref([v70], [v70], k=64, temperature=1.0)) <= 1e-7
    kl_m = top_k_forward_kl_loss_ref([t0, t1], [s0, s1], k=2, temperature=1.0, mask=[1, 0])
    assert math.isclose(_oracle_topk_kl([t0, t1], [s0, s1], k=2, mask=[1, 0]), exp_0, abs_tol=1e-9)
    assert math.isclose(kl_m, exp_0, rel_tol=1e-6, abs_tol=1e-6)
    kl_both = top_k_forward_kl_loss_ref([t0, t1], [s0, s1], k=2, temperature=1.0, mask=[1, 1])
    kl_none = top_k_forward_kl_loss_ref([t0, t1], [s0, s1], k=2, temperature=1.0, mask=None)
    or_both = _oracle_topk_kl([t0, t1], [s0, s1], k=2, temp=1.0, mask=[1, 1])
    assert kl_both > kl_m > 0.0 and math.isclose(kl_both, or_both, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(kl_none, kl_both, rel_tol=1e-6, abs_tol=1e-6)
    tr = [[rng.uniform(-5.0, 5.0) for _ in range(72)] for _ in range(3)]
    sr = [[rng.uniform(-5.0, 5.0) for _ in range(72)] for _ in range(3)]
    act64 = top_k_forward_kl_loss_ref(tr, sr, k=64, temperature=1.0, mask=[0, 1, 1])
    or64 = _oracle_topk_kl(tr, sr, k=64, temp=1.0, mask=[0, 1, 1])
    assert act64 > 0.0 and math.isclose(act64, or64, rel_tol=1e-6, abs_tol=1e-6)


@pytest.mark.tier1
def test_f13_wsd_schedule_warmup_constant_cosine_phases() -> None:
    """WSDSchedule exhibits exact linear warmup, stable plateau, and cosine decay."""
    from strataq.training.schedule import WSDSchedule

    sched = WSDSchedule(peak_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100, decay_steps=20)
    assert all(sched.lr_at(s) < sched.lr_at(s + 1) for s in range(10))
    d1, d2 = sched.lr_at(5) - sched.lr_at(4), sched.lr_at(6) - sched.lr_at(5)
    assert d1 > 0.0 and math.isclose(d1, d2, rel_tol=1e-6, abs_tol=1e-12)
    assert all(math.isclose(sched.lr_at(s), 1e-3, rel_tol=1e-7, abs_tol=1e-12)
               for s in (10, 20, 40, 60, 80))
    assert all(sched.lr_at(s) > sched.lr_at(s + 1) for s in range(80, 100))
    for step, frac in ((85, 0.25), (90, 0.50), (95, 0.75)):
        exp = 1e-4 + 0.5 * (1.0 + math.cos(math.pi * frac)) * (1e-3 - 1e-4)
        assert math.isclose(sched.lr_at(step), exp, rel_tol=1e-4, abs_tol=1e-9)
    assert math.isclose(sched.lr_at(100), 1e-4, rel_tol=1e-6, abs_tol=1e-12)
    assert all(_is_num(lr := sched.lr_at(s)) and 0.0 <= lr <= 1e-3 + 1e-12 for s in range(101))


@pytest.mark.tier1
def test_f13_teacher_top_k_cache_save_load_roundtrip(tmp_path: Path) -> None:
    """TeacherTopKCache persists Top-64 batches to disk and reloads with exact indices."""
    from strataq.training.losses import top_k_forward_kl_loss_ref
    from strataq.training.teacher_cache import TeacherTopKCache

    def _open(path: Path) -> Any:
        sig = inspect.signature(TeacherTopKCache)
        ps = list(sig.parameters.values())
        if ps and ps[0].kind is not inspect.Parameter.KEYWORD_ONLY:
            try:
                return TeacherTopKCache(path)
            except (TypeError, AttributeError):
                return TeacherTopKCache(str(path))
        k = next(x for x in ("cache_dir", "root_dir", "directory", "path") if x in sig.parameters)
        return TeacherTopKCache(**{k: path})

    def _save(cache: Any, bid: str, idx: list[list[int]], log: list[list[float]]) -> None:
        kw, roles = {}, set()
        for n, p in inspect.signature(cache.save_batch).parameters.items():
            if p.default is inspect.Parameter.empty and p.kind in _REQ_K[1:]:
                low = n.lower()
                val, r = ((log, 0) if any(t in low for t in ("logit", "val", "score", "prob"))
                          else (idx, 1) if any(t in low for t in ("ind", "idx", "token"))
                          else (bid, 2) if ("batch" in low or low in ("key", "name", "id")
                                            or low.endswith("_id")) else (None, -1))
                if r >= 0:
                    kw[n] = val
                    roles.add(r)
        cache.save_batch(**kw) if len(roles) == 3 == len(kw) else cache.save_batch(bid, idx, log)

    def _unpack(obj: Any) -> tuple[list[list[int]], list[list[float]]]:
        ri, rl = (obj[0], obj[1]) if isinstance(obj, (tuple, list)) and len(obj) == 2 else (
            extract_field(obj, "indices", "topk_indices", "top_k_indices", "token_ids"),
            extract_field(obj, "logits", "topk_logits", "top_k_logits", "values"),
        )
        assert all(_is_int(x) for row in ri for x in row)
        return [[int(x) for x in r] for r in ri], [[float(x) for x in r] for r in rl]

    def _mk(s: int) -> tuple[list[list[int]], list[list[float]]]:
        r = random.Random(s)
        return ([r.sample(range(248320), 64) for _ in range(4)],
                [sorted((r.uniform(-8.0, 8.0) for _ in range(64)), reverse=True) for _ in range(4)])

    cdir = tmp_path / "teacher_topk_cache"
    (oi0, ol0), (oi1, ol1) = _mk(42), _mk(99)
    writer = _open(cdir)
    _save(writer, "batch_0000", oi0, ol0)
    _save(writer, "batch_0001", oi1, ol1)
    files = [p for p in cdir.rglob("*") if p.is_file()]
    assert files and sum(p.stat().st_size for p in files) > 0
    reader = _open(cdir)
    i0, l0 = _unpack(reader.load_batch("batch_0000"))
    i1, l1 = _unpack(reader.load_batch("batch_0001"))
    assert len(i0) == 4 and all(len(r) == 64 for r in i0) and i0 == oi0
    assert len(i1) == 4 and all(len(r) == 64 for r in i1) and i1 == oi1 and i0 != i1 and l0 != l1
    for grs, wrs in ((l0, ol0), (l1, ol1)):
        assert all(math.isfinite(g) and math.isclose(g, w, rel_tol=1e-2, abs_tol=1e-2)
                   for gr, wr in zip(grs, wrs, strict=True) for g, w in zip(gr, wr, strict=True))
    assert top_k_forward_kl_loss_ref(ol0, l0, k=64, temperature=1.0) <= 1e-3


@pytest.mark.tier1
def test_f13_trainer_stage_cpt_dry_run(tmp_path: Path) -> None:
    """StrataQTrainer stage='cpt' dry_run() validates config and scales params without torch."""
    import strataq.training.trainer as trainer_mod
    from strataq.training.trainer import StrataQTrainer

    canon, tiny = _cfg(), _cfg(tiny=True)
    rep = _mk_trainer(trainer_mod, StrataQTrainer, canon, "cpt", tmp_path / "cpt_canon").dry_run()
    _check_dry_run(rep, ("cpt",))
    sb = extract_field(rep, "state_bytes_fp32", "state_bytes", default=_MISSING)
    assert sb is _MISSING or (_is_int(sb) and sb == CANONICAL_STATE_BYTES_FP32)
    tiny_rep = _mk_trainer(trainer_mod, StrataQTrainer, tiny, "cpt", tmp_path / "cpt_tiny").dry_run()
    tp = extract_field(tiny_rep, *_PARAM_KEYS)
    assert _is_int(tp) and tp == tiny.memory_param_count() < CANONICAL_MEMT_PARAMS


@pytest.mark.tier1
def test_f13_trainer_stage_distill_dry_run(tmp_path: Path) -> None:
    """StrataQTrainer stage='distill' dry_run() differentiates stage and validates Top-64 KL."""
    import strataq.training.trainer as trainer_mod
    from strataq.training.trainer import StrataQTrainer

    canon, tiny = _cfg(), _cfg(tiny=True)
    rep = _mk_trainer(trainer_mod, StrataQTrainer, canon, "distill", tmp_path / "d_canon").dry_run()
    _check_dry_run(rep, ("distill", "distillation"))
    tk = extract_field(rep, "top_k", "distill_top_k", "kl_top_k", default=_MISSING)
    assert tk is _MISSING or (_is_int(tk) and tk == 64)
    tmp = extract_field(rep, "temperature", "distill_temperature", default=_MISSING)
    assert tmp is _MISSING or (_is_num(tmp) and math.isclose(float(tmp), 1.0, rel_tol=1e-6))
    td = _mk_trainer(trainer_mod, StrataQTrainer, tiny, "distill", tmp_path / "d_tiny").dry_run()
    tc = _mk_trainer(trainer_mod, StrataQTrainer, tiny, "cpt", tmp_path / "c_tiny").dry_run()
    assert extract_field(td, *_PARAM_KEYS) == tiny.memory_param_count() < CANONICAL_MEMT_PARAMS
    assert (str(extract_field(td, "stage", "training_stage")).lower()
            != str(extract_field(tc, "stage", "training_stage")).lower())


@pytest.mark.tier1
@pytest.mark.torch
def test_f13_torch_top_k_kl_parity_and_gradient_step() -> None:
    """PyTorch Top-64 Forward KL matches reference oracle, isolates masks, and optimizes."""
    torch = require_torch()
    from strataq.training.losses import top_k_forward_kl_loss, top_k_forward_kl_loss_ref

    torch.manual_seed(42)
    t2d = torch.randn(6, 80, dtype=torch.float32) * 2.0
    s2d = torch.randn(6, 80, dtype=torch.float32) * 2.0
    mlist, m1d = [0, 0, 1, 1, 1, 0], torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.float32)
    tt, st, mt = t2d.unsqueeze(0), s2d.unsqueeze(0), m1d.unsqueeze(0)
    try:
        loss_t = top_k_forward_kl_loss(tt, st, k=64, temperature=1.0, mask=mt)
    except ValueError as exc:
        if not any(tok in str(exc).lower() for tok in ("unpack", "2d", "dim", "shape", "ndim")):
            raise
        tt, st, mt = t2d, s2d, m1d
        loss_t = top_k_forward_kl_loss(tt, st, k=64, temperature=1.0, mask=mt)
    ref_v = top_k_forward_kl_loss_ref(t2d.tolist(), s2d.tolist(), k=64, temperature=1.0, mask=mlist)
    or_v = _oracle_topk_kl(t2d.tolist(), s2d.tolist(), k=64, temp=1.0, mask=mlist)
    assert loss_t.ndim == 0 and torch.isfinite(loss_t).item() and loss_t.item() > 0.0
    assert math.isclose(loss_t.item(), ref_v, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(loss_t.item(), or_v, rel_tol=1e-5, abs_tol=1e-5)
    assert abs(top_k_forward_kl_loss(tt, tt.clone(), k=64, temperature=1.0, mask=mt).item()) <= 1e-6
    sp, tf = torch.nn.Parameter(st.detach().clone()), tt.detach()
    loss_0 = top_k_forward_kl_loss(tf, sp, k=64, temperature=1.0, mask=mt)
    loss_0.backward()
    assert sp.grad is not None and torch.isfinite(sp.grad).all().item()
    assert sp.grad[..., [0, 1, 5], :].abs().max().item() == 0.0
    assert sp.grad[..., [2, 3, 4], :].abs().max().item() > 0.0
    opt = torch.optim.AdamW([sp], lr=0.25)
    for _ in range(15):
        opt.zero_grad()
        top_k_forward_kl_loss(tf, sp, k=64, temperature=1.0, mask=mt).backward()
        opt.step()
    with torch.no_grad():
        final_loss = top_k_forward_kl_loss(tf, sp, k=64, temperature=1.0, mask=mt).item()
    assert math.isfinite(final_loss) and 0.0 <= final_loss < loss_0.item() * 0.5
