"""Tier 2 E2E boundary & corner-case tests for Features F10-F13.

Covers F10 (Synthetic ~5M Qwen4 Proxy), F11 (SGLang >= 1.0.0 Adapter Contract),
F12 (Trajectory Data Pipeline & EOS Isolation), and F13 (CPT & Top-64 KL Trainer).
Zero top-level imports of `memt_qwen4`, `torch`, `transformers`, `sglang`, `numpy`, or `safetensors`.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import json
import math
import struct
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_EOS_TOKEN_IDS,
    CANONICAL_MEMORY_LAYERS,
    build_canonical_config_dict,
    build_tiny_config_dict,
    extract_field,
    require_torch,
    run_cli,
    truncate_file,
)

_MISSING = object()
_CORRUPT_CACHE_ERRORS = (ValueError, OSError, EOFError, RuntimeError, KeyError, struct.error, zlib.error)
_GEN_VAL_VERBS = ("validate", "check", "verify", "assert", "ensure", "guard", "is_valid", "is_supported", "is_compatible")
_VALIDATOR_VERBS = (*_GEN_VAL_VERBS, "parse", "supports")


class _TrackedDict(dict[str, Any]):
    """Dict subclass recording keys inspected via ``[]``, ``get``, or ``in``."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        super().__init__(data)
        self.read_keys: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        self.read_keys.add(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self.read_keys.add(key)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if isinstance(key, str):
            self.read_keys.add(key)
        return super().__contains__(key)


def _public_module_exports(mod: Any) -> list[tuple[str, Any]]:
    """Return public symbols exported by ``mod``, failing hard if empty."""
    all_names = getattr(mod, "__all__", None)
    if isinstance(all_names, (list, tuple)) and all_names:
        exports = [(n, getattr(mod, n)) for n in all_names if isinstance(n, str) and not n.startswith("_") and getattr(mod, n, _MISSING) is not _MISSING]
    else:
        exports = [(n, o) for n, o in inspect.getmembers(mod) if not n.startswith("_") and (getattr(o, "__module__", None) == mod.__name__ or (getattr(o, "__module__", None) is None and not inspect.ismodule(o)))]
    assert exports, f"Module {mod.__name__!r} exposes zero public symbols"
    return exports


def _validate_config_dict(cfg_dict: Mapping[str, Any]) -> Any:
    """Build and validate a ``StrataQConfig`` from a mapping lazily."""
    from strataq.config import StrataQConfig

    cfg = StrataQConfig.from_dict(copy.deepcopy(dict(cfg_dict)))
    cfg.validate()
    return cfg


def _bind_synthetic_factory(synthetic_mod: Any, cfg: Any, torch_mod: Any) -> tuple[Any, Callable[[Any], Any]]:
    """Discover and invoke a real ``torch.nn.Module`` factory in ``synthetic_mod``."""
    exports = _public_module_exports(synthetic_mod)
    non_model = ("input", "token", "batch", "state", "tensor")
    fn_cands = sorted(
        (0 if any(t in n.lower() for t in ("model", "proxy", "backbone", "qwen4")) else (1 if any(t in n.lower() for t in ("synthetic", "build", "create", "make")) else 2), n, o)
        for n, o in exports
        if inspect.isfunction(o) and not any(t in n.lower() for t in non_model) and ("config" not in n.lower() or "from_config" in n.lower())
    )
    cls_cands = [(n, o) for n, o in exports if inspect.isclass(o) and not dataclasses.is_dataclass(o) and not n.lower().endswith(("config", "spec", "error", "exception")) and issubclass(o, torch_mod.nn.Module)]
    ordered = [(n, fn) for _, n, fn in fn_cands] + cls_cands
    assert ordered, f"No synthetic model factory/Module in {synthetic_mod.__name__!r}: {[n for n, _ in exports]}"
    extractors: list[Callable[[Any], Any]] = [lambda c: c, lambda c: getattr(c, "backbone", c), lambda c: c.to_dict() if callable(getattr(c, "to_dict", None)) else c]
    last_exc: Exception | None = None
    for _, factory in ordered:
        for ext in extractors:
            try:
                built = factory(ext(cfg))
            except (TypeError, AttributeError, ValueError) as exc:
                last_exc = exc
                continue
            model = built[0] if isinstance(built, tuple) and built else built
            if isinstance(model, torch_mod.nn.Module):
                return model, (lambda c, _f=factory, _e=ext: _f(_e(c)))
    raise AssertionError(f"Failed to build torch.nn.Module from {synthetic_mod.__name__!r} ({last_exc!r})")


def _extract_logits(output: Any, torch_mod: Any) -> Any:
    """Extract logits tensor from model forward output."""
    for cand in (
        getattr(output, "logits", _MISSING),
        output.get("logits") if isinstance(output, Mapping) else _MISSING,
        output[0] if isinstance(output, (tuple, list)) and output else _MISSING,
        output,
    ):
        if isinstance(cand, torch_mod.Tensor):
            return cand
    raise AssertionError(f"Could not extract logits Tensor from {type(output).__name__!r}")


def _sglang_base_defaults(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return canonical valid serving defaults for SGLang >= 1.0.0 Qwen4 adapter."""
    from strataq.config import StrataQConfig

    cfg = StrataQConfig.from_dict(build_canonical_config_dict())
    defaults: dict[str, Any] = {
        "sglang_version": "1.0.0", "version": "1.0.0", "model_type": "qwen4_moe",
        "architecture": "Qwen4ExpForConditionalGeneration", "architectures": ("Qwen4ExpForConditionalGeneration",),
        "quantization": "fp8", "quant_method": "fp8", "backbone_precision": "fp8", "dtype": "bf16",
        "torch_dtype": "bfloat16", "attn_implementation": "sdpa", "memory_layer_indices": CANONICAL_MEMORY_LAYERS,
        "num_hidden_layers": 40, "full_attention_interval": 4, "alt_stream_sync": True, "require_alt_stream_sync": True,
        "sync_alt_stream": True, "indexer_alt_stream_sync": True, "alt_stream_synchronized": True,
        "allow_unsynced_alt_stream": False, "config": cfg, "strataq_config": cfg, "memt_config": cfg, "backbone_config": cfg.backbone,
        "flags": (), "serving_flags": (), "extra_args": (),
    }
    return {**defaults, **overrides} if overrides else defaults


def _try_positive(
    runner: Callable[[Any], Any], valid_values: tuple[Any, ...], probe_errors: tuple[type[BaseException], ...]
) -> tuple[Callable[[Any], Any], str, Any] | None:
    """Test ``runner`` against Positive Control values; return bound runner on first valid hit."""
    for val in valid_values:
        try:
            res = runner(val)
        except probe_errors:
            continue
        if not isinstance(res, bool) or res is True:
            return runner, ("predicate" if isinstance(res, bool) else "validator"), val
    return None


def _probe_sglang_validator(
    mod: Any, *, domain_keywords: tuple[str, ...], field_names: tuple[str, ...],
    valid_values: tuple[Any, ...], valid_base_overrides: Mapping[str, Any] | None = None,
    fallback: tuple[Callable[[Any], Any], str, Any] | None = None,
) -> tuple[Callable[[Any], Any], str, Any]:
    """Bind a fail-hard SGLang contract entrypoint strictly via Positive Control first."""
    from strataq.config import ConfigValidationError, StrataQConfig

    exports = _public_module_exports(mod)
    probe_errs = (TypeError, AttributeError, ValueError, KeyError, ConfigValidationError)
    defaults = _sglang_base_defaults(valid_base_overrides)
    nouns, cfg_nouns = ("config", "adapter", "serving", "contract", "qwen4", "sglang", "spec"), ("config", "contract", "spec")
    sub_domains = ("stream", "sync", "indexer", "attn", "attention", "flag", "layer", "hook", "qkv", "o_proj", "version", "quant", "precision", "dtype", "model_type", "arch")
    skip_guards = ("require_sglang", "import_sglang", "installed", "available")
    gen_ranked: list[tuple[tuple[int, int], int, str, Any]] = []
    for n, o in exports:
        nl = n.lower().replace("async", "")
        if inspect.isfunction(o) and any(v in nl for v in _GEN_VAL_VERBS) and not any(t in nl for t in skip_guards):
            dom_idx = next((i for i, k in enumerate(domain_keywords) if k in nl), -1)
            is_cfg, has_sd = any(k in nl for k in cfg_nouns), any(sd in nl for sd in sub_domains)
            if dom_idx >= 0 or (any(k in nl for k in nouns) and (is_cfg or not has_sd)):
                tier = (0, dom_idx) if dom_idx >= 0 else ((1, 0) if is_cfg and not has_sd else ((2, 0) if not has_sd else (3, 0)))
                gen_ranked.append((tier, 0 if any(v in nl for v in _GEN_VAL_VERBS[:6]) else 1, n, o))
    gen_vals = [o for _, _, _, o in sorted(gen_ranked, key=lambda item: item[:3])]

    # Priority 1: Dedicated domain validator/predicate function or staticmethod/classmethod.
    domain_fns = [o for n, o in exports if inspect.isfunction(o) and any(k in n.lower().replace("async", "") for k in domain_keywords) and any(v in n.lower() for v in _VALIDATOR_VERBS)] + [
        mo for _, o in exports if inspect.isclass(o) for mn, mo in inspect.getmembers(o)
        if not mn.startswith("_") and callable(mo) and isinstance(inspect.getattr_static(o, mn, None), (classmethod, staticmethod)) and any(k in mn.lower().replace("async", "") for k in domain_keywords) and any(v in mn.lower() for v in _VALIDATOR_VERBS)
    ]
    for fn in domain_fns:
        if (hit := _try_positive(lambda v, _f=fn: _f(v), valid_values, probe_errs)) is not None:
            return hit

    # Priority 2: Public dataclass config whose fields overlap field_names.
    for _, obj in exports:
        if not (inspect.isclass(obj) and dataclasses.is_dataclass(obj)):
            continue
        dc_fields = dataclasses.fields(obj)
        dc_names = {f.name for f in dc_fields}
        has_val, has_post = callable(getattr(obj, "validate", None)), callable(getattr(obj, "__post_init__", None))
        for fname in (f for f in field_names if f in dc_names):
            if any(f.name != fname and f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING and f.name not in defaults for f in dc_fields):
                continue
            bkw = {f.name: copy.deepcopy(defaults[f.name]) for f in dc_fields if f.name != fname and f.name in defaults and (f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING or (valid_base_overrides and f.name in valid_base_overrides))}
            post_hit: tuple[Callable[[Any], Any], str, Any] | None = None
            for val in valid_values:
                try:
                    inst = obj(**{**bkw, fname: val})
                    vres = inst.validate() if has_val else None
                except probe_errs:
                    continue
                if has_val and vres is False:
                    continue
                ext_fn, dc_kind = None, ("predicate" if has_val and isinstance(vres, bool) else "validator")
                if not has_val:
                    for gfn in gen_vals:
                        try:
                            gres = gfn(inst)
                        except probe_errs:
                            continue
                        if gres is not False:
                            ext_fn, dc_kind = gfn, ("predicate" if isinstance(gres, bool) else "validator")
                            break
                    if ext_fn is None:
                        if has_post and post_hit is None:
                            post_hit = (lambda v, _c=obj, _b=bkw, _k=fname: _c(**{**_b, _k: v}), "validator", val)
                        continue
                return (lambda v, _c=obj, _b=bkw, _k=fname, _hv=has_val, _e=ext_fn: (_c(**{**_b, _k: v}).validate() if _hv else _e(_c(**{**_b, _k: v})))), dc_kind, val
            if post_hit is not None:
                return post_hit

    # Priority 3: General config validator (kwargs, tracked flat dict, or StrataQConfig).
    nested_paths = {"attn_implementation": ("backbone", "attn_implementation"), "model_type": ("backbone", "model_type"), "memory_layer_indices": ("strataq", "memory_layer_indices"), "backbone_precision": (None, "backbone_precision")}
    base_maps = [{"sglang_version": defaults["sglang_version"], "model_type": defaults["model_type"], "quantization": q_def, "dtype": d_def, "torch_dtype": d_def, "attn_implementation": defaults["attn_implementation"], "memory_layer_indices": list(CANONICAL_MEMORY_LAYERS), "num_hidden_layers": 40, "alt_stream_sync": True, **(dict(valid_base_overrides) if valid_base_overrides else {})} for d_def in ("bf16", "bfloat16") for q_def in ("fp8", None)]
    for gfn in gen_vals:
        try:
            params = list(inspect.signature(gfn).parameters.values())
        except (TypeError, ValueError):
            continue
        pnames = {p.name for p in params}
        req_params = [p.name for p in params if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
        for fname in (f for f in field_names if f in pnames):
            if all(n == fname or n in defaults for n in req_params):
                bkw = {n: copy.deepcopy(defaults[n]) for n in req_params if n != fname}
                if (hit := _try_positive(lambda v, _f=gfn, _b=bkw, _k=fname: _f(**{**_b, _k: v}), valid_values, probe_errs)):
                    return hit
        untracked_hit: tuple[Callable[[Any], Any], str, Any] | None = None
        for bm in base_maps:
            sub_bm = {k: v for k, v in bm.items() if k not in field_names}
            for fname in field_names:
                for val in valid_values:
                    tracked = _TrackedDict({**copy.deepcopy(sub_bm), fname: val})
                    try:
                        res = gfn(tracked)
                    except probe_errs:
                        continue
                    if res is False:
                        continue
                    def _dict_run(v: Any, _f: Any = gfn, _bm: dict[str, Any] = sub_bm, _k: str = fname) -> Any:
                        return _f({**copy.deepcopy(_bm), _k: v})
                    kind = "predicate" if isinstance(res, bool) else "validator"
                    if fname in tracked.read_keys:
                        return _dict_run, kind, val
                    if not tracked.read_keys and untracked_hit is None:
                        untracked_hit = (_dict_run, kind, val)
        if untracked_hit is not None:
            return untracked_hit
        for fname in (f for f in field_names if f in nested_paths):
            sec, key = nested_paths[fname]
            def _mk_nested(v: Any, _f: Any = gfn, _s: str | None = sec, _k: str = key, _c: Any = StrataQConfig) -> Any:
                d = build_canonical_config_dict()
                (d if _s is None else d[_s]).__setitem__(_k, list(v) if (_s is not None and isinstance(v, tuple)) else v)
                return _f(_c.from_dict(d))
            if (hit := _try_positive(_mk_nested, valid_values, probe_errs)) is not None:
                return hit

    if fallback is not None:
        return fallback
    raise AssertionError(f"No matching SGLang contract entrypoint for keywords={domain_keywords!r}, fields={field_names!r} in {mod.__name__!r}; exports={[n for n, _ in exports]}")


def _assert_sglang_rejects(
    runner: Callable[[Any], Any], kind: str, bad_value: Any, expected_exc: tuple[type[BaseException], ...], label: str
) -> None:
    """Assert locked-in SGLang contract rejects ``bad_value`` with zero TypeError swallowing."""
    if kind == "predicate":
        try:
            res = runner(bad_value)
        except expected_exc as exc:
            assert str(exc).strip(), f"{label}: raised empty error"
            return
        assert res is False, f"{label}: expected False for {bad_value!r}, got {res!r}"
        return
    with pytest.raises(expected_exc) as exc_info:
        runner(bad_value)
    assert str(exc_info.value).strip(), f"{label}: raised empty error"


def _ref_full_vocab_kl(
    teacher_logits: Sequence[Sequence[float]], student_logits: Sequence[Sequence[float]], mask: Sequence[Any] | None = None
) -> float:
    """Independent pure-Python reference forward KL(P_teacher || P_student) at T=1.0."""
    total_kl, total_w = 0.0, 0.0
    for idx, (t_row, s_row) in enumerate(zip(teacher_logits, student_logits, strict=True)):
        w = 1.0 if mask is None else float(bool(mask[idx]) if isinstance(mask[idx], bool) else mask[idx])
        if w <= 0.0:
            continue
        t_m, s_m = max(t_row), max(s_row)
        t_exp = [math.exp(x - t_m) for x in t_row]
        s_exp = [math.exp(x - s_m) for x in s_row]
        t_sum = sum(t_exp)
        t_lse, s_lse = math.log(t_sum), math.log(sum(s_exp))
        total_kl += w * sum(
            (te / t_sum) * (((tx - t_m) - t_lse) - ((sx - s_m) - s_lse))
            for tx, sx, te in zip(t_row, s_row, t_exp, strict=True)
        )
        total_w += w
    return 0.0 if total_w == 0.0 else total_kl / total_w


def _save_and_find_teacher_batch(cache: Any, cache_dir: Path, batch_id: str) -> tuple[Any, Path]:
    """Calibrate ``TeacherTopKCache.save_batch`` + ``load_batch`` and locate the written file."""
    idx_2d, lgt_2d = [[0, 1, 2, 3], [3, 2, 1, 0]], [[2.5, 1.0, 0.2, -0.5], [3.0, 0.8, 0.1, -1.0]]
    n_req = sum(1 for p in inspect.signature(cache.save_batch).parameters.values() if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD))
    last_exc: Exception | None = None
    for bid in (batch_id, 1):
        for idxs, lgts in ((idx_2d, lgt_2d), ([idx_2d], [lgt_2d])):
            arg_sets = ((bid, {"indices": idxs, "logits": lgts}), (idxs, lgts), (bid, idxs, lgts)) if n_req == 2 else ((bid, idxs, lgts), (bid, {"indices": idxs, "logits": lgts}), (idxs, lgts))
            for args in arg_sets:
                before = {p for p in cache_dir.rglob("*") if p.is_file()}
                try:
                    ret = cache.save_batch(*args)
                except (TypeError, ValueError, AttributeError) as exc:
                    last_exc = exc
                    continue
                ret_path = Path(ret) if (isinstance(ret, Path) or (isinstance(ret, str) and 0 < len(ret) < 512)) else None
                if ret_path is not None and ret_path.is_file() and ret_path.stat().st_size > 0:
                    batch_file = ret_path
                else:
                    created = sorted(p for p in cache_dir.rglob("*") if p.is_file() and p not in before and p.stat().st_size > 0)
                    if not created:
                        continue
                    tags = [str(x) for x in (bid, ret) if isinstance(x, (str, int)) and not isinstance(x, bool) and str(x)]
                    batch_file = next((p for p in created if any(t in p.name for t in tags)), created[0])
                for cand_id in [bid] + ([ret] if isinstance(ret, (str, int, Path)) and not isinstance(ret, bool) and ret != bid else []):
                    try:
                        if cache.load_batch(cand_id) is not None:
                            return cand_id, batch_file
                    except (FileNotFoundError, KeyError, ValueError, TypeError, OSError) as exc:
                        last_exc = exc
    raise AssertionError(f"TeacherTopKCache.save_batch created no round-trippable file in {cache_dir} ({last_exc!r})")


def _pick_key(available: Mapping[str, Any] | set[str], candidates: tuple[str, ...]) -> str | None:
    return next((k for k in candidates if k in available), None)


def _construct_trainer(
    trainer_cls: Any, trainer_mod: Any, memt_cfg: Any, *, stage: str, output_dir: Path, resume_from: Path | None = None
) -> tuple[Any, dict[str, Any]]:
    """Construct ``StrataQTrainer`` inspecting public signatures; returns ``(trainer, dry_run_kwargs)``."""
    init_params = {p.name: p for p in list(inspect.signature(trainer_cls.__init__).parameters.values())[1:] if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)}
    cfg_keys, out_keys = ("config", "strataq_config", "memt_config", "model_config"), ("output_dir", "checkpoint_dir", "work_dir")
    resume_keys = ("resume_from_checkpoint", "resume_from", "resume_path", "checkpoint_path")
    kwargs: dict[str, Any] = {}
    used_resume = False
    dc_classes = [o for _, o in _public_module_exports(trainer_mod) if inspect.isclass(o) and dataclasses.is_dataclass(o)]
    if (tcfg_key := _pick_key(init_params, ("trainer_config", "training_config", "train_config", "run_config"))) and dc_classes:
        ann = init_params[tcfg_key].annotation
        ann_toks = set(str(ann).replace("[", " ").replace("]", " ").replace("|", " ").replace(".", " ").replace(",", " ").replace("'", " ").split()) if ann is not inspect.Parameter.empty else set()
        suppliable = {"stage", *cfg_keys, *out_keys, *resume_keys}
        good_dc, bad_dc = ("config", "cfg", "args", "spec"), ("report", "result", "metric", "summary", "info", "meta")
        cands = sorted(
            (c for c in dc_classes if all(f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING or f.name in suppliable for f in dataclasses.fields(c)) and (ann is c or c.__name__ in ann_toks or not any(t in c.__name__.lower() for t in bad_dc))),
            key=lambda c: (0 if (ann is c or c.__name__ in ann_toks) else 1, 0 if any(t in c.__name__.lower() for t in good_dc) else 1, 0 if ({"stage", *out_keys, *resume_keys} & {f.name for f in dataclasses.fields(c)}) else 1, c.__name__),
        )
        if cands:
            tcls, fnames = cands[0], {f.name for f in dataclasses.fields(cands[0])}
            tkw: dict[str, Any] = {"stage": stage} if "stage" in fnames else {}
            if ck := _pick_key(fnames, cfg_keys):
                tkw[ck] = memt_cfg
            if ok := _pick_key(fnames, out_keys):
                tkw[ok] = output_dir
            if resume_from is not None and (rk := _pick_key(fnames, resume_keys)):
                tkw[rk], used_resume = resume_from, True
            kwargs[tcfg_key] = tcls(**tkw)
    if ck := _pick_key(init_params, cfg_keys):
        kwargs[ck] = memt_cfg
    if "stage" in init_params:
        kwargs["stage"] = stage
    if ok := _pick_key(init_params, out_keys):
        kwargs[ok] = output_dir
    if resume_from is not None and not used_resume and (rk := _pick_key(init_params, resume_keys)):
        kwargs[rk], used_resume = resume_from, True
    trainer = trainer_cls(**kwargs)
    dry_kw: dict[str, Any] = {}
    if resume_from is not None and not used_resume:
        if rk := _pick_key(set(inspect.signature(trainer.dry_run).parameters), resume_keys):
            dry_kw[rk], used_resume = resume_from, True
        assert used_resume, f"StrataQTrainer exposes no resume parameter among {resume_keys!r}"
    return trainer, dry_kw


def _assert_nonempty_structured_report(report: Any) -> None:
    if isinstance(report, Mapping):
        assert len(report) > 0
        return
    if dataclasses.is_dataclass(report) and not isinstance(report, type):
        assert len(dataclasses.asdict(report)) > 0
        return
    attrs = getattr(report, "__dict__", None)
    assert isinstance(attrs, dict) and len(attrs) > 0, f"Expected structured dry_run report, got {report!r}"


def _assert_cli_rejected(cli_res: Any) -> None:
    combined = f"{cli_res.stdout}\n{cli_res.stderr}"
    assert cli_res.returncode != 0 and combined.strip()
    assert "ModuleNotFoundError" not in combined and "SyntaxError" not in combined


def _extract_pack_fields(item: Any) -> tuple[list[int], list[Any]]:
    toks = list(extract_field(item, "input_ids", "token_ids", "tokens"))
    seq_idx = list(extract_field(item, "seq_idx", "seq_ids", "sequence_ids", "segment_ids"))
    return toks, seq_idx


# --- Group A: Feature F10 — Synthetic ~5M-Param Qwen4 Proxy Factory (5 tests) ---


@pytest.mark.tier2
def test_f10_tiny_proxy_rejects_invalid_hc_count() -> None:
    """F10.1: Tiny synthetic Qwen4 proxy rejects hc_count != 4 and hc_lowrank <= 0."""
    from strataq.config import ConfigValidationError

    assert _public_module_exports(importlib.import_module("strataq.backbone.synthetic"))
    valid_cfg = _validate_config_dict(build_tiny_config_dict())
    assert valid_cfg.backbone.hc_count == 4 and valid_cfg.backbone.hc_lowrank == 16

    for override in (
        {"backbone": {"hc_count": 1}}, {"backbone": {"hc_count": 0}},
        {"backbone": {"hc_count": -4}}, {"backbone": {"hc_lowrank": 0}},
    ):
        with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
            _validate_config_dict(build_tiny_config_dict(**override))
        assert str(exc_info.value).strip(), f"Empty error for override={override!r}"


@pytest.mark.tier2
def test_f10_tiny_proxy_rejects_indivisible_indexer_budget() -> None:
    """F10.2: Tiny synthetic proxy rejects indivisible or non-positive QSA indexer budget."""
    from strataq.config import ConfigValidationError

    valid_cfg = _validate_config_dict(build_tiny_config_dict())
    assert valid_cfg.backbone.indexer_budget % valid_cfg.backbone.indexer_compress_ratio == 0

    for budget, ratio in ((65, 4), (66, 4), (64, 3), (0, 4), (64, 0), (-64, 4)):
        with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
            _validate_config_dict(build_tiny_config_dict(backbone={"indexer_budget": budget, "indexer_compress_ratio": ratio}))
        assert str(exc_info.value).strip(), f"Empty error for budget={budget}, ratio={ratio}"


@pytest.mark.tier2
def test_f10_tiny_proxy_rejects_rotary_dim_exceeding_indexer_head_dim() -> None:
    """F10.3: Tiny synthetic proxy rejects rotary_dim > indexer_head_dim and invalid rotary factors."""
    from strataq.config import ConfigValidationError

    valid_cfg = _validate_config_dict(build_tiny_config_dict())
    assert int(valid_cfg.backbone.head_dim * valid_cfg.backbone.partial_rotary_factor) <= valid_cfg.backbone.indexer_head_dim

    for override in (
        {"backbone": {"partial_rotary_factor": 0.75}},  # rotary_dim=24 > 16
        {"backbone": {"partial_rotary_factor": 1.0}},   # rotary_dim=32 > 16
        {"backbone": {"indexer_head_dim": 4}},          # rotary_dim=8 > 4
        {"backbone": {"partial_rotary_factor": 0.0}},
        {"backbone": {"partial_rotary_factor": 1.5}},
    ):
        with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
            _validate_config_dict(build_tiny_config_dict(**override))
        assert str(exc_info.value).strip(), f"Empty error for override={override!r}"


@pytest.mark.tier2
def test_f10_tiny_proxy_rejects_zero_or_negative_layers_and_bad_memory_layers(e2e_workspace: Path) -> None:
    """F10.4: Tiny synthetic proxy rejects zero/negative layers and invalid memory layer indices."""
    from strataq.config import ConfigValidationError, StrataQConfig

    valid_cfg = _validate_config_dict(build_tiny_config_dict())
    assert tuple(valid_cfg.strataq.memory_layer_indices) == (3, 7)

    invalid_overrides = [
        {"backbone": {"num_hidden_layers": 0}, "memt": {"memory_layer_indices": []}},
        {"backbone": {"num_hidden_layers": 0}, "memt": {"memory_layer_indices": [3, 7]}},
        {"backbone": {"num_hidden_layers": -4}, "memt": {"memory_layer_indices": []}},
        {"memt": {"memory_layer_indices": []}},
        {"memt": {"memory_layer_indices": [3, 7, 11]}},
        {"memt": {"memory_layer_indices": [0, 2]}},
        {"memt": {"memory_layer_indices": [3, 3]}},
    ]
    for override in invalid_overrides:
        with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
            _validate_config_dict(build_tiny_config_dict(**override))
        assert str(exc_info.value).strip(), f"Empty error for override={override!r}"

    bad_json = e2e_workspace / "zero_layers.json"
    bad_json.write_text(json.dumps(build_tiny_config_dict(**invalid_overrides[0])), encoding="utf-8")
    with pytest.raises((ConfigValidationError, ValueError)) as exc_info:
        StrataQConfig.from_json_file(bad_json).validate()
    assert str(exc_info.value).strip()


@pytest.mark.tier2
@pytest.mark.torch
def test_f10_torch_synthetic_proxy_rejects_invalid_vocab_and_seq_bounds(configs_dir: Path) -> None:
    """F10.5: Genuine PyTorch tiny Qwen4 proxy rejects OOB/negative/empty tokens, bad rank, and hc_count=1."""
    torch = require_torch()
    from strataq.config import ConfigValidationError, StrataQConfig

    synthetic_mod = importlib.import_module("strataq.backbone.synthetic")
    cfg = StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    cfg.validate()
    vocab_size = int(cfg.backbone.vocab_size)
    assert vocab_size >= 4

    model, bound_factory = _bind_synthetic_factory(synthetic_mod, cfg, torch)
    assert sum(p.numel() for p in model.parameters()) > 0
    model.eval()

    with torch.no_grad():
        logits = _extract_logits(model(torch.tensor([[0, 1, 2, 3]], dtype=torch.long)), torch)
    assert tuple(logits.shape) == (1, 4, vocab_size) and bool(torch.isfinite(logits).all())

    for bad_ids in (
        torch.tensor([[0, vocab_size]], dtype=torch.long),
        torch.tensor([[0, -1]], dtype=torch.long),
        torch.empty((1, 0), dtype=torch.long),
        torch.zeros((1, 2, 3), dtype=torch.long),
    ):
        with pytest.raises((IndexError, ValueError, RuntimeError)):
            with torch.no_grad():
                model(bad_ids)

    bad_dict = copy.deepcopy(cfg.to_dict())
    bad_dict["backbone"]["hc_count"] = 1
    with pytest.raises((ConfigValidationError, ValueError)):
        bad_cfg = StrataQConfig.from_dict(bad_dict)
        bad_cfg.validate()
        bound_factory(bad_cfg)


# --- Group B: Feature F11 — SGLang >= 1.0.0 Serving Adapter Contract (5 tests) ---


@pytest.mark.tier2
def test_f11_sglang_rejects_legacy_versions_below_1_0() -> None:
    """F11.1: SGLang adapter accepts >= 1.0.0 and rejects legacy 0.5.16 and malformed versions."""
    from strataq.config import ConfigValidationError

    mod = importlib.import_module("strataq.sglang_adapter.qwen4_exp")
    runner, kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("version",), field_names=("sglang_version", "version"), valid_values=("1.0.0",)
    )
    for good_ver in ("1.2.3", "2.0.0"):
        res = runner(good_ver)
        if kind == "predicate":
            assert res is True, f"Expected valid version {good_ver!r} to return True"

    expected = (ConfigValidationError, ValueError, RuntimeError)
    for bad_ver in ("0.5.16", "0.9.9", "0.1.0", "", "not-a-version"):
        _assert_sglang_rejects(runner, kind, bad_ver, expected, f"version={bad_ver!r}")


@pytest.mark.tier2
def test_f11_sglang_rejects_unsupported_quantization_and_invalid_dtype() -> None:
    """F11.2: SGLang adapter rejects unsupported quantization methods and invalid dtypes."""
    from strataq.config import ConfigValidationError

    mod = importlib.import_module("strataq.sglang_adapter.qwen4_exp")
    expected = (ConfigValidationError, ValueError, RuntimeError)

    q_runner, q_kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("quant", "precision"),
        field_names=("quantization", "quant_method", "backbone_precision"), valid_values=("fp8", "bf16"),
    )
    for bad_q in ("awq", "gptq", "int2", "gguf"):
        _assert_sglang_rejects(q_runner, q_kind, bad_q, expected, f"quant={bad_q!r}")

    d_runner, d_kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("dtype",), field_names=("dtype", "torch_dtype", "weight_dtype"),
        valid_values=("bf16", "bfloat16", "fp8"), fallback=(q_runner, q_kind, None),
    )
    for bad_d in ("float128", "complex64", "not_a_dtype"):
        _assert_sglang_rejects(d_runner, d_kind, bad_d, expected, f"dtype={bad_d!r}")


@pytest.mark.tier2
def test_f11_sglang_rejects_invalid_model_type() -> None:
    """F11.3: SGLang adapter accepts qwen4_moe and rejects legacy qwen3_5_moe / non-Qwen4 types."""
    from strataq.config import ConfigValidationError

    mod = importlib.import_module("strataq.sglang_adapter.qwen4_exp")
    runner, kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("model_type", "arch"), field_names=("model_type",), valid_values=("qwen4_moe", "qwen4_exp")
    )
    expected = (ConfigValidationError, ValueError, RuntimeError)
    for bad_mt in ("qwen3_5_moe", "llama", "gpt2", ""):
        _assert_sglang_rejects(runner, kind, bad_mt, expected, f"model_type={bad_mt!r}")


@pytest.mark.tier2
def test_f11_sglang_rejects_disallowed_flags_broken_layers_and_alt_stream_violations() -> None:
    """F11.4: SGLang adapter rejects flash_attention_2, broken QSA layers, and unsynced alt_stream."""
    from strataq.config import ConfigValidationError

    mod = importlib.import_module("strataq.sglang_adapter.qwen4_exp")
    expected = (ConfigValidationError, ValueError, RuntimeError)

    attn_runner, attn_kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("attn", "attention", "flag"), field_names=("attn_implementation", "attention_backend", "attn_backend"),
        valid_values=("sdpa", "eager"),
    )
    _assert_sglang_rejects(attn_runner, attn_kind, "flash_attention_2", expected, "attn=flash_attention_2")

    layer_runner, layer_kind, valid_layers = _probe_sglang_validator(
        mod, domain_keywords=("layer", "hook"),
        field_names=("memory_layer_indices", "hook_layer_indices", "qsa_layer_indices"),
        valid_values=(CANONICAL_MEMORY_LAYERS, list(CANONICAL_MEMORY_LAYERS)),
    )
    for bad_layers in ((0, 2), (3, 7, 99), ()):
        bad_arg: Any = list(bad_layers) if isinstance(valid_layers, list) else bad_layers
        _assert_sglang_rejects(layer_runner, layer_kind, bad_arg, expected, f"layers={bad_arg!r}")

    sync_runner, sync_kind, valid_sync = _probe_sglang_validator(
        mod, domain_keywords=("alt_stream", "stream_sync", "indexer_sync", "stream", "sync", "indexer"),
        field_names=(
            "alt_stream_sync", "require_alt_stream_sync", "sync_alt_stream",
            "indexer_alt_stream_sync", "alt_stream_synchronized", "allow_unsynced_alt_stream",
        ),
        valid_values=(True, False, {"alt_stream": "stream_1", "synchronized": True}),
    )
    bad_sync: Any = {"alt_stream": "stream_1", "synchronized": False} if isinstance(valid_sync, dict) else (not valid_sync)
    _assert_sglang_rejects(sync_runner, sync_kind, bad_sync, expected, f"alt_stream_sync={bad_sync!r}")


@pytest.mark.tier2
def test_f11_sglang_missing_runtime_instantiation_guard() -> None:
    """F11.5: Missing sglang allows pure-Python config checks while blocking runtime instantiation."""
    from strataq.config import StrataQConfig

    mod = importlib.import_module("strataq.sglang_adapter.qwen4_exp")
    ver_runner, ver_kind, _ = _probe_sglang_validator(
        mod, domain_keywords=("version",), field_names=("sglang_version", "version"), valid_values=("1.0.0",)
    )
    if ver_kind == "predicate":
        assert ver_runner("1.0.0") is True
    if importlib.util.find_spec("sglang") is not None:
        pytest.skip("sglang is installed; missing-sglang runtime guard applies only when sglang is absent")

    exports = _public_module_exports(mod)
    guard_toks = ("require_sglang", "ensure_sglang", "assert_sglang", "import_sglang", "check_sglang_installed", "load_sglang")
    build_pfx = ("build_", "create_", "load_", "instantiate_", "attach_", "register_", "wrap_", "patch_", "mount_", "serve_")
    skip_toks, cls_toks, cls_skip = ("config", "spec", "metadata", "contract", "plan", "summary"), ("qwen4exp", "adapter", "runner", "server", "engine", "model", "hook"), ("config", "spec", "error", "exception", "contract", "metadata")
    rt_entries = sorted(
        ((n, o) for n, o in exports if (inspect.isfunction(o) and (any(t in n.lower() for t in guard_toks) or (any(n.lower().startswith(p) for p in build_pfx) and not any(t in n.lower() for t in skip_toks)))) or (inspect.isclass(o) and not dataclasses.is_dataclass(o) and any(t in n.lower() for t in cls_toks) and not n.lower().endswith(cls_skip))),
        key=lambda item: (0 if inspect.isfunction(item[1]) and any(t in item[0].lower() for t in guard_toks) else (1 if inspect.isclass(item[1]) else 2), item[0]),
    )
    assert rt_entries, f"No runtime/guard entrypoints in {mod.__name__!r}; exports={[n for n, _ in exports]}"

    cfg, defaults = StrataQConfig.from_dict(build_canonical_config_dict()), _sglang_base_defaults()
    cfg_cands: list[Any] = [cfg]
    for _, obj in exports:
        if inspect.isclass(obj) and dataclasses.is_dataclass(obj) and all(f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING or f.name in defaults for f in dataclasses.fields(obj)):
            try:
                cfg_cands.append(obj(**{f.name: copy.deepcopy(defaults[f.name]) for f in dataclasses.fields(obj) if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING}))
            except (TypeError, ValueError, AttributeError):
                continue
    guard_errs: list[str] = []
    fake_models: list[str] = []
    rt_methods = ("attach", "register_hooks", "register", "load", "build", "forward", "generate", "serve", "install", "apply", "mount")

    def _call_args(fn_obj: Any, cfg_obj: Any) -> tuple[list[Any], dict[str, Any], bool]:
        pos, kw, used_cfg = [], {}, False
        for pn, p in inspect.signature(fn_obj).parameters.items():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) or p.default is not inspect.Parameter.empty:
                continue
            pl = pn.lower()
            is_dummy = any(k in pl for k in ("model", "layer", "module")) and "path" not in pl
            val: Any = cfg_obj if ("config" in pl or "cfg" in pl) else (object() if is_dummy else ("1.0.0" if "version" in pl else ("hello" if any(k in pl for k in ("prompt", "text")) else cfg_obj)))
            used_cfg = used_cfg or (val is cfg_obj)
            (kw.__setitem__(pn, val) if p.kind is inspect.Parameter.KEYWORD_ONLY else pos.append(val))
        return pos, kw, used_cfg

    for name, entry in rt_entries:
        entry_guarded, saw_fake, tried_once = False, False, False
        for cfg_obj in cfg_cands:
            pos, kw, used_cfg = _call_args(entry, cfg_obj)
            if tried_once and not used_cfg:
                break
            tried_once = True
            try:
                inst = entry(*pos, **kw)
            except (ImportError, RuntimeError) as exc:
                if "sglang" in str(exc).lower():
                    guard_errs.append(f"{name}: {exc}")
                    entry_guarded = True
                    break
                continue
            except (TypeError, AttributeError, ValueError):
                continue
            for mname in rt_methods:
                if not callable(method := getattr(inst, mname, None)):
                    continue
                mpos, mkw, _ = _call_args(method, cfg_obj)
                try:
                    method(*mpos, **mkw)
                except (ImportError, RuntimeError) as exc:
                    if "sglang" in str(exc).lower():
                        guard_errs.append(f"{name}.{mname}: {exc}")
                        entry_guarded = True
                        break
                except (TypeError, AttributeError, ValueError):
                    continue
            if entry_guarded:
                break
            if callable(getattr(inst, "forward", None)) or callable(getattr(inst, "generate", None)):
                saw_fake = True
        if saw_fake and not entry_guarded:
            fake_models.append(name)

    assert guard_errs, f"No runtime entrypoint in {[n for n, _ in rt_entries]} raised (ImportError, RuntimeError) mentioning 'sglang'"
    assert not fake_models, f"Constructors silently returned unguarded fake models without sglang: {fake_models}"


# --- Group C: Feature F12 — Trajectory Data Pipeline & EOS Isolation (6 tests) ---


@pytest.mark.tier2
def test_f12_empty_token_sequence_and_empty_trajectories() -> None:
    """F12.1: Empty token sequences and empty trajectory lists are handled cleanly."""
    from strataq.data.chunking import chunk_token_sequence, pack_trajectories

    eos = CANONICAL_EOS_TOKEN_IDS[0]
    assert chunk_token_sequence([]) == []
    assert chunk_token_sequence((), chunk_tokens=16, eos_token_id=eos) == []
    assert pack_trajectories([], max_pack_tokens=2048, eos_token_id=eos) == []
    assert pack_trajectories([], max_pack_tokens=1, eos_token_id=eos) == []

    try:
        packed_nested = pack_trajectories([[]], max_pack_tokens=64, eos_token_id=eos)
    except ValueError as exc:
        assert str(exc).strip()
    else:
        assert isinstance(packed_nested, list) and packed_nested == []


@pytest.mark.tier2
def test_f12_single_token_and_exact_multiple_2048_chunk_boundaries() -> None:
    """F12.2: Exact 1, 2048, 4096, 2049, and chunk_tokens=1 chunking boundaries."""
    from strataq.data.chunking import chunk_token_sequence

    eos = CANONICAL_EOS_TOKEN_IDS[0]
    assert chunk_token_sequence([42], chunk_tokens=2048, eos_token_id=eos) == [[42]]

    seq_2048 = list(range(1, 2049))
    c_2048 = chunk_token_sequence(seq_2048, chunk_tokens=2048, eos_token_id=eos)
    assert len(c_2048) == 1 and c_2048[0] == seq_2048

    seq_4096 = list(range(1, 4097))
    c_4096 = chunk_token_sequence(seq_4096, chunk_tokens=2048, eos_token_id=eos)
    assert [len(c) for c in c_4096] == [2048, 2048] and [t for c in c_4096 for t in c] == seq_4096

    c_2049 = chunk_token_sequence(list(range(1, 2050)), chunk_tokens=2048, eos_token_id=eos)
    assert [len(c) for c in c_2049] == [2048, 1] and c_2049[1] == [2049]
    assert chunk_token_sequence([10, 20, 30], chunk_tokens=1, eos_token_id=eos) == [[10], [20], [30]]


@pytest.mark.tier2
def test_f12_pack_trajectories_oversized_no_silent_truncation() -> None:
    """F12.3: Oversized trajectories raise ValueError or split losslessly without truncation."""
    from strataq.data.chunking import pack_trajectories

    eos, max_pack, oversized = CANONICAL_EOS_TOKEN_IDS[0], 32, list(range(100, 149))
    for trajectories, expected in (([oversized], oversized), ([[1, 2, 3], oversized, [900, 901]], [1, 2, 3, *oversized, 900, 901])):
        try:
            packed = pack_trajectories(trajectories, max_pack_tokens=max_pack, eos_token_id=eos)
        except ValueError as exc:
            assert str(exc).strip()
            continue
        assert len(packed) >= 2, "Oversized trajectory must span >= 2 packs if not rejected"
        recovered: list[int] = []
        for item in packed:
            toks, seq_idx = _extract_pack_fields(item)
            assert 0 < len(toks) <= max_pack and len(seq_idx) == len(toks)
            recovered.extend(t for t in toks if t != eos)
        assert recovered == expected, "Silent truncation or reordering detected"


@pytest.mark.tier2
def test_f12_invalid_chunk_tokens_and_max_pack_tokens_rejected() -> None:
    """F12.4: Non-positive chunk_tokens and max_pack_tokens raise ValueError even on empty input."""
    from strataq.data.chunking import chunk_token_sequence, pack_trajectories

    eos = CANONICAL_EOS_TOKEN_IDS[0]
    for bad in (0, -1, -2048):
        for payload in ([1, 2, 3], []):
            with pytest.raises(ValueError) as exc_info:
                chunk_token_sequence(payload, chunk_tokens=bad, eos_token_id=eos)
            assert str(exc_info.value).strip()
    for bad in (0, -1, -64):
        for batch in ([[1, 2, 3]], []):
            with pytest.raises(ValueError) as exc_info:
                pack_trajectories(batch, max_pack_tokens=bad, eos_token_id=eos)
            assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f12_synthetic_dataset_zero_negative_samples_and_invalid_category() -> None:
    """F12.5: Synthetic memory dataset rejects negative counts and invalid/empty categories."""
    from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset

    for bad_n in (-1, -10):
        with pytest.raises(ValueError) as exc_info:
            generate_synthetic_memory_dataset(bad_n, seed=42)
        assert str(exc_info.value).strip()
    for bad_cats in (("unknown_category",), ("fact_recall", "bogus_cat"), ()):
        with pytest.raises(ValueError) as exc_info:
            generate_synthetic_memory_dataset(5, seed=42, categories=bad_cats)
        assert str(exc_info.value).strip()
    try:
        zero_res = generate_synthetic_memory_dataset(0, seed=42)
    except ValueError as exc:
        assert str(exc).strip()
    else:
        assert isinstance(zero_res, list) and zero_res == []


@pytest.mark.tier2
def test_f12_pack_eos_boundary_isolation_and_sub_category_sample_counts() -> None:
    """F12.6: Packed trajectories enforce EOS + seq_idx isolation; small N avoids floor-div zero."""
    from strataq.data.chunking import pack_trajectories
    from strataq.data.synthetic_datasets import generate_synthetic_memory_dataset

    eos = CANONICAL_EOS_TOKEN_IDS[0]
    packed = pack_trajectories([[10, 11, eos], [20, 21], [30, 31, eos]], max_pack_tokens=64, eos_token_id=eos)
    assert len(packed) >= 1
    owner, seen_payload = {10: 0, 11: 0, 20: 1, 21: 1, 30: 2, 31: 2}, []
    for item in packed:
        toks, seq_idx = _extract_pack_fields(item)
        assert len(seq_idx) == len(toks) <= 64
        positions = [(pos, tok, owner[tok]) for pos, tok in enumerate(toks) if tok in owner]
        seen_payload.extend(tok for _, tok, _ in positions)
        for i in range(len(positions) - 1):
            p_a, _, grp_a = positions[i]
            p_b, _, grp_b = positions[i + 1]
            assert (seq_idx[p_a] != seq_idx[p_b] and eos in toks[p_a + 1 : p_b]) if grp_a != grp_b else (seq_idx[p_a] == seq_idx[p_b])
    assert seen_payload == [10, 11, 20, 21, 30, 31]

    exact_packed = pack_trajectories([[1, 2, 3, 4], [5, 6, 7, 8]], max_pack_tokens=9, eos_token_id=eos)
    recovered: list[int] = []
    for item in exact_packed:
        toks, seq_idx = _extract_pack_fields(item)
        assert len(toks) == len(seq_idx) <= 9
        recovered.extend(t for t in toks if t != eos)
        if 4 in toks and 5 in toks:
            i4, i5 = toks.index(4), toks.index(5)
            assert seq_idx[i4] != seq_idx[i5] and eos in toks[i4 + 1 : i5]
    assert recovered == [1, 2, 3, 4, 5, 6, 7, 8]

    assert len(generate_synthetic_memory_dataset(1, seed=42)) == 1
    assert len(generate_synthetic_memory_dataset(3, seed=42)) == 3
    s_abs = generate_synthetic_memory_dataset(1, seed=42, categories=("abstention",))
    assert len(s_abs) == 1 and extract_field(s_abs[0], "category", "task_type", "kind") == "abstention"


# --- Group D: Feature F13 — Stage 1 CPT & Stage 2 Top-64 KL Trainer (7 tests) ---


@pytest.mark.tier2
def test_f13_top_k_kl_ref_k_bounds_and_nonpositive_temperature() -> None:
    """F13.1: top_k_forward_kl_loss_ref clamps k > vocab_size and rejects invalid k/T/shapes."""
    from strataq.training.losses import top_k_forward_kl_loss_ref

    teacher = [[2.5, 0.5, -1.0, 0.0], [-0.5, 3.0, 1.0, -1.5]]
    student = [[0.2, 1.8, -0.5, 0.4], [1.2, 0.1, 0.8, 2.0]]

    kl_ident = float(top_k_forward_kl_loss_ref(teacher, teacher, k=64, temperature=1.0))
    assert math.isfinite(kl_ident) and abs(kl_ident) <= 1e-6

    kl_64 = float(top_k_forward_kl_loss_ref(teacher, student, k=64, temperature=1.0))
    kl_4 = float(top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=1.0))
    assert math.isfinite(kl_64) and math.isfinite(kl_4) and kl_64 > 0.0
    assert abs(kl_64 - kl_4) <= 1e-6 and abs(kl_64 - _ref_full_vocab_kl(teacher, student)) <= 1e-5

    for bad_k in (0, -5):
        with pytest.raises(ValueError):
            top_k_forward_kl_loss_ref(teacher, student, k=bad_k, temperature=1.0)
    for bad_temp in (0.0, -1.0):
        with pytest.raises(ValueError):
            top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=bad_temp)
    with pytest.raises(ValueError):
        top_k_forward_kl_loss_ref([teacher[0]], student, k=4, temperature=1.0)
    with pytest.raises(ValueError):
        top_k_forward_kl_loss_ref([[1.0, 2.0]], [[1.0, 2.0, 3.0]], k=2, temperature=1.0)


@pytest.mark.tier2
def test_f13_top_k_kl_ref_all_masked_returns_finite_zero() -> None:
    """F13.2: All-masked KL returns finite 0.0; partial masks match single-position oracle."""
    from strataq.training.losses import top_k_forward_kl_loss_ref

    teacher = [[2.5, 0.5, -1.0, 0.0], [-0.5, 3.0, 1.0, -1.5]]
    student = [[0.2, 1.8, -0.5, 0.4], [1.2, 0.1, 0.8, 2.0]]
    assert float(top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=1.0)) > 0.1

    for zero_mask in ([0, 0], [False, False], [0.0, 0.0]):
        loss = float(top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=1.0, mask=zero_mask))
        assert math.isfinite(loss) and abs(loss) <= 1e-12
    for partial_mask in ([1, 0], [0, 1]):
        loss = float(top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=1.0, mask=partial_mask))
        assert math.isfinite(loss) and abs(loss - _ref_full_vocab_kl(teacher, student, mask=partial_mask)) <= 1e-5
    with pytest.raises(ValueError):
        top_k_forward_kl_loss_ref(teacher, student, k=4, temperature=1.0, mask=[1])


@pytest.mark.tier2
def test_f13_wsd_schedule_boundary_steps_and_negative_step() -> None:
    """F13.3: WSDSchedule clamps steps beyond total_steps and rejects negative steps."""
    from strataq.training.schedule import WSDSchedule

    sched = WSDSchedule(peak_lr=1e-3, min_lr=1e-5, warmup_steps=10, total_steps=100, decay_steps=20)
    lr_0, lr_40 = float(sched.lr_at(0)), float(sched.lr_at(40))
    lr_80, lr_90, lr_100 = float(sched.lr_at(80)), float(sched.lr_at(90)), float(sched.lr_at(100))

    assert math.isfinite(lr_0) and 0.0 <= lr_0 < 1e-3
    assert math.isclose(lr_40, 1e-3, rel_tol=1e-6) and lr_0 < lr_40
    assert lr_80 >= lr_90 >= lr_100 and math.isfinite(lr_100) and math.isclose(lr_100, 1e-5, rel_tol=1e-5, abs_tol=1e-9)

    for past in (101, 120, 10_000):
        lr_past = float(sched.lr_at(past))
        assert math.isfinite(lr_past) and 0.0 <= lr_past <= 1e-3
        assert math.isclose(lr_past, lr_100, rel_tol=1e-6, abs_tol=1e-9), f"Rebound at step={past}: {lr_past}"

    flat = WSDSchedule(peak_lr=1e-3, min_lr=1e-5, warmup_steps=0, total_steps=50, decay_steps=0)
    for step in (0, 25, 49):
        assert math.isclose(float(flat.lr_at(step)), 1e-3, rel_tol=1e-6)
    lr_flat_50 = float(flat.lr_at(50))
    assert math.isfinite(lr_flat_50) and (math.isclose(lr_flat_50, 1e-3, rel_tol=1e-6) or math.isclose(lr_flat_50, 1e-5, rel_tol=1e-6))
    for bad_step in (-1, -100):
        with pytest.raises(ValueError):
            sched.lr_at(bad_step)


@pytest.mark.tier2
def test_f13_wsd_schedule_rejects_invalid_hyperparameters() -> None:
    """F13.4: WSDSchedule rejects invalid warmup/decay/total/LR hyperparameter combinations."""
    from strataq.training.schedule import WSDSchedule

    bad_params = (
        (1e-3, 1e-5, 60, 100, 50), (1e-3, 1e-5, 0, 0, 0), (1e-3, 1e-5, 0, -10, 0),
        (0.0, 0.0, 5, 50, 5), (-1e-4, -1e-5, 5, 50, 5), (1e-3, 2e-3, 5, 50, 5),
        (1e-3, -1e-6, 5, 50, 5), (1e-3, 1e-5, -1, 50, 5), (1e-3, 1e-5, 5, 50, -1),
    )
    for peak, low, warm, total, decay in bad_params:
        with pytest.raises(ValueError) as exc_info:
            WSDSchedule(peak_lr=peak, min_lr=low, warmup_steps=warm, total_steps=total, decay_steps=decay)
        assert str(exc_info.value).strip()


@pytest.mark.tier2
def test_f13_teacher_topk_cache_missing_and_corrupt_batch_rejected(e2e_workspace: Path) -> None:
    """F13.5: TeacherTopKCache rejects missing, truncated, zero-byte, and garbage batch files."""
    from strataq.training.teacher_cache import TeacherTopKCache

    cache_dir = e2e_workspace / "teacher_cache"
    cache = TeacherTopKCache(cache_dir)
    saved_id, batch_file = _save_and_find_teacher_batch(cache, cache_dir, "batch_0001")
    orig_bytes = batch_file.read_bytes()
    assert len(orig_bytes) > 0

    missing_id: Any = 99999 if isinstance(saved_id, int) else (cache_dir / "missing_batch_99999.bin" if isinstance(saved_id, Path) else "missing_batch_99999")
    with pytest.raises((FileNotFoundError, KeyError, ValueError, OSError)):
        cache.load_batch(missing_id)

    truncate_file(batch_file, max(1, len(orig_bytes) // 3))
    with pytest.raises(_CORRUPT_CACHE_ERRORS):
        cache.load_batch(saved_id)

    for corrupt_bytes in (b"", b"\xff\xfeCORRUPT_CACHE\x00\x01\x02"):
        batch_file.write_bytes(corrupt_bytes)
        with pytest.raises(_CORRUPT_CACHE_ERRORS):
            cache.load_batch(saved_id)


@pytest.mark.tier2
def test_f13_trainer_and_cli_reject_invalid_stage(e2e_workspace: Path) -> None:
    """F13.6: StrataQTrainer API and CLI `train --dry-run` reject unsupported training stages."""
    from strataq.config import ConfigValidationError

    trainer_mod = importlib.import_module("strataq.training.trainer")
    tiny_dict = build_tiny_config_dict()
    memt_cfg = _validate_config_dict(tiny_dict)
    pos_trainer, _ = _construct_trainer(trainer_mod.StrataQTrainer, trainer_mod, memt_cfg, stage="cpt", output_dir=e2e_workspace / "cpt_ok")
    _assert_nonempty_structured_report(pos_trainer.dry_run())

    for bad_stage in ("rlhf", "", "unknown", "sft"):
        with pytest.raises((ValueError, ConfigValidationError)) as exc_info:
            t, _ = _construct_trainer(trainer_mod.StrataQTrainer, trainer_mod, memt_cfg, stage=bad_stage, output_dir=e2e_workspace / f"bad_{bad_stage or 'e'}")
            t.dry_run()
        assert str(exc_info.value).strip()

    cfg_path = e2e_workspace / "tiny_train.json"
    cfg_path.write_text(json.dumps(tiny_dict), encoding="utf-8")
    _assert_cli_rejected(run_cli(["train", "--config", str(cfg_path), "--stage", "rlhf", "--dry-run", "--output-dir", str(e2e_workspace / "cli_bad")], cwd=e2e_workspace))


@pytest.mark.tier2
def test_f13_trainer_and_cli_reject_nonexistent_resume_path(e2e_workspace: Path) -> None:
    """F13.7: StrataQTrainer API and CLI `train --resume-from` reject nonexistent checkpoint paths."""
    trainer_mod = importlib.import_module("strataq.training.trainer")
    tiny_dict = build_tiny_config_dict()
    memt_cfg = _validate_config_dict(tiny_dict)
    missing_file, missing_dir = e2e_workspace / "nonexistent" / "memt_block.safetensors", e2e_workspace / "nonexistent_dir"
    assert not missing_file.exists() and not missing_dir.exists()

    pos_trainer, _ = _construct_trainer(trainer_mod.StrataQTrainer, trainer_mod, memt_cfg, stage="cpt", output_dir=e2e_workspace / "resume_ok")
    _assert_nonempty_structured_report(pos_trainer.dry_run())

    for missing_path in (missing_file, missing_dir):
        with pytest.raises((FileNotFoundError, ValueError, OSError)) as exc_info:
            t, dry_kw = _construct_trainer(trainer_mod.StrataQTrainer, trainer_mod, memt_cfg, stage="cpt", output_dir=e2e_workspace / "resume_fail", resume_from=missing_path)
            t.dry_run(**dry_kw)
        assert str(exc_info.value).strip()

    cfg_path = e2e_workspace / "tiny_resume.json"
    cfg_path.write_text(json.dumps(tiny_dict), encoding="utf-8")
    for missing_path in (missing_file, missing_dir):
        _assert_cli_rejected(run_cli(["train", "--config", str(cfg_path), "--stage", "cpt", "--dry-run", "--output-dir", str(e2e_workspace / "cli_res"), "--resume-from", str(missing_path)], cwd=e2e_workspace))
