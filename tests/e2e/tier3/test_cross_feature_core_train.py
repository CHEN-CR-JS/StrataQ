"""Tier 3 E2E cross-feature tests: Core math, configs, backbone, data & training (F1-F13, F15)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import math
import random
import struct
import types
from collections.abc import Mapping, Sequence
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
    make_deterministic_state_tensors,
    read_safetensors_header,
    require_torch,
    run_cli,
)

_VRAM = (("vram_gb", "estimated_vram_gb", "peak_vram_gb", "gpu_memory_gb", "total_vram_gb"), ("vram_mb", "estimated_vram_mb", "peak_vram_mb", "gpu_memory_mb"), ("vram_bytes", "estimated_vram_bytes", "peak_vram_bytes"))
_RAM = (("host_ram_gb", "estimated_host_ram_gb", "peak_host_ram_gb", "total_ram_gb", "ram_gb", "estimated_ram_gb", "cpu_ram_gb", "peak_ram_gb", "system_ram_gb"), ("host_ram_mb", "estimated_host_ram_mb", "ram_mb", "estimated_ram_mb", "cpu_ram_mb"), ("host_ram_bytes", "estimated_host_ram_bytes", "ram_bytes", "estimated_ram_bytes"))
_CATS = frozenset({"fact_recall", "state_update", "rule_application", "abstention", "document_qa"})
_BAD_STATUS = frozenset({"fail", "failed", "error", "invalid", "unsupported", "rejected"})
_OK_STATUS = frozenset({"ok", "pass", "passed", "valid", "success"})
_VFLAGS, _EKEYS = ("valid", "is_valid", "ok", "passed", "all_valid", "supported", "is_supported", "compatible", "is_compatible"), ("errors", "failures", "issues", "missing", "missing_files", "failed_checks")


def _flatten(obj: Any) -> list[float]:
    tolist = getattr(obj, "tolist", None)
    obj = tolist() if callable(tolist) else obj
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [float(obj)]
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return [x for item in obj for x in _flatten(item)]
    raise TypeError(f"Expected numeric/sequence, got {type(obj).__name__}")


def _max_diff(a: Any, b: Any) -> float:
    fa, fb = _flatten(a), _flatten(b)
    assert len(fa) == len(fb) > 0 and all(math.isfinite(x) for x in fa) and all(math.isfinite(y) for y in fb)
    assert math.isfinite(diff := max(abs(x - y) for x, y in zip(fa, fb, strict=True)))
    return diff


def _gb(obj: Any, spec: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]) -> float:
    for names, scale in zip(spec, (1.0, 1.0 / 1024.0, 1.0 / (1024.0**3)), strict=True):
        val = extract_field(obj, *names, default=None)
        if val is not None:
            assert not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))
            return float(val) * scale
    raise AssertionError(f"Missing numeric memory field among {spec!r}")


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _plain(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(x) for x in obj]
    if callable(to_dict := getattr(obj, "to_dict", None)):
        return _plain(to_dict())
    raw = getattr(obj, "__dict__", None)
    return {k: _plain(v) for k, v in raw.items() if not k.startswith("_")} if isinstance(raw, Mapping) else obj


def _ref_gdn2_step(st: list[list[float]], k: list[float], v: list[float], e: float, w: float, ld: list[float]) -> list[list[float]]:
    nk = math.sqrt(sum(x * x for x in k))
    assert nk > 0.0
    es = math.exp(0.5 * (-math.log1p(math.exp(-e)) if e >= 0.0 else e - math.log1p(math.exp(e))))
    wg = 1.0 / (1.0 + math.exp(-w)) if w >= 0.0 else math.exp(w) / (1.0 + math.exp(w))
    u = [es * (x / nk) for x in k]
    dm = [[math.exp(ld[r]) * st[r][c] for c in range(len(v))] for r in range(len(k))]
    u_dm = [sum(u[r] * dm[r][c] for r in range(len(k))) for c in range(len(v))]
    return [[dm[r][c] + u[r] * (wg * v[c] - u_dm[c]) for c in range(len(v))] for r in range(len(k))]


def _try_args(fn: Any, attempts: Sequence[tuple[tuple[Any, ...], bool]], kw: dict[str, Any] | None = None, *, unwrap_tuple: bool = False, expected_size: int | None = None) -> Any:
    last: Exception | None = None
    for args, unwrap_h in attempts:
        try:
            out = fn(*args, **(kw or {}))
            out = out[0] if unwrap_tuple and isinstance(out, tuple) and len(out) >= 2 and (expected_size is None or len(_flatten(out[0])) == expected_size) else out
            cand = out[0] if unwrap_h else out
            if expected_size is not None and len(_flatten(cand)) != expected_size:
                raise ValueError(f"Unexpected output size {len(_flatten(cand))} != {expected_size}")
            return cand
        except (TypeError, ValueError, IndexError) as exc:
            last = exc
    raise TypeError(f"Failed to invoke {fn!r}") from last


def _call_wy(fn: Any, st: list[list[float]], ks: list[list[float]], vs: list[list[float]], es: list[float], ws: list[float], lds: list[list[float]]) -> Any:
    r, d, kw = len(s0 := st.tolist() if callable(getattr(st, "tolist", None)) else st), len(s0[0]), {n: 64 for n in ("wy_tile_tokens", "tile_tokens", "tile_size") if (p := inspect.signature(fn).parameters.get(n)) is not None and p.kind != inspect.Parameter.POSITIONAL_ONLY}
    try:
        return _try_args(fn, ((([list(row) for row in s0], ks, vs, es, ws, lds), False),), kw, unwrap_tuple=True, expected_size=r * d)
    except TypeError:
        k0, v0, v1, vz, l0, ok = [1.0, *([0.0] * (r - 1))], [1.0, *([0.0] * (d - 1))], ([0.0, 1.0, *([0.0] * (d - 2))] if d > 1 else [-1.0]), [0.0] * d, [-0.1] * r, []
        for nh, p_in in ((2, ([[k0], [k0]], [[v0], [v1]], [[0.0], [0.0]], [[0.0], [0.0]], [[l0], [l0]])), (2, ([[k0, k0]], [[v0, v1]], [[0.0, 0.0]], [[0.0, 0.0]], [[l0, l0]])), (1, ([[k0, k0]], [[vz, v0]], [[0.0, 0.0]], [[0.0, 0.0]], [[l0, l0]])), (1, ([[k0], [k0]], [[vz], [v0]], [[0.0], [0.0]], [[0.0], [0.0]], [[l0], [l0]]))):
            try:
                pl = po.tolist() if callable(getattr(po := _try_args(fn, ((([[[0.0] * d for _ in range(r)] for _ in range(nh)], *p_in), False),), kw, unwrap_tuple=True, expected_size=nh * r * d), "tolist", None)) else po
                ok.append(isinstance(pl, Sequence) and len(pl) == nh and all(all(math.isfinite(x) for x in fi) and max((abs(x) for x in fi), default=0.0) > 1e-6 for fi in (_flatten(pl[i]) for i in range(nh))) and (nh == 1 or _max_diff(pl[0], pl[1]) > 1e-6))
            except (TypeError, AssertionError):
                ok.append(False)
        cands = ((([[list(row) for row in s0]], [ks], [vs], [es], [ws], [lds]), True), (([[list(row) for row in s0]], [[x] for x in ks], [[x] for x in vs], [[x] for x in es], [[x] for x in ws], [[x] for x in lds]), True))
        return _try_args(fn, cands[::-1] if (not ok[0] and (ok[1] or (ok[3] and not ok[2]))) else cands, kw, unwrap_tuple=True, expected_size=r * d)


def _read_snap(fn: Any, st: list[list[float]], q: list[float], g: list[float], w: list[float]) -> list[float]:
    kw = {k: v for k, v in (("eps", 1e-6), ("tau", 2.0)) if (p := inspect.signature(fn).parameters.get(k)) is not None and p.kind != inspect.Parameter.POSITIONAL_ONLY}
    return _flatten(_try_args(fn, (((st, q, g, w), False), (([st], [q], [g], w), False), (([st], [q], [g], [w]), False)) if len(kw) == 2 else (((st, q, g, w, 1e-6, 2.0), False), (([st], [q], [g], w, 1e-6, 2.0), False), (([st], [q], [g], [w], 1e-6, 2.0), False)), kw if len(kw) == 2 else None, unwrap_tuple=True, expected_size=len(q)))


def _unpack_fp32(snap_mod: Any, shape: tuple[int, ...], raw_bytes: bytes) -> Any:
    fn, expected, last = snap_mod.unpack_fp32_tensor, math.prod(shape), None
    pos = [p for p in inspect.signature(fn).parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    b1 = bool(pos) and any(t in pos[0].name.lower() for t in ("raw", "data", "buf", "payload", "byte", "blob"))
    order: tuple[tuple[Any, ...], ...] = (((shape, raw_bytes),), (raw_bytes, shape), (shape, raw_bytes)) if len(pos) == 1 else (((raw_bytes, shape), (shape, raw_bytes), ((shape, raw_bytes),)) if b1 else ((shape, raw_bytes), (raw_bytes, shape), ((shape, raw_bytes),)))
    for args in order:
        try:
            out = fn(*args)
            if len(_flatten(out)) == expected:
                return out
        except (TypeError, ValueError, struct.error, snap_mod.SnapshotError) as exc:
            last = exc
    raise TypeError(f"Failed to invoke {fn!r}") from last


def _check_spectral(fn: Any, u: list[float], *, expect_valid: bool) -> None:
    try:
        res = fn(u)
    except ValueError:
        if not expect_valid:
            return
        raise
    if isinstance(res, bool):
        assert res is expect_valid
    elif isinstance(res, (int, float)):
        assert math.isfinite(res) and ((res <= 1.0 + 1e-6) if expect_valid else (res > 1.0 + 1e-6))
    elif isinstance(res, tuple):
        bs, ns = [x for x in res if isinstance(x, bool)], [float(x) for x in res if isinstance(x, (int, float)) and not isinstance(x, bool)]
        assert (bs or ns) and (not bs or bs[0] is expect_valid) and (not ns or (all(math.isfinite(n) for n in ns) and ((ns[0] <= 1.0 + 1e-6) if expect_valid else (ns[0] > 1.0 + 1e-6))))
    else:
        fl, nm = extract_field(res, "ok", "valid", "is_valid", "passed", "bounded", "is_bounded", default=None), extract_field(res, "spectral_norm", "norm", "max_singular_value", "value", default=None)
        assert (fl is not None or nm is not None) and (fl is None or (isinstance(fl, bool) and fl is expect_valid))
        assert nm is None or (not isinstance(nm, bool) and isinstance(nm, (int, float)) and math.isfinite(float(nm)) and ((float(nm) <= 1.0 + 1e-6) if expect_valid else (float(nm) > 1.0 + 1e-6)))


def _ref_topk_kl_variants(t_rows: Sequence[Sequence[float]], s_rows: Sequence[Sequence[float]], k: int, temp: float = 1.0, mask: Sequence[int | float] | None = None) -> tuple[float, float]:
    ren, full = [], []
    for i, (tr, sr) in enumerate(zip(t_rows, s_rows, strict=True)):
        if mask is not None and mask[i] <= 0:
            continue
        top = sorted(range(len(tr)), key=lambda j, r=tr: r[j], reverse=True)[: min(k, len(tr))]
        ts, st, sa = [tr[j] / temp for j in top], [sr[j] / temp for j in top], [x / temp for x in sr]
        lp = [x - (max(ts) + math.log(sum(math.exp(y - max(ts)) for y in ts))) for x in ts]
        p = [math.exp(x) for x in lp]
        st_lse, sa_lse = max(st) + math.log(sum(math.exp(x - max(st)) for x in st)), max(sa) + math.log(sum(math.exp(x - max(sa)) for x in sa))
        ren.append((temp * temp) * sum(pi * (lpi - (sti - st_lse)) for pi, lpi, sti in zip(p, lp, st, strict=True)))
        full.append((temp * temp) * sum(pi * (lpi - (sa[j] - sa_lse)) for pi, lpi, j in zip(p, lp, top, strict=True)))
    assert ren
    return sum(ren) / len(ren), sum(full) / len(full)


def _call_cfg(fn: Any, cfg: Any, *, allow_zero_arg: bool = True) -> Any:
    def is_cfg(n: str) -> bool:
        return (nl := n.lower()) in ("cfg", "config", "backbone", "strataq", "memt", "backbone_spec", "strataq_spec", "memt_spec") or nl.endswith(("_config", "_cfg"))
    last, no_arg = None, object()
    cands: list[Any] = [cfg, *(s for k in ("backbone", "strataq", "memt") if (s := (cfg.get(k) if isinstance(cfg, Mapping) else getattr(cfg, k, None))) is not None), *([td()] if callable(td := getattr(cfg, "to_dict", None)) else [])]
    if isinstance(fn, type) and dataclasses.is_dataclass(fn) and getattr(getattr(fn, "__dataclass_params__", None), "init", True):
        init_f = [f for f in dataclasses.fields(fn) if f.init]
        cfg_f, has_req = next((f for f in init_f if is_cfg(f.name)), None), any(f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING for f in init_f)
        ordered = [p, *(x for x in cands if x is not p)] if (cfg_f and (sk := "backbone" if "backbone" in cfg_f.name.lower() else ("strataq" if cfg_f.name.lower() in ("strataq", "strataq_spec", "memt", "memt_spec") else "")) and (p := (cfg.get(sk) if isinstance(cfg, Mapping) else getattr(cfg, sk, None))) is not None) else cands
        calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = ([((), {cfg_f.name: c}) for c in ordered] if cfg_f is not None else []) + ([((), {})] if allow_zero_arg and not has_req else [])
    else:
        ps = list(inspect.signature(fn).parameters.values())
        req, pos, has_vp = [p for p in ps if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)], [p for p in ps if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)], any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in ps)
        kw_n = req[0].name if (len(req) == 1 and req[0].kind == inspect.Parameter.KEYWORD_ONLY) else (next((p.name for p in ps if p.kind == inspect.Parameter.KEYWORD_ONLY and is_cfg(p.name)), None) if (not pos and not has_vp and not req) else None)
        if allow_zero_arg and not req:
            cands = [no_arg, *cands] if (not has_vp and ((not pos and kw_n is None) or (isinstance(fn, type) and pos and not is_cfg(pos[0].name)))) else [*cands, no_arg]
        calls = [((), {}) if c is no_arg else (((), {kw_n: c}) if kw_n else ((c,), {})) for c in cands]
    for args, kw in calls:
        try:
            return fn(*args, **kw)
        except (TypeError, AttributeError) as exc:
            last = exc
    raise TypeError(f"Could not bind config for {fn!r}") from last


def _run_trainer_dry(cls: Any, cfg: Any, stage: str, out_dir: Path) -> dict[str, Any]:
    ps = inspect.signature(cls.__init__).parameters
    kw = {k: cfg for k in ("config", "cfg", "strataq_config", "memt_config") if k in ps} | ({"stage": stage} if "stage" in ps else {}) | ({od: out_dir} if (od := next((k for k in ("output_dir", "out_dir", "checkpoint_dir", "work_dir") if k in ps), None)) else {})
    tr = cls(**kw) if kw else cls(cfg)
    s = _plain(tr.dry_run(stage=stage) if "stage" in inspect.signature(tr.dry_run).parameters else tr.dry_run())
    assert isinstance(s, Mapping) and len(s) >= 2
    st, pc = extract_field(s, "stage", "training_stage", default=None), extract_field(s, "memory_param_count", "trainable_params", "trainable_param_count", "param_count", "num_trainable_params", default=None)
    pf = extract_field(s, "schedule", "lr_schedule", "vram_plan", "resource_plan", "vram_gb", "estimated_vram_gb", "state_bytes_fp32", "memory_layers", default=None)
    has_pf = pf is not None and not isinstance(pf, bool) and ((isinstance(pf, (int, float)) and math.isfinite(float(pf)) and float(pf) > 0.0) or (isinstance(pf, str) and bool(pf.strip())) or (isinstance(pf, (Mapping, list, tuple, set)) and len(pf) > 0))
    assert (st is None or str(st).lower() == stage) and (pc is None or (not isinstance(pc, bool) and isinstance(pc, int) and pc == cfg.memory_param_count())) and (st is not None or pc is not None or has_pf)
    return dict(s)


def _build_synth(mod: Any, cfg: Any) -> Any:
    fn = next((f for n in ("build_synthetic_qwen4_model", "build_synthetic_qwen4_backbone", "create_synthetic_qwen4_model", "create_synthetic_qwen4_backbone", "build_synthetic_model", "build_synthetic_qwen4", "SyntheticQwen4MoeForCausalLM") if callable(f := getattr(mod, n, None))), None)
    assert fn is not None, "No public synthetic Qwen4 builder on strataq.backbone.synthetic"
    return _call_cfg(fn, cfg)


def _owned_exports(mod: types.ModuleType) -> tuple[dict[str, Any], dict[str, Any]]:
    items = [(k, v) for k, v in vars(mod).items() if not k.startswith("_") and not isinstance(v, types.ModuleType) and not (isinstance(v, type) and issubclass(v, BaseException))]
    return {k: v for k, v in items if callable(v) and getattr(v, "__module__", None) == mod.__name__}, {k: v for k, v in items if not callable(v) and (isinstance(v, (str, int, float, bool, list, tuple, set, frozenset, Mapping)) or getattr(type(v), "__module__", None) == mod.__name__)}


def _cfg_plains(cfg: Any) -> tuple[Any, ...]:
    td = _plain(cfg.to_dict()) if callable(getattr(cfg, "to_dict", None)) else None
    return tuple(x for x in (_plain(cfg), _plain(cfg.backbone), _plain(cfg.strataq), *((td, td.get("backbone"), td.get("strataq"), td.get("memt")) if isinstance(td, Mapping) else ())) if isinstance(x, Mapping))


def _strip_echoed_cfg(obj: Any, cfg_plains: tuple[Any, ...]) -> Any:
    if obj in cfg_plains or (isinstance(obj, Mapping) and any(isinstance(cp, Mapping) and len(obj) >= max(4, (len(cp) + 1) // 2) and all(k in cp and cp[k] == v for k, v in obj.items()) for cp in cfg_plains)):
        return None
    if isinstance(obj, Mapping):
        return {k: sv for k, v in obj.items() if (sv := _strip_echoed_cfg(v, cfg_plains)) is not None} or (None if obj else {})
    return ([sv for x in obj if (sv := _strip_echoed_cfg(x, cfg_plains)) is not None] or (None if obj else [])) if isinstance(obj, list) else obj


def _has_three_state_semantics(objs: Sequence[Any]) -> bool:
    stack, toks = list(objs), []
    while stack:
        if isinstance(x := stack.pop(), Mapping):
            for k, v in x.items():
                toks.append(kl := str(k).lower())
                if kl.endswith(("number_of_states", "num_states", "state_count")) and not isinstance(v, bool) and isinstance(v, int) and v == 3:
                    return True
                stack.append(v)
        elif isinstance(x, (list, tuple, set)):
            stack.extend(x)
        elif isinstance(x, str):
            toks.append(x.lower())
    return all(t in (j := " ".join(toks)) for t in ("gdn", "ple")) and any(t in j for t in ("conv", "ngram", "n_gram", "n-gram"))


def _check_valid(res: Any, *, expect_valid: bool, allow_none: bool = False, allow_contract: bool = False) -> None:
    if res is None or isinstance(res, bool):
        assert (expect_valid and allow_none) if res is None else (res is expect_valid)
    elif isinstance(res, tuple) and len(res) >= 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in res):
        assert expect_valid and res >= (1, 0)
    elif isinstance(res, (list, tuple)):
        assert (len(res) == 0) if expect_valid else (len(res) > 0 and all(isinstance(x, str) and x.strip() for x in res))
    else:
        pl = _plain(res)
        assert isinstance(pl, Mapping) and len(pl) > 0
        flags, st, evs, pbool = [pl[k] for k in _VFLAGS if k in pl], str(pl.get("status", "")).lower(), [pl[k] for k in _EKEYS if k in pl], all(isinstance(v, bool) for v in pl.values())
        if expect_valid:
            assert all(isinstance(f, bool) and f is True for f in flags) and all(v is None or (isinstance(v, (list, tuple, set, dict)) and len(v) == 0) or (isinstance(v, str) and not v.strip()) for v in evs) and st not in _BAD_STATUS and (not pbool or all(pl.values())) and (bool(flags) or any(isinstance(v, (list, tuple, set, dict)) for v in evs) or st in _OK_STATUS or (pbool and all(pl.values())) or (allow_contract and any(t in json.dumps(pl, default=str).lower() for t in ("qkv_proj", "o_proj", "alt_stream", "qwen4_exp"))))
        else:
            assert not any(f is True for f in flags) and st not in _OK_STATUS and (any(isinstance(f, bool) and f is False for f in flags) or any((isinstance(v, (list, tuple, set, dict)) and len(v) > 0) or (isinstance(v, str) and bool(v.strip())) for v in evs) or st in _BAD_STATUS or (pbool and any(v is False for v in pl.values())))


def _assert_eos_packed(packed: Sequence[Any], eos_id: int, max_len: int = 128, min_seqs: int = 3, min_bounds: int = 0) -> None:
    seen, bounds = set(), 0
    for pack in packed:
        ids, seqs = list(extract_field(pack, "input_ids", "token_ids", "tokens")), list(extract_field(pack, "seq_idx", "sequence_ids", "segment_ids"))
        assert len(ids) == len(seqs) <= max_len and all(ids[i - 1] == eos_id or ids[i] == eos_id for i in range(1, len(seqs)) if seqs[i] != seqs[i - 1])
        seen.update(int(s) for s in seqs)
        bounds += sum(1 for i in range(1, len(seqs)) if seqs[i] != seqs[i - 1])
    assert len(packed) >= 1 and len(seen) >= min_seqs and bounds >= min_bounds


def _assert_cache_reset(cache_policy: types.ModuleType, cfg: Any, torch_mod: Any) -> None:
    cp_fns, _ = _owned_exports(cache_policy)
    cands: list[tuple[str, Any]] = [(k, v) for k, v in cp_fns.items() if not isinstance(v, type) and "reset" in k.lower()]
    for cn, cls in ((k, v) for k, v in cp_fns.items() if isinstance(v, type)):
        if (ms := [m for m in dir(cls) if not m.startswith("_") and "reset" in m.lower() and callable(getattr(cls, m))]):
            try:
                inst = _call_cfg(cls, cfg)
                cands.extend((f"{cn}.{m}", getattr(inst, m)) for m in ms)
            except (TypeError, AttributeError, ValueError):
                continue
    cands.sort(key=lambda kv: (0 if (nl := kv[0].split(".")[-1].lower()).startswith("reset") else (2 if nl.startswith(("should_", "is_", "get_", "has_", "can_")) else 1), 0 if any(t in nl for t in ("cache", "state")) else 1, nl))
    assert cands, "No reset callable exported by cache_policy"
    def tensors(o: Any, seen: set[int]) -> list[Any]:
        if o is None or isinstance(o, type) or id(o) in seen:
            return []
        if isinstance(o, torch_mod.Tensor):
            return [o]
        seen.add(id(o))
        return [t for v in (o.values() if isinstance(o, Mapping) else (o if isinstance(o, (list, tuple, set)) else (v for k, v in (getattr(o, "__dict__", None) or {}).items() if not k.startswith("_")))) for t in tensors(v, seen)]
    for _, reset_fn in cands:
        for kind in (None, "states", "conv_states", "named"):
            for extra in ((), (cfg,), (cfg.strataq,)):
                probe: Any = {"gdn_conv": torch_mod.ones(1, 4), "ple_conv": torch_mod.ones(1, 4), "ple_ngram": torch_mod.ones(1, 4)} if kind is None else types.SimpleNamespace(layers=[types.SimpleNamespace(number_of_states=3, layer_type="linear_attention", **({"gdn_conv": torch_mod.ones(1, 4), "ple_conv": torch_mod.ones(1, 4), "ple_ngram": torch_mod.ones(1, 4)} if kind == "named" else {kind: [torch_mod.ones(1, 4) for _ in range(3)]}))])
                try:
                    r = reset_fn(probe, *extra)
                except (TypeError, AttributeError, ValueError):
                    continue
                if all(t.abs().sum().item() == 0.0 for t in tensors(probe, set())) or (r is not None and r is not probe and ((isinstance(probe, Mapping) and isinstance(r, Mapping) and (len(r) == 0 or (any(k in r for k in probe) and all(t.abs().sum().item() == 0.0 for t in tensors(r, set()))))) or (getattr(probe, "layers", None) is not None and getattr(r, "layers", None) is not None and all(t.abs().sum().item() == 0.0 for t in tensors(r, set()))))):
                    return
    raise AssertionError(f"Cache reset among {[n for n, _ in cands]!r} did not clear/zero 3-state cache")


@pytest.mark.tier3
def test_config_identity_decay_init_gdn2_wy_read_snapshot_roundtrip(e2e_workspace: Path) -> None:
    """F1+F3+F4+F5: Config -> identity -> decay init -> T=70 GDN-2 WY & oracle -> read -> snapshot."""
    import strataq.config as cfg_mod
    import strataq.memory.reference_math as ref_math
    import strataq.snapshot as snap_mod
    cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    cfg.validate()
    snap_id = snap_mod.compute_snapshot_identity(cfg)
    assert isinstance(snap_id, str) and len(snap_id) == 64 and all(c in "0123456789abcdef" for c in snap_id.lower()) and snap_id == snap_mod.compute_snapshot_identity(cfg)
    flat_b = _flatten(ref_math.compute_decay_bias_init(2, 4, cfg.strataq.half_life_min, cfg.strataq.half_life_max, seed=42))
    assert len(flat_b) == 8 and all(math.isfinite(b) and b < 0.0 and cfg.strataq.half_life_min * 0.99 <= math.log(2.0) / math.log1p(math.exp(b)) <= cfg.strataq.half_life_max * 1.01 for b in flat_b)
    rng = random.Random(42)
    ks = [[rng.uniform(0.6, 1.4) if j == 0 else rng.uniform(-1.2, 1.2) for j in range(4)] for _ in range(70)]
    vs = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(70)]
    es, ws = [rng.uniform(-1.5, 1.5) for _ in range(70)], [rng.uniform(-1.5, 1.5) for _ in range(70)]
    ld0, ld1 = [-math.log1p(math.exp(b)) for b in flat_b[:4]], [-math.log1p(math.exp(b)) for b in flat_b[4:8]]
    zero = [[0.0] * 4 for _ in range(4)]
    seq_m, ref_m = [r[:] for r in zero], [r[:] for r in zero]
    for t in range(70):
        seq_m = _try_args(ref_math.stable_gdn2_step, (((seq_m, ks[t], vs[t], es[t], ws[t], ld0), False), (([seq_m], [ks[t]], [vs[t]], [es[t]], [ws[t]], [ld0]), True)), unwrap_tuple=True, expected_size=16)
        ref_m = _ref_gdn2_step(ref_m, ks[t], vs[t], es[t], ws[t], ld0)
    wy0, wy1 = _call_wy(ref_math.stable_gdn2_chunk_wy, zero, ks, vs, es, ws, [ld0] * 70), _call_wy(ref_math.stable_gdn2_chunk_wy, zero, ks, vs, es, ws, [ld1] * 70)
    assert _max_diff(seq_m, wy0) <= 1e-5 and _max_diff(ref_m, wy0) <= 1e-5 and max(abs(x) for x in _flatten(wy0)) > 1e-4
    nk0, es0 = math.sqrt(sum(x * x for x in ks[0])), math.exp(0.5 * (-math.log1p(math.exp(-es[0])) if es[0] >= 0 else es[0] - math.log1p(math.exp(es[0]))))
    _check_spectral(ref_math.spectral_norm_bound_check, [es0 * x / nk0 for x in ks[0]], expect_valid=True)
    _check_spectral(ref_math.spectral_norm_bound_check, [2.0, 0.0, 0.0, 0.0], expect_valid=False)
    s_pos, s_neg = float(ref_math.softcap_silu(50.0, tau=2.0)), float(ref_math.softcap_silu(-50.0, tau=2.0))
    assert math.isfinite(s_pos) and math.isfinite(s_neg) and 0.0 < s_pos <= 2.0 + 1e-6 and abs(s_neg) <= 2.0 + 1e-6
    q, g, w = [0.4, -0.3, 0.2, 0.5], [0.6, -0.4, 0.8, -0.2], [1.0] * 4
    r_mem, r_zero = _read_snap(ref_math.memory_read_snapshot, wy0, q, g, w), _read_snap(ref_math.memory_read_snapshot, zero, q, g, w)
    assert len(r_mem) == 4 and all(math.isfinite(x) for x in r_mem) and _max_diff(r_mem, r_zero) > 1e-5
    snap = e2e_workspace / "t3_gdn2.safetensors"
    snap_mod.save_memory_snapshot(snap, {int(layer): [[wy0, wy1]] for layer in cfg.strataq.memory_layer_indices}, snap_id)
    _, hdr, plen = read_safetensors_header(snap)
    assert hdr["__metadata__"]["format"] == snap_mod.SNAPSHOT_FORMAT and hdr["__metadata__"]["codec"] == snap_mod.SNAPSHOT_CODEC and hdr["__metadata__"]["identity"] == snap_id
    assert all(hdr[f"memory.{layer}"]["dtype"] == "F32" and hdr[f"memory.{layer}"]["shape"] == [1, 2, 4, 4] for layer in cfg.strataq.memory_layer_indices) and plen == len(cfg.strataq.memory_layer_indices) * 2 * 4 * 4 * 4
    loaded, meta = snap_mod.load_memory_snapshot(snap, expected_identity=snap_id)
    rel0 = _unpack_fp32(snap_mod, *loaded[3])[0][0]
    assert meta["identity"] == snap_id and _max_diff(rel0, wy0) <= 1e-6 and _max_diff(_read_snap(ref_math.memory_read_snapshot, rel0, q, g, w), r_mem) <= 1e-5


@pytest.mark.tier3
def test_configs_param_state_budget_colab_skus_to_trainer_dry_run(e2e_workspace: Path) -> None:
    """F1+F2+F10+F13: Canonical BF16/FP8 & tiny budgets across 5 Colab SKUs -> StrataQTrainer dry_run."""
    import strataq.config as cfg_mod
    cfg_bf16, cfg_fp8, cfg_tiny = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="fp8", ple_precision="fp8")), cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    for c in (cfg_bf16, cfg_fp8, cfg_tiny):
        c.validate()
    assert cfg_bf16.memory_param_count() == cfg_fp8.memory_param_count() == CANONICAL_MEMT_PARAMS
    assert cfg_bf16.state_bytes_fp32() == cfg_fp8.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32
    assert 0 < cfg_tiny.memory_param_count() < CANONICAL_MEMT_PARAMS and cfg_tiny.state_bytes_fp32() == 2 * 4 * 32 * 32 * 4
    plans = {sku: cfg_mod.plan_colab_resources(cfg_bf16, sku, mode="train", seq_len=2048) for sku in ("T4", "L4", "A100_40GB", "A100_80GB", "G4_96GB")}
    assert all(_gb(p, _VRAM) > 0.0 and _gb(p, _RAM) > 0.0 for p in plans.values())
    p_tiny_t4, p_fp8_a80 = cfg_mod.plan_colab_resources(cfg_tiny, "T4", mode="train", seq_len=2048), cfg_mod.plan_colab_resources(cfg_fp8, "A100_80GB", mode="train", seq_len=2048)
    assert extract_field(plans["T4"], "feasible", "is_feasible", "fits") is False and extract_field(p_tiny_t4, "feasible", "is_feasible", "fits") is True
    assert extract_field(plans["G4_96GB"], "feasible", "is_feasible", "fits") is True and extract_field(p_fp8_a80, "feasible", "is_feasible", "fits") is True
    assert _gb(p_fp8_a80, _VRAM) < _gb(plans["A100_80GB"], _VRAM)
    import strataq.training.trainer as tr_mod
    for cfg, stage in ((cfg_tiny, "cpt"), (cfg_fp8, "distill")):
        _run_trainer_dry(tr_mod.StrataQTrainer, cfg, stage, e2e_workspace / f"dry_{stage}")


@pytest.mark.tier3
def test_config_layer_normalization_shipped_cli_validate_plan_and_trap_reject(configs_dir: Path, e2e_workspace: Path) -> None:
    """F1+F2+F15: Layer normalization + shipped JSON configs via CLI validate/plan + trap rejections."""
    import strataq.config as cfg_mod
    na, nb = list(cfg_mod.StrataQConfig.normalize_layer_types(["linear_attention"] * 3 + ["full_attention"])), list(cfg_mod.StrataQConfig.normalize_layer_types(["linear_attention"] * 3 + ["indexed_attention"]))
    assert len(na) == 4 and na == nb and na[:3] == ["linear_attention"] * 3 and list(cfg_mod.StrataQConfig.normalize_layer_types(na)) == na
    shipped = tuple(configs_dir / n for n in ("qwen4_35b_a3b_strataq.json", "qwen4_35b_a3b_fp8_strataq.json", "qwen4_tiny_synthetic_strataq.json"))
    for p in shipped:
        assert p.is_file()
        cfg_mod.StrataQConfig.from_json_file(p).validate()
        assert run_cli(["validate-config", "--config", p, "--strict"]).returncode == 0
    r_g4 = run_cli(["plan-resources", "--config", shipped[0], "--gpu", "G4_96GB", "--mode", "train", "--json"])
    assert r_g4.returncode == 0 and extract_field(r_g4.json_output(), "feasible", "is_feasible", "fits") is True and _gb(r_g4.json_output(), _VRAM) > 0.0
    r_t4 = run_cli(["plan-resources", "--config", shipped[0], "--gpu", "T4", "--mode", "train", "--json"])
    assert r_t4.returncode == 0 and extract_field(r_t4.json_output(), "feasible", "is_feasible", "fits") is False
    for idx, payload in enumerate((build_canonical_config_dict(backbone={"attn_implementation": "flash_attention_2", "num_experts": 512, "num_experts_per_tok": 10, "ple_layer_ids": []}), build_canonical_config_dict(memt={"output_gate_type": "sigmoid"}))):
        tp = e2e_workspace / f"trap_{idx}.json"
        tp.write_text(json.dumps(payload), encoding="utf-8")
        bad = run_cli(["validate-config", "--config", tp, "--strict"])
        assert bad.returncode != 0 and (bad.stdout + bad.stderr).strip() != ""


@pytest.mark.tier3
def test_config_infer_planner_and_sglang_qwen4_exp_contract() -> None:
    """F1+F2+F11: Inference VRAM planning paired with SGLang >=1.0.0 qwen4_exp contract."""
    import strataq.config as cfg_mod
    cfg_bf16, cfg_fp8 = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="fp8", ple_precision="fp8"))
    p_tr, p_inf, p_fp8 = cfg_mod.plan_colab_resources(cfg_bf16, "G4_96GB", mode="train", seq_len=2048), cfg_mod.plan_colab_resources(cfg_bf16, "G4_96GB", mode="infer", seq_len=2048), cfg_mod.plan_colab_resources(cfg_fp8, "A100_80GB", mode="infer", seq_len=2048)
    assert extract_field(p_inf, "feasible", "is_feasible", "fits") is True and extract_field(p_fp8, "feasible", "is_feasible", "fits") is True and _gb(p_inf, _VRAM) <= _gb(p_tr, _VRAM)
    import strataq.sglang_adapter.qwen4_exp as qwen4_exp
    pub, consts = _owned_exports(qwen4_exp)
    fns = {k: v for k, v in pub.items() if not isinstance(v, type)}
    rej_excs = (ValueError, RuntimeError, cfg_mod.ConfigValidationError, *(v for k, v in vars(qwen4_exp).items() if not k.startswith("_") and isinstance(v, type) and issubclass(v, Exception) and not issubclass(v, (AssertionError, TypeError)) and getattr(v, "__module__", None) == qwen4_exp.__name__))
    ver_fn = next((fns[n] for n in ("validate_sglang_version", "check_sglang_version", "is_supported_sglang_version", "validate_version") if n in fns), next((f for n, f in fns.items() if "version" in n.lower() and bool(inspect.signature(f).parameters)), next((f for n, f in pub.items() if "version" in n.lower() and bool(inspect.signature(f).parameters)), None)))
    non_ver = {n: f for n, f in fns.items() if f is not ver_fn and "version" not in n.lower()}
    nv_pos = {n: f for n, f in non_ver.items() if any(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.KEYWORD_ONLY) for p in inspect.signature(f).parameters.values())}
    c_fn = next((f for f in (*(nv_pos[n] for n in ("validate_sglang_config", "validate_qwen4_exp_config", "validate_qwen4_config", "validate_serving_config", "validate_sglang_contract", "validate_config", "check_sglang_config", "check_config") if n in nv_pos), *(f for n, f in nv_pos.items() if "config" in n.lower() and any(t in n.lower() for t in ("valid", "check", "verify"))), *(f for n, f in nv_pos.items() if any(t in n.lower() for t in ("config", "valid", "check"))), *(nv_pos[n] for n in ("build_serving_contract", "get_sglang_contract", "build_hook_spec") if n in nv_pos), *(f for n, f in nv_pos.items() if any(t in n.lower() for t in ("contract", "hook"))), *(non_ver[n] for n in ("build_serving_contract", "get_sglang_contract", "build_hook_spec") if n in non_ver), *(f for n, f in pub.items() if f is not ver_fn and "version" not in n.lower() and any(t in n.lower() for t in ("config", "contract", "hook"))))), None)
    assert ver_fn is not None and c_fn is not None
    for ok_v in ("1.0.0", "1.2.0"):
        _check_valid(ver_fn(ok_v), expect_valid=True, allow_none=True)
    c_val = any(t in getattr(c_fn, "__name__", "").lower() for t in ("valid", "check", "verify"))
    bf16_c, fp8_c = _call_cfg(c_fn, cfg_bf16), _call_cfg(c_fn, cfg_fp8)
    _check_valid(bf16_c, expect_valid=True, allow_none=c_val, allow_contract=True)
    _check_valid(fp8_c, expect_valid=True, allow_none=c_val, allow_contract=True)
    bad_d = build_canonical_config_dict(backbone={"model_type": "llama"}, backbone_precision="int2")
    try:
        bad_cfg: Any = cfg_mod.StrataQConfig.from_dict(bad_d)
    except (ValueError, cfg_mod.ConfigValidationError):
        bad_cfg = types.SimpleNamespace(**(bad_d | {"backbone": types.SimpleNamespace(**bad_d["backbone"]), "strataq": types.SimpleNamespace(**bad_d["strataq"]), "memt": types.SimpleNamespace(**bad_d["strataq"]), "to_dict": lambda: bad_d}))
    for bad_call in (lambda: ver_fn("0.5.16"), lambda: _call_cfg(c_fn, bad_cfg, allow_zero_arg=False)):
        try:
            bad_r = bad_call()
        except rej_excs:
            continue
        _check_valid(bad_r, expect_valid=False)
    cfg_p = _cfg_plains(cfg_bf16)
    parts = [sv for raw in (_plain(bf16_c), _plain(consts)) if (sv := _strip_echoed_cfg(raw, cfg_p)) is not None]
    for k, f in pub.items():
        if any(t in k.lower() for t in ("hook", "contract", "spec")):
            try:
                if (sv := _strip_echoed_cfg(_plain(_call_cfg(f, cfg_bf16)), cfg_p)) is not None:
                    parts.append(sv)
            except (TypeError, AttributeError, ImportError, ValueError):
                continue
    blob = json.dumps(parts, default=str).lower()
    assert all(tok in blob for tok in ("qkv_proj", "o_proj", "alt_stream")) and all(str(layer) in blob for layer in CANONICAL_MEMORY_LAYERS)


@pytest.mark.tier3
def test_ple_offload_3state_cache_chunking_eos_packing_to_cpt_dry_run(e2e_workspace: Path) -> None:
    """F1+F7+F12+F13: PLE offload + 3-state cache + 2048 chunking + EOS=248046 packing -> CPT dry_run."""
    import strataq.config as cfg_mod
    cfg_sh, cfg_un, cfg_fp8 = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(sharded_ple_loader=True, ple_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(sharded_ple_loader=False, ple_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(sharded_ple_loader=True, ple_precision="fp8"))
    p_un, p_fp8 = cfg_mod.plan_colab_resources(cfg_un, "A100_40GB", mode="train", seq_len=2048), cfg_mod.plan_colab_resources(cfg_fp8, "A100_40GB", mode="train", seq_len=2048)
    assert extract_field(p_un, "feasible", "is_feasible", "fits") is False or any(t in json.dumps(_plain(p_un), default=str).lower() for t in ("ple", "concat", "ram", "82"))
    assert _gb(p_fp8, _RAM) <= _gb(p_un, _RAM)
    import strataq.backbone.cache_policy as cache_policy
    import strataq.backbone.ple_offload as ple_offload
    cfg_sh_p = _cfg_plains(cfg_sh)
    for mod, req_tokens in ((ple_offload, ("cpu", "no_placement", "sharded", "ple")), (cache_policy, ("reset_per_chunk",))):
        fns, consts = _owned_exports(mod)
        outs, ran = ([sv] if (sv := _strip_echoed_cfg(_plain(consts), cfg_sh_p)) else []), 0
        for v in fns.values():
            try:
                sv = _strip_echoed_cfg(_plain(_call_cfg(v, cfg_sh)), cfg_sh_p)
            except (TypeError, AttributeError, ImportError, ValueError):
                continue
            if sv is not None and sv != {} and sv != [] and sv != "":
                outs.append(sv)
                ran += 1
        blob = json.dumps(outs, default=str).lower()
        assert ran >= 1 and any(t in blob for t in req_tokens)
        if mod is cache_policy:
            assert _has_three_state_semantics(outs)
    import strataq.data.chunking as chunk_mod
    eos_id, raw_toks = CANONICAL_EOS_TOKEN_IDS[0], list(range(100, 5100))
    chunks = chunk_mod.chunk_token_sequence(raw_toks, chunk_tokens=2048, eos_token_id=eos_id)
    assert len(chunks) >= 3 and all(1 <= len(c) <= 2048 for c in chunks) and [t for c in chunks for t in c if t != eos_id] == raw_toks
    _assert_eos_packed(chunk_mod.pack_trajectories([list(range(10, 30)), list(range(100, 125)), list(range(200, 220))], max_pack_tokens=128, eos_token_id=eos_id), eos_id, min_bounds=2)
    import strataq.training.trainer as tr_mod
    _run_trainer_dry(tr_mod.StrataQTrainer, cfg_sh, "cpt", e2e_workspace / "cpt_dry")


@pytest.mark.tier3
def test_tiny_config_synthetic_data_teacher_cache_kl_wsd_init_to_distill_dry_run(e2e_workspace: Path) -> None:
    """F4+F10+F12+F13: 5-category data -> TeacherTopKCache -> Top-64 KL -> WSD -> decay init -> distill."""
    import strataq.config as cfg_mod
    cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    cfg.validate()
    import strataq.data.synthetic_datasets as ds_mod
    samples = ds_mod.generate_synthetic_memory_dataset(num_samples=25, seed=42)
    assert len(samples) == 25 and _plain(samples) == _plain(ds_mod.generate_synthetic_memory_dataset(num_samples=25, seed=42))
    assert {str(extract_field(s, "category", "task_type", "kind")) for s in samples} == _CATS
    rng = random.Random(42)
    t_log, s_log = [[rng.uniform(-2.0, 2.0) for _ in range(80)] for _ in range(4)], [[rng.uniform(-2.0, 2.0) for _ in range(80)] for _ in range(4)]
    top_idx = [sorted(range(80), key=lambda j, r=row: r[j], reverse=True)[:64] for row in t_log]
    top_val = [[row[j] for j in idxs] for row, idxs in zip(t_log, top_idx, strict=True)]
    import strataq.training.teacher_cache as tc_mod
    cache = tc_mod.TeacherTopKCache(e2e_workspace / "topk_cache")
    sb_ps = inspect.signature(cache.save_batch).parameters
    req_pos = [p for p in sb_ps.values() if p.default is inspect.Parameter.empty and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    if len(req_pos) == 2 and not any(k in sb_ps for k in ("logits", "topk_logits", "top_k_logits", "values")):
        cache.save_batch("batch_0", {"indices": top_idx, "logits": top_val})
    else:
        cache.save_batch("batch_0", top_idx, top_val)
    ld = cache.load_batch("batch_0")
    ld_idx, ld_val = (ld[0], ld[1]) if isinstance(ld, tuple) else (extract_field(ld, "indices", "topk_indices", "top_k_indices", "token_ids"), extract_field(ld, "logits", "topk_logits", "top_k_logits", "values"))
    assert [[int(x) for x in row] for row in ld_idx] == top_idx and _max_diff(ld_val, top_val) <= 1e-4
    import strataq.training.losses as loss_mod
    t64, mask = [row[:64] for row in t_log], [0, 0, 1, 1]
    assert float(loss_mod.top_k_forward_kl_loss_ref(t64, t64, k=64, temperature=1.0)) <= 1e-6
    loss_div = float(loss_mod.top_k_forward_kl_loss_ref(t_log, s_log, k=64, temperature=1.0, mask=mask))
    kl_r, kl_f = _ref_topk_kl_variants(t_log, s_log, k=64, temp=1.0, mask=mask)
    assert loss_div > 0.0 and min(abs(loss_div - kl_r), abs(loss_div - kl_f)) <= 1e-4
    s_mp, s_ap = [row[:] for row in s_log], [row[:] for row in s_log]
    s_mp[0], s_ap[2] = [x + 5.0 for x in s_mp[0]], [x + (3.0 if j % 2 == 0 else -3.0) for j, x in enumerate(s_ap[2])]
    assert abs(float(loss_mod.top_k_forward_kl_loss_ref(t_log, s_mp, k=64, temperature=1.0, mask=mask)) - loss_div) < 1e-6
    assert abs(float(loss_mod.top_k_forward_kl_loss_ref(t_log, s_ap, k=64, temperature=1.0, mask=mask)) - loss_div) > 1e-4
    import strataq.training.schedule as sched_mod
    sched = sched_mod.WSDSchedule(peak_lr=1e-4, min_lr=1e-5, warmup_steps=10, total_steps=100, decay_steps=20)
    assert sched.lr_at(1) < sched.lr_at(5) < sched.lr_at(10) and math.isclose(sched.lr_at(10), 1e-4, abs_tol=1e-9) and math.isclose(sched.lr_at(50), 1e-4, abs_tol=1e-9)
    assert sched.lr_at(85) > sched.lr_at(95) >= sched.lr_at(100) and math.isclose(sched.lr_at(100), 1e-5, abs_tol=1e-6)
    import strataq.memory.reference_math as ref_math
    biases = _flatten(ref_math.compute_decay_bias_init(cfg.strataq.num_heads, cfg.strataq.head_dim, cfg.strataq.half_life_min, cfg.strataq.half_life_max, seed=42))
    assert len(biases) == cfg.strataq.num_heads * cfg.strataq.head_dim and all(math.isfinite(b) and b < 0.0 for b in biases)
    import strataq.training.trainer as tr_mod
    _run_trainer_dry(tr_mod.StrataQTrainer, cfg, "distill", e2e_workspace / "distill_dry")


@pytest.mark.tier3
def test_cross_config_snapshot_identity_divergence_and_cli_inspect(e2e_workspace: Path) -> None:
    """F1+F5+F15: Cross-config & tokenizer-hash identity divergence verified via CLI inspect-snapshot."""
    import strataq.config as cfg_mod
    import strataq.snapshot as snap_mod
    cfg_a, cfg_b, cfg_c = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict()), cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict(backbone={"num_hidden_layers": 4}, memt={"memory_layer_indices": [3]})), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict())
    for c in (cfg_a, cfg_b, cfg_c):
        c.validate()
    tok1, tok2 = "1" * 64, "2" * 64
    ids = (snap_mod.compute_snapshot_identity(cfg_a, tokenizer_template_sha256=tok1), snap_mod.compute_snapshot_identity(cfg_a, tokenizer_template_sha256=tok2), snap_mod.compute_snapshot_identity(cfg_b, tokenizer_template_sha256=tok1), snap_mod.compute_snapshot_identity(cfg_c, tokenizer_template_sha256=tok1))
    assert all(isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x.lower()) for x in ids) and len(set(ids)) == 4
    id_a, id_a2, id_b, _ = ids
    snap = e2e_workspace / "cross_cfg.safetensors"
    snap_mod.save_memory_snapshot(snap, make_deterministic_state_tensors(cfg_a.strataq.memory_layer_indices, 4, 32, seed=7), id_a)
    ok = run_cli(["inspect-snapshot", "--path", snap, "--expected-identity", id_a])
    assert ok.returncode == 0 and (snap_mod.SNAPSHOT_FORMAT in ok.stdout or id_a in ok.stdout)
    bad = run_cli(["inspect-snapshot", "--path", snap, "--expected-identity", id_b])
    assert bad.returncode != 0 and (bad.stdout + bad.stderr).strip() != ""
    assert run_cli(["inspect-snapshot", "--path", snap, "--expected-identity", id_a2]).returncode != 0


@pytest.mark.tier3
def test_multichunk_trajectory_chained_gdn2_wy_snapshot_reload_read(e2e_workspace: Path) -> None:
    """F3+F5+F12: >2048-token chunking -> chained GDN-2 WY associativity -> snapshot reload -> read."""
    import strataq.data.chunking as chunk_mod
    chunks = chunk_mod.chunk_token_sequence([100 + (i * 17) % 9000 for i in range(4500)], chunk_tokens=2048, eos_token_id=CANONICAL_EOS_TOKEN_IDS[0])
    assert len(chunks) >= 3 and all(1 <= len(c) <= 2048 for c in chunks)
    import strataq.memory.reference_math as ref_math
    zero = [[0.0] * 4 for _ in range(4)]
    cur, all_k, all_v, all_e, all_w, all_ld = [r[:] for r in zero], [], [], [], [], []
    for ch in chunks:
        ck = [[math.sin(ch[(i * 7) % len(ch)] * 0.01 + j) + (0.9 if j == 0 else 0.0) for j in range(4)] for i in range(12)]
        cv = [[math.cos(ch[(i * 7) % len(ch)] * 0.02 + j) for j in range(4)] for i in range(12)]
        ce, cw, cld = [0.5 * math.sin(ch[(i * 7) % len(ch)] * 0.03) for i in range(12)], [0.5 * math.cos(ch[(i * 7) % len(ch)] * 0.04) for i in range(12)], [[-0.0005 * (j + 1) for j in range(4)] for _ in range(12)]
        nxt = _call_wy(ref_math.stable_gdn2_chunk_wy, cur, ck, cv, ce, cw, cld)
        assert _max_diff(cur, nxt) > 1e-4
        cur = nxt
        all_k, all_v, all_e, all_w, all_ld = all_k + ck, all_v + cv, all_e + ce, all_w + cw, all_ld + cld
    assert _max_diff(cur, _call_wy(ref_math.stable_gdn2_chunk_wy, zero, all_k, all_v, all_e, all_w, all_ld)) <= 1e-5
    import strataq.config as cfg_mod
    import strataq.snapshot as snap_mod
    sid = snap_mod.compute_snapshot_identity(cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict()))
    snap = e2e_workspace / "multichunk.safetensors"
    snap_mod.save_memory_snapshot(snap, {3: [[cur]], 7: [[cur]]}, sid)
    reloaded = _unpack_fp32(snap_mod, *snap_mod.load_memory_snapshot(snap, expected_identity=sid)[0][3])[0][0]
    q, g, w = [0.5, -0.2, 0.3, -0.4], [0.4, 0.7, -0.3, 0.2], [1.0] * 4
    r_orig, r_rel, r_zero = _read_snap(ref_math.memory_read_snapshot, cur, q, g, w), _read_snap(ref_math.memory_read_snapshot, reloaded, q, g, w), _read_snap(ref_math.memory_read_snapshot, zero, q, g, w)
    assert all(math.isfinite(x) for x in r_rel) and _max_diff(r_orig, r_rel) <= 1e-5 and _max_diff(r_rel, r_zero) > 1e-4


@pytest.mark.tier3
def test_chat_adapter_session_safetensors_header_reload_and_reset_epoch(e2e_workspace: Path) -> None:
    """F5+F8+F9: Qwen4ChatAdapter -> StrataQSession -> .safetensors wire check -> reload -> reset."""
    import strataq.tokenizer as tok_mod
    msgs = [{"role": "user", "content": "My kitten is named memmy."}, {"role": "assistant", "content": "<think>Remember pet name.</think>Got it, your kitten is named memmy."}]
    adapter = tok_mod.Qwen4ChatAdapter()
    p_hi, p_off = adapter.format_messages(msgs, reasoning_effort="high", preserve_thinking=True, add_generation_prompt=True), adapter.format_messages(msgs, reasoning_effort="off", preserve_thinking=False, add_generation_prompt=True)
    assert "memmy" in p_hi and "memmy" in p_off and p_hi != p_off
    parsed = adapter.parse_response("<think>Recall pet.</think>Your kitten is named memmy.")
    assert "Recall pet." in str(extract_field(parsed, "thinking")) and "memmy" in str(extract_field(parsed, "content")) and len(extract_field(parsed, "tool_calls")) == 0
    import strataq.config as cfg_mod
    cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    import strataq.session as sess_mod
    sess_cls = sess_mod.StrataQSession
    s_key = next((k for k in ("config", "cfg", "strataq_config", "memt_config") if k in inspect.signature(sess_cls.__init__).parameters), None)
    s1 = sess_cls(**{s_key: cfg}) if s_key else sess_cls(cfg)
    s1.commit_history(msgs)
    s1.ingest(p_hi)
    s1.chat("What is my kitten named?", commit=True)
    assert isinstance(s1.get_state_stats(), dict) and len(s1.get_state_stats()) > 0
    snap = e2e_workspace / "sess.safetensors"
    s1.save_state(snap)
    import strataq.snapshot as snap_mod
    hdr = read_safetensors_header(snap)[1]
    meta, tkeys = hdr["__metadata__"], [k for k in hdr if k != "__metadata__"]
    assert meta["format"] == snap_mod.SNAPSHOT_FORMAT and meta["codec"] == snap_mod.SNAPSHOT_CODEC and len(meta["identity"]) == 64
    assert tkeys and all(k.startswith("memory.") and hdr[k]["dtype"] == "F32" for k in tkeys)
    ld_t, ld_m = snap_mod.load_memory_snapshot(snap, expected_identity=meta["identity"])
    assert ld_m["identity"] == meta["identity"] and len(ld_t) > 0
    s2 = sess_cls(**{s_key: cfg}) if s_key else sess_cls(cfg)
    s2.load_state(snap)
    s2.set_memory_read(False)
    s2.set_memory_read(True)
    ep0 = extract_field(st_ld := s2.get_state_stats(), "epoch", "lease_epoch", "session_epoch", "reset_count")
    s2.reset()
    assert extract_field(st_rs := s2.get_state_stats(), "epoch", "lease_epoch", "session_epoch", "reset_count") > ep0 and st_rs != st_ld


@pytest.mark.tier3
def test_tiny_config_cli_prepare_data_eos_pack_and_cli_train_dry_run_guards(e2e_workspace: Path) -> None:
    """F1+F10+F12+F13+F15: Reproducible CLI prepare-data -> EOS packing -> CLI train CPT/distill & guards."""
    tiny_p, trap_p = e2e_workspace / "tiny.json", e2e_workspace / "trap.json"
    tiny_p.write_text(json.dumps(build_tiny_config_dict()), encoding="utf-8")
    trap_p.write_text(json.dumps(build_tiny_config_dict(backbone={"attn_implementation": "flash_attention_2"})), encoding="utf-8")
    d1, d2 = e2e_workspace / "s1.jsonl", e2e_workspace / "s2.jsonl"
    assert run_cli(["prepare-data", "--output", d1, "--num-samples", "15", "--seed", "42"]).returncode == 0 and run_cli(["prepare-data", "--output", d2, "--num-samples", "15", "--seed", "42"]).returncode == 0
    raw = d1.read_text(encoding="utf-8").strip()
    assert raw == d2.read_text(encoding="utf-8").strip() and raw != ""
    recs = json.loads(raw) if raw.startswith("[") else (json.loads(raw)["samples"] if raw.startswith("{") and "\n" not in raw and "samples" in json.loads(raw) else [json.loads(line) for line in raw.splitlines() if line.strip()])
    assert len(recs) == 15 and {str(extract_field(r, "category", "task_type", "kind")) for r in recs} == _CATS
    import strataq.data.chunking as chunk_mod
    eos_id = CANONICAL_EOS_TOKEN_IDS[0]
    _assert_eos_packed(chunk_mod.pack_trajectories([[100 + (ord(ch) % 200) for ch in json.dumps(r, sort_keys=True)[:24]] for r in recs[:3]], max_pack_tokens=128, eos_token_id=eos_id), eos_id)
    for stage in ("cpt", "distill"):
        assert run_cli(["train", "--config", tiny_p, "--stage", stage, "--dry-run", "--data", d1, "--output-dir", e2e_workspace / f"out_{stage}"]).returncode == 0
    assert run_cli(["train", "--config", tiny_p, "--stage", "unknown_stage", "--dry-run"]).returncode != 0 and run_cli(["train", "--config", trap_p, "--stage", "cpt", "--dry-run"]).returncode != 0


@pytest.mark.tier3
@pytest.mark.torch
def test_torch_synthetic_backbone_adapter_memory_read_commit_cache_reset_io(configs_dir: Path, e2e_workspace: Path) -> None:
    """F3+F4+F6+F7+F10 (torch): Synthetic backbone -> MemT adapter -> commit/read -> cache reset -> I/O."""
    torch = require_torch()
    import strataq.config as cfg_mod
    cfg = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    cfg.validate()
    torch.manual_seed(42)
    ids = torch.randint(0, min(cfg.backbone.vocab_size, 256), (1, 8))
    import strataq.backbone.adapter as adapter_mod
    import strataq.backbone.cache_policy as cache_policy
    import strataq.backbone.synthetic as synth_mod
    backbone = _build_synth(synth_mod, cfg)
    assert isinstance(backbone, torch.nn.Module)
    with torch.no_grad():
        base_logits = getattr(bo := backbone(ids), "logits", bo)
    wrapped = adapter_mod.StrataQQwen4MoeForCausalLM.from_backbone_model(backbone, cfg, init_from_backbone=True)
    import strataq.memory.block as blk_mod
    blks = [m for m in wrapped.modules() if isinstance(m, blk_mod.Qwen4MemoryBlock)]
    m_ids = {id(p) for b in blks for p in b.parameters()}
    m_params, b_params = [p for p in wrapped.parameters() if id(p) in m_ids], [p for p in wrapped.parameters() if id(p) not in m_ids]
    assert len(blks) == len(cfg.strataq.memory_layer_indices) and m_params and b_params and all(p.requires_grad for p in m_params) and all(not p.requires_grad for p in b_params)
    wrapped.set_memory_read(False)
    with torch.no_grad():
        off_logits = getattr(oo := wrapped(ids), "logits", oo)
    assert off_logits.shape == (1, 8, cfg.backbone.vocab_size) and torch.isfinite(off_logits).all() and torch.allclose(off_logits, base_logits, atol=1e-4, rtol=1e-4)
    states = wrapped.commit_memory_states(ids, states=None)
    assert set(states) == set(cfg.strataq.memory_layer_indices) and all(st.dtype == torch.float32 and tuple(st.shape) == (1, cfg.strataq.num_heads, cfg.strataq.head_dim, cfg.strataq.head_dim) and torch.isfinite(st).all() and st.abs().sum().item() > 0.0 for st in states.values())
    wrapped.set_memory_read(True)
    with torch.no_grad():
        on_logits = getattr(on_o := (wrapped(ids, **{sk: states}) if (sk := next((n for n in ("memory_states", "states", "memt_states") if n in inspect.signature(wrapped.forward).parameters), None)) else wrapped(ids)), "logits", on_o)
    assert on_logits.shape == (1, 8, cfg.backbone.vocab_size) and torch.isfinite(on_logits).all()
    _assert_cache_reset(cache_policy, cfg, torch)
    ap, orig = e2e_workspace / "memt_block.safetensors", [p.detach().clone() for p in m_params]
    wrapped.save_strataq_adapter(ap)
    _, hdr, _ = read_safetensors_header(ap)
    assert all(any(k.startswith(f"model.language_model.layers.{layer}.self_attn.strataq.") for k in hdr if k != "__metadata__") for layer in cfg.strataq.memory_layer_indices)
    with torch.no_grad():
        for p in m_params:
            p.add_(0.5)
    wrapped.load_strataq_adapter(ap)
    assert all(torch.allclose(p, o, atol=1e-6, rtol=1e-5) for p, o in zip(m_params, orig, strict=True))


@pytest.mark.tier3
@pytest.mark.torch
def test_torch_memory_block_init_param_groups_kl_parity_and_frozen_backbone_autograd(configs_dir: Path) -> None:
    """F3+F4+F6+F10+F13 (torch): App B init -> param groups -> KL parity -> T=4 & frozen-backbone autograd."""
    torch = require_torch()
    import strataq.config as cfg_mod
    import strataq.memory.block as blk_mod
    cfg = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    cfg.validate()
    torch.manual_seed(42)
    nh, nkv, dh, dhid = cfg.strataq.num_heads, cfg.backbone.num_key_value_heads, cfg.strataq.head_dim, cfg.backbone.hidden_size
    b_params = inspect.signature(blk_mod.Qwen4MemoryBlock.__init__).parameters
    b_pool = {"hidden_size": dhid, "num_heads": nh, "head_dim": dh, "gate_rank": cfg.strataq.gate_rank, "output_gate_softcap_limit": cfg.strataq.output_gate_softcap_limit, "wy_tile_tokens": cfg.strataq.wy_tile_tokens, "num_memory_experts": cfg.strataq.num_memory_experts, "rms_norm_eps": cfg.backbone.rms_norm_eps, "eps": cfg.backbone.rms_norm_eps}
    blk = blk_mod.Qwen4MemoryBlock(**{k: v for k, v in b_pool.items() if k in b_params}) if any(k in b_params for k in ("hidden_size", "num_heads", "head_dim")) else _call_cfg(blk_mod.Qwen4MemoryBlock, cfg)
    blk.init_from_qwen4_attention(torch.randn(2 * nh * dh, dhid) * 0.02, torch.randn(nkv * dh, dhid) * 0.02, torch.randn(nkv * dh, dhid) * 0.02, seed=42)
    assert blk.f_down.weight.abs().max().item() == 0.0 and blk.decay_scale_log.abs().max().item() == 0.0 and (blk.decay_bias < 0.0).all()
    assert all(cfg.strataq.half_life_min * 0.99 <= math.log(2.0) / math.log1p(math.exp(b)) <= cfg.strataq.half_life_max * 1.01 for b in _flatten(blk.decay_bias.detach()))
    assert torch.isfinite(blk.g_down.weight).all() and 0.0 < blk.g_down.weight.abs().max().item() and blk.g_down.weight.std().item() < 0.05
    grps = blk.parameter_groups(weight_decay=0.01)
    g_ids, wd = [id(p) for g in grps for p in g["params"]], {id(p): g["weight_decay"] for g in grps for p in g["params"]}
    assert len(g_ids) == len(list(blk.parameters())) and set(g_ids) == {id(p) for p in blk.parameters()} and wd[id(blk.decay_bias)] == 0.0 and wd[id(blk.decay_scale_log)] == 0.0 and wd[id(blk.in_proj.weight)] == 0.01
    import strataq.training.losses as loss_mod
    tl, sl, same = torch.randn(1, 4, 80), torch.randn(1, 4, 80), torch.randn(1, 4, 64)
    pt_kl = loss_mod.top_k_forward_kl_loss(tl, sl, k=64, temperature=1.0, mask=torch.tensor([[0, 1, 1, 1]], dtype=torch.float32))
    ref_kl = loss_mod.top_k_forward_kl_loss_ref(tl[0].tolist(), sl[0].tolist(), k=64, temperature=1.0, mask=[0, 1, 1, 1])
    assert pt_kl.item() > 0.0 and abs(pt_kl.item() - float(ref_kl)) <= 1e-4 and loss_mod.top_k_forward_kl_loss(same, same, k=64, temperature=1.0).item() <= 1e-6
    h_in = torch.randn(1, 4, dhid)
    s1 = blk.forward_commit(h_in, torch.zeros(1, nh, dh, dh, dtype=torch.float32))
    out = blk.forward_read(h_in, s1[0] if isinstance(s1, tuple) else s1)
    (out[0] if isinstance(out, tuple) else out).pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0 for p in (blk.in_proj.weight, blk.g_down.weight, next(blk.o_norm.parameters()), blk.decay_bias))
    import strataq.backbone.adapter as adapter_mod
    import strataq.backbone.synthetic as synth_mod
    wrapped = adapter_mod.StrataQQwen4MoeForCausalLM.from_backbone_model(_build_synth(synth_mod, cfg), cfg, init_from_backbone=True)
    m_blks = [m for m in wrapped.modules() if isinstance(m, blk_mod.Qwen4MemoryBlock)]
    m_ids = {id(p) for b in m_blks for p in b.parameters()}
    frozen, clones = [p for p in wrapped.parameters() if id(p) not in m_ids], [p.detach().clone() for p in wrapped.parameters() if id(p) not in m_ids]
    q_ids = torch.randint(0, min(cfg.backbone.vocab_size, 256), (1, 4))
    init_st = wrapped.commit_memory_states(q_ids, states=None)
    wrapped.set_memory_read(True)
    s_logits = getattr(ow := (wrapped(q_ids, **{sk: init_st}) if (sk := next((n for n in ("memory_states", "states", "memt_states") if n in inspect.signature(wrapped.forward).parameters), None)) else wrapped(q_ids)), "logits", ow)
    loss_mod.top_k_forward_kl_loss(torch.randn_like(s_logits), s_logits, k=min(64, s_logits.shape[-1]), temperature=1.0).backward()
    m_params = [p for p in wrapped.parameters() if id(p) in m_ids]
    assert all(p.grad is None for p in frozen) and all(p.grad is None or torch.isfinite(p.grad).all() for p in m_params) and any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in m_params)
    import strataq.training.schedule as sched_mod
    torch.optim.AdamW([g for b in m_blks for g in b.parameter_groups(weight_decay=0.01)], lr=sched_mod.WSDSchedule(1e-4, 1e-5, 2, 10, 3).lr_at(1)).step()
    assert all(torch.equal(p.detach(), c) for p, c in zip(frozen, clones, strict=True)) and all(torch.isfinite(p.detach()).all() for p in m_params)
