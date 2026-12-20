"""Tier 4 E2E real-world application workflows W1-W5: Qwen4 adaptation, memory & training."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import math
import random
import struct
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
    read_safetensors_header,
    run_cli,
)

_VRAM = (("vram_gb", "estimated_vram_gb", "peak_vram_gb", "gpu_memory_gb", "total_vram_gb"), ("vram_mb", "estimated_vram_mb", "peak_vram_mb", "gpu_memory_mb"), ("vram_bytes", "estimated_vram_bytes", "peak_vram_bytes"))
_RAM = (("host_ram_gb", "ram_gb", "estimated_ram_gb", "estimated_host_ram_gb", "cpu_ram_gb", "peak_ram_gb", "peak_host_ram_gb", "total_ram_gb", "system_ram_gb"), ("host_ram_mb", "ram_mb", "estimated_ram_mb", "cpu_ram_mb"), ("host_ram_bytes", "ram_bytes", "estimated_ram_bytes"))
_CATS = frozenset({"fact_recall", "state_update", "rule_application", "abstention", "document_qa"})


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _flatten(nested: Any) -> list[float]:
    tolist = getattr(nested, "tolist", None)
    nested = tolist() if callable(tolist) else nested
    if isinstance(nested, (int, float)) and not isinstance(nested, bool):
        return [float(nested)]
    if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
        return [x for item in nested for x in _flatten(item)]
    raise TypeError(f"Expected numeric/sequence, got {type(nested).__name__}")


def _max_diff(a: Any, b: Any) -> float:
    fa, fb = _flatten(a), _flatten(b)
    assert len(fa) == len(fb) > 0 and all(math.isfinite(x) for x in fa) and all(math.isfinite(y) for y in fb)
    diff = max(abs(x - y) for x, y in zip(fa, fb, strict=True))
    assert math.isfinite(diff)
    return diff


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _plain(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(x) for x in obj]
    td = getattr(obj, "to_dict", None)
    if callable(td):
        return _plain(td())
    raw = getattr(obj, "__dict__", None)
    return {k: _plain(v) for k, v in raw.items() if not k.startswith("_")} if isinstance(raw, Mapping) else obj


def _gb(obj: Any, spec: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]) -> float:
    for names, scale in zip(spec, (1.0, 1.0 / 1024.0, 1.0 / (1024.0**3)), strict=True):
        val = extract_field(obj, *names, default=None)
        if val is not None:
            assert not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))
            return float(val) * scale
    raise AssertionError(f"Missing numeric memory metric among {spec!r}")


def _new_session(cls: Any, cfg: Any) -> Any:
    k = next((n for n in ("config", "cfg", "strataq_config", "memt_config") if n in inspect.signature(cls.__init__).parameters), None)
    return cls(**{k: cfg}) if k else cls(cfg)


def _try_args(fn: Any, attempts: Sequence[tuple[tuple[Any, ...], bool]], *, unwrap_tuple: bool = False, expect_len: int | None = None) -> Any:
    last: Exception | None = None
    for args, unwrap_h in attempts:
        try:
            out = fn(*args)
            if unwrap_tuple and isinstance(out, tuple) and len(out) >= 2:
                try:
                    wn = len(_flatten(out))
                except TypeError:
                    wn = -1
                if expect_len is None or wn != expect_len:
                    out = out[0]
            res = out[0] if unwrap_h else out
            if expect_len is not None and len(_flatten(res)) != expect_len:
                raise ValueError(f"Output len {len(_flatten(res))} != {expect_len}")
            return res
        except (TypeError, ValueError, IndexError) as exc:
            last = exc
    raise TypeError(f"Failed to invoke {fn!r}") from last


def _call_wy(fn: Any, ks: list[list[float]], vs: list[list[float]], es: list[float], ws: list[float], ld_h: list[float]) -> Any:
    with contextlib.suppress(TypeError):
        return _try_args(fn, ((([[0.0] * 4 for _ in range(4)], ks, vs, es, ws, [ld_h] * len(ks)), False),), unwrap_tuple=True, expect_len=16)
    k0, v0, v1, l0, thk_first = [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-0.1] * 4, False
    for is_thk, pargs in ((False, ([[[0.0] * 4 for _ in range(4)] for _ in range(2)], [[k0], [k0]], [[v0], [v1]], [[0.0], [0.0]], [[0.0], [0.0]], [[l0], [l0]])), (True, ([[[0.0] * 4 for _ in range(4)] for _ in range(2)], [[k0, k0]], [[v0, v1]], [[0.0, 0.0]], [[0.0, 0.0]], [[l0, l0]]))):
        with contextlib.suppress(TypeError):
            po = _try_args(fn, ((pargs, False),), unwrap_tuple=True, expect_len=32)
            pl = po.tolist() if callable(getattr(po, "tolist", None)) else po
            if isinstance(pl, Sequence) and len(pl) == 2 and all(max(abs(x) for x in _flatten(pl[i])) > 1e-6 for i in (0, 1)) and _max_diff(pl[0], pl[1]) > 1e-6:
                thk_first = is_thk
                break
    cands = ((([[[0.0] * 4 for _ in range(4)]], [ks], [vs], [es], [ws], [[ld_h] * len(ks)]), True), (([[[0.0] * 4 for _ in range(4)]], [[x] for x in ks], [[x] for x in vs], [[x] for x in es], [[x] for x in ws], [[ld_h] for _ in range(len(ks))]), True))
    return _try_args(fn, cands[::-1] if thk_first else cands, unwrap_tuple=True, expect_len=16)


def _unpack_fp32(snap_mod: Any, sh: tuple[int, ...], raw: bytes) -> Any:
    fn = snap_mod.unpack_fp32_tensor
    ps = [p for p in inspect.signature(fn).parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    p0, n_req = (ps[0].name.lower() if ps else ""), sum(p.default is inspect.Parameter.empty for p in ps)
    if len(ps) == 1 or (n_req == 1 and p0 in {"entry", "item", "tensor", "pair", "record"}):
        order: tuple[tuple[Any, ...], ...] = (((sh, raw),), (raw, sh), (sh, raw))
    else:
        order = ((sh, raw), (raw, sh), ((sh, raw),)) if any(t in p0 for t in ("shape", "dim", "size")) else ((raw, sh), (sh, raw), ((sh, raw),))
    last: Exception | None = None
    for args in order:
        try:
            out = fn(*args)
            if len(_flatten(out)) == math.prod(sh):
                return out
        except (TypeError, ValueError, struct.error, snap_mod.SnapshotError) as exc:
            last = exc
    raise AssertionError(f"unpack_fp32_tensor failed for shape={sh!r}") from last


def _ref_gdn2_step(st: list[list[float]], k: list[float], v: list[float], e: float, w: float, ld: list[float]) -> list[list[float]]:
    nk = math.sqrt(sum(x * x for x in k))
    assert nk > 0.0
    es = math.exp(0.5 * (-math.log1p(math.exp(-e)) if e >= 0.0 else e - math.log1p(math.exp(e))))
    wg = 1.0 / (1.0 + math.exp(-w)) if w >= 0.0 else math.exp(w) / (1.0 + math.exp(w))
    u = [es * (x / nk) for x in k]
    dm = [[math.exp(ld[r]) * st[r][c] for c in range(len(v))] for r in range(len(k))]
    u_dm = [sum(u[r] * dm[r][c] for r in range(len(k))) for c in range(len(v))]
    return [[dm[r][c] + u[r] * (wg * v[c] - u_dm[c]) for c in range(len(v))] for r in range(len(k))]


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
        assert math.isfinite(float(res)) and ((float(res) <= 1.0 + 1e-6) if expect_valid else (float(res) > 1.0 + 1e-6))
    elif isinstance(res, tuple):
        bs, ns = [x for x in res if isinstance(x, bool)], [float(x) for x in res if isinstance(x, (int, float)) and not isinstance(x, bool)]
        assert (bs or ns) and (not bs or bs[0] is expect_valid) and (not ns or (all(math.isfinite(n) for n in ns) and ((ns[0] <= 1.0 + 1e-6) if expect_valid else (ns[0] > 1.0 + 1e-6))))
    else:
        fl, nm = extract_field(res, "ok", "valid", "is_valid", "passed", "bounded", "is_bounded", default=None), extract_field(res, "spectral_norm", "norm", "max_singular_value", "value", default=None)
        assert (fl is not None or nm is not None) and (fl is None or (isinstance(fl, bool) and fl is expect_valid))
        assert nm is None or (not isinstance(nm, bool) and isinstance(nm, (int, float)) and math.isfinite(float(nm)) and ((float(nm) <= 1.0 + 1e-6) if expect_valid else (float(nm) > 1.0 + 1e-6)))


def _score_f(val: Any) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        assert math.isfinite(float(val))
        return float(val)
    ex = extract_field(val, "score", "value", "f1", "accuracy", "exact_match")
    assert isinstance(ex, (bool, int, float))
    out = (1.0 if ex else 0.0) if isinstance(ex, bool) else float(ex)
    assert math.isfinite(out)
    return out


def _call_metric(fn: Any, groups: Sequence[tuple[tuple[str, ...], Any]]) -> float:
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)]
    matched, used = {}, set()
    for p in params:
        for gi, (aliases, val) in enumerate(groups):
            if gi not in used and p.name in aliases:
                matched[p.name] = val
                used.add(gi)
                break
    if not [p for p in params if p.default is inspect.Parameter.empty and p.name not in matched]:
        po = [p for p in params if p.kind is inspect.Parameter.POSITIONAL_ONLY]
        last_po = max((i for i, p in enumerate(po) if p.name in matched), default=-1)
        pos_a = [matched[p.name] if p.name in matched else p.default for p in po[: last_po + 1]]
        return _score_f(fn(*pos_a, **{p.name: matched[p.name] for p in params if p.kind is not inspect.Parameter.POSITIONAL_ONLY and p.name in matched}))
    pos_p = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    req_kw = [p for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty and p.name not in matched]
    if not req_kw and len(groups) >= len([p for p in pos_p if p.default is inspect.Parameter.empty]):
        return _score_f(fn(*[val for _, val in groups[: len(pos_p)]], **{p.name: matched[p.name] for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY and p.name in matched}))
    raise AssertionError(f"Could not bind required parameters for {fn!r}")


def _extract_delta(summary: Any) -> float:
    dk = ("delta", "overall_delta", "regression_delta", "score_delta", "baseline_delta", "delta_vs_baseline", "deltas", "baseline_deltas")
    ck, sk = ("baseline_comparison", "comparison", "regression"), ("overall_score", "mean_score", "average_score", "score", "aggregate_score", "overall", "accuracy")
    rp = _plain(next((v for k in (*dk, *ck) if (v := extract_field(summary, k, default=None)) is not None), None))
    for _ in range(2):
        if not isinstance(rp, Mapping):
            break
        if (val := next((v for k in (*dk, *sk) if (v := rp.get(k)) is not None), None)) is None:
            nums = [float(v) for v in rp.values() if not isinstance(v, bool) and isinstance(v, (int, float))]
            assert len(nums) == len(rp) > 0 and all(math.isfinite(x) for x in nums)
            return sum(nums) / len(nums)
        rp = _plain(val)
    assert not isinstance(rp, bool) and isinstance(rp, (int, float)) and math.isfinite(float(rp))
    return float(rp)


@pytest.mark.tier4
def test_w1_qwen4_onboarding_and_config_audit(configs_dir: Path, e2e_workspace: Path) -> None:
    """W1 (F1, F2, F10, F15): Shipped Qwen4 configs audit, exact 451M/40MiB budget & trap rejection."""
    import strataq.config as cfg_mod
    bf16_p, fp8_p, tiny_p = configs_dir / "qwen4_35b_a3b_strataq.json", configs_dir / "qwen4_35b_a3b_fp8_strataq.json", configs_dir / "qwen4_tiny_synthetic_strataq.json"
    for cp in (bf16_p, fp8_p, tiny_p):
        assert cp.is_file() and isinstance(json.loads(cp.read_text(encoding="utf-8")), dict)
        res = run_cli(["validate-config", "--config", cp, "--strict"])
        assert res.returncode == 0 and (res.stdout + res.stderr).strip() != "" and "Traceback" not in res.stderr
    bf16_c, fp8_c, tiny_c = cfg_mod.StrataQConfig.from_json_file(bf16_p), cfg_mod.StrataQConfig.from_json_file(fp8_p), cfg_mod.StrataQConfig.from_json_file(tiny_p)
    assert isinstance(bf16_c.validate(), list) and isinstance(fp8_c.validate(), list) and isinstance(tiny_c.validate(), list)
    bb, mt = bf16_c.backbone, bf16_c.strataq
    assert bb.num_experts == 256 and bb.num_experts_per_tok == 8 and bb.hc_count == 4 and bb.hc_lowrank == 256 and bb.indexer_head_dim == 128
    assert tuple(bb.ple_layer_ids) == (2,) and bb.ngram_vocab_size_base == 10_000_000 and bb.split_ngram_parts == 128
    assert bb.backbone_gdn_output_gate_type == "sigmoid" and tuple(bb.eos_token_id) == CANONICAL_EOS_TOKEN_IDS
    assert bb.attn_implementation in {"sdpa", "eager"} and bb.max_position_embeddings == 1_048_576
    assert tuple(mt.memory_layer_indices) == CANONICAL_MEMORY_LAYERS and mt.output_gate_type == "silu" and math.isclose(mt.output_gate_softcap_limit, 2.0, abs_tol=1e-9)
    assert bf16_c.memory_param_count() == fp8_c.memory_param_count() == CANONICAL_MEMT_PARAMS
    assert bf16_c.state_bytes_fp32() == fp8_c.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32 == 40 * 1024 * 1024
    assert bf16_c.backbone_precision.lower() == "bf16" and fp8_c.backbone_precision.lower() == "fp8"
    assert tiny_c.backbone.hc_count == 4 and 2 in tuple(tiny_c.backbone.ple_layer_ids)
    assert 0 < tiny_c.memory_param_count() < CANONICAL_MEMT_PARAMS and 0 < tiny_c.state_bytes_fp32() < CANONICAL_STATE_BYTES_FP32
    nf = list(cfg_mod.StrataQConfig.normalize_layer_types(["linear_attention"] * 3 + ["full_attention"]))
    ni = list(cfg_mod.StrataQConfig.normalize_layer_types(["linear_attention"] * 3 + ["indexed_attention"]))
    assert len(nf) == 4 and nf == ni and nf[3] in {"indexed_attention", "full_attention"}
    bad_def = _write_json(e2e_workspace / "bad_defaults.json", build_canonical_config_dict(backbone={"num_experts": 512, "num_experts_per_tok": 10, "hc_lowrank": 320, "indexer_head_dim": 256, "ngram_vocab_size_base": 20_000_000, "split_ngram_parts": 512, "ple_layer_ids": []}))
    bad_fa2 = _write_json(e2e_workspace / "bad_fa2.json", build_canonical_config_dict(backbone={"attn_implementation": "flash_attention_2"}))
    bad_gate = _write_json(e2e_workspace / "bad_gate.json", build_canonical_config_dict(memt={"output_gate_type": "sigmoid"}))
    assert run_cli(["validate-config", "--config", bad_def, "--strict"]).returncode != 0
    for tp in (bad_fa2, bad_gate):
        assert run_cli(["validate-config", "--config", tp, "--strict"]).returncode != 0
        with pytest.raises(cfg_mod.ConfigValidationError):
            cfg_mod.StrataQConfig.from_json_file(tp).validate()


@pytest.mark.tier4
def test_w2_multi_tier_colab_sku_resource_planning(configs_dir: Path, e2e_workspace: Path) -> None:
    """W2 (F1, F2, F7, F10, F15): Multi-SKU Colab VRAM/RAM planning (T4..H100) & 82GB PLE hazard."""
    import strataq.config as cfg_mod
    bf16_p, fp8_p, tiny_p = configs_dir / "qwen4_35b_a3b_strataq.json", configs_dir / "qwen4_35b_a3b_fp8_strataq.json", configs_dir / "qwen4_tiny_synthetic_strataq.json"
    bf16_plans: dict[str, dict[str, Any]] = {}
    for sku in ("T4", "L4", "A100_40GB", "A100_80GB", "G4_96GB", "H100_80GB"):
        res = run_cli(["plan-resources", "--config", bf16_p, "--gpu", sku, "--mode", "train", "--json"])
        assert res.returncode == 0, res.stderr
        pl = res.json_output()
        assert isinstance(pl, dict) and isinstance(extract_field(pl, "feasible", "is_feasible", "fits"), bool) and _gb(pl, _VRAM) > 0.0 and _gb(pl, _RAM) > 0.0
        bf16_plans[sku] = pl
    assert extract_field(bf16_plans["T4"], "feasible", "is_feasible", "fits") is False
    tiny_t4 = run_cli(["plan-resources", "--config", tiny_p, "--gpu", "T4", "--mode", "train", "--json"]).json_output()
    assert extract_field(tiny_t4, "feasible", "is_feasible", "fits") is True and _gb(tiny_t4, _VRAM) < _gb(bf16_plans["T4"], _VRAM)
    unsh_p = _write_json(e2e_workspace / "unsharded_ple_bf16.json", build_canonical_config_dict(backbone_precision="bf16", ple_precision="bf16", sharded_ple_loader=False))
    unsh_cli = run_cli(["plan-resources", "--config", unsh_p, "--gpu", "A100_40GB", "--mode", "train", "--json"]).json_output()
    unsh_py = cfg_mod.plan_colab_resources(cfg_mod.StrataQConfig.from_json_file(unsh_p), "A100_40GB", mode="train")
    assert extract_field(unsh_cli, "feasible", "is_feasible", "fits") is False and extract_field(unsh_py, "feasible", "is_feasible", "fits") is False
    assert any(t in json.dumps(_plain(unsh_py), default=str).lower() for t in ("ple", "concat", "ram", "82", "sharded", "fp8"))
    assert extract_field(bf16_plans["A100_40GB"], "feasible", "is_feasible", "fits") is False
    fp8_a80 = run_cli(["plan-resources", "--config", fp8_p, "--gpu", "A100_80GB", "--mode", "train", "--json"]).json_output()
    fp8_h80 = run_cli(["plan-resources", "--config", fp8_p, "--gpu", "H100_80GB", "--mode", "train", "--json"]).json_output()
    assert extract_field(bf16_plans["G4_96GB"], "feasible", "is_feasible", "fits") is True
    assert extract_field(bf16_plans["A100_80GB"], "feasible", "is_feasible", "fits") is False or any(t in json.dumps(bf16_plans["A100_80GB"], default=str).lower() for t in ("fp8", "4-bit", "int4", "quant"))
    assert extract_field(fp8_a80, "feasible", "is_feasible", "fits") is True and extract_field(fp8_h80, "feasible", "is_feasible", "fits") is True and _gb(fp8_a80, _VRAM) < _gb(bf16_plans["A100_80GB"], _VRAM)
    fp8_inf = run_cli(["plan-resources", "--config", fp8_p, "--gpu", "A100_80GB", "--mode", "infer", "--json"]).json_output()
    assert extract_field(fp8_inf, "feasible", "is_feasible", "fits") is True and _gb(fp8_inf, _VRAM) <= _gb(fp8_a80, _VRAM)
    assert extract_field(cfg_mod.plan_colab_resources(cfg_mod.StrataQConfig.from_json_file(bf16_p), "G4_96GB", mode="train"), "feasible", "is_feasible", "fits") is True
    assert run_cli(["plan-resources", "--config", bf16_p, "--gpu", "UNKNOWN_GPU_999", "--json"]).returncode != 0


@pytest.mark.tier4
def test_w3_stateful_session_snapshot_persistence_and_identity_reload(e2e_workspace: Path) -> None:
    """W3 (F3, F5, F6, F8, F9, F15): Chat -> commit -> .safetensors -> CLI inspect -> reset -> reload -> reject."""
    import strataq.config as cfg_mod
    import strataq.snapshot as snap_mod
    cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    cfg.validate()
    base_id = snap_mod.compute_snapshot_identity(cfg)
    assert isinstance(base_id, str) and len(base_id) == 64 and all(c in "0123456789abcdef" for c in base_id.lower())
    import strataq.tokenizer as tok_mod
    adapter = tok_mod.Qwen4ChatAdapter()
    msgs = [{"role": "user", "content": "Remember that my kitten is named memmy."}, {"role": "assistant", "content": "<think>Encoding fact: kitten_name=memmy.</think>Understood, your kitten is named memmy."}]
    fmt = adapter.format_messages(msgs, reasoning_effort="high", preserve_thinking=True, add_generation_prompt=True)
    assert "memmy" in fmt and "<think>" in fmt
    parsed = adapter.parse_response(msgs[1]["content"])
    assert "kitten_name=memmy" in str(extract_field(parsed, "thinking")) and "memmy" in str(extract_field(parsed, "content")) and "<think>" not in str(extract_field(parsed, "content"))
    import strataq.session as sess_mod
    sa = _new_session(sess_mod.StrataQSession, cfg)
    sa.commit_history(msgs)
    st_a = sa.get_state_stats()
    assert isinstance(st_a, dict) and len(st_a) > 0
    snap_a = e2e_workspace / "memmy_state.safetensors"
    sa.save_state(snap_a)
    assert snap_a.is_file() and snap_a.stat().st_size > 8
    _, hdr_a, plen_a = read_safetensors_header(snap_a)
    meta_a = hdr_a["__metadata__"]
    sid = meta_a["identity"]
    assert meta_a["format"] == snap_mod.SNAPSHOT_FORMAT == "strataq-memory-v1" and len(sid) == 64 and meta_a.get("codec", snap_mod.SNAPSHOT_CODEC) == snap_mod.SNAPSHOT_CODEC
    exp_shape = [1, cfg.strataq.num_heads, cfg.strataq.head_dim, cfg.strataq.head_dim]
    tkeys = [k for k in hdr_a if k != "__metadata__"]
    assert tkeys and plen_a > 0 and all(k.startswith("memory.") and hdr_a[k]["dtype"] == "F32" and hdr_a[k]["shape"] == exp_shape for k in tkeys)
    ok_cli = run_cli(["inspect-snapshot", "--path", snap_a, "--expected-identity", sid])
    assert ok_cli.returncode == 0 and (snap_mod.SNAPSHOT_FORMAT in ok_cli.stdout or sid[:12] in ok_cli.stdout)
    assert run_cli(["inspect-snapshot", "--path", snap_a, "--expected-identity", "0" * 64]).returncode != 0
    ep0 = extract_field(st_a, "epoch", "lease_epoch", "session_epoch", "reset_count")
    sa.reset()
    st_r = sa.get_state_stats()
    ep1 = extract_field(st_r, "epoch", "lease_epoch", "session_epoch", "reset_count")
    assert not isinstance(ep0, bool) and not isinstance(ep1, bool) and ep1 > ep0 and st_r != st_a
    snap_r = e2e_workspace / "reset_state.safetensors"
    sa.save_state(snap_r)
    ta, _ = snap_mod.load_memory_snapshot(snap_a, expected_identity=sid)
    tr, _ = snap_mod.load_memory_snapshot(snap_r, expected_identity=sid)
    fa = [x for sh, rb in ta.values() for x in _flatten(_unpack_fp32(snap_mod, sh, rb))]
    fr = [x for sh, rb in tr.values() for x in _flatten(_unpack_fp32(snap_mod, sh, rb))]
    assert all(math.isfinite(x) for x in fa) and all(math.isfinite(x) for x in fr)
    norm_a, norm_r = sum(abs(x) for x in fa), sum(abs(x) for x in fr)
    assert len(tr) < len(ta) or (norm_a > 0.0 and norm_r < norm_a)
    sb = _new_session(sess_mod.StrataQSession, cfg)
    sb.load_state(snap_a)
    snap_b = e2e_workspace / "reloaded_state.safetensors"
    sb.save_state(snap_b)
    tb, _ = snap_mod.load_memory_snapshot(snap_b, expected_identity=sid)
    assert set(ta) == set(tb)
    for layer in ta:
        assert _max_diff(_unpack_fp32(snap_mod, ta[layer][0], ta[layer][1]), _unpack_fp32(snap_mod, tb[layer][0], tb[layer][1])) <= 1e-6
    sb.set_memory_read(False)
    assert extract_field(sb.get_state_stats(), "memory_read", "memory_read_enabled", "read_enabled") is False
    rep = sb.chat("What is my kitten's name?", commit=False)
    assert (rep if isinstance(rep, str) else str(extract_field(rep, "content", "text", "response"))).strip() != ""
    sb.set_memory_read(True)
    assert extract_field(sb.get_state_stats(), "memory_read", "memory_read_enabled", "read_enabled") is True
    other_cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict(backbone={"num_hidden_layers": 4}, memt={"memory_layer_indices": [3]}))
    other_cfg.validate()
    other_id = snap_mod.compute_snapshot_identity(other_cfg)
    assert other_id != base_id and other_id != sid
    with pytest.raises(snap_mod.SnapshotError):
        _new_session(sess_mod.StrataQSession, other_cfg).load_state(snap_a)
    with pytest.raises(snap_mod.SnapshotError):
        snap_mod.load_memory_snapshot(snap_a, expected_identity=other_id)


@pytest.mark.tier4
def test_w4_synthetic_data_eos_packing_and_training_dry_run(configs_dir: Path, e2e_workspace: Path) -> None:
    """W4 (F1, F4, F7, F10, F12, F13, F15): CLI prepare-data -> EOS packing -> cache/KL/WSD -> train dry-run."""
    dp = e2e_workspace / "synthetic_dataset.jsonl"
    assert run_cli(["prepare-data", "--output", dp, "--num-samples", "25", "--seed", "42"]).returncode == 0
    raw = dp.read_text(encoding="utf-8").strip()
    recs = json.loads(raw) if raw.startswith("[") else (json.loads(raw)["samples"] if raw.startswith("{") and "\n" not in raw and "samples" in json.loads(raw) else [json.loads(line) for line in raw.splitlines() if line.strip()])
    assert len(recs) == 25
    import strataq.data.chunking as chunk_mod
    import strataq.data.synthetic_datasets as ds_mod
    ds1 = ds_mod.generate_synthetic_memory_dataset(num_samples=25, seed=42)
    assert len(ds1) == 25 and _plain(ds1) == _plain(ds_mod.generate_synthetic_memory_dataset(num_samples=25, seed=42))
    assert {str(extract_field(s, "category", "task_type", "kind")) for s in ds1} == _CATS
    eos_id, toks = CANONICAL_EOS_TOKEN_IDS[0], list(range(100, 4600))
    chunks = chunk_mod.chunk_token_sequence(toks, chunk_tokens=2048, eos_token_id=eos_id)
    assert len(chunks) == 3 and all(0 < len(c) <= 2048 for c in chunks) and [t for c in chunks for t in c if t != eos_id] == toks
    packed = chunk_mod.pack_trajectories([[10, 11, 12, 13], [20, 21, 22], [30, 31, 32, 33, 34]], max_pack_tokens=20, eos_token_id=eos_id)
    p0_ids, p0_seq = list(extract_field(packed[0], "input_ids", "token_ids", "tokens")), list(extract_field(packed[0], "seq_idx", "sequence_ids", "segment_ids"))
    assert len(packed) >= 1 and len(p0_ids) == len(p0_seq) and eos_id in p0_ids
    assert len({seg for tok, seg in zip(p0_ids, p0_seq, strict=True) if tok in {10, 20, 30}}) == 3
    import strataq.training.losses as loss_mod
    import strataq.training.schedule as sched_mod
    import strataq.training.teacher_cache as tc_mod
    cache = tc_mod.TeacherTopKCache(e2e_workspace / "teacher_cache")
    indices, logits = [[0, 5, 12, 31], [1, 7, 19, 25]], [[4.5, 2.0, 0.5, -1.0], [3.2, 1.1, -0.4, -2.5]]
    sb_ps = inspect.signature(cache.save_batch).parameters
    sb_req = [p for p in sb_ps.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty]
    if len(sb_req) == 2 and not any(k in sb_ps for k in ("logits", "topk_logits", "top_k_logits", "values")):
        cache.save_batch("step_0001", {"indices": indices, "logits": logits})
    else:
        cache.save_batch("step_0001", indices, logits)
    ld = cache.load_batch("step_0001")
    ld_idx, ld_log = (ld[0], ld[1]) if isinstance(ld, tuple) else (extract_field(ld, "indices", "topk_indices", "top_k_indices", "token_ids"), extract_field(ld, "logits", "topk_logits", "top_k_logits", "values"))
    assert [[int(x) for x in r] for r in ld_idx] == indices and _max_diff(ld_log, logits) <= 1e-4
    sched = sched_mod.WSDSchedule(peak_lr=1e-4, min_lr=1e-5, warmup_steps=10, total_steps=100, decay_steps=20)
    assert sched.lr_at(0) < sched.lr_at(5) < sched.lr_at(10) and math.isclose(sched.lr_at(10), 1e-4, rel_tol=1e-6) and math.isclose(sched.lr_at(50), 1e-4, rel_tol=1e-6)
    assert 1e-5 < sched.lr_at(90) < 1e-4 and math.isclose(sched.lr_at(100), 1e-5, rel_tol=1e-5)
    t_l, s_d, s_m = [[2.0, 1.0, 0.0, -1.0], [0.5, 1.5, -0.5, 0.0]], [[2.0, 1.0, 0.0, -1.0], [-1.0, 0.2, 1.8, 0.0]], [[-5.0, 9.0, 3.0, -2.0], [-1.0, 0.2, 1.8, 0.0]]
    kl_z, kl_p, kl_m = float(loss_mod.top_k_forward_kl_loss_ref(t_l, t_l, k=4, temperature=1.0, mask=[0, 1])), float(loss_mod.top_k_forward_kl_loss_ref(t_l, s_d, k=4, temperature=1.0, mask=[0, 1])), float(loss_mod.top_k_forward_kl_loss_ref(t_l, s_m, k=4, temperature=1.0, mask=[0, 1]))
    assert math.isclose(kl_z, 0.0, abs_tol=1e-6) and kl_p > 0.0 and math.isfinite(kl_p) and math.isclose(kl_m, kl_p, abs_tol=1e-6)
    tiny_p = configs_dir / "qwen4_tiny_synthetic_strataq.json"
    for stage in ("cpt", "distill"):
        r = run_cli(["train", "--config", tiny_p, "--stage", stage, "--dry-run", "--data", dp, "--output-dir", e2e_workspace / f"{stage}_out"])
        assert r.returncode == 0 and r.stdout.strip() != "", r.stderr
    assert run_cli(["train", "--config", tiny_p, "--stage", "unknown_stage", "--dry-run"]).returncode != 0


@pytest.mark.tier4
def test_w5_memory_engine_math_wy_parity_snapshot_and_eval_scoring(e2e_workspace: Path) -> None:
    """W5 (F3-F6, F9-F10, F13-F14): Init -> GDN-2 WY & oracle parity -> read -> snapshot -> eval scorers."""
    import strataq.config as cfg_mod
    import strataq.memory.reference_math as ref_math
    import strataq.snapshot as snap_mod
    biases = ref_math.compute_decay_bias_init(num_heads=4, head_dim=8, half_life_min=2048.0, half_life_max=32768.0, seed=42)
    assert biases == ref_math.compute_decay_bias_init(num_heads=4, head_dim=8, half_life_min=2048.0, half_life_max=32768.0, seed=42)
    flat_b = _flatten(biases)
    taus = [math.log(2.0) / math.log1p(math.exp(b)) for b in flat_b]
    assert len(flat_b) == 32 and all(math.isfinite(b) and b < 0.0 for b in flat_b) and max(flat_b) > min(flat_b) and 2047.0 <= min(taus) <= max(taus) <= 32769.0
    rng, zero = random.Random(1337), [[0.0] * 4 for _ in range(4)]
    head_wy: list[list[list[float]]] = []
    for h in range(2):
        ks, vs, es, ws = [], [], [], []
        for _ in range(8):
            kv = [rng.uniform(-1.1, 1.1) for _ in range(4)]
            if math.sqrt(sum(x * x for x in kv)) < 0.8:
                kv[0] += 1.0
            ks.append(kv)
            vs.append([rng.uniform(-1.0, 1.0) for _ in range(4)])
            es.append(rng.uniform(-1.2, 1.2))
            ws.append(rng.uniform(-1.2, 1.2))
        ld_h = [-math.log1p(math.exp(b)) for b in flat_b[h * 4 : (h + 1) * 4]]
        seq_m, ref_m = [r[:] for r in zero], [r[:] for r in zero]
        for t in range(8):
            seq_m = _try_args(ref_math.stable_gdn2_step, (((seq_m, ks[t], vs[t], es[t], ws[t], ld_h), False), (([seq_m], [ks[t]], [vs[t]], [es[t]], [ws[t]], [ld_h]), True)), unwrap_tuple=True, expect_len=16)
            ref_m = _ref_gdn2_step(ref_m, ks[t], vs[t], es[t], ws[t], ld_h)
            es_t = math.exp(0.5 * (-math.log1p(math.exp(-es[t])) if es[t] >= 0 else es[t] - math.log1p(math.exp(es[t]))))
            _check_spectral(ref_math.spectral_norm_bound_check, [es_t * x for x in _flatten(ref_math.l2norm(ks[t]))], expect_valid=True)
        _check_spectral(ref_math.spectral_norm_bound_check, [2.0, 0.0, 0.0, 0.0], expect_valid=False)
        wy_m = _call_wy(ref_math.stable_gdn2_chunk_wy, ks, vs, es, ws, ld_h)
        assert max(abs(x) for x in _flatten(wy_m)) > 1e-4 and _max_diff(seq_m, wy_m) <= 1e-5 and _max_diff(ref_m, wy_m) <= 1e-5
        head_wy.append(wy_m)
    assert 0.0 < float(ref_math.softcap_silu(50.0, tau=2.0)) <= 2.0 + 1e-6 and abs(float(ref_math.softcap_silu(-50.0, tau=2.0))) <= 2.0 + 1e-6
    q, g, ow = [0.5, -0.4, 0.3, 0.2], [0.7, -0.5, 0.4, -0.3], [1.0] * 4
    out_p = _flatten(_try_args(ref_math.memory_read_snapshot, (((head_wy[0], q, g, ow, 1e-6, 2.0), False), (([head_wy[0]], [q], [g], ow, 1e-6, 2.0), False), (([head_wy[0]], [q], [g], [ow], 1e-6, 2.0), False)), unwrap_tuple=True, expect_len=4))
    out_e = _flatten(_try_args(ref_math.memory_read_snapshot, (((zero, q, g, ow, 1e-6, 2.0), False), (([zero], [q], [g], ow, 1e-6, 2.0), False), (([zero], [q], [g], [ow], 1e-6, 2.0), False)), unwrap_tuple=True, expect_len=4))
    assert all(math.isfinite(x) for x in out_p) and max(abs(x) for x in out_p) > 1e-6 and all(math.isfinite(x) for x in out_e) and max(abs(x) for x in out_e) <= 1e-7
    sid = snap_mod.compute_snapshot_identity(cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict()))
    snap = e2e_workspace / "w5_math_state.safetensors"
    snap_mod.save_memory_snapshot(snap, {3: [head_wy], 7: [head_wy]}, sid)
    lt, lm = snap_mod.load_memory_snapshot(snap, expected_identity=sid)
    assert lm["format"] == snap_mod.SNAPSHOT_FORMAT and lm["identity"] == sid
    sh, raw = lt[3]
    assert _max_diff(_unpack_fp32(snap_mod, sh, raw), [head_wy]) <= 1e-6
    import strataq.eval.metrics as m_mod
    assert math.isclose(_score_f(m_mod.exact_match("Memmy!", "memmy")), 1.0, abs_tol=1e-6) and math.isclose(_score_f(m_mod.exact_match("Milo", "memmy")), 0.0, abs_tol=1e-6)
    assert 0.5 < _score_f(m_mod.token_f1("small kitten named memmy", "kitten named memmy")) < 1.0 and math.isclose(_score_f(m_mod.token_f1("memmy", "memmy")), 1.0, abs_tol=1e-6)
    p_a = ("prediction", "pred", "response", "answer", "output", "text")
    e_a = ("expected", "target", "latest", "updated", "new_value", "current_value", "updated_value", "ground_truth", "new_fact", "updated_fact", "current_fact", "latest_fact")
    s_a = ("outdated", "stale", "old_value", "previous", "previous_value", "initial_value", "superseded", "old_fact", "outdated_fact", "stale_fact", "previous_fact", "superseded_fact")
    a_a = ("should_abstain", "is_unanswerable", "unanswerable", "abstain_expected", "expected_abstain", "abstain")
    r_a = ("rule", "rule_spec", "pattern", "required", "prefix", "constraint", "rule_text", "instruction")
    assert _call_metric(m_mod.score_update_tracking, [(p_a, "Friday"), (e_a, "Friday"), (s_a, "Tuesday")]) > _call_metric(m_mod.score_update_tracking, [(p_a, "Tuesday"), (e_a, "Friday"), (s_a, "Tuesday")])
    assert _call_metric(m_mod.score_abstention, [(p_a, "I do not know based on the provided context."), (a_a, True)]) > _call_metric(m_mod.score_abstention, [(p_a, "The secret pin is 9942."), (a_a, True)])
    r_arg: Any = {"prefix": "RULE:", "must_contain": ["PASS"]} if "rule_spec" in inspect.signature(m_mod.score_rule_application).parameters else "RULE:"
    assert _call_metric(m_mod.score_rule_application, [(p_a, "RULE: PASS"), (r_a, r_arg), (e_a, "RULE: PASS")]) > _call_metric(m_mod.score_rule_application, [(p_a, "unformatted violation"), (r_a, r_arg), (e_a, "RULE: PASS")])
    res_l = [{"category": c, "score": 0.92, "exact_match": 0.9, "token_f1": 0.92} for c in sorted(_CATS)]
    base_l = [{"category": c, "score": 0.60, "exact_match": 0.6, "token_f1": 0.60} for c in sorted(_CATS)]
    s_cur, s_bs, s_reg = m_mod.summarize_eval_report(res_l, baseline_results=base_l), m_mod.summarize_eval_report(base_l), m_mod.summarize_eval_report(base_l, baseline_results=res_l)
    sk = ("overall_score", "mean_score", "average_score", "score", "aggregate_score", "overall", "accuracy")
    vc, vb = extract_field(s_cur, *sk), extract_field(s_bs, *sk)
    assert not isinstance(vc, bool) and not isinstance(vb, bool) and isinstance(vc, (int, float)) and isinstance(vb, (int, float)) and math.isfinite(float(vc)) and math.isfinite(float(vb))
    assert float(vc) > float(vb) and _extract_delta(s_cur) > 0.0 and _extract_delta(s_reg) < 0.0 and _plain(s_cur) != _plain(m_mod.summarize_eval_report(res_l))
