"""Tier 4 E2E real-world application workflows W6-W10: Serving, Colab ops & release readiness."""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import importlib
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import types
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_MEMORY_LAYERS,
    CANONICAL_MEMT_PARAMS,
    CANONICAL_STATE_BYTES_FP32,
    COLAB_NOTEBOOK_MIME_TYPE,
    COLAB_NOTEBOOKS_FOLDER_ID,
    DRIVE_FOLDER_ID,
    SRC_DIR,
    RuntimeHookRecorder,
    build_canonical_config_dict,
    build_sample_benchmark_report_dict,
    extract_field,
    require_torch,
    run_cli,
)

_NBS = ("00_infra_benchmark.ipynb", "01_verify_and_smoke_test.ipynb", "02_train_strataq_qwen4.ipynb", "03_eval_strataq_qwen4.ipynb")
_SUBS = ("validate-config", "plan-resources", "prepare-data", "train", "eval", "inspect-snapshot", "analyze-benchmark", "build-notebooks", "sync-drive")
_M2A = ("google-colab-cli", "colaboratory", "colaboratory.googleapis.com", "serverUrl", "300", "create_runtime", "delete_runtime", "unassign")
_VALID_K = ("valid", "is_valid", "ok", "passed", "all_valid", "supported", "is_supported", "compatible", "is_compatible")
_ERR_K = ("errors", "missing", "missing_files", "failed_checks", "failures", "issues")


@contextlib.contextmanager
def _scoped_env(updates: Mapping[str, str]) -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in updates}
    try:
        os.environ.update(updates)
        yield
    finally:
        for k, old in prev.items():
            os.environ.pop(k, None) if old is None else os.environ.__setitem__(k, old)


def _src_env() -> dict[str, str]:
    src = str(SRC_DIR)
    return {"PYTHONPATH": os.pathsep.join([src, *[p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != src]])}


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


def _strip_echoed_cfg(obj: Any, cfg_plains: Sequence[Any]) -> Any:
    if isinstance(obj, Mapping):
        return None if any(isinstance(cp, Mapping) and (obj == cp or (len(obj) >= max(4, (len(cp) + 1) // 2) and all(k in cp and cp[k] == v for k, v in obj.items()))) for cp in cfg_plains) else ({k: sv for k, v in obj.items() if (sv := _strip_echoed_cfg(v, cfg_plains)) is not None} or None)
    return ([sv for x in obj if (sv := _strip_echoed_cfg(x, cfg_plains)) is not None] or None) if isinstance(obj, list) else obj


def _resolved_path(res: Any) -> str:
    text = str(res) if isinstance(res, (Path, str)) else str(extract_field(res, "path", "tokenizer_path", "source", "source_path", "dir", "directory"))
    assert text.strip() != "", f"Resolved tokenizer path is empty: {res!r}"
    return text


def _has_kv(obj: Any, key: str, val: Any) -> bool:
    if isinstance(obj, Mapping):
        return obj.get(key) == val or any(_has_kv(v, key, val) for v in obj.values())
    return isinstance(obj, list) and any(_has_kv(x, key, val) for x in obj)


def _assert_m2a_doc(doc_path: Path) -> str:
    assert doc_path.is_file(), f"Missing Method 2A handoff doc: {doc_path}"
    text = doc_path.read_text(encoding="utf-8")
    low = text.lower()
    for tok in _M2A:
        assert (tok in text) if tok == "serverUrl" else (tok.lower() in low), f"{doc_path} missing Method 2A marker {tok!r}"
    assert re.search(r"colaboratory(?!\.googleapis\.com)", low) is not None, f"{doc_path} missing standalone 'colaboratory' OAuth scope"
    return text


def _walk_exec(stmts: list[ast.stmt]) -> Iterator[ast.AST]:
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if not isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield cur
            stack.extend(ast.iter_child_nodes(cur))


def _nb_ast_ok(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and isinstance(nb.get("cells"), list) and nb["cells"]
    srcs, has_flush, has_unassign = [], False, False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        raw = cell.get("source", "")
        src = "".join(raw) if isinstance(raw, list) else str(raw)
        srcs.append(src)
        for node in ast.walk(ast.parse(src, filename=str(nb_path))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"flush_and_unmount", "flush_drive"}:
                has_flush = True
            if isinstance(node, ast.Try) and node.finalbody:
                for sub in _walk_exec(node.finalbody):
                    if isinstance(sub, ast.Call) and ((isinstance(sub.func, ast.Attribute) and "unassign" in sub.func.attr) or (isinstance(sub.func, ast.Name) and "unassign" in sub.func.id)):
                        has_unassign = True
    assert has_flush and has_unassign, f"{nb_path.name} missing AST flush_and_unmount or finally: runtime.unassign()"
    return "\n".join(srcs)


def _fake_gdrive_env(ws: Path) -> tuple[Path, Path, dict[str, str]]:
    bdir, log = ws / "fake_bin", ws / "fake_gdrive_calls.jsonl"
    bdir.mkdir(parents=True, exist_ok=True)
    script = bdir / "gdrive"
    script.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "lp = os.environ.get('FAKE_GDRIVE_LOG')\n"
        "if lp:\n    with open(lp, 'a', encoding='utf-8') as fh:\n        fh.write(json.dumps({'argv': sys.argv[1:]}) + '\\n')\n"
        "fail = os.environ.get('FAKE_GDRIVE_FAIL', '')\n"
        "if fail:\n    sys.stderr.write(f'HTTP {fail} Forbidden: insufficientFilePermissions\\n')\n    raise SystemExit(1)\n"
        "print(json.dumps({'id': 'offline-drive-id', 'name': 'offline-folder', 'mimeType': 'application/vnd.google-apps.folder', 'files': [], 'capabilities': {'canAddChildren': True, 'canEdit': True, 'canListChildren': True}, 'ok': True}))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    safe = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and "antigravity" not in p.lower() and not (Path(p) / "gdrive").exists()]
    return script, log, {"PATH": os.pathsep.join([str(bdir), *safe]), "GDRIVE_BIN": str(script), "FAKE_GDRIVE_LOG": str(log)}


def _reap_pid(pid: int | None, timeout: float = 3.0) -> None:
    if pid is None or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return
    if pid in {os.getpid(), os.getppid()}:
        raise AssertionError(f"Refusing to kill current/parent pytest PID {pid}")

    def _alive() -> bool:
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    if _alive():
        for sig in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                if (pgid := os.getpgid(pid)) > 0 and pgid != os.getpgrp():
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(pgid, sig)
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)
            end = time.monotonic() + (timeout if sig == signal.SIGTERM else 1.5)
            while time.monotonic() < end and _alive():
                time.sleep(0.05)
            if not _alive():
                break
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _stalled_copy(status: Any) -> Any:
    upd = (("state", "stalled"), ("status", "stalled"), ("stalled", True), ("is_stalled", True), ("running", False), ("is_running", False), ("alive", False), ("is_alive", False), ("done", True), ("is_terminal", True))
    if isinstance(status, Mapping):
        return {**status, **{k: v for k, v in upd if k in status}, "state": "stalled", "stalled": True, "running": False, "is_alive": False}
    if dataclasses.is_dataclass(status) and not isinstance(status, type):
        upd_kw = {k: v for k, v in upd if k in {f.name for f in dataclasses.fields(status) if f.init}}
        assert upd_kw, f"Unsupported AsyncJobStatus dataclass: {type(status).__name__}"
        return dataclasses.replace(status, **upd_kw)
    cp, changed, miss = copy.copy(status), 0, object()
    for k, v in upd:
        if getattr(cp, k, miss) is not miss:
            with contextlib.suppress(AttributeError, TypeError):
                setattr(cp, k, v)
                changed += 1
    assert changed > 0, f"Unsupported AsyncJobStatus type: {type(status).__name__}"
    return cp


def _call_cfg(fn: Any, cfg: Any, *, allow_zero_arg: bool = True) -> Any:
    def _cfg_nm(n: str) -> bool:
        return (lo := n.lower()) in {"config", "cfg", "backbone", "strataq", "memt"} or lo.endswith(("_config", "_cfg"))
    cands: list[Any] = [cfg] + ([cfg[k] for k in ("backbone", "strataq", "memt") if isinstance(cfg.get(k), Mapping)] if isinstance(cfg, Mapping) else [s for a in ("backbone", "strataq", "memt") if (s := getattr(cfg, a, None)) is not None]) + ([cfg.to_dict()] if not isinstance(cfg, Mapping) and callable(getattr(cfg, "to_dict", None)) else [])
    if isinstance(fn, type) and dataclasses.is_dataclass(fn):
        init_f = [f for f in dataclasses.fields(fn) if f.init]
        req_f = [f for f in init_f if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        if (cfg_f := next((f for f in init_f if _cfg_nm(f.name)), None)) is not None and all(f.name == cfg_f.name for f in req_f):
            sk = "backbone" if "backbone" in cfg_f.name.lower() else ("strataq" if cfg_f.name.lower() in ("strataq", "memt") else None)
            sv = (cfg.get(sk) if isinstance(cfg, Mapping) else getattr(cfg, sk, None)) if sk else None
            for cand in ([sv, *[c for c in cands if c is not sv]] if sv is not None else cands):
                with contextlib.suppress(TypeError, AttributeError):
                    return fn(**{cfg_f.name: cand})
        if allow_zero_arg and not req_f:
            return fn()
        raise TypeError(f"Could not bind config for dataclass {fn!r}")
    ps = list(inspect.signature(fn).parameters.values())
    has_va, pos_p = any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in ps), [p for p in ps if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    req_p = [p for p in ps if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    if allow_zero_arg and not req_p and ((not pos_p and not has_va) or (isinstance(fn, type) and (not pos_p or not _cfg_nm(pos_p[0].name)))):
        return fn()
    last: Exception | None = None
    for cand in cands:
        try:
            return fn(**{req_p[0].name: cand}) if (not pos_p and not has_va and len(req_p) == 1) else fn(cand)
        except (TypeError, AttributeError) as exc:
            last = exc
    if allow_zero_arg and not req_p:
        return fn()
    raise TypeError(f"Could not bind config for {fn!r}") from last


def _assert_valid_result(res: Any, *, allow_none: bool = True, allow_contract: bool = False) -> None:
    if res is None or isinstance(res, bool):
        assert allow_none if res is None else (res is True)
        return
    if isinstance(res, tuple) and len(res) >= 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in res):
        assert res >= (1, 0)
        return
    if isinstance(res, (list, tuple)):
        assert len(res) == 0
        return
    pl = _plain(res)
    assert isinstance(pl, Mapping) and len(pl) > 0, f"Expected non-empty valid result, got {res!r}"
    flags, errs, st = [pl[k] for k in _VALID_K if k in pl], [pl[k] for k in _ERR_K if k in pl], str(pl.get("status", "")).lower()
    assert all(f is True for f in flags) and st not in {"fail", "failed", "error", "invalid", "unsupported", "rejected"} and (not all(isinstance(v, bool) for v in pl.values()) or all(pl.values()))
    assert all(v is None or v == "" or (isinstance(v, (list, tuple, dict, set)) and len(v) == 0) for v in errs)
    pos_sig = bool(flags) or any(v is not None for v in errs) or st in {"ok", "pass", "passed", "valid", "success"} or (all(isinstance(v, bool) for v in pl.values()) and all(pl.values()))
    assert pos_sig or (allow_contract and any(t in json.dumps(pl, default=str).lower() for t in ("qkv_proj", "o_proj", "alt_stream", "qwen4_exp"))), f"Expected positive signal in {res!r}"


def _assert_invalid_result(res: Any) -> None:
    if isinstance(res, tuple) and len(res) >= 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in res):
        raise AssertionError(f"Expected invalid result, got version tuple {res!r}")
    if isinstance(res, (bool, list, tuple)):
        assert res is False if isinstance(res, bool) else len(res) > 0
        return
    pl = _plain(res)
    assert isinstance(pl, Mapping) and len(pl) > 0, f"Expected invalid result, got {res!r}"
    st = str(pl.get("status", "")).lower()
    assert not any(pl.get(k) is True for k in _VALID_K) and st not in {"ok", "pass", "passed", "valid", "success"}, f"Unexpected positive indicator in {res!r}"
    bad_f, bad_s = any(pl.get(k) is False for k in _VALID_K), st in {"fail", "failed", "error", "invalid", "unsupported", "rejected"}
    has_e = any((isinstance(pl[k], (list, tuple, dict, set)) and len(pl[k]) > 0) or (isinstance(pl[k], str) and bool(pl[k].strip())) for k in _ERR_K if k in pl)
    assert bad_f or has_e or bad_s or (all(isinstance(v, bool) for v in pl.values()) and any(v is False for v in pl.values())), f"Expected failure indicator in {res!r}"


def _find_weight_source(obj: Any) -> tuple[str, bool]:
    sk = ("base_weights_source", "weights_source", "model_weights_source", "model_source", "backbone_source", "primary_weights_source", "base_weights", "model_weights", "weights")
    sub_k, nest = ("source", "channel", "provider", "backend", "location", "primary", "method"), ("recommendation", "storage_plan", "placement", "storage_split", "plan", "strategy")
    if isinstance(obj, Mapping):
        fb_v: str | None = None
        for k in sk:
            if (v := obj.get(k)) is not None and not isinstance(v, (bool, int, float)):
                if isinstance(v, Mapping) and (sub := next((sv for ck in sub_k if isinstance((sv := v.get(ck)), str) and sv.strip()), None)) is not None:
                    return sub.lower(), True
                if isinstance(v, (Mapping, list)):
                    fb_v = fb_v or json.dumps(v, default=str).lower()
                elif str(v).strip():
                    return str(v).lower(), True
        for sub in [obj[nk] for nk in nest if isinstance(obj.get(nk), Mapping)] + [v for k, v in obj.items() if k not in nest and isinstance(v, Mapping)]:
            if (res := _find_weight_source(sub))[1]:
                return res
        return (fb_v, False) if fb_v is not None else (json.dumps(obj, default=str).lower(), False)
    return json.dumps(obj, default=str).lower(), False


def _check_handoff_kit(hr: Any, repo_root: Path, empty_dir: Path) -> None:
    kit = hr.validate_handoff_kit(repo_root)
    assert isinstance(kit, dict)
    _assert_valid_result(kit, allow_none=False)
    empty_dir.mkdir(exist_ok=True)
    try:
        bk = hr.validate_handoff_kit(empty_dir)
    except (FileNotFoundError, ValueError, RuntimeError):
        return
    _assert_invalid_result(bk)


def _verify_sglang_contract(mod: Any, bf16_cfg: Any, fp8_cfg: Any, bad_cfg: Any, cfg_err: type[BaseException] = ValueError) -> None:
    def _has_p(fn: Any) -> bool:
        with contextlib.suppress(TypeError, ValueError):
            return bool(inspect.signature(fn).parameters)
        return False
    rej = (ValueError, RuntimeError, cfg_err, *(v for v in vars(mod).values() if isinstance(v, type) and issubclass(v, Exception) and not issubclass(v, (AssertionError, TypeError)) and getattr(v, "__module__", None) == mod.__name__))
    pub = {k: v for k, v in vars(mod).items() if not k.startswith("_") and callable(v) and getattr(v, "__module__", None) == mod.__name__ and not (isinstance(v, type) and issubclass(v, BaseException))}
    fns = {k: v for k, v in pub.items() if not isinstance(v, type)}
    ver_fn = next((m[n] for m in (fns, pub) for n in ("validate_sglang_version", "check_sglang_version", "is_supported_sglang_version", "validate_version") if n in m), next((f for m in (fns, pub) for n, f in m.items() if "version" in n.lower() and _has_p(f)), None))
    nv = [{k: v for k, v in m.items() if v is not ver_fn and "version" not in k.lower()} for m in (fns, pub)]
    val_n, get_n = ("validate_sglang_config", "validate_qwen4_exp_config", "validate_qwen4_config", "validate_serving_config", "validate_sglang_contract", "validate_config", "check_sglang_config", "check_config"), ("build_serving_contract", "get_sglang_contract", "build_hook_spec")
    c_fn = next((f for g in ((m[n] for m in nv for n in val_n if n in m and _has_p(m[n])), (f for m in nv for n, f in m.items() if "config" in n.lower() and _has_p(f)), (f for m in nv for n, f in m.items() if any(t in n.lower() for t in ("valid", "check", "verify")) and _has_p(f)), (m[n] for m in nv for n in get_n if n in m and _has_p(m[n])), (f for m in nv for n, f in m.items() if any(t in n.lower() for t in ("contract", "hook")) and _has_p(f)), (m[n] for m in nv for n in get_n if n in m), (f for m in nv for n, f in m.items() if any(t in n.lower() for t in ("contract", "hook")))) for f in g), None)
    assert ver_fn is not None and c_fn is not None
    for v in ("1.0.0", "1.2.0"):
        _assert_valid_result(ver_fn(v), allow_none=True)
    c_val = any(t in getattr(c_fn, "__name__", "").lower() for t in ("valid", "check", "verify"))
    bf16_c, fp8_c = _call_cfg(c_fn, bf16_cfg), _call_cfg(c_fn, fp8_cfg)
    _assert_valid_result(bf16_c, allow_none=c_val, allow_contract=True)
    _assert_valid_result(fp8_c, allow_none=c_val, allow_contract=True)
    for neg_call in (lambda: ver_fn("0.5.16"), lambda: _call_cfg(c_fn, bad_cfg, allow_zero_arg=False)):
        try:
            neg_res = neg_call()
        except rej:
            continue
        _assert_invalid_result(neg_res)
    td_p = [_plain(bf16_cfg.to_dict())] if callable(getattr(bf16_cfg, "to_dict", None)) else []
    cfg_p = (_plain(bf16_cfg), _plain(bf16_cfg.backbone), _plain(bf16_cfg.strataq), *td_p, *(d[k] for d in td_p if isinstance(d, Mapping) for k in ("backbone", "strataq", "memt") if isinstance(d.get(k), Mapping)))
    corpus = [sv for item in (_plain(bf16_c), *[{k: _plain(v)} for k, v in vars(mod).items() if not k.startswith("_") and not callable(v) and not isinstance(v, types.ModuleType)]) if (sv := _strip_echoed_cfg(item, cfg_p)) is not None]
    for k, f in pub.items():
        if any(t in k.lower() for t in ("hook", "contract", "spec")):
            with contextlib.suppress(TypeError, AttributeError, ImportError, ValueError):
                if (sv := _strip_echoed_cfg(_plain(_call_cfg(f, bf16_cfg)), cfg_p)) is not None:
                    corpus.append(sv)
    blob = json.dumps(corpus, default=str).lower()
    assert all(t in blob for t in ("qkv_proj", "o_proj", "alt_stream")) and all(str(layer) in blob for layer in CANONICAL_MEMORY_LAYERS)


@pytest.mark.tier4
def test_w6_dual_tokenizer_chat_parsing_sglang_contract_and_eval_cli(configs_dir: Path, e2e_workspace: Path) -> None:
    """W6 (F8, F11, F12, F14, F15): Dual-tokenizer compat, chat/tool parsing, SGLang >=1.0 & CLI eval."""
    mdir = e2e_workspace / "qwen4_model"
    (mdir / "tokenizer-compat").mkdir(parents=True)
    (mdir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4Tokenizer"}', encoding="utf-8")
    (mdir / "tokenizer-compat" / "tokenizer_config.json").write_text('{"tokenizer_class": "PreTrainedTokenizerFast"}', encoding="utf-8")
    (mdir / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
    import strataq.tokenizer as tok_mod
    adapter = tok_mod.Qwen4ChatAdapter()
    rfn = getattr(adapter, "resolve_tokenizer_source", None) or getattr(tok_mod, "resolve_tokenizer_source", None)
    assert callable(rfn)
    c_path, r_path = _resolved_path(rfn(mdir, allow_remote_code=False)), _resolved_path(rfn(mdir, allow_remote_code=True))
    assert c_path.rstrip("/").endswith("tokenizer-compat") and not r_path.rstrip("/").endswith("tokenizer-compat") and mdir.name in r_path
    msg = [{"role": "user", "content": "Select optimal Colab GPU SKU."}]
    fmts = {e: adapter.format_messages(msg, reasoning_effort=e, preserve_thinking=True, add_generation_prompt=True) for e in ("xhigh", "high", "low", "off")}
    assert all(isinstance(v, str) and "Select optimal Colab GPU SKU." in v for v in fmts.values())
    assert fmts["off"] != fmts["high"] or fmts["off"] != fmts["xhigh"]
    parsed = adapter.parse_response('<think>Checking VRAM for 35B FP8.</think><tool_call>{"name": "plan_resources", "arguments": {"gpu": "A100_80GB"}}</tool_call>Use A100_80GB with FP8.')
    content = str(extract_field(parsed, "content"))
    tcs = extract_field(parsed, "tool_calls")
    assert "VRAM" in str(extract_field(parsed, "thinking")) and "A100_80GB" in content and "<think>" not in content and len(tcs) >= 1 and "plan_resources" in json.dumps(_plain(tcs), default=str)
    with pytest.raises(ValueError):
        adapter.format_messages(msg, reasoning_effort="ultra_invalid")
    import strataq.config as cfg_mod
    bf16_c = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="bf16"))
    fp8_c = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="fp8", ple_precision="fp8"))
    bad_d = build_canonical_config_dict(backbone={"model_type": "llama"}, backbone_precision="int2")
    try:
        bad_c: Any = cfg_mod.StrataQConfig.from_dict(bad_d)
    except (ValueError, cfg_mod.ConfigValidationError):
        bad_c = types.SimpleNamespace(**(bad_d | {"backbone": types.SimpleNamespace(**bad_d["backbone"]), "strataq": types.SimpleNamespace(**bad_d["strataq"]), "memt": types.SimpleNamespace(**bad_d["strataq"]), "to_dict": lambda: bad_d}))
        with contextlib.suppress(TypeError, ValueError, cfg_mod.ConfigValidationError):
            bad_c = dataclasses.replace(bf16_c, backbone=dataclasses.replace(bf16_c.backbone, model_type="llama"), backbone_precision="int2")
    import strataq.sglang_adapter.qwen4_exp as qwen4_exp
    _verify_sglang_contract(qwen4_exp, bf16_c, fp8_c, bad_c, cfg_mod.ConfigValidationError)
    out_r = e2e_workspace / "w6_eval_report.json"
    assert run_cli(["eval", "--config", configs_dir / "qwen4_tiny_synthetic_strataq.json", "--dry-run", "--output", out_r]).returncode == 0
    payload = json.loads(out_r.read_text(encoding="utf-8"))
    assert isinstance(payload, dict) and len(payload) > 0


@pytest.mark.tier4
def test_w7_transfer_benchmark_analysis_to_storage_split_plan(e2e_workspace: Path) -> None:
    """W7 (F2, F13, F15-F18): HF-fast vs Drive-fast CPU transfer benchmarks -> storage-split plans."""
    da = build_sample_benchmark_report_dict(github_clone=45.0, drive_fuse_cp=70.0, drive_fuse_tar=115.0, drive_api=120.0, hf_xet=450.0, hf_transfer=310.0, drive_flush_latency_s=4.0)
    db = build_sample_benchmark_report_dict(github_clone=40.0, drive_fuse_cp=40.0, drive_fuse_tar=120.0, drive_api=125.0, hf_xet=15.0, hf_transfer=12.0, drive_flush_latency_s=45.0)
    in_a, out_a, in_b, out_b = e2e_workspace / "ba.json", e2e_workspace / "pa.json", e2e_workspace / "bb.json", e2e_workspace / "pb.json"
    in_a.write_text(json.dumps(da, indent=2), encoding="utf-8")
    in_b.write_text(json.dumps(db, indent=2), encoding="utf-8")
    assert run_cli(["analyze-benchmark", "--input", in_a, "--output", out_a]).returncode == 0 and run_cli(["analyze-benchmark", "--input", in_b, "--output", out_b]).returncode == 0
    pa, pb = json.loads(out_a.read_text(encoding="utf-8")), json.loads(out_b.read_text(encoding="utf-8"))
    (sa, _), (sb, fb) = _find_weight_source(pa), _find_weight_source(pb)
    assert ("hf" in sa or "xet" in sa) and "drive" in sb and sa != sb and (not fb or "hf_xet" not in sb)
    ba_s, bb_s = json.dumps(pa, default=str).lower(), json.dumps(pb, default=str).lower()
    assert "github" in ba_s and "drive" in ba_s and "github" in bb_s and "drive" in bb_s and any(t in bb_s for t in ("flush", "api", "latency"))
    import strataq.colab.benchmark as bench_mod
    fd = getattr(bench_mod.TransferBenchmarkReport, "from_dict", None)
    py_a = _plain(bench_mod.recommend_storage_strategy(fd(da) if callable(fd) else bench_mod.TransferBenchmarkReport(**da)))
    py_b = _plain(bench_mod.recommend_storage_strategy(fd(db) if callable(fd) else bench_mod.TransferBenchmarkReport(**db)))
    (psa, _), (psb, pfb) = _find_weight_source(py_a), _find_weight_source(py_b)
    assert ("hf" in psa or "xet" in psa) and "drive" in psb and psa != psb and (not pfb or "hf_xet" not in psb)
    assert run_cli(["analyze-benchmark", "--input", e2e_workspace / "nonexistent.json"]).returncode != 0


@pytest.mark.tier4
def test_w8_double_layer_quota_safe_colab_execution_and_teardown(e2e_workspace: Path) -> None:
    """W8 (F15, F17, F18): Inner controller (5 outcomes) + Option 2 300s-safe async & 4-outcome outer teardown."""
    import strataq.colab.controller as ctrl_mod
    import strataq.colab.headless_runner as hr

    def _inner(name: str, cmd: list[str], *, wall: float = 1.0, stall: float = 1.0, fail_flush: bool = False) -> tuple[Any, RuntimeHookRecorder, Path, float]:
        od = e2e_workspace / name
        od.mkdir()
        rec = RuntimeHookRecorder(fail_on_flush=fail_flush)
        t0, res = time.monotonic(), None
        try:
            res = ctrl_mod.run_quota_safe_job(ctrl_mod.ColabRunConfig(command=cmd, drive_output_dir=od, max_wall_minutes=wall, stall_timeout_minutes=stall, auto_unassign=True, flush_sleep_seconds=0.01), runtime_hooks=rec.as_hooks())
        except RuntimeError:
            if not fail_flush:
                raise
        return res, rec, od, time.monotonic() - t0

    r_ok, rec_ok, d_ok, _ = _inner("in_ok", [sys.executable, "-c", "print('w8_ok', flush=True)"])
    assert int(extract_field(r_ok, "returncode", "exit_code", "return_code")) == 0 and (d_ok / "status.json").is_file() and (d_ok / "DONE.sha256").is_file() and rec_ok.flush_preceded_unassign
    r_cr, rec_cr, _, _ = _inner("in_cr", [sys.executable, "-c", "import sys; sys.exit(7)"])
    assert int(extract_field(r_cr, "returncode", "exit_code", "return_code")) == 7 and rec_cr.flush_preceded_unassign
    r_wl, rec_wl, _, dt_wl = _inner("in_wl", [sys.executable, "-c", "import time; time.sleep(30)"], wall=0.015, stall=5.0)
    assert dt_wl < 10.0 and int(extract_field(r_wl, "returncode", "exit_code", "return_code")) != 0 and rec_wl.flush_preceded_unassign
    r_st, rec_st, _, dt_st = _inner("in_st", [sys.executable, "-c", "import time; print('start', flush=True); time.sleep(30)"], wall=5.0, stall=0.015)
    assert dt_st < 10.0 and int(extract_field(r_st, "returncode", "exit_code", "return_code")) != 0 and rec_st.flush_preceded_unassign
    _, rec_ff, _, _ = _inner("in_ff", [sys.executable, "-c", "print('ok', flush=True)"], fail_flush=True)
    assert rec_ff.flush_called and rec_ff.unassign_called and rec_ff.flush_preceded_unassign

    assert hr.COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp" and hr.MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300
    (aw := e2e_workspace / "aw").mkdir()
    (ad := e2e_workspace / "ad").mkdir()
    with pytest.raises(ValueError):
        hr.HeadlessJobSpec(job_id="bad_b", command=[sys.executable, "-c", "print('x')"], work_dir=aw, drive_output_dir=ad, gpu_sku="T4", max_wall_minutes=1.0, stall_timeout_minutes=1.0, mcp_poll_interval_seconds=1, mcp_call_budget_seconds=300)
    spec = hr.HeadlessJobSpec(job_id="w8_async", command=[sys.executable, "-c", "import time; print('async_begin', flush=True); time.sleep(0.2); print('async_complete', flush=True)"], work_dir=aw, drive_output_dir=ad, gpu_sku="T4", max_wall_minutes=1.0, stall_timeout_minutes=1.0, mcp_poll_interval_seconds=1, mcp_call_budget_seconds=240, auto_unassign=False, flush_sleep_seconds=0.0)
    pid: int | None = None
    handle, term_st = None, None
    with _scoped_env(_src_env()):
        try:
            t0 = time.monotonic()
            handle = hr.launch_async_job(spec)
            assert time.monotonic() - t0 < 5.0
            raw_pid = extract_field(handle, "pid", "process_id")
            assert not isinstance(raw_pid, bool) and (cand_pid := int(raw_pid)) > 0 and cand_pid not in {os.getpid(), os.getppid()}
            pid = cand_pid
            end = time.monotonic() + 10.0
            while time.monotonic() < end:
                st = hr.poll_async_job(handle, tail_lines=40)
                if extract_field(st, "running", "is_running", "alive", "is_alive", default=None) is False or str(extract_field(st, "state", "status", default="")).lower() in {"completed", "succeeded", "success", "failed", "error", "killed", "timed_out", "stalled", "done"}:
                    term_st = st
                    break
                time.sleep(0.1)
            assert term_st is not None
        finally:
            _reap_pid(pid)
    assert "async_complete" in json.dumps(_plain(term_st), default=str)
    jdir = Path(extract_field(handle, "job_dir", "run_dir", "dir", "work_dir", default=aw))
    art_dirs = (jdir, aw, ad, aw / spec.job_id, ad / spec.job_id)
    assert any((d / "status.json").is_file() for d in art_dirs) and any((d / "stdout.log").is_file() for d in art_dirs)

    def _rec_del(target: list[str]) -> Any:
        return lambda *a, **kw: target.append(str(a[0] if a else kw.get("runtime_id", next(iter(kw.values())))))

    for rt_id, poll_fn, catch_exc in (
        ("rt-normal", lambda *_a, **_kw: term_st, ()),
        ("rt-error", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA OOM")), (RuntimeError,)),
        ("rt-stall", lambda *_a, **_kw: _stalled_copy(term_st), (RuntimeError, TimeoutError)),
    ):
        deleted, res, raised = [], None, False
        try:
            res = hr.run_with_outer_teardown(spec, lambda *_a, r=rt_id, **_kw: r, lambda *_a, **_kw: handle, poll_fn, _rec_del(deleted), sleep_fn=lambda _: None)
        except catch_exc:
            raised = True
        assert deleted == [rt_id]
        if rt_id == "rt-normal":
            assert not raised and res is not None and extract_field(res, "ok", "succeeded", "success", default=None) in (None, True) and extract_field(res, "error", "exception", default=None) in (None, "") and str(extract_field(res, "state", "status", "outcome", default="")).lower() not in {"failed", "error", "stalled", "timed_out", "killed"}
        elif not raised:
            ok_f, st_v, err_v, rc_v = extract_field(res, "ok", "succeeded", "success", default=None), str(extract_field(res, "state", "status", "outcome", default="")).lower(), extract_field(res, "error", "exception", default=None), extract_field(res, "returncode", "exit_code", default=None)
            assert res is not None and ok_f is not True and (ok_f is False or st_v in {"failed", "error", "stalled", "timed_out", "killed", "aborted"} or bool(err_v) or (isinstance(rc_v, int) and not isinstance(rc_v, bool) and rc_v != 0))
    del_kbd: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        hr.run_with_outer_teardown(spec, lambda *_a, **_kw: "rt-kbd", lambda *_a, **_kw: handle, lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()), _rec_del(del_kbd), sleep_fn=lambda _: None)
    assert del_kbd == ["rt-kbd"]
    ast.parse(hr.render_mcp_launch_snippet(spec))
    ast.parse(hr.render_mcp_poll_snippet(spec.work_dir))
    cmds = hr.render_cli_commands(spec)
    assert isinstance(cmds, dict) and len(cmds) >= 2 and all(isinstance(v, list) and v for v in cmds.values())


@pytest.mark.tier4
def test_w9_turnkey_notebooks_handoff_kit_and_offline_dual_drive_sync(repo_root: Path, scripts_dir: Path, e2e_workspace: Path) -> None:
    """W9 (F5, F9, F14, F15, F17, F18): Notebooks AST + Method 2A handoff kit + offline dual-Drive sync."""
    import strataq.colab as colab_pkg
    import strataq.colab.drive_sync as ds
    import strataq.colab.headless_runner as hr
    import strataq.colab.notebook_builder as nb_mod
    nb_out = e2e_workspace / "built_notebooks"
    assert run_cli(["build-notebooks", "--output-dir", nb_out, "--verify"]).returncode == 0
    nb_srcs = []
    for name in _NBS:
        assert (np := nb_out / name).is_file()
        _assert_valid_result(nb_mod.validate_notebook(np), allow_none=True)
        nb_srcs.append(_nb_ast_ok(np))
    assert DRIVE_FOLDER_ID in "\n".join(nb_srcs) and "Qwen4-35B-A3B" in "\n".join(nb_srcs)
    _check_handoff_kit(hr, repo_root, e2e_workspace / "empty_repo")
    setup_t = _assert_m2a_doc(repo_root / "docs" / "COLAB_AUTO_SETUP.md")
    assert hr.COLAB_MCP_ENDPOINT in setup_t and DRIVE_FOLDER_ID in setup_t and COLAB_NOTEBOOKS_FOLDER_ID in setup_t
    _assert_m2a_doc(repo_root / ".agents" / "skills" / "colab-autonomous-gpu" / "SKILL.md")
    assert _has_kv(json.loads((repo_root / "configs" / "colab_mcp_config.example.json").read_text(encoding="utf-8")), "serverUrl", hr.COLAB_MCP_ENDPOINT)
    ast.parse((scripts_dir / "colab_headless_run.py").read_text(encoding="utf-8"))
    assert (scripts_dir / "colab_bootstrap.sh").is_file() and subprocess.run(["bash", "-n", str(scripts_dir / "colab_bootstrap.sh")], capture_output=True, text=True, check=False, timeout=10).returncode == 0
    assert extract_field(ds, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", default=getattr(colab_pkg, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", None)) == DRIVE_FOLDER_ID
    assert extract_field(ds, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", default=getattr(colab_pkg, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", None)) == COLAB_NOTEBOOKS_FOLDER_ID
    assert extract_field(ds, "COLAB_NOTEBOOK_MIME_TYPE", default=getattr(colab_pkg, "COLAB_NOTEBOOK_MIME_TYPE", None)) == COLAB_NOTEBOOK_MIME_TYPE
    fake_gdrive, call_log, fake_env = _fake_gdrive_env(e2e_workspace)
    assert shutil.which("gdrive", path=fake_env["PATH"]) == str(fake_gdrive)
    local_art = e2e_workspace / "local_art"
    local_art.mkdir()
    (local_art / "metrics.json").write_text('{"ok": true}', encoding="utf-8")
    assert run_cli(["sync-drive", "--action", "status", "--folder-id", DRIVE_FOLDER_ID, "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID], env=fake_env).returncode == 0
    assert run_cli(["sync-drive", "--action", "push", "--folder-id", DRIVE_FOLDER_ID, "--local-dir", local_art], env=fake_env).returncode == 0
    assert run_cli(["sync-drive", "--action", "push-notebooks", "--folder-id", DRIVE_FOLDER_ID, "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID, "--local-dir", nb_out], env=fake_env).returncode == 0
    assert call_log.is_file()
    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blob = json.dumps(calls)
    assert len(calls) >= 2 and DRIVE_FOLDER_ID in blob and COLAB_NOTEBOOKS_FOLDER_ID in blob and COLAB_NOTEBOOK_MIME_TYPE in blob and all(n in blob for n in _NBS)
    r403 = run_cli(["sync-drive", "--action", "status", "--folder-id", DRIVE_FOLDER_ID], env={**fake_env, "FAKE_GDRIVE_FAIL": "403"})
    assert r403.returncode != 0 or any(t in (r403.stdout + r403.stderr).lower() for t in ("403", "permission", "forbidden"))


@pytest.mark.tier4
def test_w10_full_repository_operational_readiness_gate(repo_root: Path, configs_dir: Path, notebooks_dir: Path, scripts_dir: Path, e2e_workspace: Path) -> None:
    """W10 (F1-F3, F6, F10-F11, F14-F15, F17-F18): Full repository 7-gate DevBox CPU readiness audit."""
    import strataq.config as cfg_mod
    bf16_c = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_35b_a3b_strataq.json")
    fp8_c = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_35b_a3b_fp8_strataq.json")
    tiny_c = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    for c in (bf16_c, fp8_c, tiny_c):
        c.validate()
    assert bf16_c.memory_param_count() == fp8_c.memory_param_count() == CANONICAL_MEMT_PARAMS
    assert bf16_c.state_bytes_fp32() == fp8_c.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32
    assert extract_field(cfg_mod.plan_colab_resources(tiny_c, "T4", mode="train"), "feasible", "is_feasible", "fits") is True
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert "Qwen4-35B-A3B" in readme and "CHEN-CR-JS/StrataQ" in readme and "https://colab.research.google.com/github/CHEN-CR-JS/StrataQ/" in readme and all(n in readme for n in _NBS)
    assert "MIT" in (repo_root / "LICENSE").read_text(encoding="utf-8")
    import strataq.colab.headless_runner as hr
    import strataq.colab.notebook_builder as nb_mod
    for n in _NBS:
        np = notebooks_dir / n
        assert np.is_file()
        _assert_valid_result(nb_mod.validate_notebook(np), allow_none=True)
        _nb_ast_ok(np)
    _check_handoff_kit(hr, repo_root, e2e_workspace / "w10_empty_repo")
    assert _has_kv(json.loads((repo_root / "configs" / "colab_mcp_config.example.json").read_text(encoding="utf-8")), "serverUrl", hr.COLAB_MCP_ENDPOINT)
    _assert_m2a_doc(repo_root / "docs" / "COLAB_AUTO_SETUP.md")
    _assert_m2a_doc(repo_root / ".agents" / "skills" / "colab-autonomous-gpu" / "SKILL.md")
    assert subprocess.run(["bash", "-n", str(scripts_dir / "colab_bootstrap.sh")], capture_output=True, text=True, check=False, timeout=10).returncode == 0
    ast.parse((scripts_dir / "colab_headless_run.py").read_text(encoding="utf-8"))
    hr_cli = run_cli(["--help"])
    assert hr_cli.returncode == 0 and all(sub in hr_cli.stdout for sub in _SUBS)
    assert run_cli(["validate-config", "--config", configs_dir / "qwen4_35b_a3b_strataq.json", "--strict"]).returncode == 0
    pr = run_cli(["plan-resources", "--config", configs_dir / "qwen4_35b_a3b_fp8_strataq.json", "--gpu", "A100_80GB", "--json"])
    assert pr.returncode == 0 and isinstance(pr.json_output(), dict)
    ev_out = e2e_workspace / "w10_eval.json"
    assert run_cli(["eval", "--config", configs_dir / "qwen4_tiny_synthetic_strataq.json", "--dry-run", "--output", ev_out]).returncode == 0 and ev_out.is_file()
    assert run_cli(["train", "--config", configs_dir / "qwen4_tiny_synthetic_strataq.json", "--stage", "cpt", "--dry-run"]).returncode == 0
    for mod_name in ("strataq", "strataq.memory.block", "strataq.backbone.adapter", "strataq.backbone.synthetic", "strataq.sglang_adapter.qwen4_exp", "memt_qwen4"):
        assert importlib.import_module(mod_name) is not None


@pytest.mark.tier4
@pytest.mark.torch
def test_w10_torch_synthetic_proxy_smoke_gate(configs_dir: Path, e2e_workspace: Path) -> None:
    """W10 PyTorch companion (F3, F4, F6, F10): Synthetic proxy wrap, frozen-backbone mask, forward & I/O."""
    torch = require_torch()
    import strataq.config as cfg_mod
    tiny_c = cfg_mod.StrataQConfig.from_json_file(configs_dir / "qwen4_tiny_synthetic_strataq.json")
    tiny_c.validate()
    import strataq.backbone.adapter as adapter_mod
    import strataq.backbone.synthetic as synth_mod
    s_pub = {k: v for k, v in vars(synth_mod).items() if not k.startswith("_") and callable(v) and getattr(v, "__module__", None) == synth_mod.__name__ and not (isinstance(v, type) and issubclass(v, BaseException))}
    s_fns = {k: v for k, v in s_pub.items() if not isinstance(v, type)}
    builder = next((m[n] for m in (s_fns, s_pub) for n in ("build_synthetic_qwen4_model", "build_synthetic_qwen4_backbone", "create_synthetic_qwen4_model", "create_synthetic_qwen4_backbone", "build_synthetic_model", "build_synthetic_qwen4", "SyntheticQwen4MoeForCausalLM") if n in m), next((f for k, f in s_fns.items() if any(t in k.lower() for t in ("build", "create", "make", "synth"))), None))
    assert builder is not None
    model = adapter_mod.StrataQQwen4MoeForCausalLM.from_backbone_model(_call_cfg(builder, tiny_c), tiny_c, init_from_backbone=True)
    import strataq.memory.block as blk_mod
    m_blks = [m for m in model.modules() if isinstance(m, blk_mod.Qwen4MemoryBlock)]
    m_ids = {id(p) for b in m_blks for p in b.parameters()}
    m_params, frozen = [p for p in model.parameters() if id(p) in m_ids], [p for p in model.parameters() if id(p) not in m_ids]
    assert len(m_blks) == len(tiny_c.strataq.memory_layer_indices) and frozen and all(not p.requires_grad for p in frozen) and sum(p.numel() for p in m_params if p.requires_grad) > 0
    torch.manual_seed(42)
    ids = torch.randint(0, min(int(tiny_c.backbone.vocab_size), 256), (1, 8))
    for read_en in (False, True):
        model.set_memory_read(read_en)
        with torch.no_grad():
            out = model(ids)
            assert torch.isfinite(getattr(out, "logits", out)).all()
    ap, orig = e2e_workspace / "w10_proxy_adapter.safetensors", [p.detach().clone() for p in m_params]
    model.save_strataq_adapter(ap)
    assert ap.is_file() and ap.stat().st_size > 0
    with torch.no_grad():
        for p in m_params:
            p.add_(0.25)
    model.load_strataq_adapter(ap)
    assert all(torch.allclose(p, o, atol=1e-6, rtol=1e-5) for p, o in zip(m_params, orig, strict=True))
