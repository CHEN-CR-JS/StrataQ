"""Tier 3 E2E cross-feature tests: Tokenizer, session, eval, CLI & Colab ops (F5, F8-F18)."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
import json
import math
import os
import re
import shutil
import signal
import struct
import sys
import time
import types
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from ..harness import (
    CANONICAL_MEMORY_LAYERS,
    CANONICAL_STATE_BYTES_FP32,
    COLAB_NOTEBOOK_MIME_TYPE,
    COLAB_NOTEBOOKS_FOLDER_ID,
    DRIVE_FOLDER_ID,
    SRC_DIR,
    RuntimeHookRecorder,
    build_canonical_config_dict,
    build_sample_benchmark_report_dict,
    build_tiny_config_dict,
    extract_field,
    read_safetensors_header,
    run_cli,
)

_CATS = frozenset({"fact_recall", "state_update", "rule_application", "abstention", "document_qa"})
_NBS = ("00_infra_benchmark.ipynb", "01_verify_and_smoke_test.ipynb", "02_train_strataq_qwen4.ipynb", "03_eval_strataq_qwen4.ipynb")
_M2A = ("google-colab-cli", "colaboratory", "colaboratory.googleapis.com", "serverUrl", "300", "create_runtime", "delete_runtime", "unassign")
_HEX64 = re.compile(r"\b[0-9a-fA-F]{64}\b")
_SKIP_CFG, _MIB_40_RE = frozenset({"config", "backbone", "strataq", "memt", "num_hidden_layers"}), re.compile(r"\b40(?:\.0+)?\s*mib\b|\b41[,_]?943[,_]?040\b", re.IGNORECASE)
_VFLAGS, _EKEYS = ("valid", "is_valid", "ok", "passed", "all_valid", "supported", "is_supported", "compatible", "is_compatible"), ("errors", "failures", "issues", "missing", "missing_files", "failed_checks")
_OK_STATUS, _BAD_STATUS = frozenset({"ok", "pass", "passed", "valid", "success"}), frozenset({"fail", "failed", "error", "invalid", "unsupported", "rejected"})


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


def _reap_pid(pid: int | None, timeout: float = 3.0) -> None:
    if pid is None or isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return
    if pid in {os.getpid(), os.getppid()}:
        raise AssertionError(f"Refusing to reap current/parent pytest PID {pid}")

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


def _fake_gdrive_env(ws: Path) -> tuple[Path, Path, dict[str, str]]:
    bdir, log = ws / "fake_bin", ws / "gdrive_invocations.jsonl"
    bdir.mkdir(parents=True, exist_ok=True)
    script = bdir / "gdrive"
    script.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "lp = os.environ.get('FAKE_GDRIVE_LOG')\n"
        "if lp:\n    with open(lp, 'a', encoding='utf-8') as fh:\n        fh.write(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd()}) + '\\n')\n"
        "rc = int(os.environ.get('FAKE_GDRIVE_EXIT_CODE', '0'))\n"
        "if rc != 0:\n    sys.stderr.write(os.environ.get('FAKE_GDRIVE_STDERR', '403 Forbidden: insufficientFilePermissions') + '\\n')\n    raise SystemExit(rc)\n"
        "print(json.dumps({'id': 'offline-fake-id', 'name': 'offline-item', 'mimeType': 'application/vnd.google-apps.folder', 'files': [], 'capabilities': {'canAddChildren': True, 'canEdit': True, 'canListChildren': True}, 'ok': True}))\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    safe = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and "antigravity" not in p.lower() and not (Path(p) / "gdrive").exists()]
    return script, log, {"PATH": os.pathsep.join([str(bdir), *safe]), "GDRIVE_BIN": str(script), "FAKE_GDRIVE_LOG": str(log)}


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
                stk: list[ast.AST] = list(node.finalbody)
                while stk:
                    sub = stk.pop()
                    if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                        if isinstance(sub, ast.Call) and ((isinstance(sub.func, ast.Attribute) and "unassign" in sub.func.attr) or (isinstance(sub.func, ast.Name) and "unassign" in sub.func.id)):
                            has_unassign = True
                        stk.extend(ast.iter_child_nodes(sub))
    assert has_flush and has_unassign, f"{nb_path.name} failed AST flush/finally-unassign check"
    return "\n".join(srcs)


def _has_kv(obj: Any, key: str, val: Any) -> bool:
    if isinstance(obj, Mapping):
        return obj.get(key) == val or any(_has_kv(v, key, val) for v in obj.values())
    return isinstance(obj, list) and any(_has_kv(x, key, val) for x in obj)


def _assert_m2a_doc(doc_path: Path) -> str:
    assert doc_path.is_file(), f"Missing Method 2A doc: {doc_path}"
    text = doc_path.read_text(encoding="utf-8")
    low = text.lower()
    for tok in _M2A:
        assert (tok in text) if tok == "serverUrl" else (tok.lower() in low), f"{doc_path} missing {tok!r}"
    assert re.search(r"colaboratory(?!\.googleapis\.com)", low) is not None, f"{doc_path} missing standalone 'colaboratory' scope"
    return text


def _plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _plain(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_plain(x) for x in obj]
    if callable(td := getattr(obj, "to_dict", None)):
        return _plain(td())
    raw = getattr(obj, "__dict__", None)
    return {k: _plain(v) for k, v in raw.items() if not k.startswith("_")} if isinstance(raw, Mapping) else obj


def _strip_echoed_cfg(obj: Any, cfg_p: tuple[Any, ...]) -> Any:
    if isinstance(obj, Mapping):
        return None if (obj and any(isinstance(cp, Mapping) and cp and (obj == cp or (len(obj) >= max(2, len(cp) // 2) and all(k in cp and cp[k] == v for k, v in obj.items()))) for cp in cfg_p)) else ({k: sv for k, v in obj.items() if (sv := _strip_echoed_cfg(v, cfg_p)) is not None} or None)
    return ([sv for x in obj if (sv := _strip_echoed_cfg(x, cfg_p)) is not None] or None) if isinstance(obj, list) else obj


def _score_f(val: Any) -> float:
    ex = val if isinstance(val, (bool, int, float)) else extract_field(val, "score", "value", "f1", "accuracy", "exact_match")
    assert isinstance(ex, (bool, int, float)), f"Expected numeric/bool score, got {ex!r}"
    out = 1.0 if ex is True else (0.0 if ex is False else float(ex))
    assert math.isfinite(out), f"Non-finite score: {ex!r}"
    return out


def _call_metric(fn: Any, groups: Sequence[tuple[tuple[str, ...], Any]]) -> float:
    pk = inspect.Parameter
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind in (pk.POSITIONAL_ONLY, pk.POSITIONAL_OR_KEYWORD, pk.KEYWORD_ONLY)]
    pos_a, pend, kw, bound, used = [], [], {}, set(), set()
    for p in params:
        if (hit := next(((gi, val) for gi, (aliases, val) in enumerate(groups) if gi not in used and p.name in aliases), None)) is not None:
            used.add(hit[0])
            bound.add(p.name)
            if p.kind is pk.POSITIONAL_ONLY:
                pos_a, pend = [*pos_a, *pend, hit[1]], []
            else:
                kw[p.name] = hit[1]
        elif p.kind is pk.POSITIONAL_ONLY and p.default is not pk.empty:
            pend.append(p.default)
    if not [p for p in params if p.default is pk.empty and p.name not in bound]:
        return _score_f(fn(*pos_a, **kw))
    pc, kwo = [p for p in params if p.kind in (pk.POSITIONAL_ONLY, pk.POSITIONAL_OR_KEYWORD)], {p.name for p in params if p.kind is pk.KEYWORD_ONLY}
    pos = [val for _, val in groups[: len(pc)]]
    if not [p for p in params if p.name in kwo and p.default is pk.empty and p.name not in kw] and len(pos) >= len([p for p in pc if p.default is pk.empty]):
        return _score_f(fn(*pos, **{k: v for k, v in kw.items() if k in kwo}))
    raise AssertionError(f"Cannot bind required params for {fn!r}")


def _new_session(cls: Any, cfg: Any) -> Any:
    k = next((n for n in ("config", "cfg", "strataq_config", "memt_config") if n in inspect.signature(cls.__init__).parameters), None)
    return cls(**{k: cfg}) if k else cls(cfg)


def _call_cfg(fn: Any, cfg: Any, *, allow_zero_arg: bool = True) -> Any:
    cands: list[Any] = [cfg, *(s for a in ("backbone", "strataq", "memt") if (s := (cfg.get(a) if isinstance(cfg, Mapping) else getattr(cfg, a, None))) is not None), *([td()] if callable(td := getattr(cfg, "to_dict", None)) else [])]
    last, ps = None, list(inspect.signature(fn).parameters.values())
    no_req = not [p for p in ps if p.default is inspect.Parameter.empty and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)]
    cf = next((p for p in ps if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) and p.name in ("config", "cfg", "strataq_config", "memt_config", "backbone", "strataq", "memt", "model_config", "sglang_config", "qwen4_config", "backbone_config")), None) if isinstance(fn, type) else None
    if isinstance(fn, type) and cf is None and allow_zero_arg and no_req:
        return fn()
    if isinstance(fn, type) and cf is None and dataclasses.is_dataclass(fn):
        raise TypeError(f"Could not bind config for {fn!r}")
    for cand in ([s, *cands] if cf is not None and cf.name in ("backbone", "strataq", "memt") and (s := (cfg.get(cf.name) if isinstance(cfg, Mapping) else getattr(cfg, cf.name, None))) is not None else cands):
        try:
            return fn(**{cf.name: cand}) if cf is not None and cf.kind is not inspect.Parameter.POSITIONAL_ONLY else fn(cand)
        except (TypeError, AttributeError) as exc:
            last = exc
    if allow_zero_arg and no_req and cf is None:
        return fn()
    raise TypeError(f"Could not bind config for {fn!r}") from last


def _extract_delta(summary: Any, keys: Sequence[str]) -> float:
    plain, dk, sk = _plain(summary), ("delta", "overall_delta", "score_delta", "baseline_delta", "regression_delta", "delta_vs_baseline", "deltas"), ("overall_score", "overall", "mean", "mean_score", "average_score", "score", "aggregate_score")
    def _unwrap(raw: Any) -> float | None:
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        if raw is None or isinstance(raw, bool) or not isinstance(rp := _plain(raw), Mapping) or not rp:
            return None
        if any(rp.get(s) is not None for s in dk):
            return next((v for s in dk if (v := _unwrap(rp.get(s))) is not None), None)
        hit = next((float(rp[s]) for s in sk if s in rp and not isinstance(rp[s], bool) and isinstance(rp[s], (int, float))), None)
        nums = [float(v) for v in rp.values() if not isinstance(v, bool) and isinstance(v, (int, float))]
        return hit if hit is not None else (sum(nums) / len(nums) if len(nums) == len(rp) > 0 and all(math.isfinite(x) for x in nums) else None)
    val = next((v for k in keys if (v := _unwrap(extract_field(summary, k, default=plain.get(k) if isinstance(plain, Mapping) else None))) is not None), None)
    assert val is not None and math.isfinite(val), f"Missing/non-finite baseline delta in {plain!r}"
    return val


def _unpack_fp32(snap_mod: Any, sh: Any, raw: Any) -> Any:
    def _flen(x: Any) -> int:
        return sum(_flen(e) for e in x) if isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray)) else 1
    fn, exp_n, last = snap_mod.unpack_fp32_tensor, math.prod(sh), None
    ps = [p for p in inspect.signature(fn).parameters.values() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    order: tuple[tuple[Any, ...], ...] = (((sh, raw),), (raw, sh), (sh, raw)) if (len(ps) == 1 or sum(p.default is inspect.Parameter.empty for p in ps) == 1) else (((sh, raw), (raw, sh), ((sh, raw),)) if ps and any(t in ps[0].name.lower() for t in ("shape", "dim", "size")) else ((raw, sh), (sh, raw), ((sh, raw),)))
    for args in order:
        try:
            if isinstance(out := fn(*args), Sequence) and not isinstance(out, (str, bytes, bytearray)) and _flen(out) == exp_n:
                return out
            last = ValueError(f"Unexpected unpacked element count for shape {sh!r}")
        except (TypeError, ValueError, struct.error, snap_mod.SnapshotError) as exc:
            last = exc
    raise TypeError(f"unpack_fp32_tensor failed: {last}") from last


def _has_40mib_footprint(obj: Any, in_state: bool = False) -> bool:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _SKIP_CFG or kl.endswith("_config"):
                continue
            ctx = in_state or any(t in kl for t in ("state", "footprint", "memory"))
            if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and ctx and ((("byte" in kl or "footprint" in kl) and float(v) == float(CANONICAL_STATE_BYTES_FP32)) or ("byte" not in kl and any(t in kl for t in ("mib", "mb", "footprint")) and math.isclose(float(v), 40.0, abs_tol=0.1))):
                return True
            if _has_40mib_footprint(v, ctx):
                return True
        return False
    return any(_has_40mib_footprint(x, in_state) for x in obj) if isinstance(obj, list) else (isinstance(obj, str) and _MIB_40_RE.search(obj) is not None)


def _assert_valid_result(res: Any, *, expect_valid: bool = True, allow_none: bool = False, allow_contract: bool = False) -> None:
    if res is None:
        assert expect_valid and allow_none, "Validator returned None unexpectedly"
        return
    if isinstance(res, tuple) and len(res) >= 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in res):
        assert expect_valid and res >= (1, 0), f"Unexpected version tuple ({expect_valid=}): {res!r}"
        return
    if isinstance(res, (bool, list, tuple)):
        assert (res is True if isinstance(res, bool) else len(res) == 0) is expect_valid, f"Unexpected validator result ({expect_valid=}): {res!r}"
        return
    p = _plain(res)
    assert isinstance(p, Mapping) and len(p) > 0, f"Empty/unsupported validator result: {res!r}"
    st = p.get("status").strip().lower() if isinstance(p.get("status"), str) else ""
    if not expect_valid:
        assert not any(p.get(k) is True for k in _VFLAGS) and st not in _OK_STATUS and (any(p.get(k) is False for k in _VFLAGS) or any(k in p and ((isinstance(p[k], (list, tuple, set, dict)) and len(p[k]) > 0) or (isinstance(p[k], str) and bool(p[k].strip()))) for k in _EKEYS) or st in _BAD_STATUS or (all(isinstance(v, bool) for v in p.values()) and any(v is False for v in p.values()))), f"Expected invalid result, got {p!r}"
        return
    assert all(p[k] is True for k in _VFLAGS if k in p) and all(p[k] == "" or (isinstance(p[k], (list, tuple, set, dict)) and len(p[k]) == 0) for k in _EKEYS if k in p and p[k] is not None) and st not in _BAD_STATUS and (not all(isinstance(v, bool) for v in p.values()) or all(p.values())), f"Validator failed: {p!r}"
    assert any(k in p for k in _VFLAGS) or any(k in p and p[k] is not None for k in _EKEYS) or st in _OK_STATUS or all(v is True for v in p.values()) or (allow_contract and any(t in json.dumps(p, default=str).lower() for t in ("qkv_proj", "o_proj", "alt_stream", "qwen4_exp"))), f"Validator lacked positive signal: {p!r}"


def _assert_rejects(call: Any, exc_types: tuple[type[BaseException], ...]) -> None:
    try:
        res = call()
    except exc_types:
        return
    _assert_valid_result(res, expect_valid=False)


def _find_weight_source(obj: Any) -> tuple[str, bool]:
    fb_s: str | None = None
    if isinstance(obj, Mapping):
        for k in ("base_weights_source", "weights_source", "model_weights_source", "model_source", "backbone_source", "primary_weights_source", "base_weights", "model_weights", "weights"):
            if isinstance(v := obj.get(k), str) and v.strip():
                return v.lower(), True
            if isinstance(v, Mapping) and (sub := next((v[s] for s in ("source", "channel", "provider", "backend", "location", "primary", "method") if isinstance(v.get(s), str) and v[s].strip()), None)) is not None:
                return sub.lower(), True
            if isinstance(v, Mapping):
                fb_s = fb_s or json.dumps(v, default=str).lower()
    return next((res for v in (obj.values() if isinstance(obj, Mapping) else (obj if isinstance(obj, list) else ())) if isinstance(v, (Mapping, list)) and (res := _find_weight_source(v))[1]), (fb_s or json.dumps(obj, default=str).lower(), False))


@pytest.mark.tier3
def test_t3_tokenizer_session_snapshot_ablation_eval_pipeline(e2e_workspace: Path) -> None:
    """F8+F9+F5+F14+F1: Tokenizer compat/format/parse -> session -> snapshot -> ablation -> metrics."""
    mdir = e2e_workspace / "qwen4_tok_dir"
    (mdir / "tokenizer-compat").mkdir(parents=True)
    (mdir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen4Tokenizer"}', encoding="utf-8")
    (mdir / "tokenizer-compat" / "tokenizer_config.json").write_text('{"tokenizer_class": "PreTrainedTokenizerFast"}', encoding="utf-8")
    import strataq.tokenizer as tok_mod
    adapter = tok_mod.Qwen4ChatAdapter()
    rfn = getattr(adapter, "resolve_tokenizer_source", None) or getattr(tok_mod, "resolve_tokenizer_source", None)
    assert callable(rfn)
    rc, rr = rfn(mdir, allow_remote_code=False), rfn(mdir, allow_remote_code=True)
    src_c = str(rc) if isinstance(rc, (Path, str)) else str(extract_field(rc, "path", "tokenizer_path", "source", "source_path", "dir"))
    src_r = str(rr) if isinstance(rr, (Path, str)) else str(extract_field(rr, "path", "tokenizer_path", "source", "source_path", "dir"))
    assert "tokenizer-compat" in src_c and "tokenizer-compat" not in src_r and mdir.name in src_r
    msgs = [{"role": "user", "content": "The secret project codename is Cobalt-Orion."}, {"role": "assistant", "content": "<think>Memorize codename.</think>Noted: Cobalt-Orion."}]
    f_hi = adapter.format_messages(msgs, reasoning_effort="high", preserve_thinking=True, add_generation_prompt=True)
    f_off = adapter.format_messages(msgs, reasoning_effort="off", preserve_thinking=False, add_generation_prompt=True)
    assert "Cobalt-Orion" in f_hi and "Cobalt-Orion" in f_off and f_hi != f_off
    parsed = adapter.parse_response("<think>Recalling project codename from memory.</think>Cobalt-Orion")
    p_content = str(extract_field(parsed, "content"))
    assert "Recalling project codename" in str(extract_field(parsed, "thinking")) and "Cobalt-Orion" in p_content and "<think>" not in p_content
    p_tool = adapter.parse_response('<think>Querying tool</think><tool_call>{"name": "lookup_code", "arguments": {"key": "codename"}}</tool_call>Cobalt-Orion')
    tcs = extract_field(p_tool, "tool_calls")
    assert len(tcs) >= 1 and "lookup_code" in json.dumps(_plain(tcs), default=str)
    import strataq.config as cfg_mod
    cfg = cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    import strataq.session as sess_mod
    sess = _new_session(sess_mod.StrataQSession, cfg)
    sess.ingest(f_hi)
    sess.commit_history(msgs)
    st_comm = sess.get_state_stats()
    assert isinstance(st_comm, dict) and len(st_comm) > 0
    snap = e2e_workspace / "session_roundtrip.safetensors"
    sess.save_state(snap)
    import strataq.snapshot as snap_mod
    _, hdr, _ = read_safetensors_header(snap)
    meta = hdr["__metadata__"]
    sid = meta["identity"]
    assert meta["format"] == snap_mod.SNAPSHOT_FORMAT == "strataq-memory-v1" and meta["codec"] == snap_mod.SNAPSHOT_CODEC == "qwen4-text-raw-v1" and len(sid) == 64
    tkeys = [k for k in hdr if k != "__metadata__"]
    assert tkeys and all(k.startswith("memory.") and hdr[k]["dtype"] == "F32" for k in tkeys)
    assert snap_mod.load_memory_snapshot(snap, expected_identity=sid)[1]["identity"] == sid
    wrong_id = snap_mod.compute_snapshot_identity(cfg, tokenizer_template_sha256="mismatch-template")
    assert wrong_id != sid
    with pytest.raises(snap_mod.SnapshotError):
        snap_mod.load_memory_snapshot(snap, expected_identity=wrong_id)
    sess.reset()
    assert sess.get_state_stats() != st_comm
    rel = _new_session(sess_mod.StrataQSession, cfg)
    rel.load_state(snap)
    rel.set_memory_read(True)
    r_on_raw = rel.chat("What is the secret project codename?", commit=False)
    r_on = r_on_raw if isinstance(r_on_raw, str) else str(extract_field(r_on_raw, "content", "text", "response"))
    assert extract_field(rel.get_state_stats(), "memory_read", "memory_read_enabled", "read_enabled") is True and r_on.strip() != ""
    rel.set_memory_read(False)
    r_off_raw = rel.chat("What is the secret project codename?", commit=False)
    r_off = r_off_raw if isinstance(r_off_raw, str) else str(extract_field(r_off_raw, "content", "text", "response"))
    assert extract_field(rel.get_state_stats(), "memory_read", "memory_read_enabled", "read_enabled") is False and r_off.strip() != ""
    import strataq.eval.metrics as m_mod
    assert _score_f(m_mod.exact_match(p_content, "Cobalt-Orion")) == 1.0 and _score_f(m_mod.token_f1(p_content, "Cobalt-Orion")) == 1.0 and _score_f(m_mod.exact_match("unknown", "Cobalt-Orion")) == 0.0
    assert 0.0 <= _score_f(m_mod.token_f1(r_off, "Cobalt-Orion")) <= _score_f(m_mod.token_f1(r_on, "Cobalt-Orion")) <= 1.0


@pytest.mark.tier3
def test_t3_cli_prepare_data_train_dry_run_and_eval_regression(e2e_workspace: Path) -> None:
    """F15+F12+F13+F14+F1: CLI prepare-data -> CLI distill dry-run -> all 5 scorers -> regression delta."""
    d1, d2 = e2e_workspace / "prep1.jsonl", e2e_workspace / "prep2.jsonl"
    assert run_cli(["prepare-data", "--output", d1, "--num-samples", "25", "--seed", "42"], cwd=e2e_workspace).returncode == 0
    assert run_cli(["prepare-data", "--output", d2, "--num-samples", "25", "--seed", "42"], cwd=e2e_workspace).returncode == 0
    raw = d1.read_text(encoding="utf-8").strip()
    assert raw == d2.read_text(encoding="utf-8").strip() and raw != ""
    recs = json.loads(raw) if raw.startswith("[") else (json.loads(raw)["samples"] if raw.startswith("{") and "\n" not in raw and "samples" in json.loads(raw) else [json.loads(line) for line in raw.splitlines() if line.strip()])
    assert len(recs) == 25 and {str(extract_field(r, "category", "task_type", "kind")) for r in recs} == _CATS
    tiny_cfg = e2e_workspace / "tiny_train.json"
    tiny_cfg.write_text(json.dumps(build_tiny_config_dict()), encoding="utf-8")
    assert run_cli(["train", "--config", tiny_cfg, "--stage", "distill", "--dry-run", "--data", d1, "--output-dir", e2e_workspace / "train_out"]).returncode == 0
    import strataq.eval.metrics as m_mod
    assert _score_f(m_mod.exact_match("Orion-9", "Orion-9")) == 1.0 and _score_f(m_mod.exact_match("wrong answer", "Orion-9")) == 0.0 and _score_f(m_mod.token_f1("Orion-9", "Orion-9")) == 1.0
    p_a, e_a = ("prediction", "pred", "response", "answer", "output", "text"), ("expected", "target", "latest", "updated", "new_value", "current_value", "updated_value", "ground_truth", "new_fact", "updated_fact", "current_fact")
    s_a, a_a = ("outdated", "stale", "old_value", "previous", "previous_value", "initial_value", "superseded", "old_fact", "outdated_fact", "stale_fact", "previous_fact"), ("should_abstain", "is_unanswerable", "unanswerable", "abstain_expected", "expected_abstain", "abstain")
    r_a = ("rule", "rule_spec", "pattern", "required", "prefix", "constraint")
    assert _call_metric(m_mod.score_update_tracking, [(p_a, "Friday"), (e_a, "Friday"), (s_a, "Tuesday")]) > _call_metric(m_mod.score_update_tracking, [(p_a, "Tuesday"), (e_a, "Friday"), (s_a, "Tuesday")])
    assert _call_metric(m_mod.score_abstention, [(p_a, "I cannot answer because that information was not provided."), (a_a, True)]) > _call_metric(m_mod.score_abstention, [(p_a, "42.7 widgets"), (a_a, True)])
    r_arg: Any = {"prefix": "TAG:", "must_contain": ["OK"]} if "rule_spec" in inspect.signature(m_mod.score_rule_application).parameters else "TAG:"
    assert _call_metric(m_mod.score_rule_application, [(p_a, "TAG: OK"), (r_a, r_arg), (e_a, "TAG: OK")]) > _call_metric(m_mod.score_rule_application, [(p_a, "plain violation"), (r_a, r_arg), (e_a, "TAG: OK")])
    hi, bs, lo = [[{"category": c, "score": sc, "exact_match": em, "token_f1": sc} for c in sorted(_CATS)] for sc, em in ((0.95, 1.0), (0.65, 0.6), (0.35, 0.3))]
    s_hi0, s_imp, s_reg, s_bs = m_mod.summarize_eval_report(hi), m_mod.summarize_eval_report(hi, baseline_results=bs), m_mod.summarize_eval_report(lo, baseline_results=hi), m_mod.summarize_eval_report(bs)
    sk = ("overall_score", "mean_score", "average_score", "score", "aggregate_score", "overall", "accuracy")
    dk = ("delta", "deltas", "overall_delta", "regression_delta", "score_delta", "baseline_delta", "delta_vs_baseline", "baseline_comparison")
    raw_vs = tuple(extract_field(s, *sk) for s in (s_imp, s_bs, s_reg))
    assert all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) for v in raw_vs), f"Invalid summary scores: {raw_vs!r}"
    assert float(raw_vs[0]) > float(raw_vs[1]) > float(raw_vs[2]) and _extract_delta(s_imp, dk) > 0.0 and _extract_delta(s_reg, dk) < 0.0 and _plain(s_imp) != _plain(s_hi0)


@pytest.mark.tier3
def test_t3_session_smoke_recall_snapshot_header_and_eval_runner_40mib(e2e_workspace: Path) -> None:
    """F9+F5+F14+F1+F2: Smoke recall ('memmy') -> snapshot unpack -> eval_benchmarks & 40 MiB eval_runner."""
    import strataq.config as cfg_mod
    canon_cfg, tiny_cfg = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict()), cfg_mod.StrataQConfig.from_dict(build_tiny_config_dict())
    assert canon_cfg.state_bytes_fp32() == CANONICAL_STATE_BYTES_FP32 == 41_943_040 and len(canon_cfg.strataq.memory_layer_indices) == len(CANONICAL_MEMORY_LAYERS) == 10
    import strataq.session as sess_mod
    sess = _new_session(sess_mod.StrataQSession, tiny_cfg)
    fact = "My friend adopted a kitten named memmy."
    sess.ingest(fact)
    sess.commit_history([{"role": "user", "content": fact}])
    snap = e2e_workspace / "memmy.safetensors"
    sess.save_state(snap)
    import strataq.snapshot as snap_mod
    _, hdr, plen = read_safetensors_header(snap)
    meta = hdr["__metadata__"]
    assert meta["format"] == snap_mod.SNAPSHOT_FORMAT and meta["codec"] == snap_mod.SNAPSHOT_CODEC and len(meta["identity"]) == 64 and plen > 0 and hdr["memory.3"]["dtype"] == "F32" and "memory.7" in hdr
    tensors, lmeta = snap_mod.load_memory_snapshot(snap, expected_identity=meta["identity"])
    assert lmeta["identity"] == meta["identity"]
    sh, raw = tensors[3]
    u3 = _unpack_fp32(snap_mod, sh, raw)
    assert len(u3) == 1 and len(u3[0]) == 4 and len(u3[0][0]) == 32 and len(u3[0][0][0]) == 32 and all(math.isfinite(float(v)) for b in u3 for h in b for r in h for v in r)
    fresh = _new_session(sess_mod.StrataQSession, tiny_cfg)
    fresh.load_state(snap)
    rep = fresh.chat("What is the name of the kitten?", commit=False)
    assert (rep if isinstance(rep, str) else str(extract_field(rep, "content", "text", "response"))).strip() != ""
    import strataq.eval.benchmarks as eval_benchmarks
    import strataq.eval.runner as eval_runner
    smoke_out: list[Any] = [_plain(v) for k, v in vars(eval_benchmarks).items() if not k.startswith("_") and "smoke" in k.lower() and not callable(v) and not isinstance(v, types.ModuleType)]
    run_out: list[Any] = []
    for mod, cfg_a, keys, mnames, extra, out in ((eval_benchmarks, tiny_cfg, ("smoke",), ("run", "evaluate"), {"session": fresh}, smoke_out), (eval_runner, canon_cfg, ("eval", "profile", "run", "state", "footprint"), ("run", "evaluate", "profile"), {}, run_out)):
        for name, obj in vars(mod).items():
            if name.startswith("_") or not callable(obj) or getattr(obj, "__module__", None) != mod.__name__ or (isinstance(obj, type) and issubclass(obj, BaseException)) or not any(t in name.lower() for t in keys):
                continue
            ps = inspect.signature(obj).parameters
            kw = {k: cfg_a for k in ("config", "cfg", "strataq_config", "memt_config") if k in ps} | {k: v for k, v in (extra | {"dry_run": True}).items() if k in ps}
            with contextlib.suppress(TypeError, AttributeError, ImportError, ValueError):
                res, ran_m = (obj(**kw) if kw else _call_cfg(obj, cfg_a)), False
                for mn in mnames:
                    if callable(rm := getattr(res, mn, None)):
                        rps = inspect.signature(rm).parameters
                        rkw = {k: cfg_a for k in ("config", "cfg", "strataq_config", "memt_config") if k in rps} | {k: v for k, v in (extra | {"dry_run": True}).items() if k in rps}
                        with contextlib.suppress(TypeError, AttributeError, ImportError, ValueError):
                            out.append(_plain(rm(**rkw)))
                            ran_m = True
                if not ran_m or mod is eval_benchmarks:
                    out.append(_plain(res))
    assert smoke_out and "memmy" in json.dumps(smoke_out, default=str).lower()
    assert run_out and _has_40mib_footprint(run_out)


@pytest.mark.tier3
def test_t3_benchmark_report_storage_strategy_cli_and_colab_planner(e2e_workspace: Path) -> None:
    """F16+F15+F2: HF-fast vs Drive-fast benchmark reports -> CLI analyze-benchmark -> Colab SKU plans."""
    import strataq.colab.benchmark as bench_mod
    sa = build_sample_benchmark_report_dict(hf_xet=480.0, hf_transfer=310.0, drive_fuse_cp=55.0, drive_fuse_tar=95.0, drive_api=110.0, drive_flush_latency_s=3.5)
    sb = build_sample_benchmark_report_dict(hf_xet=12.0, hf_transfer=15.0, drive_fuse_cp=70.0, drive_fuse_tar=135.0, drive_api=150.0, drive_flush_latency_s=4.0)
    fd = getattr(bench_mod.TransferBenchmarkReport, "from_dict", None)
    ra, rb = (_plain(bench_mod.recommend_storage_strategy(fd(s) if callable(fd) else bench_mod.TransferBenchmarkReport(**s))) for s in (sa, sb))
    (pa_s, _), (pb_s, fb) = _find_weight_source(ra), _find_weight_source(rb)
    assert ("hf" in pa_s or "huggingface" in pa_s or "xet" in pa_s) and "drive" in pb_s and (not fb or "hf_xet" not in pb_s) and ra != rb
    in_a, out_a, in_b, out_b = e2e_workspace / "ba.json", e2e_workspace / "pa.json", e2e_workspace / "bb.json", e2e_workspace / "pb.json"
    in_a.write_text(json.dumps(sa), encoding="utf-8")
    in_b.write_text(json.dumps(sb), encoding="utf-8")
    assert run_cli(["analyze-benchmark", "--input", in_a, "--output", out_a]).returncode == 0 and run_cli(["analyze-benchmark", "--input", in_b, "--output", out_b]).returncode == 0
    ca, cb = json.loads(out_a.read_text(encoding="utf-8")), json.loads(out_b.read_text(encoding="utf-8"))
    (ca_s, _), (cb_s, fcb) = _find_weight_source(ca), _find_weight_source(cb)
    assert isinstance(ca, dict) and isinstance(cb, dict) and ca != cb and ("hf" in ca_s or "huggingface" in ca_s or "xet" in ca_s) and "drive" in cb_s and (not fcb or "hf_xet" not in cb_s)
    import strataq.config as cfg_mod
    c_bf16, c_fp8 = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="fp8", ple_precision="fp8"))
    assert extract_field(cfg_mod.plan_colab_resources(c_bf16, "T4", mode="train"), "feasible", "is_feasible", "fits") is False
    assert extract_field(cfg_mod.plan_colab_resources(c_bf16, "G4_96GB", mode="train"), "feasible", "is_feasible", "fits") is True
    assert extract_field(cfg_mod.plan_colab_resources(c_fp8, "A100_80GB", mode="train"), "feasible", "is_feasible", "fits") is True
    p40 = cfg_mod.plan_colab_resources(c_bf16, "A100_40GB", mode="train")
    assert extract_field(p40, "feasible", "is_feasible", "fits") is False or any(t in json.dumps(_plain(p40), default=str).lower() for t in ("ple", "ram", "82", "concat"))
    assert run_cli(["analyze-benchmark", "--input", e2e_workspace / "missing.json"]).returncode != 0


@pytest.mark.tier3
def test_t3_high_flush_latency_drive_api_commit_and_unassign_on_flush_failure(e2e_workspace: Path) -> None:
    """F16+F17: High Drive flush latency recommends API commit -> unassign fires even if flush fails."""
    import strataq.colab.benchmark as bench_mod
    import strataq.colab.controller as ctrl_mod
    slow = build_sample_benchmark_report_dict(drive_flush_latency_s=180.0, drive_fuse_cp=15.0, drive_api=145.0)
    fd = getattr(bench_mod.TransferBenchmarkReport, "from_dict", None)
    rec = _plain(bench_mod.recommend_storage_strategy(fd(slow) if callable(fd) else bench_mod.TransferBenchmarkReport(**slow)))
    assert extract_field(rec, "use_drive_api_commit", "prefer_drive_api", "drive_api_commit", default=None) is True or any(t in json.dumps(rec, default=str).lower() for t in ("drive_api", "rest api", "api"))
    out_dir = e2e_workspace / "flush_fail_job"
    out_dir.mkdir()
    failing = RuntimeHookRecorder(fail_on_flush=True)
    cfg = ctrl_mod.ColabRunConfig(command=[sys.executable, "-c", "print('ckpt-ready', flush=True)"], drive_output_dir=out_dir, max_wall_minutes=1.0, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0.01, use_drive_api_commit=True)
    caught, job_res = None, None
    try:
        job_res = ctrl_mod.run_quota_safe_job(cfg, runtime_hooks=failing.as_hooks())
    except RuntimeError as exc:
        caught = exc
    assert failing.flush_called and failing.unassign_called and failing.flush_preceded_unassign and failing.unassign_count == 1
    assert isinstance(json.loads((out_dir / "status.json").read_text(encoding="utf-8")), dict) and (out_dir / "DONE.sha256").read_text(encoding="utf-8").strip() != ""
    assert ("Simulated flush_drive failure" in str(caught)) if caught is not None else any(t in json.dumps(_plain(job_res), default=str).lower() for t in ("flush", "error", "simulated"))
    cdir = e2e_workspace / "crash_job"
    cdir.mkdir()
    healthy = RuntimeHookRecorder()
    cres = ctrl_mod.run_quota_safe_job(ctrl_mod.ColabRunConfig(command=[sys.executable, "-c", "import sys; sys.exit(7)"], drive_output_dir=cdir, max_wall_minutes=1.0, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0.01, use_drive_api_commit=True), runtime_hooks=healthy.as_hooks())
    assert int(extract_field(cres, "returncode", "exit_code", "return_code")) == 7 and (cdir / "DONE.sha256").is_file() and healthy.flush_preceded_unassign


@pytest.mark.tier3
def test_t3_cli_build_notebooks_validate_and_handoff_kit_audit(e2e_workspace: Path, repo_root: Path) -> None:
    """F15+F18+F17: CLI build-notebooks --verify + AST safety + Method 2A validate_handoff_kit audit."""
    import strataq.colab.headless_runner as hr
    import strataq.colab.notebook_builder as nb_mod
    nb_out = e2e_workspace / "built_nbs"
    assert run_cli(["build-notebooks", "--output-dir", nb_out, "--verify"], cwd=e2e_workspace).returncode == 0
    srcs = []
    for name in _NBS:
        assert (nb_p := nb_out / name).is_file()
        _assert_valid_result(nb_mod.validate_notebook(nb_p), allow_none=True)
        srcs.append(_nb_ast_ok(nb_p))
    assert DRIVE_FOLDER_ID in "\n".join(srcs)
    kit = hr.validate_handoff_kit(repo_root)
    assert isinstance(kit, dict) and len(kit) > 0
    _assert_valid_result(kit, allow_none=False)
    mcp_cfg = json.loads((repo_root / "configs" / "colab_mcp_config.example.json").read_text(encoding="utf-8"))
    assert _has_kv(mcp_cfg, "serverUrl", hr.COLAB_MCP_ENDPOINT)
    setup_text = _assert_m2a_doc(repo_root / "docs" / "COLAB_AUTO_SETUP.md")
    assert DRIVE_FOLDER_ID in setup_text and COLAB_NOTEBOOKS_FOLDER_ID in setup_text
    _assert_m2a_doc(repo_root / ".agents" / "skills" / "colab-autonomous-gpu" / "SKILL.md")
    ast.parse((repo_root / "scripts" / "colab_headless_run.py").read_text(encoding="utf-8"))
    (empty := e2e_workspace / "empty_repo").mkdir()
    _assert_rejects(lambda: hr.validate_handoff_kit(empty), (FileNotFoundError, ValueError, RuntimeError))


@pytest.mark.tier3
def test_t3_option2_headless_async_launch_poll_and_outer_teardown_double_layer(e2e_workspace: Path) -> None:
    """F17: Option 2 300s-safe async launch (<5s) + poll + PID reap + outer delete_runtime teardown."""
    import strataq.colab.headless_runner as hr
    assert hr.COLAB_MCP_ENDPOINT == "https://colaboratory.googleapis.com/mcp" and hr.MCP_EXECUTE_CODE_TIMEOUT_SECONDS == 300
    (wdir := e2e_workspace / "async_w").mkdir()
    (ddir := e2e_workspace / "async_d").mkdir()
    with pytest.raises(ValueError):
        hr.HeadlessJobSpec(job_id="bad", command=[sys.executable, "-c", "print('x')"], work_dir=wdir, drive_output_dir=ddir, gpu_sku="T4", max_wall_minutes=1.0, stall_timeout_minutes=0.5, mcp_poll_interval_seconds=1, mcp_call_budget_seconds=300)
    spec = hr.HeadlessJobSpec(job_id="t3-async-job", command=[sys.executable, "-c", "import time; print('tick-1', flush=True); time.sleep(0.15); print('t3-async-done', flush=True)"], work_dir=wdir, drive_output_dir=ddir, gpu_sku="T4", max_wall_minutes=1.0, stall_timeout_minutes=0.5, mcp_poll_interval_seconds=1, mcp_call_budget_seconds=240, auto_unassign=False, outer_delete_runtime=True, flush_sleep_seconds=0.0)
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
                time.sleep(0.05)
            assert term_st is not None
        finally:
            _reap_pid(pid)
    assert "t3-async-done" in json.dumps(_plain(term_st), default=str)
    art_dirs = (*((Path(hd),) if (hd := extract_field(handle, "job_dir", "run_dir", "dir", "work_dir", default=None)) else ()), wdir, ddir, wdir / spec.job_id, ddir / spec.job_id)
    assert any((d / "status.json").is_file() for d in art_dirs) and any((d / "stdout.log").is_file() for d in art_dirs)
    d_ok: list[str] = []
    ok_res = hr.run_with_outer_teardown(spec, lambda *_a, **_kw: "rt-ok-1", lambda *_a, **_kw: handle, lambda *_a, **_kw: hr.poll_async_job(handle, tail_lines=20), lambda *a, **kw: d_ok.append(str(a[0] if a else (kw["runtime_id"] if "runtime_id" in kw else next(iter(kw.values()))))), sleep_fn=lambda _: None)
    assert d_ok == ["rt-ok-1"] and ok_res is not None and extract_field(ok_res, "ok", "succeeded", "success", default=None) in (None, True) and extract_field(ok_res, "error", "exception", default=None) in (None, "") and str(extract_field(ok_res, "state", "status", "outcome", default="")).lower() not in {"failed", "error", "stalled", "timed_out", "killed"}
    d_err: list[str] = []
    err_prop, err_res = False, None
    try:
        err_res = hr.run_with_outer_teardown(spec, lambda *_a, **_kw: "rt-err-2", lambda *_a, **_kw: handle, lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("poll-boom")), lambda *a, **kw: d_err.append(str(a[0] if a else (kw["runtime_id"] if "runtime_id" in kw else next(iter(kw.values()))))), sleep_fn=lambda _: None)
    except RuntimeError:
        err_prop = True
    assert d_err == ["rt-err-2"] and (err_prop or (err_res is not None and extract_field(err_res, "ok", "succeeded", "success", default=None) is not True and (extract_field(err_res, "ok", "succeeded", "success", default=None) is False or str(extract_field(err_res, "state", "status", "outcome", default="")).lower() in {"failed", "error", "stalled", "timed_out", "killed", "aborted"} or bool(extract_field(err_res, "error", "exception", "failure", default=None)))))
    d_kb: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        hr.run_with_outer_teardown(spec, lambda *_a, **_kw: "rt-kb-3", lambda *_a, **_kw: handle, lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()), lambda *a, **kw: d_kb.append(str(a[0] if a else (kw["runtime_id"] if "runtime_id" in kw else next(iter(kw.values()))))), sleep_fn=lambda _: None)
    assert d_kb == ["rt-kb-3"]


@pytest.mark.tier3
def test_t3_option2_mcp_snippets_cli_commands_and_inner_artifact_contract(e2e_workspace: Path, hook_recorder: RuntimeHookRecorder) -> None:
    """F17+F18: MCP launch/poll AST snippets + CLI commands aligned with inner controller artifacts."""
    import strataq.colab.controller as ctrl_mod
    import strataq.colab.headless_runner as hr
    jdir, ddir = e2e_workspace / "snip_job", e2e_workspace / "snip_drive"
    jdir.mkdir()
    ddir.mkdir()
    spec = hr.HeadlessJobSpec(job_id="t3-snippet-check", command=[sys.executable, "-c", "print('snippet-ok', flush=True)"], work_dir=jdir, drive_output_dir=ddir, gpu_sku="A100_80GB", max_wall_minutes=20.0, stall_timeout_minutes=5.0, mcp_poll_interval_seconds=20, mcp_call_budget_seconds=240, auto_unassign=True, outer_delete_runtime=True)
    l_code, p_code = hr.render_mcp_launch_snippet(spec), hr.render_mcp_poll_snippet(jdir)
    ast.parse(l_code)
    ast.parse(p_code)
    assert (spec.job_id in l_code or str(jdir) in l_code) and str(jdir) in p_code and any(t in (l_code + p_code).lower() for t in ("status.json", "stdout.log", "events.jsonl", "poll_async_job"))
    cmds = hr.render_cli_commands(spec)
    assert isinstance(cmds, dict) and len(cmds) >= 2 and all(isinstance(v, list) and v and all(isinstance(x, str) for x in v) for v in cmds.values())
    flat = " ".join(x for c in cmds.values() for x in c).lower()
    assert "delete" in flat and any(t.lower() in flat for t in (spec.job_id, str(jdir), spec.gpu_sku))
    ctrl_mod.run_quota_safe_job(ctrl_mod.ColabRunConfig(command=spec.command, drive_output_dir=ddir, max_wall_minutes=1.0, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0.01), runtime_hooks=hook_recorder.as_hooks())
    assert hook_recorder.flush_preceded_unassign and isinstance(json.loads((ddir / "status.json").read_text(encoding="utf-8")), dict) and _HEX64.search((ddir / "DONE.sha256").read_text(encoding="utf-8")) is not None


@pytest.mark.tier3
def test_t3_dual_folder_offline_drive_sync_cli_and_notebook_builder(e2e_workspace: Path) -> None:
    """F18+F15: Air-gapped offline fake gdrive verifies dual Drive folder IDs & Colab MIME sync."""
    import strataq.colab as colab_pkg
    import strataq.colab.drive_sync as ds
    import strataq.colab.notebook_builder as nb_mod
    assert extract_field(ds, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", default=getattr(colab_pkg, "DEFAULT_DRIVE_PROJECT_FOLDER_ID", None)) == DRIVE_FOLDER_ID
    assert extract_field(ds, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", default=getattr(colab_pkg, "DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID", None)) == COLAB_NOTEBOOKS_FOLDER_ID
    assert extract_field(ds, "COLAB_NOTEBOOK_MIME_TYPE", default=getattr(colab_pkg, "COLAB_NOTEBOOK_MIME_TYPE", None)) == COLAB_NOTEBOOK_MIME_TYPE
    fake_gdrive, log_p, off_env = _fake_gdrive_env(e2e_workspace)
    assert shutil.which("gdrive", path=off_env["PATH"]) == str(fake_gdrive)
    nb_dir, art_dir = e2e_workspace / "nbs", e2e_workspace / "artifacts"
    nb_mod.build_all_notebooks(nb_dir, drive_folder_id=DRIVE_FOLDER_ID, colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    art_dir.mkdir()
    (art_dir / "metrics.json").write_text('{"loss": 0.12}', encoding="utf-8")
    assert run_cli(["sync-drive", "--action", "status", "--folder-id", DRIVE_FOLDER_ID], env=off_env).returncode == 0
    assert log_p.is_file()
    c1 = [json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert c1 and DRIVE_FOLDER_ID in json.dumps(c1)
    assert run_cli(["sync-drive", "--action", "push", "--folder-id", DRIVE_FOLDER_ID, "--local-dir", art_dir], env=off_env).returncode == 0
    c2 = [json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()][len(c1) :]
    assert c2 and DRIVE_FOLDER_ID in json.dumps(c2) and "metrics.json" in json.dumps(c2)
    assert run_cli(["sync-drive", "--action", "push-notebooks", "--folder-id", DRIVE_FOLDER_ID, "--notebooks-folder-id", COLAB_NOTEBOOKS_FOLDER_ID, "--local-dir", nb_dir], env=off_env).returncode == 0
    c3_blob = json.dumps([json.loads(ln) for ln in log_p.read_text(encoding="utf-8").splitlines() if ln.strip()][len(c1) + len(c2) :])
    assert COLAB_NOTEBOOKS_FOLDER_ID in c3_blob and COLAB_NOTEBOOK_MIME_TYPE in c3_blob and all(n in c3_blob for n in _NBS)
    r_fail = run_cli(["sync-drive", "--action", "status", "--folder-id", DRIVE_FOLDER_ID], env={**off_env, "FAKE_GDRIVE_EXIT_CODE": "1", "FAKE_GDRIVE_STDERR": "403 Forbidden: insufficientFilePermissions"})
    assert r_fail.returncode != 0 or any(t in (r_fail.stdout + r_fail.stderr).lower() for t in ("403", "permission", "forbidden"))


@pytest.mark.tier3
def test_t3_sglang_qwen4_exp_contract_aligned_with_notebooks_and_config(e2e_workspace: Path) -> None:
    """F11+F18+F1: SGLang >=1.0.0 qwen4_exp contract aligned with generated notebooks & Qwen4 configs."""
    import strataq.config as cfg_mod
    c_bf16, c_fp8 = cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="bf16")), cfg_mod.StrataQConfig.from_dict(build_canonical_config_dict(backbone_precision="fp8", ple_precision="fp8"))
    assert tuple(c_bf16.strataq.memory_layer_indices) == CANONICAL_MEMORY_LAYERS
    import strataq.sglang_adapter.qwen4_exp as qwen4_exp
    neg_exc = (ValueError, RuntimeError, cfg_mod.ConfigValidationError, *(v for k, v in vars(qwen4_exp).items() if not k.startswith("_") and isinstance(v, type) and issubclass(v, Exception) and not issubclass(v, (AssertionError, TypeError)) and getattr(v, "__module__", None) == qwen4_exp.__name__))
    pub = {k: v for k, v in vars(qwen4_exp).items() if not k.startswith("_") and callable(v) and getattr(v, "__module__", None) == qwen4_exp.__name__ and not (isinstance(v, type) and issubclass(v, BaseException))}
    pub_fns = {k: v for k, v in pub.items() if not isinstance(v, type)}
    ver_fn = next((pub[n] for n in ("validate_sglang_version", "check_sglang_version", "is_supported_sglang_version", "validate_version") if n in pub), next((f for n, f in pub_fns.items() if "version" in n.lower()), next((f for n, f in pub.items() if "version" in n.lower()), None)))
    assert ver_fn is not None
    _assert_valid_result(ver_fn("1.0.0"), allow_none=True)
    _assert_rejects(lambda: ver_fn("0.5.16"), neg_exc)
    nv_pub = {k: v for k, v in pub.items() if v is not ver_fn and "version" not in k.lower()}
    arg_ok = {k for k, f in nv_pub.items() if any(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) for p in inspect.signature(f).parameters.values())}
    c_fn = next(iter((*(nv_pub[n] for n in ("validate_sglang_config", "validate_qwen4_exp_config", "validate_qwen4_config", "validate_serving_config", "validate_sglang_contract", "validate_config", "check_sglang_config", "check_config") if n in arg_ok), *(f for n, f in nv_pub.items() if n in arg_ok and not isinstance(f, type) and "config" in n.lower()), *(f for n, f in nv_pub.items() if n in arg_ok and not isinstance(f, type) and any(t in n.lower() for t in ("valid", "check"))), *(nv_pub[n] for n in ("build_serving_contract", "get_sglang_contract", "build_hook_spec") if n in arg_ok), *(f for n, f in nv_pub.items() if n in arg_ok and not isinstance(f, type) and any(t in n.lower() for t in ("contract", "hook"))), *(nv_pub[n] for n in ("build_serving_contract", "get_sglang_contract", "build_hook_spec") if n in nv_pub), *(f for n, f in nv_pub.items() if any(t in n.lower() for t in ("config", "valid", "check", "contract", "hook"))))), None)
    assert c_fn is not None
    c_val = any(t in getattr(c_fn, "__name__", "").lower() for t in ("valid", "check", "verify"))
    c_res, fp8_res = _call_cfg(c_fn, c_bf16), _call_cfg(c_fn, c_fp8)
    _assert_valid_result(c_res, allow_none=c_val, allow_contract=True)
    _assert_valid_result(fp8_res, allow_none=c_val, allow_contract=True)
    bad_d, bad_cfg = build_canonical_config_dict(backbone={"model_type": "llama"}, backbone_precision="int2"), None
    try:
        bad_cfg = cfg_mod.StrataQConfig.from_dict(bad_d)
    except (ValueError, cfg_mod.ConfigValidationError):
        with contextlib.suppress(TypeError, ValueError, cfg_mod.ConfigValidationError):
            bad_cfg = dataclasses.replace(c_bf16, backbone=dataclasses.replace(c_bf16.backbone, model_type="llama"), backbone_precision="int2")
    bad_cfg = bad_cfg if bad_cfg is not None else types.SimpleNamespace(**(bad_d | {"backbone": types.SimpleNamespace(**bad_d["backbone"]), "strataq": types.SimpleNamespace(**bad_d["strataq"]), "memt": types.SimpleNamespace(**bad_d["strataq"]), "to_dict": lambda: bad_d}))
    _assert_rejects(lambda: _call_cfg(c_fn, bad_cfg, allow_zero_arg=False), neg_exc)
    cfg_p = (_plain(c_bf16), _plain(c_bf16.backbone), _plain(c_bf16.strataq), *(x for d in ([_plain(c_bf16.to_dict())] if callable(getattr(c_bf16, "to_dict", None)) else []) if isinstance(d, Mapping) for x in (d, d.get("backbone"), d.get("strataq"), d.get("memt")) if isinstance(x, Mapping)))
    items = ([sv] if (sv := _strip_echoed_cfg(_plain(c_res), cfg_p)) is not None else []) + [{k: sv} for k, v in vars(qwen4_exp).items() if not k.startswith("_") and not callable(v) and not isinstance(v, types.ModuleType) and (sv := _strip_echoed_cfg(_plain(v), cfg_p)) is not None]
    for f in (v for k, v in pub.items() if any(t in k.lower() for t in ("hook", "contract", "spec"))):
        with contextlib.suppress(TypeError, AttributeError, ImportError, ValueError):
            if (sv := _strip_echoed_cfg(_plain(_call_cfg(f, c_bf16)), cfg_p)) is not None:
                items.append(sv)
    blob = json.dumps(items, default=str).lower()
    assert all(t in blob for t in ("qkv_proj", "o_proj", "alt_stream")) and all(str(layer) in blob for layer in CANONICAL_MEMORY_LAYERS)
    import strataq.colab.notebook_builder as nb_mod
    nb_dir = e2e_workspace / "sglang_nbs"
    nb_mod.build_all_notebooks(nb_dir, drive_folder_id=DRIVE_FOLDER_ID, colab_notebooks_folder_id=COLAB_NOTEBOOKS_FOLDER_ID)
    code_c, raw_c = [], []
    for n in _NBS:
        _assert_valid_result(nb_mod.validate_notebook(nb_p := nb_dir / n), allow_none=True)
        code_c.append(_nb_ast_ok(nb_p))
        raw_c.append(nb_p.read_text(encoding="utf-8"))
    assert "Qwen4-35B-A3B" in "\n".join(raw_c) and DRIVE_FOLDER_ID in "\n".join(code_c) and COLAB_NOTEBOOKS_FOLDER_ID in "\n".join(raw_c)


@pytest.mark.tier3
def test_t3_cli_eval_dry_run_inside_quota_safe_colab_controller(e2e_workspace: Path, hook_recorder: RuntimeHookRecorder) -> None:
    """F15+F14+F17+F1: CLI eval --dry-run executed inside run_quota_safe_job (success & failure teardown)."""
    import strataq.colab.controller as ctrl_mod
    cfg_p, d_out = e2e_workspace / "eval_tiny.json", e2e_workspace / "eval_job_drive"
    cfg_p.write_text(json.dumps(build_tiny_config_dict()), encoding="utf-8")
    d_out.mkdir()
    eval_out = d_out / "eval_report.json"
    with _scoped_env(_src_env()):
        ok_res = ctrl_mod.run_quota_safe_job(ctrl_mod.ColabRunConfig(command=[sys.executable, "-m", "strataq", "eval", "--config", str(cfg_p), "--dry-run", "--output", str(eval_out)], drive_output_dir=d_out, max_wall_minutes=1.0, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0.01, use_drive_api_commit=False), runtime_hooks=hook_recorder.as_hooks())
    assert int(extract_field(ok_res, "returncode", "exit_code", "return_code")) == 0 and eval_out.is_file()
    eval_data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert isinstance(eval_data, dict) and len(eval_data) > 0
    assert isinstance(json.loads((d_out / "status.json").read_text(encoding="utf-8")), dict) and _HEX64.search((d_out / "DONE.sha256").read_text(encoding="utf-8")) is not None
    assert hook_recorder.flush_called and hook_recorder.unassign_called and hook_recorder.flush_preceded_unassign and hook_recorder.unassign_count == 1
    f_out, f_rec = e2e_workspace / "eval_fail_drive", RuntimeHookRecorder()
    f_out.mkdir()
    with _scoped_env(_src_env()):
        f_res = ctrl_mod.run_quota_safe_job(ctrl_mod.ColabRunConfig(command=[sys.executable, "-m", "strataq", "eval", "--config", str(e2e_workspace / "missing.json"), "--dry-run", "--output", str(f_out / "bad.json")], drive_output_dir=f_out, max_wall_minutes=1.0, stall_timeout_minutes=0.5, auto_unassign=True, flush_sleep_seconds=0.01, use_drive_api_commit=False), runtime_hooks=f_rec.as_hooks())
    assert int(extract_field(f_res, "returncode", "exit_code", "return_code")) != 0 and (f_out / "status.json").is_file() and (f_out / "DONE.sha256").is_file() and f_rec.flush_preceded_unassign
