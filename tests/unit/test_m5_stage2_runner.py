"""Pure-stdlib unit tests for scripts/stage2_real_qwen4_train.py.

Runnable via both:
  - ``python -m unittest tests/unit/test_m5_stage2_runner.py -v`` (pure Python stdlib, 0 ML deps)
  - ``pytest tests/unit/test_m5_stage2_runner.py -v`` (on Colab or DevBox)

Clean-room MIT test suite; zero network access, zero GPU required, zero local bloat.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "stage2_real_qwen4_train.py"
_FP8_CONFIG_PATH = _REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_strataq.json"

if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _load_stage2_module() -> Any:
    mod_name = "stage2_real_qwen4_train_under_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


s2 = _load_stage2_module()

from strataq.config import ConfigValidationError, StrataQConfig  # noqa: E402
from strataq.data.production_datasets import (  # noqa: E402
    FORBIDDEN_TRAIN_ENTITIES,
    HELD_OUT_VAL_ENTITIES,
    SMOKE_FORBIDDEN_ENTITIES,
    build_held_out_eval_suite,
    generate_production_memory_dataset,
    pack_history_chunks,
    stream_production_cpt_docs,
    stream_real_qa_distill_samples,
    verify_zero_train_eval_leakage,
)
from strataq.data.synthetic_datasets import MEMORY_CATEGORIES, MemorySample  # noqa: E402
from strataq.eval.benchmarks import SMOKE_BENCHMARK_CASES, BenchmarkCase  # noqa: E402
from strataq.memory.state import LayerMemoryState  # noqa: E402


# ---------------------------------------------------------------------------
# Deterministic Mock Google Drive REST API v3 Transport
# ---------------------------------------------------------------------------


class _MockDriveServer:
    """In-memory Drive REST v3 server for recursive listing, Range GET, and resumable upload."""

    def __init__(self, *, valid_tokens: set[str] | None = None) -> None:
        self.lock = threading.Lock()
        self.valid_tokens: set[str] = set(valid_tokens or {"tok-valid-1"})
        self.folders: dict[str, list[dict[str, Any]]] = {}
        self.file_bytes: dict[str, bytes] = {}
        self.fail_file_ids: set[str] = set()
        self.transient_errors: dict[str, list[int]] = {}
        self.range_requests: list[tuple[str, str]] = []
        self.upload_sessions: dict[str, dict[str, Any]] = {}
        self.uploaded_files: dict[str, dict[str, Any]] = {}
        self.force_bad_remote_size: bool = False
        self.force_stalled_308: bool = False
        self.next_id: int = 1000

    def add_folder_items(self, folder_id: str, items: list[dict[str, Any]]) -> None:
        self.folders[folder_id] = list(items)

    def add_file(
        self,
        folder_id: str,
        file_id: str,
        name: str,
        payload: bytes,
        mime_type: str = "application/octet-stream",
    ) -> None:
        self.folders.setdefault(folder_id, []).append(
            {"id": file_id, "name": name, "mimeType": mime_type, "size": str(len(payload))}
        )
        self.file_bytes[file_id] = payload

    def add_subfolder(self, parent_id: str, folder_id: str, name: str) -> None:
        self.folders.setdefault(parent_id, []).append(
            {"id": folder_id, "name": name, "mimeType": s2.DRIVE_FOLDER_MIME}
        )
        self.folders.setdefault(folder_id, [])

    def transport(self, req: Any, _timeout: float) -> Any:
        headers = {k.lower(): v for k, v in req.header_items()}
        auth = headers.get("authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        if token not in self.valid_tokens:
            return s2.HttpResponseData(status=401, headers={}, body=b'{"error":"unauthorized"}')

        parsed = urllib.parse.urlparse(req.full_url)
        qs = urllib.parse.parse_qs(parsed.query)
        method = req.get_method().upper()

        with self.lock:
            # 1. Resumable upload chunk PUT
            if parsed.path.startswith("/upload-session/"):
                sid = parsed.path.rsplit("/", 1)[-1]
                sess = self.upload_sessions[sid]
                chunk = req.data or b""
                cr = headers.get("content-range", "")
                if self.force_stalled_308 and not cr.endswith(f"/{sess['expected_size']}"):
                    pass
                if cr:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", cr)
                    assert m is not None, f"Bad Content-Range: {cr}"
                    start, end, total = int(m.group(1)), int(m.group(2)), int(m.group(3))
                    assert len(chunk) == (end - start + 1)
                    if self.force_stalled_308:
                        return s2.HttpResponseData(
                            status=308,
                            headers={"range": f"bytes=0-{max(0, start - 1)}"},
                            body=b"",
                        )
                    sess["buf"][start : end + 1] = chunk
                    if end + 1 < total:
                        return s2.HttpResponseData(
                            status=308,
                            headers={"range": f"bytes=0-{end}"},
                            body=b"",
                        )
                    final_bytes = bytes(sess["buf"])
                else:
                    final_bytes = bytes(chunk)

                fid = sess.get("file_id") or f"up_{self.next_id}"
                self.next_id += 1
                reported_size = len(final_bytes) - 1 if self.force_bad_remote_size else len(final_bytes)
                meta = {"id": fid, "name": sess["name"], "size": str(reported_size)}
                self.uploaded_files[fid] = {
                    "meta": meta,
                    "bytes": final_bytes,
                    "method": sess["init_method"],
                    "folder_id": sess["folder_id"],
                }
                self.file_bytes[fid] = final_bytes
                return s2.HttpResponseData(
                    status=200,
                    headers={"content-type": "application/json"},
                    body=json.dumps(meta).encode("utf-8"),
                )

            # 2. Resumable upload initiation (POST / PATCH)
            if parsed.path.startswith("/upload/drive/v3/files"):
                body_meta = json.loads((req.data or b"{}").decode("utf-8"))
                self.next_id += 1
                sid = f"sess_{self.next_id}"
                expected_size = int(headers.get("x-upload-content-length", "0"))
                existing_fid = None
                if method == "PATCH":
                    existing_fid = parsed.path.rsplit("/", 1)[-1]
                self.upload_sessions[sid] = {
                    "name": body_meta.get("name", "unnamed"),
                    "folder_id": (body_meta.get("parents") or [None])[0],
                    "file_id": existing_fid,
                    "init_method": method,
                    "expected_size": expected_size,
                    "buf": bytearray(expected_size),
                }
                return s2.HttpResponseData(
                    status=200,
                    headers={"location": f"https://www.googleapis.com/upload-session/{sid}"},
                    body=b"",
                )

            # 3. File download or metadata GET /drive/v3/files/<id>
            if parsed.path.startswith("/drive/v3/files/"):
                fid = parsed.path.rsplit("/", 1)[-1]
                if fid in self.transient_errors and self.transient_errors[fid]:
                    code = self.transient_errors[fid].pop(0)
                    return s2.HttpResponseData(
                        status=code,
                        headers={"retry-after": "0"},
                        body=f"transient {code}".encode("utf-8"),
                    )
                if fid in self.fail_file_ids:
                    return s2.HttpResponseData(status=403, headers={}, body=b"forced drive failure")
                if qs.get("alt") == ["media"]:
                    data = self.file_bytes[fid]
                    rng = headers.get("range")
                    if rng:
                        self.range_requests.append((fid, rng))
                        m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                        assert m is not None
                        s_idx, e_idx = int(m.group(1)), int(m.group(2))
                        return s2.HttpResponseData(
                            status=206,
                            headers={"content-range": f"bytes {s_idx}-{e_idx}/{len(data)}"},
                            body=data[s_idx : e_idx + 1],
                        )
                    return s2.HttpResponseData(status=200, headers={}, body=data)
                # Metadata verification GET
                if fid in self.uploaded_files:
                    meta = self.uploaded_files[fid]["meta"]
                else:
                    meta = {"id": fid, "name": fid, "size": str(len(self.file_bytes[fid]))}
                return s2.HttpResponseData(
                    status=200,
                    headers={"content-type": "application/json"},
                    body=json.dumps(meta).encode("utf-8"),
                )

            # 4. Folder listing / find_file GET /drive/v3/files?q=...
            if parsed.path == "/drive/v3/files":
                q = (qs.get("q") or [""])[0]
                m_parent = re.search(r"'([^']+)' in parents", q)
                assert m_parent is not None, f"Missing parent in query: {q}"
                fid = m_parent.group(1)
                items = list(self.folders.get(fid, []))
                m_name = re.search(r"name = '([^']+)'", q)
                if m_name is not None:
                    target_name = m_name.group(1).replace("\\'", "'").replace("\\\\", "\\")
                    items = [it for it in items if it["name"] == target_name]
                    return s2.HttpResponseData(
                        status=200,
                        headers={"content-type": "application/json"},
                        body=json.dumps({"files": items}).encode("utf-8"),
                    )
                # Paginate at 2 items per page to exercise nextPageToken handling!
                page_idx = int((qs.get("pageToken") or ["0"])[0])
                page_size = 2
                slice_items = items[page_idx : page_idx + page_size]
                body_obj: dict[str, Any] = {"files": slice_items}
                if page_idx + page_size < len(items):
                    body_obj["nextPageToken"] = str(page_idx + page_size)
                return s2.HttpResponseData(
                    status=200,
                    headers={"content-type": "application/json"},
                    body=json.dumps(body_obj).encode("utf-8"),
                )

        raise AssertionError(f"Unhandled mock request: {method} {req.full_url}")


# ---------------------------------------------------------------------------
# Pure-Python Lightweight Fake Torch for Training/Eval Loop Wiring Tests
# ---------------------------------------------------------------------------


class _FakeDevice:
    def __init__(self, spec: str = "cpu") -> None:
        self.spec = spec
        self.type = spec.split(":", 1)[0]

    def __str__(self) -> str:
        return self.spec


class _FakeTensor:
    """Minimal pure-Python tensor supporting indexing, arithmetic, backward, and topk."""

    def __init__(
        self,
        data: Any,
        *,
        device: Any = None,
        requires_grad: bool = False,
        on_backward: Any = None,
    ) -> None:
        self.data = data
        self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(str(device or "cpu"))
        self.requires_grad = requires_grad
        self.grad: Any = None
        self._on_backward = on_backward

    @property
    def shape(self) -> tuple[int, ...]:
        dims: list[int] = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else None
        return tuple(dims)

    def float(self) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return _FakeTensor(self.data, device=self.device, requires_grad=False)

    def item(self) -> float:
        cur = self.data
        while isinstance(cur, list):
            cur = cur[0]
        return float(cur)

    def abs(self) -> _FakeTensor:
        def _abs(x: Any) -> Any:
            return [_abs(v) for v in x] if isinstance(x, list) else abs(float(x))

        return _FakeTensor(_abs(self.data), device=self.device)

    def _flat(self, x: Any = None) -> list[float]:
        v = self.data if x is None else x
        if isinstance(v, list):
            out: list[float] = []
            for item in v:
                out.extend(self._flat(item))
            return out
        return [float(v)]

    def max(self) -> _FakeTensor:
        vals = self._flat()
        return _FakeTensor(max(vals) if vals else 0.0, device=self.device)

    def mean(self) -> _FakeTensor:
        vals = self._flat()
        return _FakeTensor((sum(vals) / len(vals)) if vals else 0.0, device=self.device)

    def __getitem__(self, idx: Any) -> _FakeTensor:
        if isinstance(idx, tuple):
            # Support 3D [:, a:b, :] or [:, -1, :] slicing used by runner.
            b_idx, s_idx, v_idx = idx
            assert b_idx == slice(None) and v_idx == slice(None)
            if isinstance(s_idx, slice):
                return _FakeTensor([row[s_idx] for row in self.data], device=self.device)
            return _FakeTensor([row[s_idx] for row in self.data], device=self.device)
        return _FakeTensor(self.data[idx], device=self.device)

    def _combine(self, other: Any, op: Any) -> _FakeTensor:
        oval = other.data if isinstance(other, _FakeTensor) else other

        def _rec(a: Any, b: Any) -> Any:
            if isinstance(a, list) and isinstance(b, list):
                return [_rec(x, y) for x, y in zip(a, b)]
            if isinstance(a, list):
                return [_rec(x, b) for x in a]
            if isinstance(b, list):
                return [_rec(a, y) for y in b]
            return op(float(a), float(b))

        cb = self._on_backward or (other._on_backward if isinstance(other, _FakeTensor) else None)
        return _FakeTensor(_rec(self.data, oval), device=self.device, on_backward=cb)

    def __add__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: b + a)

    def __sub__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: b * a)

    def __truediv__(self, other: Any) -> _FakeTensor:
        return self._combine(other, lambda a, b: a / b)

    def backward(self) -> None:
        if callable(self._on_backward):
            self._on_backward()


class _FakeTorchModule:
    long = "int64"
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self) -> None:
        self.grad_enabled: bool = True
        self.no_grad_entries: int = 0
        self.clip_calls: int = 0
        self.optimizer_steps: int = 0
        self.cuda = SimpleNamespace(
            is_available=lambda: False,
            max_memory_allocated=lambda _dev=0: 0,
            empty_cache=lambda: None,
        )
        self.nn = SimpleNamespace(
            utils=SimpleNamespace(clip_grad_norm_=self._clip_grad_norm)
        )
        self.optim = SimpleNamespace(AdamW=self._make_adamw)

    def _clip_grad_norm(self, params: list[Any], max_norm: float) -> _FakeTensor:
        self.clip_calls += 1
        return _FakeTensor(min(0.42, float(max_norm)))

    def _make_adamw(self, param_groups: list[dict[str, Any]], **kwargs: Any) -> Any:
        parent = self
        for grp in param_groups:
            grp.setdefault("lr", kwargs.get("lr", 1e-4))

        class _FakeOpt:
            def __init__(self) -> None:
                self.param_groups = param_groups
                self.zero_grad_calls = 0

            def zero_grad(self, set_to_none: bool = True) -> None:
                self.zero_grad_calls += 1
                for grp in self.param_groups:
                    for p in grp["params"]:
                        p.grad = None if set_to_none else 0.0

            def step(self) -> None:
                parent.optimizer_steps += 1

        return _FakeOpt()

    def device(self, spec: str) -> _FakeDevice:
        return _FakeDevice(spec)

    def tensor(self, data: Any, *, dtype: Any = None, device: Any = None) -> _FakeTensor:
        _ = dtype
        return _FakeTensor(data, device=device)

    @contextlib.contextmanager
    def no_grad(self) -> Any:
        prev = self.grad_enabled
        self.grad_enabled = False
        self.no_grad_entries += 1
        try:
            yield
        finally:
            self.grad_enabled = prev

    def topk(self, tensor: _FakeTensor, *, k: int, dim: int = -1) -> tuple[_FakeTensor, _FakeTensor]:
        assert dim == -1
        vals_out: list[Any] = []
        idx_out: list[Any] = []
        for batch in tensor.data:
            b_vals: list[list[float]] = []
            b_idx: list[list[int]] = []
            for row in batch:
                ranked = sorted(enumerate(row), key=lambda kv: -kv[1])[:k]
                b_vals.append([float(v) for _, v in ranked])
                b_idx.append([int(i) for i, _ in ranked])
            vals_out.append(b_vals)
            idx_out.append(b_idx)
        return _FakeTensor(vals_out, device=tensor.device), _FakeTensor(idx_out, device=tensor.device)

    def argmax(self, tensor: _FakeTensor, *, dim: int = -1) -> _FakeTensor:
        assert dim == -1
        row = tensor.data[0]
        best_i = max(range(len(row)), key=lambda i: row[i])
        return _FakeTensor([best_i], device=tensor.device)

    def cat(self, tensors: list[_FakeTensor], *, dim: int = 1) -> _FakeTensor:
        assert dim == 1
        merged = [list(a) + list(b) for a, b in zip(tensors[0].data, tensors[1].data)]
        return _FakeTensor(merged, device=tensors[0].device)


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestStage2ImportHygiene(unittest.TestCase):
    """Verify scripts/stage2_real_qwen4_train.py imports strictly pure Python stdlib."""

    def test_clean_subprocess_import_zero_ml_deps(self) -> None:
        forbidden = (
            "torch",
            "transformers",
            "datasets",
            "huggingface_hub",
            "numpy",
            "safetensors",
            "bitsandbytes",
            "accelerate",
        )
        with tempfile.TemporaryDirectory(prefix="memt_s2_bomb_") as td:
            bomb_dir = Path(td)
            for mod_name in forbidden:
                (bomb_dir / f"{mod_name}.py").write_text(
                    f'raise AssertionError("Forbidden eager ML import: {mod_name}")\n',
                    encoding="utf-8",
                )
            env = dict(os.environ)
            env["PYTHONPATH"] = os.pathsep.join([str(bomb_dir), str(_SRC_DIR)])
            code = (
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('s2', {str(_SCRIPT_PATH)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['s2'] = mod; "
                "spec.loader.exec_module(mod); "
                f"bad = [m for m in {forbidden!r} if m in sys.modules]; "
                "assert not bad, f'Eagerly imported: {bad}'; "
                "print('CLEAN_IMPORT_OK')"
            )
            cp = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
            self.assertIn("CLEAN_IMPORT_OK", cp.stdout)


class TestDriveTokenStoreAndRestClient(unittest.TestCase):
    """Verify in-memory token security, 12-stream Range download, HF fallback, & 64 MiB upload."""

    def test_token_store_deletes_file_masks_repr_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_tok_") as td:
            tok_path = Path(td) / ".drive_access_tok"
            tok_path.write_text(
                json.dumps(
                    {
                        "access_token": "ya29.secret-initial",
                        "quota_project": "proj-123",
                        "hf_token": "hf_secret_abc",
                    }
                ),
                encoding="utf-8",
            )
            store = s2.DriveTokenStore(tok_path, delete_after_read=True)
            self.assertFalse(tok_path.exists(), "Token file must be deleted immediately after read")
            self.assertEqual(store.access_token, "ya29.secret-initial")
            self.assertEqual(store.quota_project, "proj-123")
            self.assertEqual(store.hf_token, "hf_secret_abc")
            self.assertEqual(store.load_count, 1)

            rep = repr(store)
            self.assertNotIn("ya29.secret-initial", rep)
            self.assertNotIn("hf_secret_abc", rep)
            self.assertIn("has_access_token=True", rep)

            hdrs = store.auth_headers({"Range": "bytes=0-10"})
            self.assertEqual(hdrs["Authorization"], "Bearer ya29.secret-initial")
            self.assertEqual(hdrs["x-goog-user-project"], "proj-123")
            self.assertEqual(hdrs["Range"], "bytes=0-10")

            # Reload when a fresh token file is dropped on disk
            self.assertFalse(store.maybe_reload_token())
            tok_path.write_text(json.dumps({"access_token": "ya29.refreshed-2"}), encoding="utf-8")
            self.assertTrue(store.maybe_reload_token())
            self.assertFalse(tok_path.exists())
            self.assertEqual(store.access_token, "ya29.refreshed-2")
            self.assertEqual(store.quota_project, "proj-123")
            self.assertEqual(store.load_count, 2)

    def test_12_stream_ranged_download_resume_retry_and_hf_fallback(self) -> None:
        server = _MockDriveServer(valid_tokens={"tok-1", "tok-2"})
        root_id = s2.DRIVE_FOLDER_WEIGHTS_FP8
        sub_id = "sub_tok_compat_01"
        server.add_subfolder(root_id, sub_id, "tokenizer-compat")

        # Create 3 files: large shard (split across 3 Range streams), nested tokenizer file, and fallback file.
        shard_bytes = bytes((i * 31) % 251 for i in range(60000))
        cfg_bytes = b'{"architectures":["Qwen4MoeForConditionalGeneration"]}'
        tok_bytes = b'{"version":"1.0","model":{"type":"BPE"}}'
        fb_bytes = b"fallback-shard-content-from-hf-hub"

        server.add_file(root_id, "f_shard1", "model-00001-of-00050.safetensors", shard_bytes)
        server.add_file(root_id, "f_cfg", "config.json", cfg_bytes)
        server.add_file(sub_id, "f_tok", "tokenizer.json", tok_bytes)
        server.add_file(root_id, "f_fail", "model-00002-of-00050.safetensors", fb_bytes)

        # Inject transient 429 & 503 on f_cfg and permanent 403 on f_fail to verify retries + HF fallback.
        server.transient_errors["f_cfg"] = [429, 503]
        server.fail_file_ids.add("f_fail")

        sleeps: list[float] = []
        hf_calls: list[tuple[str, str]] = []

        def _fake_hf_download(repo_id: str, rel_name: str, local_dir: Path, _token: str) -> Path:
            hf_calls.append((repo_id, rel_name))
            out = local_dir / rel_name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(fb_bytes)
            return out

        with tempfile.TemporaryDirectory(prefix="memt_dl_") as td:
            dest_dir = Path(td) / "weights"
            store = s2.DriveTokenStore(Path(td) / "missing_tok", access_token="tok-1", hf_token="hf_x")
            client = s2.DriveRestClient(
                store,
                transport=server.transport,
                max_retries=4,
                base_backoff_s=0.01,
                sleep_fn=lambda s: sleeps.append(s),
            )
            with mock.patch.object(s2, "RANGE_MIN_SPLIT_BYTES", 1024):
                # Also patch default arg via download_file_ranged wrapper using small split threshold.
                orig_dl = client.download_file_ranged

                def _dl_small_split(rf: Any, dst: Path, *, num_streams: int = 3) -> tuple[bool, int]:
                    return orig_dl(rf, dst, num_streams=num_streams, min_split_bytes=1024)

                with mock.patch.object(client, "download_file_ranged", side_effect=_dl_small_split):
                    summary = client.download_weights_12_stream(
                        root_id,
                        dest_dir,
                        file_concurrency=4,
                        streams_per_file=3,
                        hf_fallback=True,
                        hf_downloader=_fake_hf_download,
                    )

            self.assertEqual(summary.total_files, 4)
            self.assertEqual(summary.downloaded_drive, 3)
            self.assertEqual(summary.downloaded_hf_fallback, 1)
            self.assertEqual(summary.skipped_complete, 0)
            self.assertEqual(summary.fallback_files, ("model-00002-of-00050.safetensors",))
            self.assertEqual(len(hf_calls), 1)
            self.assertGreaterEqual(len(sleeps), 2, "Should have backed off on 429/503")

            # Verify multi-stream Range requests were issued for the large shard
            shard_ranges = [r for fid, r in server.range_requests if fid == "f_shard1"]
            self.assertEqual(len(shard_ranges), 3)

            # Verify exact byte assembly
            self.assertEqual((dest_dir / "model-00001-of-00050.safetensors").read_bytes(), shard_bytes)
            self.assertEqual((dest_dir / "config.json").read_bytes(), cfg_bytes)
            self.assertEqual((dest_dir / "tokenizer-compat" / "tokenizer.json").read_bytes(), tok_bytes)
            self.assertEqual((dest_dir / "model-00002-of-00050.safetensors").read_bytes(), fb_bytes)

            # Second pass must skip ALL 4 complete files (exact-size resume skip, 0 bytes downloaded!)
            summary2 = client.download_weights_12_stream(
                root_id,
                dest_dir,
                file_concurrency=4,
                streams_per_file=3,
                hf_fallback=False,
            )
            self.assertEqual(summary2.skipped_complete, 4)
            self.assertEqual(summary2.downloaded_drive, 0)
            self.assertEqual(summary2.downloaded_bytes, 0)

    def test_401_triggers_token_reload_and_succeeds(self) -> None:
        server = _MockDriveServer(valid_tokens={"tok-fresh"})
        server.add_file(s2.DRIVE_FOLDER_DATASETS, "f1", "a.txt", b"hello")

        with tempfile.TemporaryDirectory(prefix="memt_401_") as td:
            tok_path = Path(td) / ".drive_access_tok"
            store = s2.DriveTokenStore(tok_path, access_token="tok-expired", delete_after_read=True)
            # Drop refreshed token file right before transport returns 401
            tok_path.write_text(json.dumps({"access_token": "tok-fresh"}), encoding="utf-8")
            client = s2.DriveRestClient(store, transport=server.transport, sleep_fn=lambda _: None)
            files = client.list_folder_recursive(s2.DRIVE_FOLDER_DATASETS)
            self.assertEqual(len(files), 1)
            self.assertEqual(store.access_token, "tok-fresh")
            self.assertFalse(tok_path.exists())

    def test_path_traversal_rejected_in_drive_listing(self) -> None:
        server = _MockDriveServer(valid_tokens={"tok-1"})
        server.add_file(s2.DRIVE_FOLDER_WEIGHTS_FP8, "bad", "../escape.bin", b"evil")
        store = s2.DriveTokenStore("/nonexistent", access_token="tok-1")
        client = s2.DriveRestClient(store, transport=server.transport)
        with self.assertRaises(ValueError):
            client.list_folder_recursive(s2.DRIVE_FOLDER_WEIGHTS_FP8)

    def test_resumable_chunked_upload_post_patch_and_verification(self) -> None:
        server = _MockDriveServer(valid_tokens={"tok-1"})
        store = s2.DriveTokenStore("/nonexistent", access_token="tok-1")
        client = s2.DriveRestClient(store, transport=server.transport, sleep_fn=lambda _: None)

        chunk_sz = 256 * 1024  # 256 KiB (minimum valid Drive resumable multiple)
        payload = bytes((i * 17) % 256 for i in range(chunk_sz * 2 + 12345))

        with tempfile.TemporaryDirectory(prefix="memt_up_") as td:
            fpath = Path(td) / "memt_block.safetensors"
            fpath.write_bytes(payload)

            # 1. Fresh POST upload across 3 chunks (308 -> 308 -> 200) + size verified
            res = client.upload_file_resumable(
                fpath,
                s2.DRIVE_FOLDER_CHECKPOINTS,
                chunk_bytes=chunk_sz,
                replace_existing=True,
            )
            self.assertTrue(res.verified)
            self.assertEqual(res.http_status, 200)
            self.assertEqual(res.local_bytes, len(payload))
            self.assertEqual(res.remote_bytes, len(payload))
            self.assertEqual(server.uploaded_files[res.file_id]["method"], "POST")
            self.assertEqual(server.uploaded_files[res.file_id]["bytes"], payload)

            # 2. Replace-existing PATCH upload when file already exists in folder
            server.add_file(s2.DRIVE_FOLDER_CHECKPOINTS, "existing_id_9", "memt_block.safetensors", b"old")
            res2 = client.upload_file_resumable(
                fpath,
                s2.DRIVE_FOLDER_CHECKPOINTS,
                chunk_bytes=chunk_sz,
                replace_existing=True,
            )
            self.assertEqual(res2.file_id, "existing_id_9")
            self.assertEqual(server.uploaded_files["existing_id_9"]["method"], "PATCH")
            self.assertEqual(server.uploaded_files["existing_id_9"]["bytes"], payload)

            # 3. Remote size mismatch must raise DriveRestError
            server.force_bad_remote_size = True
            with self.assertRaises(s2.DriveRestError):
                client.upload_file_resumable(
                    fpath,
                    s2.DRIVE_FOLDER_CHECKPOINTS,
                    chunk_bytes=chunk_sz,
                    replace_existing=False,
                )
            server.force_bad_remote_size = False

            # 4. Stalled 308 Range response must raise DriveRestError (no infinite loop)
            server.force_stalled_308 = True
            with self.assertRaises(s2.DriveRestError):
                client.upload_file_resumable(
                    fpath,
                    s2.DRIVE_FOLDER_CHECKPOINTS,
                    chunk_bytes=chunk_sz,
                    replace_existing=False,
                )

    def test_live_default_transport_streams_in_bounded_chunks_with_retries(self) -> None:
        """Verify live default transport streams Range & single GETs in bounded chunks (never resp.read())."""
        payload = bytes((i * 29) % 251 for i in range(40000))
        read_sizes: list[int | None] = []
        attempts = {"count": 0}

        class _ChunkedResponse:
            def __init__(self, raw: bytes, status: int) -> None:
                self._bio = io.BytesIO(raw)
                self.status = status
                self.headers: dict[str, str] = {}

            def read(self, size: int | None = None) -> bytes:
                read_sizes.append(size)
                assert size is not None and size <= s2.DOWNLOAD_STREAM_CHUNK_BYTES, (
                    f"Must stream in bounded chunks <= {s2.DOWNLOAD_STREAM_CHUNK_BYTES}, got read({size!r})"
                )
                return self._bio.read(min(size, 4096))

            def __enter__(self) -> _ChunkedResponse:
                return self

            def __exit__(self, *_a: Any) -> None:
                self._bio.close()

        def _fake_open(req: Any, timeout: float = 0.0) -> Any:
            _ = timeout
            hdrs = {k.lower(): v for k, v in req.header_items()}
            if hdrs.get("authorization") != "Bearer tok-live-ok":
                raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"unauth"))
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b"rate")
                )
            rng = hdrs.get("range")
            if rng:
                m = re.fullmatch(r"bytes=(\d+)-(\d+)", rng)
                assert m is not None
                s_i, e_i = int(m.group(1)), int(m.group(2))
                # Exercise 200 full-body slice fallback on the first Range stream and 206 on others!
                if s_i == 0:
                    return _ChunkedResponse(payload, status=200)
                return _ChunkedResponse(payload[s_i : e_i + 1], status=206)
            return _ChunkedResponse(payload, status=200)

        with tempfile.TemporaryDirectory(prefix="memt_stream_") as td:
            tok_path = Path(td) / ".drive_access_tok"
            store = s2.DriveTokenStore(tok_path, access_token="tok-stale", delete_after_read=True)
            tok_path.write_text(json.dumps({"access_token": "tok-live-ok"}), encoding="utf-8")
            # Default transport (None) activates live chunked streaming path.
            client = s2.DriveRestClient(store, sleep_fn=lambda _: None, base_backoff_s=0.001)

            with mock.patch.object(s2._DEFAULT_OPENER, "open", side_effect=_fake_open):
                # Multi-stream ranged download
                rf = s2.DriveRemoteFile("f_stream", "shard.safetensors", "shard.safetensors", len(payload))
                dst_ranged = Path(td) / "shard_ranged.safetensors"
                skipped, nbytes = client.download_file_ranged(
                    rf, dst_ranged, num_streams=3, min_split_bytes=1024
                )
                self.assertFalse(skipped)
                self.assertEqual(nbytes, len(payload))
                self.assertEqual(dst_ranged.read_bytes(), payload)

                # Single-stream download
                dst_single = Path(td) / "shard_single.safetensors"
                skipped2, nbytes2 = client.download_file_ranged(
                    rf, dst_single, num_streams=1, min_split_bytes=1024
                )
                self.assertFalse(skipped2)
                self.assertEqual(nbytes2, len(payload))
                self.assertEqual(dst_single.read_bytes(), payload)

            self.assertGreater(len(read_sizes), 5)
            self.assertTrue(all(sz == s2.DOWNLOAD_STREAM_CHUNK_BYTES for sz in read_sizes))


class TestBackboneGuardsAndLoadPlan(unittest.TestCase):
    """Verify Qwen4-35B-A3B-FP8 architectural guards, arch detection, missing_keys, & device_map."""

    def setUp(self) -> None:
        self.cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)

    def test_architectural_guards_accept_canonical_and_reject_violations(self) -> None:
        res = s2.enforce_qwen4_architectural_guards(self.cfg, expect_canonical_35b=True)
        self.assertTrue(res["valid"])
        self.assertEqual(res["attn_implementation"], "sdpa")
        self.assertEqual(res["ple_device"], "cpu")
        self.assertEqual(res["trainable_params"], 450_931_360)
        self.assertEqual(res["state_bytes_fp32"], 41_943_040)
        self.assertEqual(res["memory_layer_indices"], [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])

        # Reject flash_attention_2
        bad_attn = dataclasses.replace(
            self.cfg,
            backbone=dataclasses.replace(self.cfg.backbone, attn_implementation="flash_attention_2"),
        )
        with self.assertRaises(ConfigValidationError):
            s2.enforce_qwen4_architectural_guards(bad_attn, expect_canonical_35b=True)

        # Reject ple_device="cuda:0"
        bad_ple = dataclasses.replace(self.cfg, ple_device="cuda:0")
        with self.assertRaises(ConfigValidationError):
            s2.enforce_qwen4_architectural_guards(bad_ple, expect_canonical_35b=True)

        # Reject wrong StrataQ softcap limit
        bad_softcap = dataclasses.replace(
            self.cfg,
            strataq=dataclasses.replace(self.cfg.strataq, output_gate_softcap_limit=1.0),
        )
        with self.assertRaises(ConfigValidationError):
            s2.enforce_qwen4_architectural_guards(bad_softcap, expect_canonical_35b=True)

    def test_detect_checkpoint_architecture_conditional_vs_causal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_arch_") as td:
            d_cond = Path(td) / "cond"
            d_cond.mkdir()
            (d_cond / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "text_config": {"hidden_size": 2048},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                s2.detect_checkpoint_architecture(d_cond),
                ("Qwen4MoeForConditionalGeneration", "model.language_model", True),
            )

            d_causal = Path(td) / "causal"
            d_causal.mkdir()
            (d_causal / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe_text",
                        "architectures": ["Qwen4MoeForCausalLM"],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                s2.detect_checkpoint_architecture(d_causal),
                ("Qwen4MoeForCausalLM", "model", False),
            )

            # Fallback to safetensors index inspection when config.json lacks architectures
            d_idx = Path(td) / "idx_only"
            d_idx.mkdir()
            (d_idx / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.linear_attn.out_proj.weight": "s0.safetensors"}}),
                encoding="utf-8",
            )
            self.assertEqual(
                s2.detect_checkpoint_architecture(d_idx),
                ("Qwen4MoeForCausalLM", "model", False),
            )

    def test_validate_backbone_loading_info_fail_fast(self) -> None:
        # Clean load with expected unexpected MTP keys and benign rotary buffer
        audit = s2.validate_backbone_loading_info(
            {
                "missing_keys": ["model.language_model.rotary_emb.inv_freq"],
                "unexpected_keys": ["mtp.layers.0.self_attn.q_proj.weight"],
                "mismatched_keys": [],
                "error_msgs": [],
            },
            loader_class="Qwen4MoeForConditionalGeneration",
            tie_word_embeddings=False,
        )
        self.assertEqual(audit["critical_missing_count"], 0)
        self.assertEqual(audit["unexpected_mtp_count"], 1)

        # Missing decoder weight MUST fail fast!
        with self.assertRaises(RuntimeError) as ctx:
            s2.validate_backbone_loading_info(
                {
                    "missing_keys": ["model.language_model.layers.3.self_attn.q_proj.weight"],
                    "unexpected_keys": [],
                    "mismatched_keys": [],
                    "error_msgs": [],
                },
                loader_class="Qwen4MoeForConditionalGeneration",
            )
        self.assertIn("CRITICAL backbone weight load failure", str(ctx.exception))

        # Mismatched keys MUST fail fast!
        with self.assertRaises(RuntimeError):
            s2.validate_backbone_loading_info(
                {
                    "missing_keys": [],
                    "unexpected_keys": [],
                    "mismatched_keys": [("lm_head.weight", (1, 1), (2, 2))],
                    "error_msgs": [],
                },
                loader_class="Qwen4MoeForCausalLM",
            )

    def test_fp8_load_plan_sm120_vs_sm80_qsa_pinned_and_cpu_ple(self) -> None:
        # 1. Native FP8 (G4_96GB sm_120 and H100_80GB sm_90): 0 linear layers offloaded!
        for cap in ((12, 0), (9, 0), (8, 9)):
            plan = s2.build_fp8_backbone_load_plan(
                self.cfg,
                compute_capability=cap,
                model_prefix="model.language_model",
                include_visual_cpu=True,
            )
            self.assertTrue(plan.native_fp8_ok)
            self.assertFalse(plan.dequantize_fp8_to_bf16)
            self.assertEqual(plan.cpu_offloaded_linear_layers, ())
            self.assertEqual(plan.device_map["model.visual"], "cpu")
            self.assertEqual(plan.device_map["model.language_model.layers.1.ple.ple_embedding"], "cpu")
            self.assertNotIn(
                f"model.language_model.layers.1.{s2.PLE_NO_PLACEMENT_PARAM}",
                plan.device_map,
                "Avoid parent/child device_map conflict with ple.ple_embedding",
            )
            for qsa_idx in s2.EXPECTED_35B_QSA_LAYERS:
                self.assertEqual(plan.device_map[f"model.language_model.layers.{qsa_idx}"], "cuda:0")

        # 2. Ampere A100_80GB (sm_80): offloads early non-QSA non-PLE linear layers, pins all 10 QSA on GPU!
        plan_a100_10 = s2.build_fp8_backbone_load_plan(
            self.cfg,
            compute_capability=(8, 0),
            model_prefix="model.language_model",
            include_visual_cpu=True,
            sm80_cpu_offload_layers=10,
        )
        self.assertFalse(plan_a100_10.native_fp8_ok)
        self.assertTrue(plan_a100_10.dequantize_fp8_to_bf16)
        self.assertEqual(plan_a100_10.cpu_offloaded_linear_layers, (0, 2, 4, 5, 6, 8, 9, 10, 12, 13))
        self.assertEqual(plan_a100_10.device_map["model.visual"], "cpu")
        self.assertEqual(plan_a100_10.device_map["model.language_model.layers.1.ple.ple_embedding"], "cpu")
        self.assertEqual(plan_a100_10.device_map["model.language_model.layers.1.linear_attn"], "cuda:0")
        self.assertEqual(plan_a100_10.device_map["model.language_model.embed_tokens"], "cuda:0")
        self.assertEqual(plan_a100_10.device_map["model.language_model.norm"], "cuda:0")
        self.assertEqual(plan_a100_10.device_map["lm_head"], "cuda:0")
        for idx in plan_a100_10.cpu_offloaded_linear_layers:
            self.assertEqual(plan_a100_10.device_map[f"model.language_model.layers.{idx}"], "cpu")
            self.assertNotIn(idx, s2.EXPECTED_35B_QSA_LAYERS)
            self.assertNotEqual(idx, 1)
        for qsa_idx in s2.EXPECTED_35B_QSA_LAYERS:
            self.assertEqual(plan_a100_10.device_map[f"model.language_model.layers.{qsa_idx}"], "cuda:0")

        # Also test 8-layer offload matching {0,2,4,5,6,8,9,10} and CausalLM prefix "model"
        plan_causal_8 = s2.build_fp8_backbone_load_plan(
            self.cfg,
            compute_capability=(8, 0),
            model_prefix="model",
            include_visual_cpu=False,
            sm80_cpu_offload_layers=8,
        )
        self.assertEqual(plan_causal_8.cpu_offloaded_linear_layers, (0, 2, 4, 5, 6, 8, 9, 10))
        self.assertNotIn("model.visual", plan_causal_8.device_map)
        self.assertEqual(plan_causal_8.device_map["model.layers.1.ple.ple_embedding"], "cpu")

    def test_load_real_qwen4_fp8_model_mocked_checks_missing_keys_and_ple_cpu(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_load_") as td:
            wdir = Path(td)
            (wdir / "config.json").write_text(
                json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"]}),
                encoding="utf-8",
            )

            def _make_fake_backbone(ple_dev: str) -> Any:
                params = [
                    ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight", SimpleNamespace(device=_FakeDevice(ple_dev), dtype="float8_e4m3fn", requires_grad=False, numel=lambda: 1)),
                    ("model.language_model.layers.3.self_attn.q_proj.weight", SimpleNamespace(device=_FakeDevice("cuda:0"), dtype="bfloat16", requires_grad=False, numel=lambda: 1)),
                ]
                return SimpleNamespace(
                    parameters=lambda: [p for _, p in params],
                    named_parameters=lambda: list(params),
                )

            class _FakeCondCls:
                _no_placement_params: list[str] = []
                calls: list[dict[str, Any]] = []

                @classmethod
                def from_pretrained(cls, path: str, *, dtype: Any = None, **kwargs: Any) -> Any:
                    cls.calls.append({"path": path, "dtype": dtype, **kwargs})
                    return _make_fake_backbone("cpu"), {
                        "missing_keys": [],
                        "unexpected_keys": ["mtp.layers.0.weight"],
                        "mismatched_keys": [],
                        "error_msgs": [],
                    }

            class _FakeWrapped:
                def __init__(self, bb: Any) -> None:
                    self.backbone = bb
                    self.init_report = {3: "qwen4_attention"}
                    self.gc_enabled = False

                def assert_backbone_frozen(self) -> None:
                    return None

                def trainable_param_count(self) -> int:
                    return s2.EXPECTED_35B_MEMT_PARAMS

                def gradient_checkpointing_enable(self, _kw: Any = None) -> None:
                    self.gc_enabled = True

            fake_torch = SimpleNamespace(
                bfloat16="bf16",
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    get_device_capability=lambda _i=0: (8, 0),
                    get_device_name=lambda _i=0: "NVIDIA A100-SXM4-80GB",
                    get_device_properties=lambda _i=0: SimpleNamespace(total_memory=80 * (1024**3)),
                    memory_allocated=lambda _i=0: 54 * (1024**3),
                    memory_reserved=lambda _i=0: 56 * (1024**3),
                    empty_cache=lambda: None,
                ),
            )
            fake_tf = SimpleNamespace(Qwen4MoeForConditionalGeneration=_FakeCondCls)

            from strataq.backbone import adapter as adapter_mod

            with (
                mock.patch.object(s2.importlib, "import_module", return_value=fake_torch),
                mock.patch.object(adapter_mod, "require_transformers", return_value=fake_tf),
                mock.patch.object(
                    adapter_mod.StrataQQwen4MoeForCausalLM,
                    "from_backbone_model",
                    side_effect=lambda **kw: _FakeWrapped(kw["backbone"]),
                ),
            ):
                model, plan, stats = s2.load_real_qwen4_fp8_model(wdir, self.cfg)
                self.assertEqual(stats["loader_class"], "Qwen4MoeForConditionalGeneration")
                self.assertEqual(stats["model_prefix"], "model.language_model")
                self.assertEqual(stats["compute_capability"], "sm_80")
                self.assertFalse(stats["native_fp8_ok"])
                self.assertEqual(stats["loading_audit"]["critical_missing_count"], 0)
                self.assertTrue(model.gc_enabled)
                self.assertEqual(plan.cpu_offloaded_linear_layers, (0, 2, 4, 5, 6, 8, 9, 10, 12, 13))
                self.assertTrue(_FakeCondCls.calls[0]["output_loading_info"])
                self.assertEqual(_FakeCondCls.calls[0]["attn_implementation"], "sdpa")
                self.assertFalse(_FakeCondCls.calls[0]["trust_remote_code"])

            # Verify PLE landing on GPU fails fast!
            class _BadPleCondCls(_FakeCondCls):
                @classmethod
                def from_pretrained(cls, path: str, *, dtype: Any = None, **kwargs: Any) -> Any:
                    return _make_fake_backbone("cuda:0"), {
                        "missing_keys": [],
                        "unexpected_keys": [],
                        "mismatched_keys": [],
                        "error_msgs": [],
                    }

            with (
                mock.patch.object(s2.importlib, "import_module", return_value=fake_torch),
                mock.patch.object(
                    adapter_mod,
                    "require_transformers",
                    return_value=SimpleNamespace(Qwen4MoeForConditionalGeneration=_BadPleCondCls),
                ),
                mock.patch.object(
                    adapter_mod.StrataQQwen4MoeForCausalLM,
                    "from_backbone_model",
                    side_effect=lambda **kw: _FakeWrapped(kw["backbone"]),
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    s2.load_real_qwen4_fp8_model(wdir, self.cfg)
                self.assertIn("landed on cuda:0 instead of cpu", str(ctx.exception))

    def test_materialize_cpu_resident_ple_restores_meta_weights_and_replaces_offload_hook(self) -> None:
        """Verify Accelerate `meta` + `offload=True` PLE is converted to true CPU-resident module."""

        class _FakeTypedTensor:
            def __init__(
                self,
                tag: str,
                *,
                device: str,
                dtype: str = "float8_e4m3fn",
                requires_grad: bool = False,
            ) -> None:
                self.tag = tag
                self.device = _FakeDevice(device)
                self.dtype = dtype
                self.requires_grad = requires_grad

            def detach(self) -> _FakeTypedTensor:
                return _FakeTypedTensor(
                    self.tag, device=str(self.device), dtype=self.dtype, requires_grad=False
                )

            def to(self, *, device: Any = None) -> _FakeTypedTensor:
                target = str(device) if device is not None else str(self.device)
                if target.startswith("cuda"):
                    raise AssertionError("PLE tensor must NEVER be copied to CUDA!")
                return _FakeTypedTensor(self.tag, device=target, dtype=self.dtype, requires_grad=False)

        class _FakeModule:
            def __init__(
                self,
                *,
                params: dict[str, Any] | None = None,
                buffers: dict[str, Any] | None = None,
                children: dict[str, Any] | None = None,
            ) -> None:
                self._parameters: dict[str, Any] = dict(params or {})
                self._buffers: dict[str, Any] = dict(buffers or {})
                self._children: dict[str, Any] = dict(children or {})
                self._hf_hook: Any = None

            def named_modules(self, prefix: str = "") -> list[tuple[str, Any]]:
                out: list[tuple[str, Any]] = [(prefix, self)]
                for cname, child in self._children.items():
                    sub_prefix = f"{prefix}.{cname}" if prefix else cname
                    out.extend(child.named_modules(sub_prefix))
                return out

            def named_parameters(self, *, recurse: bool = True) -> list[tuple[str, Any]]:
                out = list(self._parameters.items())
                if recurse:
                    for cname, child in self._children.items():
                        for k, v in child.named_parameters(recurse=True):
                            out.append((f"{cname}.{k}", v))
                return out

            def named_buffers(self, *, recurse: bool = True) -> list[tuple[str, Any]]:
                out = list(self._buffers.items())
                if recurse:
                    for cname, child in self._children.items():
                        for k, v in child.named_buffers(recurse=True):
                            out.append((f"{cname}.{k}", v))
                return out

        class _FakeAlignDevicesHook:
            def __init__(
                self,
                *,
                execution_device: Any,
                offload: bool = False,
                io_same_device: bool = False,
                place_submodules: bool = False,
                weights_map: dict[str, Any] | None = None,
            ) -> None:
                self.execution_device = execution_device
                self.offload = offload
                self.io_same_device = io_same_device
                self.place_submodules = place_submodules
                self.weights_map = weights_map

        def _fake_remove_hook(mod: Any, *, recurse: bool = False) -> None:
            # Mirrors Accelerate detach_hook bug: discards weights_map WITHOUT restoring `meta` tensors!
            for _, m in (mod.named_modules() if recurse else [("", mod)]):
                if m._hf_hook is not None:
                    if getattr(m._hf_hook, "weights_map", None) is not None:
                        m._hf_hook.weights_map.clear()
                    m._hf_hook = None

        def _fake_add_hook(mod: Any, hook: Any, *, append: bool = False) -> Any:
            _ = append
            mod._hf_hook = hook
            return mod

        def _fake_set_tensor(mod: Any, tensor_name: str, *, device: Any, value: Any) -> None:
            parts = tensor_name.split(".")
            cur = mod
            for part in parts[:-1]:
                cur = cur._children[part]
            leaf = parts[-1]
            assert value.device.type == str(device), f"Expected {device}, got {value.device}"
            if leaf in cur._parameters:
                # Enforce that FP8 requires_grad=False was set before materialization!
                assert not cur._parameters[leaf].requires_grad
                cur._parameters[leaf] = value
            elif leaf in cur._buffers:
                cur._buffers[leaf] = value
            else:
                raise KeyError(f"Unknown tensor {tensor_name}")

        fake_hooks_mod = SimpleNamespace(
            AlignDevicesHook=_FakeAlignDevicesHook,
            remove_hook_from_module=_fake_remove_hook,
            add_hook_to_module=_fake_add_hook,
        )
        fake_utils_mod = SimpleNamespace(set_module_tensor_to_device=_fake_set_tensor)
        fake_torch = _FakeTorchModule()

        # Simulate Accelerate dispatch_model: 20.5 GB FP8 table + scale on `meta`, real values in weights_map,
        # and layer_multipliers mistakenly on `cuda:0`.
        real_ngram_cpu = _FakeTypedTensor("real_ngram_20gb", device="cpu", dtype="float8_e4m3fn")
        real_scale_cpu = _FakeTypedTensor("real_scale", device="cpu", dtype="bfloat16")
        ngram_mod = _FakeModule(
            params={
                "weight": _FakeTypedTensor("meta_w", device="meta", dtype="float8_e4m3fn", requires_grad=True),
                "weight_scale_inv": _FakeTypedTensor("meta_s", device="meta", dtype="bfloat16", requires_grad=False),
            }
        )
        ple_emb_mod = _FakeModule(
            buffers={"layer_multipliers": _FakeTypedTensor("mults", device="cuda:0", dtype="int64")},
            children={"ngram_embedding": ngram_mod},
        )
        # Wrap inside SequentialHook to verify nested hook unpacking as well!
        ple_emb_mod._hf_hook = SimpleNamespace(
            hooks=[
                _FakeAlignDevicesHook(
                    execution_device=_FakeDevice("cuda:0"),
                    offload=True,
                    weights_map={
                        "ngram_embedding.weight": real_ngram_cpu,
                        "ngram_embedding.weight_scale_inv": real_scale_cpu,
                    },
                )
            ]
        )
        backbone = _FakeModule(
            children={
                "model": _FakeModule(
                    children={
                        "language_model": _FakeModule(
                            children={
                                "layers": _FakeModule(
                                    children={
                                        "1": _FakeModule(
                                            children={"ple": _FakeModule(children={"ple_embedding": ple_emb_mod})}
                                        )
                                    }
                                )
                            }
                        )
                    }
                )
            }
        )

        report = s2._materialize_cpu_resident_ple(
            backbone,
            fake_torch,
            accelerate_hooks_mod=fake_hooks_mod,
            accelerate_utils_mod=fake_utils_mod,
        )
        self.assertEqual(report["modules_processed"], ["model.language_model.layers.1.ple.ple_embedding"])
        self.assertEqual(len(report["restored_from_weights_map"]), 2)
        self.assertEqual(
            report["moved_to_cpu"],
            ["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"],
        )

        # Verify real CPU tensors preserved exact dtype and zero meta/cuda tensors remain!
        w_after = ngram_mod._parameters["weight"]
        s_after = ngram_mod._parameters["weight_scale_inv"]
        m_after = ple_emb_mod._buffers["layer_multipliers"]
        self.assertEqual(w_after.tag, "real_ngram_20gb")
        self.assertEqual(w_after.device.type, "cpu")
        self.assertEqual(w_after.dtype, "float8_e4m3fn")
        self.assertEqual(s_after.tag, "real_scale")
        self.assertEqual(s_after.device.type, "cpu")
        self.assertEqual(m_after.device.type, "cpu")

        # Verify new non-offloading CPU execution hook attached!
        hook_after = ple_emb_mod._hf_hook
        self.assertIsInstance(hook_after, _FakeAlignDevicesHook)
        self.assertEqual(hook_after.execution_device.type, "cpu")
        self.assertFalse(hook_after.offload)
        self.assertTrue(hook_after.io_same_device)
        self.assertFalse(hook_after.place_submodules)

        # Verify unrecoverable meta tensor (missing from weights_map) fails fast!
        broken_ple = _FakeModule(
            params={"weight": _FakeTypedTensor("orphaned_meta", device="meta", dtype="float8_e4m3fn")}
        )
        broken_bb = _FakeModule(children={"ple": _FakeModule(children={"ple_embedding": broken_ple})})
        with self.assertRaises(RuntimeError) as ctx:
            s2._materialize_cpu_resident_ple(
                broken_bb,
                fake_torch,
                accelerate_hooks_mod=fake_hooks_mod,
                accelerate_utils_mod=fake_utils_mod,
            )
        self.assertIn("remained on meta device", str(ctx.exception))


class TestHybridDatasetAndFallbacks(unittest.TestCase):
    """Verify hybrid web-corpus streaming fallback chain + 5-category synthetic memory mix."""

    def setUp(self) -> None:
        self.cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)
        self.tok = s2.build_stage2_tokenizer(self.cfg, None, dry_run=True)

    def test_dry_run_hybrid_dataset_balances_all_5_categories_and_writes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_ds_") as td:
            out_jsonl = Path(td) / "hybrid.jsonl"
            bundle = s2.build_hybrid_dataset(
                output_jsonl=out_jsonl,
                tokenizer=self.tok,
                num_cpt_samples=6,
                num_memory_samples=15,
                chunk_tokens=512,
                target_tokens=128,
                seed=7,
                dry_run=True,
            )
            self.assertEqual(bundle.num_cpt_samples, 6)
            self.assertEqual(bundle.num_memory_samples, 15)
            self.assertEqual(bundle.total_samples, 21)
            self.assertEqual(bundle.eos_token_id, 248046)
            for cat in MEMORY_CATEGORIES:
                self.assertEqual(bundle.category_counts[cat], 3)

            lines = out_jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 21)
            parsed = [json.loads(ln) for ln in lines]
            self.assertEqual(sum(1 for r in parsed if r["stage"] == "cpt"), 6)
            self.assertEqual(sum(1 for r in parsed if r["stage"] == "distill"), 15)

    def test_hf_corpus_fallback_chain_fineweb_to_wikipedia_to_offline(self) -> None:
        calls: list[tuple[str, str]] = []

        def _flaky_loader(repo_id: str, config_name: str, **_kwargs: Any) -> list[dict[str, str]]:
            calls.append((repo_id, config_name))
            if repo_id == "HuggingFaceFW/fineweb-edu":
                raise ConnectionError("simulated fineweb timeout")
            return [{"text": ("Wikipedia long context sample text. " * 40)} for _ in range(12)]

        with tempfile.TemporaryDirectory(prefix="memt_ds_fb_") as td:
            bundle = s2.build_hybrid_dataset(
                output_jsonl=Path(td) / "wiki.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=4,
                num_memory_samples=10,
                chunk_tokens=256,
                target_tokens=64,
                dry_run=False,
                datasets_loader=_flaky_loader,
            )
            self.assertEqual(calls[0][0], "HuggingFaceFW/fineweb-edu")
            self.assertEqual(calls[1][0], "wikimedia/wikipedia")
            self.assertEqual(bundle.corpus_source, "wikimedia/wikipedia/20231101.en")
            self.assertEqual(bundle.num_cpt_samples, 4)

            # All 3 failing -> deterministic offline fallback without crashing
            def _always_fail(*_a: Any, **_kw: Any) -> list[dict[str, str]]:
                raise ConnectionError("offline")

            bundle_off = s2.build_hybrid_dataset(
                output_jsonl=Path(td) / "offline.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=3,
                num_memory_samples=5,
                chunk_tokens=256,
                target_tokens=64,
                dry_run=False,
                datasets_loader=_always_fail,
            )
            self.assertEqual(bundle_off.corpus_source, "offline_synthetic_long_corpus_fallback")
            self.assertEqual(bundle_off.num_cpt_samples, 3)


class TestStage2TrainingEvalAndSnapshotWiring(unittest.TestCase):
    """Verify CPT, Top-64 Forward KL (same-backbone teacher), frozen guard, Stage 3 eval, & 40 MiB snapshot."""

    def setUp(self) -> None:
        self.cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)
        self.tok = s2.build_stage2_tokenizer(self.cfg, None, dry_run=True)

    def _make_fake_model(self, fake_torch: _FakeTorchModule, *, poison_backbone_grad: bool = False) -> Any:
        bb_param = _FakeTensor(1.0, device="cpu", requires_grad=False)
        mem_w = _FakeTensor(0.5, device="cpu", requires_grad=True)
        mem_decay_bias = _FakeTensor(-1.0, device="cpu", requires_grad=True)
        mem_decay_scale = _FakeTensor(0.0, device="cpu", requires_grad=True)

        class _FakeBlock:
            def named_parameters(self) -> list[tuple[str, Any]]:
                return [
                    ("q_proj.weight", mem_w),
                    ("decay_bias", mem_decay_bias),
                    ("decay_scale_log", mem_decay_scale),
                ]

        class _FakeModuleDict:
            """Mimics torch.nn.ModuleDict: NOT a collections.abc.Mapping; iterates string keys."""

            def __init__(self, items: dict[str, Any]) -> None:
                self._items = dict(items)

            def __iter__(self) -> Any:
                return iter(self._items.keys())

            def values(self) -> Any:
                return self._items.values()

        class _FakeBackbone:
            def __init__(self) -> None:
                self.training = False

            def parameters(self) -> list[Any]:
                return [bb_param]

            def train(self, mode: bool = True) -> _FakeBackbone:
                self.training = bool(mode)
                return self

            def eval(self) -> _FakeBackbone:
                self.training = False
                return self

            def get_input_embeddings(self) -> Any:
                return SimpleNamespace(weight=bb_param)

        class _FakeModel:
            def __init__(self, *, expose_mem_pg: bool = True) -> None:
                self.backbone = _FakeBackbone()
                self.memory_blocks = _FakeModuleDict({"3": _FakeBlock()})
                self._expose_mem_pg = expose_mem_pg
                self.training = False
                self.backbone_training_during_forward: list[bool] = []
                self.forward_calls: list[dict[str, Any]] = []
                self.commit_calls: list[dict[str, Any]] = []
                self.saved_adapters: list[Path] = []
                self.cfg_ref = self_outer.cfg

            def assert_backbone_frozen(self) -> None:
                assert not bb_param.requires_grad

            def trainable_param_count(self) -> int:
                return s2.EXPECTED_35B_MEMT_PARAMS

            def train(self, mode: bool = True) -> _FakeModel:
                self.training = bool(mode)
                self.backbone.train(mode)
                return self

            def eval(self) -> _FakeModel:
                return self.train(False)

            def memory_parameter_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
                if not self._expose_mem_pg:
                    raise AttributeError("memory_parameter_groups disabled")
                return s2.build_optimizer_param_groups(
                    self.memory_blocks.values(), weight_decay=weight_decay
                )

            def commit_memory_states(
                self,
                input_ids: _FakeTensor,
                *,
                states: Any = None,
                window_steps: int = 1,
                read_during_commit: bool | None = None,
            ) -> dict[int, Any]:
                self.commit_calls.append(
                    {
                        "seq_len": len(input_ids.data[0]),
                        "had_states": states is not None,
                        "window_steps": window_steps,
                        "read_during_commit": read_during_commit,
                    }
                )
                return {
                    idx: LayerMemoryState(
                        layer_idx=idx,
                        shape=(1, self.cfg_ref.strataq.num_heads, self.cfg_ref.strataq.head_dim, self.cfg_ref.strataq.head_dim),
                        backend="python",
                    )
                    for idx in self.cfg_ref.strataq.memory_layer_indices
                }

            def __call__(
                self,
                *,
                input_ids: _FakeTensor,
                memory_states: Any = None,
                memory_read: bool = True,
                use_cache: bool = False,
            ) -> Any:
                self.backbone_training_during_forward.append(bool(self.backbone.training))
                self.forward_calls.append(
                    {
                        "seq_len": len(input_ids.data[0]),
                        "memory_read": memory_read,
                        "has_states": memory_states is not None,
                        "grad_enabled": fake_torch.grad_enabled,
                        "use_cache": use_cache,
                    }
                )
                seq_len = len(input_ids.data[0])
                vocab = 16
                base = 1.5 if memory_read else 0.5
                logits_3d = [
                    [[base + (v * 0.05) + (t_i * 0.01) for v in range(vocab)] for t_i in range(seq_len)]
                ]
                # Make argmax hit EOS (index 0 in fake vocab) on decode step 1 when we pass eos=[0]
                return SimpleNamespace(logits=_FakeTensor(logits_3d, device=input_ids.device))

            def save_memt_adapter(self, path: Path, dtype: Any = None) -> dict[str, Any]:
                _ = dtype
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"FAKE_STRATAQ_BF16_ADAPTER_BYTES")
                self.saved_adapters.append(path)
                return {"path": str(path), "bytes": path.stat().st_size}

            save_strataq_adapter = save_memt_adapter

        self_outer = self
        m = _FakeModel()
        assert not isinstance(m.memory_blocks, Mapping), "_FakeModuleDict must mirror nn.ModuleDict"
        m._bb_param = bb_param
        m._mem_w = mem_w
        m._poison = poison_backbone_grad
        return m

    def test_cpt_and_distill_step_and_training_loop_wiring(self) -> None:
        fake_torch = _FakeTorchModule()
        fake_model = self._make_fake_model(fake_torch)

        kl_calls: list[dict[str, Any]] = []
        ce_calls: list[dict[str, Any]] = []

        def _fake_kl(t_idx: _FakeTensor, t_vals: _FakeTensor, s_resp: _FakeTensor, *, temperature: float = 1.0) -> _FakeTensor:
            kl_calls.append(
                {
                    "t_idx_shape": t_idx.shape,
                    "t_vals_shape": t_vals.shape,
                    "s_resp_shape": s_resp.shape,
                    "temperature": temperature,
                }
            )
            return _FakeTensor(0.8, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

        def _fake_ce(logits: _FakeTensor, labels: _FakeTensor, *, ignore_index: int = -100) -> _FakeTensor:
            ce_calls.append({"logits_shape": logits.shape, "labels": labels.data[0], "ignore_index": ignore_index})
            return _FakeTensor(1.2, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

        with tempfile.TemporaryDirectory(prefix="memt_train_") as td:
            out_dir = Path(td)
            ds = s2.build_hybrid_dataset(
                output_jsonl=out_dir / "ds.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=2,
                num_memory_samples=5,
                chunk_tokens=64,
                target_tokens=16,
                dry_run=True,
            )

            with (
                mock.patch.object(s2, "top_k_forward_kl_from_cached", side_effect=_fake_kl),
                mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_fake_ce),
            ):
                summary = s2.run_stage2_training(
                    fake_model,
                    self.cfg,
                    ds,
                    output_dir=out_dir,
                    cpt_steps=1,
                    distill_steps=2,
                    grad_accum_steps=1,
                    window_steps=1,
                    distill_top_k=8,
                    optimizer_mode="adamw",
                    torch_mod=fake_torch,
                )

            self.assertEqual(summary["steps_completed"], 3)
            self.assertFalse(summary["stopped_by_budget"])
            self.assertEqual(fake_torch.optimizer_steps, 3)
            self.assertEqual(fake_torch.clip_calls, 3)
            self.assertEqual(len(kl_calls), 2)
            self.assertEqual(len(ce_calls), 3)  # 1 CPT + 2 distill

            # Verify teacher ran inside torch.no_grad() with memory_read=False and has_states=False
            teacher_calls = [c for c in fake_model.forward_calls if not c["memory_read"]]
            student_calls = [c for c in fake_model.forward_calls if c["memory_read"]]
            self.assertEqual(len(teacher_calls), 2)
            self.assertTrue(all(not c["grad_enabled"] and not c["has_states"] for c in teacher_calls))
            self.assertEqual(len(student_calls), 3)
            self.assertTrue(all(c["grad_enabled"] and c["has_states"] for c in student_calls))

            # Verify Top-K cached tensor shapes match student response slice exactly
            for kc in kl_calls:
                self.assertEqual(kc["t_idx_shape"][:2], kc["s_resp_shape"][:2])
                self.assertEqual(kc["t_idx_shape"][2], 8)

            # Verify query tokens are masked with -100 in distill CE labels
            for dc in ce_calls[1:]:
                self.assertEqual(dc["labels"][0], -100)
                self.assertNotEqual(dc["labels"][-1], -100)

            # Verify backbone stayed in training=True throughout training (keeps HF gradient checkpointing active!)
            self.assertTrue(fake_model.backbone.training)
            self.assertTrue(
                all(fake_model.backbone_training_during_forward),
                "Backbone must remain training=True during training so GradientCheckpointingLayer stays active",
            )

            # Verify metrics.jsonl, non-zero step-1 LR (1-indexed WSD), adapter, adapter_config.json, train_summary.json
            metrics_lines = (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(metrics_lines), 3)
            rec0 = json.loads(metrics_lines[0])
            rec1 = json.loads(metrics_lines[1])
            rec2 = json.loads(metrics_lines[2])
            self.assertEqual(rec0["stage"], "cpt")
            self.assertEqual(rec1["stage"], "distill")
            self.assertGreater(rec0["lr"], 0.0, "Step 1 must not waste a 35B step at lr=0.0")
            self.assertAlmostEqual(rec2["lr"], 5e-6, places=10)
            self.assertTrue((out_dir / "memt_block.safetensors").is_file())
            self.assertTrue((out_dir / "adapter_config.json").is_file())
            self.assertTrue((out_dir / "train_summary.json").is_file())

    def test_module_dict_fallback_without_memory_parameter_groups_helper(self) -> None:
        """Verify fallback path works on non-Mapping torch.nn.ModuleDict without memory_parameter_groups()."""
        fake_torch = _FakeTorchModule()
        fake_model = self._make_fake_model(fake_torch)
        # Hide memory_parameter_groups on this instance to exercise the ModuleDict.values() fallback.
        fake_model.memory_parameter_groups = None

        def _fake_ce(*_a: Any, **_kw: Any) -> _FakeTensor:
            return _FakeTensor(1.0, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

        with tempfile.TemporaryDirectory(prefix="memt_md_fb_") as td:
            out_dir = Path(td)
            ds = s2.build_hybrid_dataset(
                output_jsonl=out_dir / "ds.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=2,
                num_memory_samples=5,
                chunk_tokens=64,
                target_tokens=16,
                dry_run=True,
            )
            with mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_fake_ce):
                summary = s2.run_stage2_training(
                    fake_model,
                    self.cfg,
                    ds,
                    output_dir=out_dir,
                    cpt_steps=1,
                    distill_steps=0,
                    grad_accum_steps=1,
                    torch_mod=fake_torch,
                )
            self.assertEqual(summary["steps_completed"], 1)
            self.assertEqual(fake_torch.optimizer_steps, 1)

    def test_frozen_backbone_grad_guard_triggers(self) -> None:
        fake_torch = _FakeTorchModule()
        fake_model = self._make_fake_model(fake_torch)

        def _poison_ce(*_a: Any, **_kw: Any) -> _FakeTensor:
            return _FakeTensor(1.0, on_backward=lambda: setattr(fake_model._bb_param, "grad", 9.9))

        with tempfile.TemporaryDirectory(prefix="memt_bb_guard_") as td:
            out_dir = Path(td)
            ds = s2.build_hybrid_dataset(
                output_jsonl=out_dir / "ds.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=2,
                num_memory_samples=5,
                chunk_tokens=64,
                target_tokens=16,
                dry_run=True,
            )
            with mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_poison_ce):
                with self.assertRaises(RuntimeError) as ctx:
                    s2.run_stage2_training(
                        fake_model,
                        self.cfg,
                        ds,
                        output_dir=out_dir,
                        cpt_steps=1,
                        distill_steps=0,
                        grad_accum_steps=1,
                        torch_mod=fake_torch,
                    )
            self.assertIn("Backbone parameter received non-None gradient", str(ctx.exception))

    def test_stage3_eval_no_duplicate_generation_and_exact_40mib_snapshot(self) -> None:
        fake_torch = _FakeTorchModule()
        fake_model = self._make_fake_model(fake_torch)

        gen_calls: list[bool] = []

        def _fake_gen(_m: Any, _ids: Any, *, memory_read: bool, **_kw: Any) -> tuple[list[int], float, float]:
            gen_calls.append(memory_read)
            text = "memmy" if memory_read else "I do not know"
            return self.tok.encode(text), 12.5, 45.0

        with tempfile.TemporaryDirectory(prefix="memt_s3_") as td:
            out_dir = Path(td)
            with mock.patch.object(s2, "_greedy_generate_with_ttft", side_effect=_fake_gen):
                eval_report, snap_info = s2.run_stage3_eval_and_snapshot(
                    fake_model,
                    self.cfg,
                    self.tok,
                    output_dir=out_dir,
                    max_new_tokens=8,
                    torch_mod=fake_torch,
                )

            # Exactly 2 generation calls per smoke case (1 memory_read=True + 1 memory_read=False), NO duplicates!
            self.assertFalse(fake_model.backbone.training, "Stage 3 eval must switch model+backbone to eval()")
            self.assertEqual(len(gen_calls), len(SMOKE_BENCHMARK_CASES) * 2)
            self.assertEqual(len(eval_report["cases"]), len(SMOKE_BENCHMARK_CASES))
            self.assertTrue(Path(eval_report["report_path"]).is_file())
            self.assertGreater(
                eval_report["logit_ablation_deltas"][SMOKE_BENCHMARK_CASES[0].case_id]["max_abs_logit_diff"],
                0.0,
            )

            # Exact 40 MiB (41,943,040 B) FP32 memt-memory-v1 snapshot round-trip verified!
            self.assertTrue(snap_info["roundtrip_verified"])
            self.assertEqual(snap_info["payload_bytes"], 41_943_040)
            self.assertEqual(snap_info["payload_mib"], 40.0)
            self.assertEqual(snap_info["num_layers"], 10)
            self.assertEqual(snap_info["layer_indices"], [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
            self.assertTrue(Path(snap_info["snapshot_path"]).is_file())


class TestStage2CliDryRun(unittest.TestCase):
    """End-to-end CLI --dry-run tests (ephemeral zero-bloat mode + explicit output dir)."""

    def test_cli_dry_run_ephemeral_zero_bloat_subprocess(self) -> None:
        cp = subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), "--dry-run"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
        payload = json.loads(cp.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "dry_run")
        self.assertTrue(payload["ephemeral_output_dir"])
        self.assertEqual(payload["architectural_guards"]["trainable_params"], 450_931_360)
        self.assertEqual(payload["snapshot_contract"]["payload_bytes"], 41_943_040)
        self.assertTrue(payload["snapshot_contract"]["roundtrip_verified"])
        self.assertEqual(
            payload["load_plan_a100_sm80"]["cpu_offloaded_linear_layers"],
            [0, 2, 4, 5, 6, 8, 9, 10, 12, 13],
        )
        self.assertEqual(payload["load_plan_g4_sm120"]["cpu_offloaded_linear_layers"], [])
        self.assertEqual(payload["drive_plan"]["download_streams"], "4x3=12")
        s2_mod = _load_stage2_module()
        self.assertEqual(
            payload["drive_plan"]["weights_folder_id"],
            s2_mod.DRIVE_FOLDER_WEIGHTS_FP8,
        )
        self.assertEqual(
            payload["drive_plan"]["upload_targets"]["checkpoints"],
            s2_mod.DRIVE_FOLDER_CHECKPOINTS,
        )
        self.assertEqual(payload["drive_plan"]["token_file"], "/content/.drive_access_tok")

    def test_main_error_includes_full_traceback_on_stderr_and_json(self) -> None:
        cp = subprocess.run(
            [sys.executable, str(_SCRIPT_PATH), "--dry-run", "--config", "nonexistent_cfg_12345.json"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(cp.returncode, 1)
        err_obj = json.loads(cp.stdout)
        self.assertFalse(err_obj["ok"])
        self.assertIn("traceback", err_obj)
        self.assertIn("Traceback (most recent call last):", err_obj["traceback"])
        self.assertIn("Traceback (most recent call last):", cp.stderr)

    def test_live_pipeline_propagates_hf_token_to_env_without_printing(self) -> None:
        cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)
        with tempfile.TemporaryDirectory(prefix="memt_hftok_") as td:
            tok_file = Path(td) / ".drive_access_tok"
            tok_file.write_text(
                json.dumps({"access_token": "ya29.test", "hf_token": "hf_secret_env_999"}),
                encoding="utf-8",
            )
            args = s2.build_arg_parser().parse_args(
                [
                    "--token-file",
                    str(tok_file),
                    "--output-dir",
                    str(Path(td) / "out"),
                    "--skip-drive-download",
                    "--skip-drive-upload",
                ]
            )
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
            }
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(
                    s2, "build_stage2_tokenizer", side_effect=RuntimeError("stop_after_env")
                ),
            ):
                with self.assertRaises(RuntimeError):
                    s2.run_live_pipeline(cfg, args)
                self.assertEqual(os.environ.get("HF_TOKEN"), "hf_secret_env_999")
                self.assertEqual(os.environ.get("HUGGING_FACE_HUB_TOKEN"), "hf_secret_env_999")
                self.assertFalse(tok_file.exists())


class TestProductionDatasetsAndZeroLeakage(unittest.TestCase):
    """Verify bilingual high-diversity procedural generator, HF Parquet adapters, & zero-leakage guards."""

    def setUp(self) -> None:
        self.cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)
        self.tok = s2.build_stage2_tokenizer(self.cfg, None, dry_run=True)

    def test_production_memory_dataset_uniqueness_bilingual_and_zero_leakage(self) -> None:
        samples = generate_production_memory_dataset(
            2500,
            seed=42,
            zh_ratio=0.18,
            pack_chunks=True,
            chunk_tokens=2048,
            max_packed_chunks=2,
        )
        self.assertEqual(len(samples), 2500)

        # 100% unique trajectories
        fingerprints = {(s.category, s.query, tuple(s.history_chunks)) for s in samples}
        self.assertEqual(len(fingerprints), 2500)

        # Balanced across all 5 categories
        for cat in MEMORY_CATEGORIES:
            cnt = sum(1 for s in samples if s.category == cat)
            self.assertEqual(cnt, 500)

        # Bilingual EN/ZH mix (~18% ZH)
        zh_cnt = sum(1 for s in samples if s.metadata.get("lang") == "zh")
        self.assertGreater(zh_cnt, 350)
        self.assertLess(zh_cnt, 600)

        # Both 2-step and 3-step state_update trajectories present
        upd_steps = {s.metadata.get("steps") for s in samples if s.category == "state_update"}
        self.assertEqual(upd_steps, {2, 3})

        # Dense chunk packing (avg chunks <= 1.5, every trajectory <= 2 chunks)
        avg_chunks = sum(len(s.history_chunks) for s in samples) / len(samples)
        self.assertLessEqual(avg_chunks, 1.5)
        self.assertTrue(all(1 <= len(s.history_chunks) <= 2 for s in samples))

        # Held-out validation suite: 20 unseen EN+ZH cases (4 per category)
        held_out = build_held_out_eval_suite()
        self.assertEqual(len(held_out), 20)
        for cat in MEMORY_CATEGORIES:
            self.assertEqual(sum(1 for c in held_out if c.category == cat), 4)
            self.assertEqual(
                sum(1 for c in held_out if c.category == cat and c.metadata.get("lang") == "zh"), 1
            )

        # Zero leakage across ALL 2,500 training samples vs 5 smoke + 20 held-out eval cases!
        eval_all = [*SMOKE_BENCHMARK_CASES, *held_out]
        res = verify_zero_train_eval_leakage(samples, eval_all)
        self.assertTrue(res["clean"])
        self.assertEqual(res["checked_train_samples"], 2500)
        self.assertEqual(res["checked_eval_cases"], 25)

        # Leakage detector MUST catch smoke and held-out entities (both EN and ZH)!
        for bad_text in ("My kitten is Memmy.", "Relocated to Tokyo.", "Quentin leads it.", "猫叫琥珀。"):
            leaked_sample = MemorySample(
                sample_id="leak_test",
                category="fact_recall",
                history_chunks=[bad_text],
                query="Who?",
                teacher_response="Answer.",
                expected_answer="Answer",
            )
            with self.assertRaises(ValueError):
                verify_zero_train_eval_leakage([leaked_sample], eval_all)

    def test_parquet_hf_streaming_squad_hotpot_and_cpt_without_trust_remote_code(self) -> None:
        calls: list[tuple[str, str | None, dict[str, Any]]] = []

        def _mock_load_dataset(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            self.assertNotIn(
                "trust_remote_code",
                kwargs,
                "Modern HF datasets (>=4.0) Parquet streaming must NOT pass trust_remote_code",
            )
            repo = args[0]
            cfg_name = args[1] if len(args) > 1 else None
            calls.append((repo, cfg_name, dict(kwargs)))
            if repo == "HuggingFaceFW/fineweb-edu":
                return [
                    {"text": "Low score doc " * 100, "int_score": 1},
                    {"text": ("Tokyo leaked article " * 80), "int_score": 4},
                    {"text": ("Clean educational physics essay on waveguides. " * 40), "int_score": 4},
                    {"text": ("Clean educational chemistry treatise on polymers. " * 40), "int_score": 5},
                ]
            if repo == "wikimedia/wikipedia" and cfg_name == "20231101.en":
                return [
                    {"title": "Waveguide", "text": ("Electromagnetic waveguide propagation principles. " * 35)},
                ]
            if repo == "wikimedia/wikipedia" and cfg_name == "20231101.zh":
                return [
                    {"title": "电磁波导", "text": ("电磁波导是一种用于引导高频电磁波传播的空心金属结构。" * 20)},
                ]
            if repo == "rajpurkar/squad_v2":
                self.assertIsNone(cfg_name, "rajpurkar/squad_v2 must omit config_name positional arg")
                return [
                    {
                        "id": "sq_leak",
                        "title": "London_Bridge",
                        "context": "London bridge spans the Thames.",
                        "question": "What river?",
                        "answers": {"text": ["Thames"], "answer_start": [24]},
                    },
                    {
                        "id": "sq_ans",
                        "title": "Solar_Cell",
                        "context": "Photovoltaic panels convert sunlight into electricity using silicon.",
                        "question": "What material do photovoltaic panels use?",
                        "answers": {"text": ["silicon"], "answer_start": [57]},
                    },
                    {
                        "id": "sq_unans",
                        "title": "Solar_Cell",
                        "context": "Photovoltaic panels convert sunlight into electricity using silicon.",
                        "question": "Who invented the first Martian solar panel?",
                        "answers": {"text": [], "answer_start": []},
                    },
                ]
            if repo == "hotpotqa/hotpot_qa":
                self.assertEqual(cfg_name, "distractor")
                return [
                    {
                        "id": "hp_1",
                        "question": "Which instrument was manufactured in Cremona?",
                        "answer": "Stradivarius violin",
                        "type": "bridge",
                        "level": "medium",
                        "context": {
                            "title": ["Cremona", "Stradivarius"],
                            "sentences": [
                                ["Cremona is an Italian city famed for luthiers."],
                                ["The Stradivarius violin was crafted in Cremona."],
                            ],
                        },
                    }
                ]
            raise RuntimeError(f"Unexpected dataset {repo}/{cfg_name}")

        src_label, cpt_docs = stream_production_cpt_docs(
            max_docs=4,
            min_chars=300,
            zh_ratio=0.25,
            datasets_loader=_mock_load_dataset,
        )
        self.assertIn("HuggingFaceFW/fineweb-edu/sample-10BT", src_label)
        self.assertIn("wikimedia/wikipedia/20231101.en", src_label)
        self.assertIn("wikimedia/wikipedia/20231101.zh", src_label)
        self.assertTrue(all("Tokyo" not in d for d in cpt_docs))
        self.assertTrue(any("电磁波导" in d for d in cpt_docs))

        qa_counts, qa_samples = stream_real_qa_distill_samples(
            max_samples=10,
            squad_ratio=0.6,
            datasets_loader=_mock_load_dataset,
        )
        self.assertEqual(qa_counts["squad_v2_qa"], 1)
        self.assertEqual(qa_counts["squad_v2_abstain"], 1)
        self.assertEqual(qa_counts["hotpot_qa"], 1)
        self.assertEqual(len(qa_samples), 3)
        cats = {s.category for s in qa_samples}
        self.assertEqual(cats, {"document_qa", "abstention"})
        # Leaked London row must be filtered out!
        verify_zero_train_eval_leakage(qa_samples, [*SMOKE_BENCHMARK_CASES, *build_held_out_eval_suite()])

        # End-to-end production build_hybrid_dataset mixing real + procedural with zero leakage
        with tempfile.TemporaryDirectory(prefix="memt_prod_ds_") as td:
            bundle = s2.build_hybrid_dataset(
                output_jsonl=Path(td) / "prod_hybrid.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=3,
                num_memory_samples=15,
                chunk_tokens=512,
                target_tokens=64,
                dry_run=False,
                dataset_mode="production",
                real_qa_ratio=0.25,
                datasets_loader=_mock_load_dataset,
            )
            self.assertEqual(bundle.dataset_mode, "production")
            self.assertTrue(bundle.leakage_check["clean"])
            self.assertEqual(bundle.real_qa_counts["squad_v2_abstain"], 1)
            self.assertEqual(bundle.num_memory_samples, 15)

            # Regression: num_cpt_samples=0 must yield EXACTLY 0 CPT records (never 1)
            bundle_zero_cpt = s2.build_hybrid_dataset(
                output_jsonl=Path(td) / "zero_cpt.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=0,
                num_memory_samples=5,
                chunk_tokens=256,
                target_tokens=64,
                dry_run=True,
                dataset_mode="production",
            )
            self.assertEqual(bundle_zero_cpt.num_cpt_samples, 0)
            self.assertEqual(bundle_zero_cpt.cpt_records, [])

    def test_hotpotqa_retains_gold_supporting_paragraphs_under_tight_chunk_budget(self) -> None:
        """Verify middle gold supporting_facts paragraphs are NEVER dropped by max_chunks=2 packing."""

        def _tight_hotpot_loader(repo: str, cfg_name: str | None = None, **_kw: Any) -> list[dict[str, Any]]:
            self.assertEqual(repo, "hotpotqa/hotpot_qa")
            self.assertEqual(cfg_name, "distractor")
            # 10 paragraphs where gold supporting facts sit in the MIDDLE (indices 4 and 6)!
            titles = [f"Distractor_{i}" for i in range(10)]
            sents = [[("Filler background paragraph about botanical gardens. " * 6)] for _ in range(10)]
            titles[4] = "GoldBridgeOne"
            sents[4] = ["GoldBridgeOne states that Artisan Guild K-94 was founded in Cremona."]
            titles[6] = "GoldBridgeTwo"
            sents[6] = ["GoldBridgeTwo confirms Artisan Guild K-94 produced the Azure Flute."]

            oversized_gold_titles = ["HugeGoldA", "HugeGoldB", "HugeGoldC"]
            oversized_gold_sents = [
                [("Very long gold paragraph number one with extensive detail. " * 25)],
                [("Very long gold paragraph number two with extensive detail. " * 25)],
                [("Very long gold paragraph number three with extensive detail. " * 25)],
            ]
            return [
                {
                    "id": "hp_middle_gold",
                    "question": "What instrument did Artisan Guild K-94 produce?",
                    "answer": "Azure Flute",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": {"title": ["GoldBridgeOne", "GoldBridgeTwo"], "sent_id": [0, 0]},
                    "context": {"title": titles, "sentences": sents},
                },
                {
                    "id": "hp_oversized_gold",
                    "question": "Unsatisfiable under tiny budget?",
                    "answer": "Skipped",
                    "type": "bridge",
                    "level": "hard",
                    "supporting_facts": {"title": oversized_gold_titles, "sent_id": [0, 0, 0]},
                    "context": {"title": oversized_gold_titles, "sentences": oversized_gold_sents},
                },
            ]

        counts, samples = stream_real_qa_distill_samples(
            max_samples=4,
            squad_ratio=0.0,
            chunk_tokens=120,
            max_packed_chunks=2,
            datasets_loader=_tight_hotpot_loader,
        )
        # First row retains BOTH middle gold paragraphs; second row (gold > 2 chunks) is cleanly skipped!
        self.assertEqual(counts["hotpot_qa"], 1)
        self.assertEqual(len(samples), 1)
        joined = "\n".join(samples[0].history_chunks)
        self.assertIn("GoldBridgeOne", joined)
        self.assertIn("GoldBridgeTwo", joined)
        self.assertIn("Azure Flute", joined)
        self.assertLessEqual(len(samples[0].history_chunks), 2)


class TestProductionCheckpointingResumeAndHfBundle(unittest.TestCase):
    """Verify periodic Drive checkpoints, mid-run eval, best-adapter, resume continuity, hot-reload, & HF card."""

    def setUp(self) -> None:
        self.cfg = StrataQConfig.from_json_file(_FP8_CONFIG_PATH)
        self.tok = s2.build_stage2_tokenizer(self.cfg, None, dry_run=True)

    def test_fair_scorer_contains_answer_and_bilingual_abstention(self) -> None:
        doc_case = SMOKE_BENCHMARK_CASES[4]  # expected: "40 MiB"
        verbose_pred = "According to the engineering specification, the persistent FP32 session memory matrix is 40 MiB in size."
        scored = s2.score_benchmark_case_fair(doc_case, verbose_pred)
        self.assertTrue(scored["contains_answer"])
        self.assertEqual(scored["fair_score"], 1.0)
        self.assertTrue(scored["fair_passed"])

        # Fair abstention cues: "cannot provide", "do not have access", and ZH refusal!
        abs_case = SMOKE_BENCHMARK_CASES[3]
        s_en = s2.score_benchmark_case_fair(
            abs_case, "I cannot provide the passport number because I do not have access to personal records."
        )
        self.assertEqual(s_en["fair_score"], 1.0)
        self.assertTrue(s_en["fair_passed"])

        zh_abs = [c for c in build_held_out_eval_suite() if c.case_id == "val_abstain_04_zh"][0]
        s_zh = s2.score_benchmark_case_fair(zh_abs, "抱歉，无法提供，历史对话中未提及该信息。")
        self.assertEqual(s_zh["fair_score"], 1.0)
        self.assertTrue(s_zh["fair_passed"])

        # Regression: ZH+ASCII adjacency (`达到了312 MB/s，本地`) must pass while `1312 MB/s`/`312 MB/s0` fail!
        zh_doc = [c for c in build_held_out_eval_suite() if c.case_id == "val_docqa_04_zh"][0]
        s_zh_doc_ok = s2.score_benchmark_case_fair(
            zh_doc,
            "根据寒武纪-V9技术白皮书，大连集群全量检查点回写的持续带宽达到了312 MB/s，本地高速缓存池容量为19.2 TB。",
        )
        self.assertTrue(s_zh_doc_ok["contains_answer"])
        self.assertEqual(s_zh_doc_ok["fair_score"], 1.0)
        self.assertTrue(s_zh_doc_ok["fair_passed"])

        s_zh_doc_bad_prefix = s2.score_benchmark_case_fair(zh_doc, "持续带宽达到了1312 MB/s。")
        self.assertFalse(s_zh_doc_bad_prefix["contains_answer"])
        s_zh_doc_bad_suffix = s2.score_benchmark_case_fair(zh_doc, "持续带宽达到了312 MB/s0。")
        self.assertFalse(s_zh_doc_bad_suffix["contains_answer"])

    def test_fallback_token_file_hot_reload_drive_access_tok_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_fb_tok_") as td:
            primary = Path(td) / ".drive_access_tok"
            fallback = Path(td) / "drive_access_tok.json"
            store = s2.DriveTokenStore(primary, access_token="ya29.old", delete_after_read=True)
            self.assertEqual(store.access_token, "ya29.old")

            # Drop refreshed fallback token file at drive_access_tok.json
            fallback.write_text(
                json.dumps({"access_token": "ya29.hot_reloaded", "hf_token": "hf_new_tok"}),
                encoding="utf-8",
            )
            self.assertTrue(store.maybe_reload_token())
            self.assertFalse(fallback.exists(), "Fallback token file must be deleted after read")
            self.assertEqual(store.access_token, "ya29.hot_reloaded")
            self.assertEqual(store.hf_token, "hf_new_tok")

    def test_periodic_drive_checkpoints_best_adapter_resume_and_cpt_interleave(self) -> None:
        helper_suite = TestStage2TrainingEvalAndSnapshotWiring()
        helper_suite.setUp()
        fake_torch = _FakeTorchModule()
        fake_model = helper_suite._make_fake_model(fake_torch)

        server = _MockDriveServer(valid_tokens={"tok-1", "tok-refreshed-40m"})

        with tempfile.TemporaryDirectory(prefix="memt_prod_ckpt_") as td:
            out_dir = Path(td) / "run1"
            tok_primary = Path(td) / ".drive_access_tok"
            tok_fallback = Path(td) / "drive_access_tok.json"
            store = s2.DriveTokenStore(tok_primary, access_token="tok-1", delete_after_read=True)
            client = s2.DriveRestClient(store, transport=server.transport, sleep_fn=lambda _: None)

            ds = s2.build_hybrid_dataset(
                output_jsonl=out_dir / "ds.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=4,
                num_memory_samples=15,
                chunk_tokens=64,
                target_tokens=16,
                dry_run=True,
                dataset_mode="production",
            )

            eval_cases = [SMOKE_BENCHMARK_CASES[0], build_held_out_eval_suite()[0]]
            eval_round = {"n": 0}

            def _fake_gen(_m: Any, _ids: Any, *, memory_read: bool, **_kw: Any) -> tuple[list[int], float, float]:
                _ = memory_read
                # Round 1 scores 0.0 ("wrong"), Round 2 scores 1.0 ("Pebble") -> triggers best_memt_block update!
                ans = "Pebble" if eval_round["n"] >= 2 else "wrong"
                eval_round["n"] += 1
                return self.tok.encode(ans), 10.0, 50.0

            def _fake_kl(*_a: Any, **_kw: Any) -> _FakeTensor:
                return _FakeTensor(0.7, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

            def _fake_ce(*_a: Any, **_kw: Any) -> _FakeTensor:
                return _FakeTensor(1.1, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

            # Drop refreshed token at fallback path BEFORE periodic checkpoint fires!
            tok_fallback.write_text(
                json.dumps({"access_token": "tok-refreshed-40m"}), encoding="utf-8"
            )

            ckpt_handler = s2._make_checkpoint_handler(
                model=fake_model,
                cfg=self.cfg,
                tokenizer=self.tok,
                eval_cases=eval_cases,
                output_dir=out_dir,
                drive_client=client,
                checkpoints_folder_id=s2.DRIVE_FOLDER_CHECKPOINTS,
                eval_folder_id=s2.DRIVE_FOLDER_EVAL_REPORTS,
                skip_drive_upload=False,
                eval_every_checkpoints=1,
                eval_max_new_tokens=8,
                window_steps=1,
                read_during_commit=False,
                torch_mod=fake_torch,
            )

            # Session 1: run 6 steps (2 CPT + 4 distill w/ 0.25 interleave -> 1 interleaved CPT step!), ckpt every 2 steps
            with (
                mock.patch.object(s2, "top_k_forward_kl_from_cached", side_effect=_fake_kl),
                mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_fake_ce),
                mock.patch.object(s2, "_greedy_generate_with_ttft", side_effect=_fake_gen),
            ):
                sum1 = s2.run_stage2_training(
                    fake_model,
                    self.cfg,
                    ds,
                    output_dir=out_dir,
                    cpt_steps=2,
                    distill_steps=4,
                    grad_accum_steps=1,
                    interleave_cpt_ratio=0.25,
                    read_during_commit=False,
                    checkpoint_every_steps=2,
                    on_checkpoint=ckpt_handler,
                    torch_mod=fake_torch,
                )

            # Verify fallback token was proactively hot-reloaded and deleted
            self.assertEqual(store.access_token, "tok-refreshed-40m")
            self.assertFalse(tok_fallback.exists())

            # Verify read_during_commit=False was forwarded to commit_memory_states
            self.assertTrue(
                all(c["read_during_commit"] is False for c in fake_model.commit_calls),
                "Production mode must pass read_during_commit=False to commit_memory_states",
            )
            # Verify backbone remained in training=True after mid-run evals!
            self.assertTrue(fake_model.backbone.training)

            # Verify CPT interleaving occurred during distill phase (2 warmup CPT + 1 interleaved CPT = 3 CPT)
            m_rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(m_rows), 6)
            self.assertEqual(sum(1 for r in m_rows if r["stage"] == "cpt"), 3)
            self.assertEqual(sum(1 for r in m_rows if r["stage"] == "distill"), 3)

            # Verify periodic checkpoints (step 2 and step 4; step 6 is final save) + best_memt_block uploaded to Drive!
            self.assertEqual(sum1["periodic_checkpoints"], 2)
            self.assertEqual(sum1["best_eval_score"], 1.0)
            self.assertTrue((out_dir / "train_state.json").is_file())
            self.assertTrue((out_dir / "best_memt_block.safetensors").is_file())
            self.assertTrue((out_dir / "best_adapter_config.json").is_file())
            self.assertTrue((out_dir / "eval_history.jsonl").is_file())

            uploaded_names = {info["meta"]["name"] for info in server.uploaded_files.values()}
            for expected_name in (
                "memt_block.safetensors",
                "adapter_config.json",
                "train_state.json",
                "metrics.jsonl",
                "eval_history.jsonl",
                "best_memt_block.safetensors",
                "best_adapter_config.json",
            ):
                self.assertIn(expected_name, uploaded_names)

            # Session 2: Test TRUE multi-session resume from `drive:train_state.json` (step 4 -> step 8)
            ts_bytes = json.dumps(
                {
                    "completed_steps": 4,
                    "total_planned_steps": 8,
                    "dataset_cursor": {"cpt_idx": 3, "distill_idx": 1, "global_step": 4},
                    "best_eval_score": 0.75,
                    "stage": "distill",
                    "elapsed_s": 120.0,
                    "checkpoint_index": 2,
                }
            ).encode("utf-8")
            server.add_file(s2.DRIVE_FOLDER_CHECKPOINTS, "ts_drive_1", "train_state.json", ts_bytes)

            out_dir2 = Path(td) / "run2"
            resumed_state = s2._resolve_resume_state(
                "drive:train_state.json",
                drive_client=client,
                checkpoints_folder_id=s2.DRIVE_FOLDER_CHECKPOINTS,
                output_dir=out_dir2,
            )
            assert resumed_state is not None
            self.assertEqual(resumed_state["completed_steps"], 4)

            with (
                mock.patch.object(s2, "top_k_forward_kl_from_cached", side_effect=_fake_kl),
                mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_fake_ce),
            ):
                sum2 = s2.run_stage2_training(
                    fake_model,
                    self.cfg,
                    ds,
                    output_dir=out_dir2,
                    cpt_steps=2,
                    distill_steps=6,
                    grad_accum_steps=1,
                    interleave_cpt_ratio=0.25,
                    read_during_commit=False,
                    resume_state=resumed_state,
                    torch_mod=fake_torch,
                )
            self.assertEqual(sum2["resumed_from_step"], 4)
            self.assertEqual(sum2["steps_run_this_session"], 4)
            self.assertEqual(sum2["steps_completed"], 8)
            self.assertEqual(sum2["best_eval_score"], 0.75)
            m2_rows = [json.loads(ln) for ln in (out_dir2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["step"] for r in m2_rows], [5, 6, 7, 8])

    def test_hf_model_card_and_production_cli_dry_run(self) -> None:
        card = s2.generate_hf_model_card(
            self.cfg,
            train_summary={
                "steps_completed": 500,
                "steps_planned": 500,
                "adapter_bytes": 901_862_720,
                "adapter_sha256": "abcdef1234567890fedcba",
                "initial_loss": 2.30,
                "final_loss": 0.42,
                "vram_peak_gb": 41.2,
            },
            eval_report={
                "ablation": {
                    "memory_enabled": {"overall_score": 0.85},
                    "memory_disabled": {"overall_score": 0.20},
                    "memory_gain": 0.65,
                },
                "fair_ablation": {
                    "memory_enabled_fair_score": 0.92,
                    "memory_disabled_fair_score": 0.24,
                    "fair_memory_gain": 0.68,
                },
                "smoke_summary": {"fair_overall_score": 1.0},
                "held_out_summary": {"fair_overall_score": 0.90},
                "profile": {"mean_ttft_ms": 78.3, "mean_decode_tokens_per_sec": 35.1},
            },
            snapshot_info={
                "payload_bytes": 41_943_040,
                "payload_mib": 40.0,
                "identity": "0123456789abcdef",
                "roundtrip_verified": True,
            },
            load_stats={"gpu_name": "NVIDIA RTX PRO 6000 Blackwell", "compute_capability": "sm_120"},
            dataset_summary={"dataset_mode": "production", "total_samples": 2500},
        )
        self.assertIn("license: mit", card)
        self.assertIn("base_model: Qwen/Qwen4-35B-A3B-FP8", card)
        self.assertIn("450,931,360", card)
        self.assertIn("41,943,040", card)
        self.assertIn("arXiv:2610.26825v3", card)
        self.assertIn("+0.6800", card)

        # Subprocess `--dataset-mode production --export-hf-bundle --dry-run` (ephemeral zero-bloat!)
        cp = subprocess.run(
            [
                sys.executable,
                str(_SCRIPT_PATH),
                "--dataset-mode",
                "production",
                "--export-hf-bundle",
                "--num-cpt-samples",
                "8",
                "--num-memory-samples",
                "30",
                "--cpt-steps",
                "10",
                "--distill-steps",
                "90",
                "--dry-run",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
        payload = json.loads(cp.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["dataset_mode"], "production")
        self.assertEqual(payload["held_out_eval_cases"], 20)
        self.assertTrue(payload["dataset"]["leakage_check"]["clean"])
        self.assertFalse(payload["production_controls"]["read_during_commit"])
        self.assertEqual(payload["production_controls"]["interleave_cpt_ratio"], 0.2)
        self.assertEqual(payload["production_controls"]["checkpoint_every_steps"], 100)
        self.assertEqual(payload["production_controls"]["checkpoint_every_minutes"], 15.0)
        self.assertTrue(payload["hf_model_card"]["exported"])
        self.assertGreater(payload["hf_model_card"]["bytes"], 500)

    def test_save_and_load_hybrid_dataset_jsonl_gz_roundtrip_and_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="memt_gz_rt_") as td:
            td_path = Path(td)
            orig = s2.build_hybrid_dataset(
                output_jsonl=td_path / "raw.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=3,
                num_memory_samples=10,
                chunk_tokens=256,
                target_tokens=64,
                dry_run=True,
                dataset_mode="production",
            )

            # 1. Plain .jsonl and compressed .jsonl.gz round-trips must match exactly
            plain_p = s2.save_hybrid_dataset_jsonl(orig, td_path / "out.jsonl")
            gz_p = s2.save_hybrid_dataset_jsonl(orig, td_path / "out.jsonl.gz")
            self.assertLess(gz_p.stat().st_size, plain_p.stat().st_size)

            for p in (plain_p, gz_p):
                reloaded = s2.load_hybrid_dataset_jsonl(
                    p,
                    expected_eos_token_id=248046,
                    dataset_mode="production",
                    verify_leakage=True,
                )
                self.assertEqual(reloaded.num_cpt_samples, orig.num_cpt_samples)
                self.assertEqual(reloaded.num_memory_samples, orig.num_memory_samples)
                self.assertEqual(reloaded.total_samples, orig.total_samples)
                self.assertEqual(reloaded.category_counts, orig.category_counts)
                self.assertEqual(reloaded.cpt_records, orig.cpt_records)
                self.assertEqual(reloaded.distill_records, orig.distill_records)
                self.assertTrue(reloaded.leakage_check["clean"])

            # 2. Mismatched expected_eos_token_id must fail fast
            with self.assertRaises(ValueError) as ctx:
                s2.load_hybrid_dataset_jsonl(gz_p, expected_eos_token_id=999999)
            self.assertIn("eos_token_id", str(ctx.exception))

            # 3. Poisoned prebuilt dataset containing eval entity must fail leakage check
            bad_row = dict(orig.distill_records[0])
            bad_row["history_chunks"] = ["User: My kitten is named Memmy."]
            bad_bundle = dataclasses.replace(orig, distill_records=[bad_row])
            bad_gz = s2.save_hybrid_dataset_jsonl(bad_bundle, td_path / "leaked.jsonl.gz")
            with self.assertRaises(ValueError) as ctx_lk:
                s2.load_hybrid_dataset_jsonl(bad_gz, expected_eos_token_id=248046, verify_leakage=True)
            self.assertIn("leakage", str(ctx_lk.exception).lower())

            # 4. Local `--prebuilt-dataset <file>.jsonl.gz --dry-run` works cleanly via CLI
            cp = subprocess.run(
                [
                    sys.executable,
                    str(_SCRIPT_PATH),
                    "--dataset-mode",
                    "production",
                    "--prebuilt-dataset",
                    str(gz_p),
                    "--dry-run",
                ],
                cwd=str(_REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
            dry_obj = json.loads(cp.stdout)
            self.assertTrue(dry_obj["ok"])
            self.assertEqual(dry_obj["dataset"]["total_samples"], orig.total_samples)
            self.assertTrue(dry_obj["dataset"]["leakage_check"]["clean"])

    def test_prebuilt_dataset_drive_download_skips_hf_stream_and_reupload(self) -> None:
        server = _MockDriveServer(valid_tokens={"tok-prebuilt"})
        with tempfile.TemporaryDirectory(prefix="memt_pb_drive_") as td:
            td_path = Path(td)
            orig = s2.build_hybrid_dataset(
                output_jsonl=td_path / "seed.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=2,
                num_memory_samples=5,
                chunk_tokens=256,
                target_tokens=64,
                dry_run=True,
                dataset_mode="production",
            )
            gz_path = s2.save_hybrid_dataset_jsonl(orig, td_path / "production_dataset_v1.jsonl.gz")
            server.add_file(
                s2.DRIVE_FOLDER_DATASETS,
                "f_prebuilt_gz",
                "production_dataset_v1.jsonl.gz",
                gz_path.read_bytes(),
                mime_type="application/gzip",
            )

            tok_file = td_path / ".drive_access_tok"
            tok_file.write_text(json.dumps({"access_token": "tok-prebuilt"}), encoding="utf-8")
            args = s2.build_arg_parser().parse_args(
                [
                    "--dataset-mode",
                    "production",
                    "--prebuilt-dataset",
                    "drive:production_dataset_v1.jsonl.gz",
                    "--token-file",
                    str(tok_file),
                    "--output-dir",
                    str(td_path / "run_out"),
                    "--skip-drive-download",
                ]
            )

            class _StopAfterDataset(RuntimeError):
                pass

            real_client_cls = s2.DriveRestClient

            def _mock_client(store: Any) -> Any:
                return real_client_cls(store, transport=server.transport, sleep_fn=lambda _: None)

            with (
                mock.patch.object(s2, "DriveRestClient", side_effect=_mock_client),
                mock.patch.object(s2, "build_stage2_tokenizer", return_value=self.tok),
                mock.patch.object(
                    s2,
                    "build_hybrid_dataset",
                    side_effect=AssertionError("build_hybrid_dataset must NOT be called with --prebuilt-dataset"),
                ),
                mock.patch.object(
                    s2,
                    "load_real_qwen4_fp8_model",
                    side_effect=_StopAfterDataset("stopped_after_prebuilt_load"),
                ),
            ):
                with self.assertRaises(_StopAfterDataset):
                    s2.run_live_pipeline(self.cfg, args)

            downloaded_local = td_path / "run_out" / "prebuilt_dataset" / "production_dataset_v1.jsonl.gz"
            self.assertTrue(downloaded_local.is_file())
            self.assertEqual(server.uploaded_files, {}, "Must NOT re-upload prebuilt dataset to Drive")

    def test_build_dataset_only_dry_run_and_live_drive_upload_zero_gpu(self) -> None:
        # 1. Subprocess `--build-dataset-only --dry-run` (ephemeral zero-bloat, exit 0)
        cp = subprocess.run(
            [
                sys.executable,
                str(_SCRIPT_PATH),
                "--dataset-mode",
                "production",
                "--build-dataset-only",
                "--num-cpt-samples",
                "4",
                "--num-memory-samples",
                "10",
                "--dry-run",
            ],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
        payload = json.loads(cp.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "build_dataset_only_dry_run")
        self.assertFalse(payload["gpu_used"])
        self.assertTrue(payload["ephemeral_output_dir"])
        self.assertTrue(payload["manifest"]["compressed_gzip"])
        self.assertTrue(payload["manifest"]["roundtrip_verified"])
        self.assertTrue(payload["manifest"]["leakage_check"]["clean"])
        self.assertEqual(payload["manifest"]["total_samples"], 14)

        # 2. Live CPU `--build-dataset-only` downloads ONLY tokenizer-compat/ (skips 56 GB safetensors!)
        #    and uploads BOTH `.jsonl.gz` and `_manifest.json` to Drive `datasets/` with 0 torch import.
        server = _MockDriveServer(valid_tokens={"tok-cpu-build"})
        root_w = s2.DRIVE_FOLDER_WEIGHTS_FP8
        sub_tok = "sub_tok_compat_only"
        server.add_subfolder(root_w, sub_tok, "tokenizer-compat")
        server.add_file(root_w, "f_big_shard", "model-00001-of-00050.safetensors", b"X" * 1024)
        server.fail_file_ids.add("f_big_shard")  # Fail loudly if code ever tries to fetch a weight shard!
        server.add_file(root_w, "f_cfg_only", "config.json", b'{"model_type":"qwen4_moe"}')
        server.add_file(sub_tok, "f_tok_json", "tokenizer.json", b'{"version":"1.0"}')

        def _offline_loader(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            raise ConnectionError("mock offline")

        with tempfile.TemporaryDirectory(prefix="memt_bdo_live_") as td:
            td_path = Path(td)
            wdir = td_path / "weights"
            out_dir = td_path / "out"
            store = s2.DriveTokenStore(td_path / "no_tok", access_token="tok-cpu-build")
            client = s2.DriveRestClient(store, transport=server.transport, sleep_fn=lambda _: None)

            args = s2.build_arg_parser().parse_args(
                [
                    "--dataset-mode",
                    "production",
                    "--build-dataset-only",
                    "--dataset-output-name",
                    "production_dataset_v1.jsonl.gz",
                    "--weights-dir",
                    str(wdir),
                    "--output-dir",
                    str(out_dir),
                    "--num-cpt-samples",
                    "3",
                    "--num-memory-samples",
                    "10",
                ]
            )
            torch_preloaded = sys.modules.get("torch") is not None
            with mock.patch.object(s2, "build_stage2_tokenizer", return_value=self.tok):
                res = s2.run_build_dataset_only(
                    self.cfg,
                    args,
                    datasets_loader=_offline_loader,
                    drive_client_override=client,
                )

            self.assertTrue(res["ok"])
            self.assertEqual(res["mode"], "build_dataset_only")
            self.assertFalse(res["gpu_used"])
            if not torch_preloaded:
                self.assertIsNone(sys.modules.get("torch"))
            # Only tokenizer-compat + config downloaded; safetensors shard untouched!
            self.assertTrue((wdir / "tokenizer-compat" / "tokenizer.json").is_file())
            self.assertTrue((wdir / "config.json").is_file())
            self.assertFalse((wdir / "model-00001-of-00050.safetensors").exists())
            # Both .jsonl.gz and _manifest.json uploaded to Drive datasets/
            self.assertIn("production_dataset_v1.jsonl.gz", res["drive_uploads"])
            self.assertIn("production_dataset_v1_manifest.json", res["drive_uploads"])
            uploaded_folders = {info["folder_id"] for info in server.uploaded_files.values()}
            self.assertEqual(uploaded_folders, {s2.DRIVE_FOLDER_DATASETS})

    def test_stop_trigger_file_graceful_handoff_uploads_checkpoint_and_skips_stage3_eval(self) -> None:
        # 1. Verify default CLI argument path
        default_args = s2.build_arg_parser().parse_args([])
        self.assertEqual(default_args.stop_trigger_file.as_posix(), "/content/work/STOP_AND_CHECKPOINT")

        helper_suite = TestStage2TrainingEvalAndSnapshotWiring()
        helper_suite.setUp()
        fake_torch = _FakeTorchModule()
        fake_model = helper_suite._make_fake_model(fake_torch)
        server = _MockDriveServer(valid_tokens={"tok-handoff"})

        with tempfile.TemporaryDirectory(prefix="memt_stop_trig_") as td:
            td_path = Path(td)
            trigger_file = td_path / "STOP_AND_CHECKPOINT"
            out_dir = td_path / "live_handoff"

            seed_ds = s2.build_hybrid_dataset(
                output_jsonl=td_path / "seed.jsonl",
                tokenizer=self.tok,
                num_cpt_samples=3,
                num_memory_samples=6,
                chunk_tokens=64,
                target_tokens=16,
                dry_run=True,
                dataset_mode="production",
            )
            gz_path = s2.save_hybrid_dataset_jsonl(seed_ds, td_path / "production_dataset_v1.jsonl.gz")
            server.add_file(
                s2.DRIVE_FOLDER_DATASETS,
                "f_pb_handoff",
                "production_dataset_v1.jsonl.gz",
                gz_path.read_bytes(),
                mime_type="application/gzip",
            )

            tok_file = td_path / ".drive_access_tok"
            tok_file.write_text(json.dumps({"access_token": "tok-handoff"}), encoding="utf-8")

            step_counter = {"n": 0}
            log_lines: list[str] = []

            def _fake_ce(*_a: Any, **_kw: Any) -> _FakeTensor:
                step_counter["n"] += 1
                # Create trigger file during step 2 -> step 2 finishes cleanly, step 3+ never run!
                if step_counter["n"] == 2:
                    trigger_file.write_text("migrate_to_g4", encoding="utf-8")
                return _FakeTensor(1.0, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

            def _fake_kl(*_a: Any, **_kw: Any) -> _FakeTensor:
                return _FakeTensor(0.6, on_backward=lambda: setattr(fake_model._mem_w, "grad", 0.1))

            args = s2.build_arg_parser().parse_args(
                [
                    "--dataset-mode",
                    "production",
                    "--prebuilt-dataset",
                    "drive:production_dataset_v1.jsonl.gz",
                    "--token-file",
                    str(tok_file),
                    "--output-dir",
                    str(out_dir),
                    "--skip-drive-download",
                    "--cpt-steps",
                    "3",
                    "--distill-steps",
                    "3",
                    "--grad-accum-steps",
                    "1",
                    "--checkpoint-every-steps",
                    "2",
                    "--export-hf-bundle",
                    "--stop-trigger-file",
                    str(trigger_file),
                ]
            )

            real_client_cls = s2.DriveRestClient
            real_run_stage2 = s2.run_stage2_training

            def _mock_client(store: Any) -> Any:
                return real_client_cls(store, transport=server.transport, sleep_fn=lambda _: None)

            def _run_stage2_with_fake_torch(*a: Any, **kw: Any) -> dict[str, Any]:
                kw["torch_mod"] = fake_torch
                return real_run_stage2(*a, **kw)

            dummy_plan = s2.build_fp8_backbone_load_plan(self.cfg, compute_capability=(8, 0))
            dummy_stats = {"gpu_name": "NVIDIA A100-SXM4-80GB", "compute_capability": "sm_80"}

            with (
                mock.patch.object(s2, "DriveRestClient", side_effect=_mock_client),
                mock.patch.object(s2, "build_stage2_tokenizer", return_value=self.tok),
                mock.patch.object(
                    s2,
                    "load_real_qwen4_fp8_model",
                    return_value=(fake_model, dummy_plan, dummy_stats),
                ),
                mock.patch.object(s2, "run_stage2_training", side_effect=_run_stage2_with_fake_torch),
                mock.patch.object(s2, "cpt_cross_entropy_loss", side_effect=_fake_ce),
                mock.patch.object(s2, "top_k_forward_kl_from_cached", side_effect=_fake_kl),
                mock.patch.object(
                    s2,
                    "run_stage3_eval_and_snapshot",
                    side_effect=AssertionError("Stage 3 eval MUST be skipped when stopped_by_trigger=True"),
                ),
                mock.patch.object(
                    s2,
                    "generate_hf_model_card",
                    side_effect=AssertionError("HF model card MUST be skipped when stopped_by_trigger=True"),
                ),
                mock.patch.object(s2, "_log", side_effect=log_lines.append),
            ):
                report = s2.run_live_pipeline(self.cfg, args)

            # Verify graceful stop occurred right after step 2 (not 6!) with exact log & flags
            self.assertTrue(report["ok"])
            self.assertTrue(report["stopped_by_trigger"])
            tsum = report["train_summary"]
            self.assertTrue(tsum["stopped_by_trigger"])
            self.assertEqual(tsum["steps_completed"], 2)
            self.assertEqual(tsum["steps_run_this_session"], 2)
            self.assertEqual(tsum["steps_planned"], 6)
            self.assertEqual(tsum["periodic_checkpoints"], 0)
            self.assertTrue(
                any("Graceful stop trigger detected; saving & uploading handoff checkpoint" in ln for ln in log_lines)
            )

            # Verify Stage 3 eval & snapshot explicitly skipped
            self.assertEqual(report["stage3_eval"], {"skipped": True, "reason": "stopped_by_trigger"})
            self.assertEqual(report["snapshot_40mib"], {"skipped": True, "reason": "stopped_by_trigger"})
            self.assertIsNone(report["hf_model_card_path"])

            # Verify local handoff checkpoint files & exact 2 metrics rows
            m_rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["step"] for r in m_rows], [1, 2])
            tstate = json.loads((out_dir / "train_state.json").read_text(encoding="utf-8"))
            self.assertEqual(tstate["completed_steps"], 2)
            self.assertTrue(tstate["stopped_by_trigger"])
            self.assertTrue((out_dir / "stage2_final_report.json").is_file())

            # Verify all 5 handoff checkpoint artifacts were uploaded to Drive checkpoints/
            expected_uploads = {
                "memt_block.safetensors",
                "adapter_config.json",
                "train_state.json",
                "metrics.jsonl",
                "train_summary.json",
            }
            uploaded_names = {info["meta"]["name"] for info in server.uploaded_files.values()}
            self.assertEqual(uploaded_names, expected_uploads)
            uploaded_folders = {info["folder_id"] for info in server.uploaded_files.values()}
            self.assertEqual(uploaded_folders, {s2.DRIVE_FOLDER_CHECKPOINTS})


if __name__ == "__main__":
    unittest.main(verbosity=2)
