#!/usr/bin/env python3
"""Stage 2 Real Qwen4-35B-A3B-FP8 StrataQ Training + Stage 3 Eval Autonomous Colab Runner.

Clean-room MIT implementation for **StrataQ** derived strictly from MemT-1.0 (arXiv 2610.26825v3,
``MemTensor/MemT-1.0``) and public Apache-2.0 Hugging Face ``transformers >= 5.27.1`` ``qwen4_moe`` APIs.

Pure Python 3.11+ standard library at import time (zero eager ``torch``,
``transformers``, ``datasets``, or ``huggingface_hub`` imports). Supports:
1. Fast 12-stream (4 files x 3 Range threads) Google Drive REST API v3 weight
   downloader with in-memory token store (deletes ``/content/.drive_access_tok``
   immediately after read), exact-size resume skip, 429/5xx retry backoff, and
   automatic Hugging Face ``hf_xet`` / ``hf_hub_download`` fallback.
2. Compute-capability-aware ``Qwen/Qwen4-35B-A3B-FP8`` frozen-backbone loader:
   - Native FP8 GPUs (``sm_89+``, e.g. ``G4_96GB`` ``sm_120``, ``H100_80GB``
     ``sm_90``): all 40 non-PLE layers on ``cuda:0``, 20.48B Layer-2 PLE on CPU.
   - Ampere ``A100_80GB`` (``sm_80``, where ``FineGrainedFP8HfQuantizer``
     auto-dequantizes to BF16): QSA-pinned hybrid ``device_map`` offloading early
     non-QSA linear layers to CPU (preserving all 10 QSA MemT layers + PLE siblings
     + embed/norm/lm_head on ``cuda:0``) for ~24-27 GB VRAM training headroom.
3. Hybrid dataset pipeline mixing public ungated HF long-context corpora
   (``fineweb-edu`` -> ``wikipedia`` -> ``wikitext``) packed at ``chunk_tokens=2048``
   with deterministic 5-category synthetic memory trajectories from ``strataq.data``,
   saved as JSONL and persisted to Google Drive ``datasets/``.
4. Stage 1 CPT (commit -> read -> shifted CE) + Stage 2 Top-64 Forward KL
   distillation using the SAME frozen backbone (``memory_read=False`` teacher pass
   under ``torch.no_grad()``, zero second 35B model copy in VRAM), WSD LR schedule,
   Appendix B.2 zero-WD decay parameter groups, and ``--max-train-minutes`` budget.
5. Post-training Stage 3 eval (5 canonical smoke cases including "kitten named memmy",
   ``memory_read=False`` ablation delta, TTFT/VRAM profile), exact 40 MiB
   (``41,943,040`` B) FP32 ``memt-memory-v1`` snapshot round-trip verification, and
   64 MiB chunked resumable Drive REST API v3 uploads (HTTP 200 size-verified).
6. ``--dry-run`` mode runnable purely on CPU/stdlib with zero GPU or network access.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import gzip
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from strataq.backbone.adapter import (  # noqa: E402
    MIN_TRANSFORMERS_VERSION,
    PLE_NO_PLACEMENT_PARAM,
    validate_attn_implementation,
)
from strataq.backbone.ple_offload import (  # noqa: E402
    build_ple_device_map,
    get_ple_zero_based_layer_indices,
)
from strataq.config import (  # noqa: E402
    ConfigValidationError,
    StrataQConfig,
    plan_colab_resources,
)
from strataq.data.chunking import (  # noqa: E402
    DEFAULT_CHUNK_TOKENS,
    DEFAULT_EOS_TOKEN_ID,
    chunk_token_sequence,
    pack_trajectories,
)
from strataq.data.production_datasets import (  # noqa: E402
    FORBIDDEN_TRAIN_ENTITIES,
    build_held_out_eval_suite,
    generate_production_memory_dataset,
    stream_production_cpt_docs,
    stream_real_qa_distill_samples,
    verify_zero_train_eval_leakage,
)
from strataq.data.synthetic_datasets import (  # noqa: E402
    MEMORY_CATEGORIES,
    MemorySample,
    generate_synthetic_memory_dataset,
)
from strataq.eval.benchmarks import (  # noqa: E402
    SMOKE_BENCHMARK_CASES,
    BenchmarkCase,
    run_ablation_study,
    score_benchmark_case,
)
from strataq.eval.metrics import (  # noqa: E402
    ABSTENTION_CUES,
    normalize_text,
    score_rule_application,
)
from strataq.memory.state import LayerMemoryState  # noqa: E402
from strataq.snapshot import (  # noqa: E402
    SNAPSHOT_FORMAT,
    compute_snapshot_identity,
    hash_tokenizer_template,
    inspect_memory_snapshot,
    load_memory_snapshot,
    save_memory_snapshot,
)
from strataq.tokenizer import (  # noqa: E402
    QWEN4_EOS_TOKEN_IDS,
    Qwen4ChatAdapter,
    load_hf_tokenizer,
)
from strataq.training.losses import (  # noqa: E402
    cpt_cross_entropy_loss,
    top_k_forward_kl_from_cached,
)
from strataq.training.schedule import (  # noqa: E402
    WSDSchedule,
    build_optimizer_param_groups,
)
from strataq.training.trainer import StrataQTrainer, TrainConfig  # noqa: E402

MemTQwen4Config = StrataQConfig
MemTTrainer = StrataQTrainer

# ---------------------------------------------------------------------------
# Locked Operational Constants
# ---------------------------------------------------------------------------

DEFAULT_TOKEN_FILE: Final[str] = "/content/.drive_access_tok"
DEFAULT_FALLBACK_TOKEN_FILE: Final[str] = "/content/drive_access_tok.json"
DEFAULT_WEIGHTS_DIR: Final[str] = "/content/weights/Qwen4-35B-A3B-FP8"
DEFAULT_OUTPUT_DIR: Final[str] = "/content/work/runs/stage2_real_qwen4_fp8"
DEFAULT_STOP_TRIGGER_FILE: Final[str] = "/content/work/STOP_AND_CHECKPOINT"
_CAND_STRATAQ_FP8_CFG: Final[Path] = _REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_strataq.json"
DEFAULT_CONFIG_PATH: Final[Path] = (
    _CAND_STRATAQ_FP8_CFG
    if _CAND_STRATAQ_FP8_CFG.is_file()
    else _REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_memt.json"
)
DEFAULT_HF_REPO_ID: Final[str] = "Qwen/Qwen4-35B-A3B-FP8"

DRIVE_FOLDER_WEIGHTS_FP8: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_WEIGHTS_FP8_ID", "YOUR_DRIVE_WEIGHTS_FP8_FOLDER_ID"
)
DRIVE_FOLDER_DATASETS: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_DATASETS_ID", "YOUR_DRIVE_DATASETS_FOLDER_ID"
)
DRIVE_FOLDER_CHECKPOINTS: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_CHECKPOINTS_ID", "YOUR_DRIVE_CHECKPOINTS_FOLDER_ID"
)
DRIVE_FOLDER_EVAL_REPORTS: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_EVAL_REPORTS_ID", "YOUR_DRIVE_EVAL_REPORTS_FOLDER_ID"
)
DRIVE_FOLDER_SNAPSHOTS: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_SNAPSHOTS_ID", "YOUR_DRIVE_SNAPSHOTS_FOLDER_ID"
)

DRIVE_API_FILES_URL: Final[str] = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_FILES_URL: Final[str] = "https://www.googleapis.com/upload/drive/v3/files"
DRIVE_FOLDER_MIME: Final[str] = "application/vnd.google-apps.folder"

UPLOAD_CHUNK_BYTES: Final[int] = 64 * 1024 * 1024  # 64 MiB (multiple of 256 KiB)
DOWNLOAD_STREAM_CHUNK_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB stream buffer (<50 MiB across 12 threads)
RANGE_MIN_SPLIT_BYTES: Final[int] = 8 * 1024 * 1024  # Split into Range streams above 8 MiB
RETRYABLE_HTTP_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})

EXPECTED_35B_STRATAQ_PARAMS: Final[int] = 450_931_360
EXPECTED_35B_MEMT_PARAMS: Final[int] = EXPECTED_35B_STRATAQ_PARAMS
EXPECTED_35B_STATE_BYTES_FP32: Final[int] = 41_943_040
EXPECTED_35B_QSA_LAYERS: Final[tuple[int, ...]] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
DEFAULT_SM80_CPU_OFFLOAD_COUNT: Final[int] = 10

HF_CORPUS_CANDIDATES: Final[tuple[tuple[str, str, str], ...]] = (
    ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    ("wikimedia/wikipedia", "20231101.en", "text"),
    ("Salesforce/wikitext", "wikitext-103-raw-v1", "text"),
)

_SAFE_DRIVE_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    sys.stderr.write(f"[stage2 {ts}Z] {msg}\n")
    sys.stderr.flush()


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_jsonable(v) for v in obj]
    return repr(obj)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_to_jsonable(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_relative_posix_path(rel_path: str) -> str:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError(f"Invalid empty relative path: {rel_path!r}")
    if "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = rel_path.split("/")
    for part in parts:
        if part in ("", ".", "..") or ":" in part:
            raise ValueError(f"Path traversal or illegal component in {rel_path!r}")
    return "/".join(parts)


# ---------------------------------------------------------------------------
# 1. In-Memory Token Store & 12-Stream Google Drive REST API v3 Client
# ---------------------------------------------------------------------------


class DriveRestError(RuntimeError):
    """Raised when a Google Drive REST API v3 operation fails after retries."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DriveTokenStore:
    """In-memory OAuth/HF token holder that immediately deletes temp token files on read."""

    def __init__(
        self,
        token_file: str | Path = DEFAULT_TOKEN_FILE,
        *,
        fallback_token_files: Sequence[str | Path] | None = None,
        access_token: str | None = None,
        quota_project: str | None = None,
        hf_token: str | None = None,
        delete_after_read: bool = True,
    ) -> None:
        self.token_file: Path = Path(token_file)
        if fallback_token_files is None:
            sibling_json = self.token_file.parent / "drive_access_tok.json"
            fb_list = [sibling_json] if sibling_json != self.token_file else []
        else:
            fb_list = [Path(p) for p in fallback_token_files if Path(p) != self.token_file]
        self.fallback_token_files: tuple[Path, ...] = tuple(fb_list)
        self.delete_after_read: bool = bool(delete_after_read)
        self._lock = threading.Lock()
        self._access_token: str = (access_token or "").strip()
        self._quota_project: str = (quota_project or "").strip()
        self._hf_token: str = (hf_token or os.environ.get("HF_TOKEN", "")).strip()
        self.load_count: int = 0
        if not self._access_token:
            self.maybe_reload_token()

    def __repr__(self) -> str:
        return (
            f"DriveTokenStore(has_access_token={bool(self._access_token)}, "
            f"has_quota_project={bool(self._quota_project)}, "
            f"has_hf_token={bool(self._hf_token)}, load_count={self.load_count})"
        )

    def _candidate_token_files(self) -> tuple[Path, ...]:
        return (self.token_file, *self.fallback_token_files)

    def _load_one_file_locked(self, path: Path) -> bool:
        if not path.is_file():
            return False
        raw_text = path.read_text(encoding="utf-8")
        if self.delete_after_read:
            with contextlib.suppress(OSError):
                path.unlink()
        data = json.loads(raw_text)
        if not isinstance(data, Mapping):
            raise DriveRestError("Token file must contain a JSON object")
        tok = str(data.get("access_token") or "").strip()
        if tok:
            self._access_token = tok
        qp = str(data.get("quota_project") or "").strip()
        if qp:
            self._quota_project = qp
        hft = str(data.get("hf_token") or "").strip()
        if hft:
            self._hf_token = hft
        self.load_count += 1
        return bool(self._access_token)

    def load_from_file(self, path: str | Path | None = None) -> bool:
        """Read token JSON into RAM and immediately delete the on-disk token file."""
        target = self.token_file if path is None else Path(path)
        with self._lock:
            return self._load_one_file_locked(target)

    def maybe_reload_token(self) -> bool:
        """Reload refreshed token JSON from primary or fallback file (deleting it immediately)."""
        reloaded = False
        with self._lock:
            for cand in self._candidate_token_files():
                if cand.is_file():
                    if self._load_one_file_locked(cand):
                        reloaded = True
        return reloaded

    @property
    def access_token(self) -> str:
        with self._lock:
            return self._access_token

    @property
    def quota_project(self) -> str:
        with self._lock:
            return self._quota_project

    @property
    def hf_token(self) -> str:
        with self._lock:
            return self._hf_token

    def auth_headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        self.maybe_reload_token()
        with self._lock:
            tok = self._access_token
            qp = self._quota_project
        if not tok:
            raise DriveRestError(
                f"No Google Drive OAuth access_token available in memory or at {self.token_file}"
            )
        headers: dict[str, str] = {"Authorization": f"Bearer {tok}"}
        if qp:
            headers["x-goog-user-project"] = qp
        if extra:
            headers.update(extra)
        return headers


@dataclass(frozen=True)
class DriveRemoteFile:
    """Descriptor for a remote file inside a Google Drive folder tree."""

    file_id: str
    name: str
    rel_path: str
    size: int
    mime_type: str = "application/octet-stream"


@dataclass(frozen=True)
class WeightDownloadSummary:
    """Telemetry summary for the 12-stream Drive weight download with HF fallback."""

    dest_dir: str
    total_files: int
    skipped_complete: int
    downloaded_drive: int
    downloaded_hf_fallback: int
    total_bytes: int
    downloaded_bytes: int
    elapsed_s: float
    mib_per_sec: float
    fallback_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dest_dir": self.dest_dir,
            "total_files": self.total_files,
            "skipped_complete": self.skipped_complete,
            "downloaded_drive": self.downloaded_drive,
            "downloaded_hf_fallback": self.downloaded_hf_fallback,
            "total_bytes": self.total_bytes,
            "downloaded_bytes": self.downloaded_bytes,
            "elapsed_s": round(self.elapsed_s, 3),
            "mib_per_sec": round(self.mib_per_sec, 2),
            "fallback_files": list(self.fallback_files),
        }


@dataclass(frozen=True)
class DriveUploadResult:
    """Verified outcome of a Drive REST API v3 resumable upload."""

    local_path: str
    remote_name: str
    folder_id: str
    file_id: str
    local_bytes: int
    remote_bytes: int
    http_status: int
    elapsed_s: float
    mib_per_sec: float
    verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "local_path": self.local_path,
            "remote_name": self.remote_name,
            "folder_id": self.folder_id,
            "file_id": self.file_id,
            "local_bytes": self.local_bytes,
            "remote_bytes": self.remote_bytes,
            "http_status": self.http_status,
            "elapsed_s": round(self.elapsed_s, 3),
            "mib_per_sec": round(self.mib_per_sec, 2),
            "verified": self.verified,
        }


@dataclass(frozen=True)
class HttpResponseData:
    """Normalized HTTP response returned by pluggable stdlib/mock transport."""

    status: int
    headers: dict[str, str]
    body: bytes


HttpTransport = Callable[[urllib.request.Request, float], HttpResponseData]


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve 308 Resume Incomplete responses during Google Drive resumable uploads."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        if code == 308:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_DEFAULT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


def _default_http_transport(req: urllib.request.Request, timeout: float) -> HttpResponseData:
    try:
        with _DEFAULT_OPENER.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read()
            return HttpResponseData(status=status, headers=hdrs, body=body)
    except urllib.error.HTTPError as err:
        status = int(err.code)
        hdrs = {k.lower(): v for k, v in (err.headers.items() if err.headers else ())}
        body = b""
        with contextlib.suppress(Exception):
            body = err.read()
        return HttpResponseData(status=status, headers=hdrs, body=body)


class DriveRestClient:
    """Stdlib Google Drive REST API v3 client with 12-stream Range download & 64 MiB upload."""

    def __init__(
        self,
        token_store: DriveTokenStore,
        *,
        transport: HttpTransport | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 5,
        base_backoff_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.token_store = token_store
        self._transport: HttpTransport = transport or _default_http_transport
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.base_backoff_s = float(base_backoff_s)
        self._sleep = sleep_fn

    def _call_with_retry(
        self,
        build_request: Callable[[], urllib.request.Request],
        *,
        expected_statuses: Sequence[int] = (200,),
        label: str = "drive_api",
    ) -> HttpResponseData:
        last_err: str = ""
        last_status: int | None = None
        for attempt in range(self.max_retries):
            try:
                req = build_request()
                resp = self._transport(req, self.timeout_s)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_status = None
                if attempt + 1 < self.max_retries:
                    delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
                    self._sleep(min(delay, 30.0))
                    continue
                raise DriveRestError(
                    f"{label} failed after {self.max_retries} attempts: {last_err}"
                ) from exc

            if resp.status in expected_statuses:
                return resp

            last_status = resp.status
            snippet = resp.body[:300].decode("utf-8", errors="replace")
            last_err = f"HTTP {resp.status}: {snippet}"

            if resp.status == 401 and self.token_store.maybe_reload_token():
                continue

            if resp.status in RETRYABLE_HTTP_CODES and attempt + 1 < self.max_retries:
                retry_after = resp.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    delay = float(retry_after)
                else:
                    delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.35)
                self._sleep(min(delay, 30.0))
                continue

            raise DriveRestError(f"{label} failed ({last_err})", status_code=last_status)

        raise DriveRestError(
            f"{label} exhausted retries ({last_err})", status_code=last_status
        )

    def _validate_folder_id(self, folder_id: str) -> str:
        if not isinstance(folder_id, str) or _SAFE_DRIVE_ID_RE.fullmatch(folder_id) is None:
            raise ValueError(f"Invalid Google Drive folder_id: {folder_id!r}")
        return folder_id

    def list_folder_recursive(
        self,
        folder_id: str,
        *,
        rel_prefix: str = "",
    ) -> list[DriveRemoteFile]:
        """Recursively list all non-trashed files under a Google Drive folder."""
        fid = self._validate_folder_id(folder_id)
        files_out: list[DriveRemoteFile] = []
        subfolders: list[tuple[str, str]] = []
        page_token: str | None = None

        while True:
            params: dict[str, str] = {
                "q": f"'{fid}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size)",
                "pageSize": "1000",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            url = f"{DRIVE_API_FILES_URL}?{urllib.parse.urlencode(params)}"
            resp = self._call_with_retry(
                lambda _u=url: urllib.request.Request(
                    _u, headers=self.token_store.auth_headers(), method="GET"
                ),
                expected_statuses=(200,),
                label=f"list_folder({fid})",
            )
            payload = json.loads(resp.body.decode("utf-8"))
            for item in payload.get("files", []):
                item_id = str(item["id"]).strip()
                name = str(item["name"])
                if "/" in name or "\\" in name or name in ("", ".", ".."):
                    raise ValueError(f"Unsafe Drive entry name: {name!r}")
                mime = str(item.get("mimeType") or "application/octet-stream")
                rel = _validate_relative_posix_path(f"{rel_prefix}/{name}" if rel_prefix else name)
                if mime == DRIVE_FOLDER_MIME:
                    subfolders.append((item_id, rel))
                else:
                    size = int(item.get("size") or 0)
                    files_out.append(
                        DriveRemoteFile(
                            file_id=item_id,
                            name=name,
                            rel_path=rel,
                            size=size,
                            mime_type=mime,
                        )
                    )
            page_token = payload.get("nextPageToken")
            if not page_token:
                break

        for sub_id, sub_rel in sorted(subfolders, key=lambda x: x[1]):
            files_out.extend(self.list_folder_recursive(sub_id, rel_prefix=sub_rel))
        return files_out

    def find_file_in_folder(self, folder_id: str, filename: str) -> DriveRemoteFile | None:
        """Locate an exact-name non-trashed file inside a Drive folder."""
        fid = self._validate_folder_id(folder_id)
        escaped = filename.replace("\\", "\\\\").replace("'", "\\'")
        params = {
            "q": f"'{fid}' in parents and name = '{escaped}' and trashed = false",
            "fields": "files(id,name,mimeType,size)",
            "pageSize": "10",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        url = f"{DRIVE_API_FILES_URL}?{urllib.parse.urlencode(params)}"
        resp = self._call_with_retry(
            lambda _u=url: urllib.request.Request(
                _u, headers=self.token_store.auth_headers(), method="GET"
            ),
            expected_statuses=(200,),
            label=f"find_file({filename})",
        )
        payload = json.loads(resp.body.decode("utf-8"))
        for item in payload.get("files", []):
            if str(item.get("mimeType", "")) != DRIVE_FOLDER_MIME:
                return DriveRemoteFile(
                    file_id=str(item["id"]),
                    name=str(item["name"]),
                    rel_path=str(item["name"]),
                    size=int(item.get("size") or 0),
                    mime_type=str(item.get("mimeType") or "application/octet-stream"),
                )
        return None

    def _stream_get_into_file(
        self,
        url: str,
        part_path: Path,
        *,
        start: int,
        end: int | None,
        expected: int | None,
        label: str,
        extra_headers: Mapping[str, str] | None = None,
        open_mode: str = "r+b",
        chunk_bytes: int = DOWNLOAD_STREAM_CHUNK_BYTES,
    ) -> int:
        """Stream a Drive GET/Range response directly to disk in 4 MiB chunks (<50 MiB across 12 threads)."""
        expected_statuses = (200, 206) if end is not None else (200,)
        last_err: str = ""
        last_status: int | None = None

        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    url,
                    headers=self.token_store.auth_headers(extra_headers),
                    method="GET",
                )
                with _DEFAULT_OPENER.open(req, timeout=self.timeout_s) as resp:
                    status = int(getattr(resp, "status", 200))
                    if status not in expected_statuses:
                        last_status = status
                        last_err = f"HTTP {status}"
                        raise DriveRestError(f"{label} unexpected status {status}", status_code=status)

                    written = 0
                    to_skip = start if (status == 200 and end is not None and start > 0) else 0
                    with part_path.open(open_mode) as fh:
                        if open_mode == "r+b":
                            fh.seek(start)
                        while True:
                            buf = resp.read(chunk_bytes)
                            if not buf:
                                break
                            if to_skip > 0:
                                if len(buf) <= to_skip:
                                    to_skip -= len(buf)
                                    continue
                                buf = buf[to_skip:]
                                to_skip = 0
                            if expected is not None and status == 200 and end is not None:
                                remaining = expected - written
                                if remaining <= 0:
                                    break
                                if len(buf) > remaining:
                                    buf = buf[:remaining]
                            fh.write(buf)
                            written += len(buf)

                    if expected is not None and written != expected:
                        last_err = f"stream length mismatch: got {written}, expected {expected}"
                        last_status = status
                        if attempt + 1 < self.max_retries:
                            delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
                            self._sleep(min(delay, 30.0))
                            continue
                        raise DriveRestError(
                            f"Range/stream length mismatch for {label}: "
                            f"got {written} bytes, expected {expected}",
                            status_code=status,
                        )
                    return written
            except urllib.error.HTTPError as err:
                status = int(err.code)
                last_status = status
                hdrs = {k.lower(): v for k, v in (err.headers.items() if err.headers else ())}
                snippet = b""
                with contextlib.suppress(Exception):
                    snippet = err.read(300)
                with contextlib.suppress(Exception):
                    err.close()
                last_err = f"HTTP {status}: {snippet.decode('utf-8', errors='replace')}"
                if status == 401 and self.token_store.maybe_reload_token():
                    continue
                if status in RETRYABLE_HTTP_CODES and attempt + 1 < self.max_retries:
                    retry_after = hdrs.get("retry-after")
                    if retry_after and retry_after.isdigit():
                        delay = float(retry_after)
                    else:
                        delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.35)
                    self._sleep(min(delay, 30.0))
                    continue
                raise DriveRestError(f"{label} failed ({last_err})", status_code=status) from err
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                last_status = None
                if attempt + 1 < self.max_retries:
                    delay = self.base_backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
                    self._sleep(min(delay, 30.0))
                    continue
                raise DriveRestError(
                    f"{label} failed after {self.max_retries} attempts: {last_err}"
                ) from exc

        raise DriveRestError(f"{label} exhausted retries ({last_err})", status_code=last_status)

    def _download_range_into_file(
        self,
        file_id: str,
        part_path: Path,
        start: int,
        end: int,
        *,
        label: str,
    ) -> int:
        expected = end - start + 1
        url = f"{DRIVE_API_FILES_URL}/{file_id}?alt=media&supportsAllDrives=true"
        range_hdr = f"bytes={start}-{end}"

        if self._transport is _default_http_transport:
            return self._stream_get_into_file(
                url,
                part_path,
                start=start,
                end=end,
                expected=expected,
                label=f"range_get({label},{range_hdr})",
                extra_headers={"Range": range_hdr},
                open_mode="r+b",
            )

        resp = self._call_with_retry(
            lambda: urllib.request.Request(
                url,
                headers=self.token_store.auth_headers({"Range": range_hdr}),
                method="GET",
            ),
            expected_statuses=(200, 206),
            label=f"range_get({label},{range_hdr})",
        )
        data = resp.body
        if resp.status == 200 and len(data) >= end + 1 and len(data) > expected:
            data = data[start : end + 1]
        if len(data) != expected:
            raise DriveRestError(
                f"Range length mismatch for {label} ({range_hdr}): "
                f"got {len(data)} bytes, expected {expected}"
            )
        with part_path.open("r+b") as fh:
            fh.seek(start)
            fh.write(data)
        return len(data)

    def download_file_ranged(
        self,
        remote_file: DriveRemoteFile,
        dest_path: Path,
        *,
        num_streams: int = 3,
        min_split_bytes: int = RANGE_MIN_SPLIT_BYTES,
    ) -> tuple[bool, int]:
        """Download one Drive file using up to ``num_streams`` concurrent Range threads.

        Returns ``(was_skipped_complete, bytes_transferred)``.
        """
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.is_file() and remote_file.size >= 0:
            if dest_path.stat().st_size == remote_file.size:
                return True, 0

        part_path = dest_path.with_name(f".{dest_path.name}.part.{threading.get_ident()}")
        try:
            total = remote_file.size
            if total == 0:
                part_path.write_bytes(b"")
                os.replace(part_path, dest_path)
                return False, 0

            streams = max(1, int(num_streams))
            if streams == 1 or total < min_split_bytes:
                url = f"{DRIVE_API_FILES_URL}/{remote_file.file_id}?alt=media&supportsAllDrives=true"
                if self._transport is _default_http_transport:
                    written = self._stream_get_into_file(
                        url,
                        part_path,
                        start=0,
                        end=None,
                        expected=(total if total > 0 else None),
                        label=f"get({remote_file.rel_path})",
                        open_mode="wb",
                    )
                    os.replace(part_path, dest_path)
                    return False, written
                resp = self._call_with_retry(
                    lambda: urllib.request.Request(
                        url, headers=self.token_store.auth_headers(), method="GET"
                    ),
                    expected_statuses=(200,),
                    label=f"get({remote_file.rel_path})",
                )
                if total > 0 and len(resp.body) != total:
                    raise DriveRestError(
                        f"Download size mismatch for {remote_file.rel_path}: "
                        f"got {len(resp.body)}, expected {total}"
                    )
                part_path.write_bytes(resp.body)
                os.replace(part_path, dest_path)
                return False, len(resp.body)

            # Pre-allocate file to exact size and fetch contiguous ranges concurrently.
            with part_path.open("wb") as fh:
                fh.truncate(total)

            chunk = (total + streams - 1) // streams
            ranges: list[tuple[int, int]] = []
            cursor = 0
            while cursor < total:
                end = min(cursor + chunk - 1, total - 1)
                ranges.append((cursor, end))
                cursor = end + 1

            total_written = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                futs = [
                    pool.submit(
                        self._download_range_into_file,
                        remote_file.file_id,
                        part_path,
                        r_start,
                        r_end,
                        label=remote_file.rel_path,
                    )
                    for r_start, r_end in ranges
                ]
                for fut in concurrent.futures.as_completed(futs):
                    total_written += fut.result()

            if total_written != total or part_path.stat().st_size != total:
                raise DriveRestError(
                    f"Assembled size mismatch for {remote_file.rel_path}: "
                    f"written={total_written}, expected={total}"
                )
            os.replace(part_path, dest_path)
            return False, total_written
        finally:
            if part_path.exists():
                with contextlib.suppress(OSError):
                    part_path.unlink()

    def download_weights_12_stream(
        self,
        folder_id: str,
        dest_dir: str | Path,
        *,
        file_concurrency: int = 4,
        streams_per_file: int = 3,
        hf_repo_id: str = DEFAULT_HF_REPO_ID,
        hf_fallback: bool = True,
        hf_downloader: Callable[[str, str, Path, str], Path] | None = None,
    ) -> WeightDownloadSummary:
        """Download an entire Drive weight folder using 4 files x 3 Range streams = 12 threads."""
        t0 = time.monotonic()
        dest_root = Path(dest_dir)
        dest_root.mkdir(parents=True, exist_ok=True)

        remote_files = self.list_folder_recursive(folder_id)
        # Largest-first (LPT) scheduling avoids straggler tail on multi-GB shards.
        remote_files.sort(key=lambda f: (-f.size, f.rel_path))

        skipped = 0
        dl_drive = 0
        dl_hf = 0
        dl_bytes = 0
        fallback_list: list[str] = []
        stats_lock = threading.Lock()

        def _default_hf_download(repo_id: str, filename: str, local_dir: Path, token: str) -> Path:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
            hf_hub = importlib.import_module("huggingface_hub")
            res = hf_hub.hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(local_dir),
                token=token or None,
            )
            return Path(res)

        hf_fn = hf_downloader or _default_hf_download

        def _worker(rf: DriveRemoteFile) -> None:
            nonlocal skipped, dl_drive, dl_hf, dl_bytes
            rel_safe = _validate_relative_posix_path(rf.rel_path)
            target = (dest_root / rel_safe).resolve()
            root_resolved = dest_root.resolve()
            target.relative_to(root_resolved)

            try:
                was_skip, nbytes = self.download_file_ranged(
                    rf, target, num_streams=streams_per_file
                )
                with stats_lock:
                    if was_skip:
                        skipped += 1
                    else:
                        dl_drive += 1
                        dl_bytes += nbytes
            except Exception as drive_exc:
                if not hf_fallback:
                    raise
                _log(
                    f"Drive download failed for {rel_safe} ({drive_exc}); "
                    f"falling back to HF Hub {hf_repo_id}"
                )
                out_path = hf_fn(hf_repo_id, rel_safe, dest_root, self.token_store.hf_token)
                size_now = out_path.stat().st_size if out_path.is_file() else rf.size
                with stats_lock:
                    dl_hf += 1
                    dl_bytes += size_now
                    fallback_list.append(rel_safe)

        max_workers = max(1, int(file_concurrency))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as outer_pool:
            futs = [outer_pool.submit(_worker, rf) for rf in remote_files]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        elapsed = max(1e-6, time.monotonic() - t0)
        total_bytes = sum(rf.size for rf in remote_files)
        mib_s = (dl_bytes / (1024.0 * 1024.0)) / elapsed
        return WeightDownloadSummary(
            dest_dir=str(dest_root),
            total_files=len(remote_files),
            skipped_complete=skipped,
            downloaded_drive=dl_drive,
            downloaded_hf_fallback=dl_hf,
            total_bytes=total_bytes,
            downloaded_bytes=dl_bytes,
            elapsed_s=elapsed,
            mib_per_sec=mib_s,
            fallback_files=tuple(sorted(fallback_list)),
        )

    def upload_file_resumable(
        self,
        local_path: str | Path,
        folder_id: str,
        *,
        remote_name: str | None = None,
        mime_type: str = "application/octet-stream",
        chunk_bytes: int = UPLOAD_CHUNK_BYTES,
        replace_existing: bool = True,
    ) -> DriveUploadResult:
        """Upload a local file to Google Drive via 64 MiB chunked resumable upload (HTTP 200 verified)."""
        fid = self._validate_folder_id(folder_id)
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Upload source file does not exist: {src}")
        target_name = remote_name or src.name
        local_size = src.stat().st_size
        if chunk_bytes < 256 * 1024 or (chunk_bytes % (256 * 1024)) != 0:
            raise ValueError(
                f"chunk_bytes must be a positive multiple of 256 KiB (262144), got {chunk_bytes}"
            )

        t0 = time.monotonic()
        existing = self.find_file_in_folder(fid, target_name) if replace_existing else None

        if existing is not None:
            init_url = (
                f"{DRIVE_UPLOAD_FILES_URL}/{existing.file_id}"
                f"?uploadType=resumable&supportsAllDrives=true&fields=id,name,size"
            )
            init_method = "PATCH"
            meta_bytes = json.dumps({"name": target_name}).encode("utf-8")
        else:
            init_url = (
                f"{DRIVE_UPLOAD_FILES_URL}"
                f"?uploadType=resumable&supportsAllDrives=true&fields=id,name,size"
            )
            init_method = "POST"
            meta_bytes = json.dumps({"name": target_name, "parents": [fid]}).encode("utf-8")

        init_resp = self._call_with_retry(
            lambda: urllib.request.Request(
                init_url,
                data=meta_bytes,
                headers=self.token_store.auth_headers(
                    {
                        "Content-Type": "application/json; charset=UTF-8",
                        "X-Upload-Content-Type": mime_type,
                        "X-Upload-Content-Length": str(local_size),
                    }
                ),
                method=init_method,
            ),
            expected_statuses=(200,),
            label=f"upload_init({target_name})",
        )
        session_uri = init_resp.headers.get("location")
        if not session_uri:
            raise DriveRestError(f"Drive resumable upload init missing Location header for {target_name}")

        final_resp: HttpResponseData | None = None
        if local_size == 0:
            final_resp = self._call_with_retry(
                lambda: urllib.request.Request(
                    session_uri,
                    data=b"",
                    headers=self.token_store.auth_headers(
                        {"Content-Length": "0", "Content-Type": mime_type}
                    ),
                    method="PUT",
                ),
                expected_statuses=(200, 201),
                label=f"upload_empty({target_name})",
            )
        else:
            with src.open("rb") as fh:
                offset = 0
                while offset < local_size:
                    fh.seek(offset)
                    data = fh.read(chunk_bytes)
                    if not data:
                        raise DriveRestError(f"Unexpected EOF reading {src} at offset {offset}")
                    end = offset + len(data) - 1
                    is_last = (end + 1) == local_size
                    content_range = f"bytes {offset}-{end}/{local_size}"
                    expected_codes = (200, 201) if is_last else (308, 200, 201)
                    resp = self._call_with_retry(
                        lambda _d=data, _cr=content_range: urllib.request.Request(
                            session_uri,
                            data=_d,
                            headers=self.token_store.auth_headers(
                                {
                                    "Content-Type": mime_type,
                                    "Content-Length": str(len(_d)),
                                    "Content-Range": _cr,
                                }
                            ),
                            method="PUT",
                        ),
                        expected_statuses=expected_codes,
                        label=f"upload_chunk({target_name},{content_range})",
                    )
                    if resp.status in (200, 201):
                        final_resp = resp
                        break
                    # Parse server-confirmed byte offset from Range header if provided.
                    srv_range = resp.headers.get("range", "")
                    match = re.search(r"bytes=0-(\d+)", srv_range)
                    new_offset = (int(match.group(1)) + 1) if match else (end + 1)
                    if new_offset <= offset:
                        raise DriveRestError(
                            f"Resumable upload stalled for {target_name}: "
                            f"server Range={srv_range!r} did not advance past {offset}"
                        )
                    offset = new_offset

        if final_resp is None:
            raise DriveRestError(f"Resumable upload for {target_name} did not receive HTTP 200")

        meta = json.loads(final_resp.body.decode("utf-8"))
        file_id = str(meta.get("id", "")).strip()
        if not file_id:
            raise DriveRestError(f"Upload response missing file id for {target_name}: {meta!r}")

        remote_bytes = int(meta["size"]) if "size" in meta and meta["size"] is not None else -1
        if remote_bytes != local_size:
            verify_url = (
                f"{DRIVE_API_FILES_URL}/{file_id}?fields=id,name,size&supportsAllDrives=true"
            )
            vresp = self._call_with_retry(
                lambda: urllib.request.Request(
                    verify_url, headers=self.token_store.auth_headers(), method="GET"
                ),
                expected_statuses=(200,),
                label=f"upload_verify({target_name})",
            )
            vmeta = json.loads(vresp.body.decode("utf-8"))
            remote_bytes = int(vmeta.get("size", -1))

        verified = remote_bytes == local_size
        if not verified:
            raise DriveRestError(
                f"Uploaded size verification failed for {target_name}: "
                f"local={local_size}, remote={remote_bytes}",
                status_code=final_resp.status,
            )

        elapsed = max(1e-6, time.monotonic() - t0)
        return DriveUploadResult(
            local_path=str(src),
            remote_name=target_name,
            folder_id=fid,
            file_id=file_id,
            local_bytes=local_size,
            remote_bytes=remote_bytes,
            http_status=final_resp.status,
            elapsed_s=elapsed,
            mib_per_sec=(local_size / (1024.0 * 1024.0)) / elapsed,
            verified=verified,
        )


# ---------------------------------------------------------------------------
# 2. Qwen4-35B-A3B-FP8 Architectural Guards & sm_80/sm_89+ Device-Map Planner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackboneLoadPlan:
    """Validated compute-capability-aware loading plan for Qwen4-35B-A3B-FP8."""

    gpu_compute_capability: tuple[int, int] | None
    native_fp8_ok: bool
    dequantize_fp8_to_bf16: bool
    model_prefix: str
    cpu_offloaded_linear_layers: tuple[int, ...]
    gpu_qsa_memory_layers: tuple[int, ...]
    ple_layers_cpu: tuple[int, ...]
    device_map: dict[str, str | int]
    attn_implementation: str
    expected_trainable_params: int
    expected_state_bytes_fp32: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_compute_capability": (
                list(self.gpu_compute_capability) if self.gpu_compute_capability else None
            ),
            "native_fp8_ok": self.native_fp8_ok,
            "dequantize_fp8_to_bf16": self.dequantize_fp8_to_bf16,
            "model_prefix": self.model_prefix,
            "cpu_offloaded_linear_layers": list(self.cpu_offloaded_linear_layers),
            "gpu_qsa_memory_layers": list(self.gpu_qsa_memory_layers),
            "ple_layers_cpu": list(self.ple_layers_cpu),
            "attn_implementation": self.attn_implementation,
            "expected_trainable_params": self.expected_trainable_params,
            "expected_state_bytes_fp32": self.expected_state_bytes_fp32,
            "device_map_entries": len(self.device_map),
        }


def enforce_qwen4_architectural_guards(
    cfg: MemTQwen4Config,
    *,
    expect_canonical_35b: bool = True,
) -> dict[str, Any]:
    """Strictly verify every Qwen4-35B-A3B + MemT-1.0 architectural invariant."""
    warnings = cfg.validate(strict=True)
    attn_impl = validate_attn_implementation(cfg.backbone.attn_implementation)
    if attn_impl != "sdpa":
        raise ConfigValidationError(
            f"Stage 2 requires attn_implementation='sdpa' (never flash_attention_2); got {attn_impl!r}"
        )
    if cfg.ple_device != "cpu":
        raise ConfigValidationError(
            f"Stage 2 requires ple_device='cpu' to keep 20.48B PLE off GPU; got {cfg.ple_device!r}"
        )
    if cfg.backbone.backbone_gdn_output_gate_type != "sigmoid":
        raise ConfigValidationError(
            "Backbone GDN output_gate_type must be 'sigmoid'; "
            f"got {cfg.backbone.backbone_gdn_output_gate_type!r}"
        )
    if cfg.memt.output_gate_type != "silu":
        raise ConfigValidationError(
            f"MemT output_gate_type must be 'silu' (SoftCapSiLU); got {cfg.memt.output_gate_type!r}"
        )
    if abs(float(cfg.memt.output_gate_softcap_limit) - 2.0) > 1e-6:
        raise ConfigValidationError(
            f"MemT output_gate_softcap_limit must be 2.0; got {cfg.memt.output_gate_softcap_limit!r}"
        )

    mem_params = cfg.memory_param_count()
    state_bytes = cfg.state_bytes_fp32()
    if expect_canonical_35b:
        if tuple(cfg.memt.memory_layer_indices) != EXPECTED_35B_QSA_LAYERS:
            raise ConfigValidationError(
                f"Expected canonical 10 QSA layers {EXPECTED_35B_QSA_LAYERS}, "
                f"got {tuple(cfg.memt.memory_layer_indices)}"
            )
        if not cfg.memt.is_dual_tier_v2 and cfg.memt.num_memory_experts == 1:
            if mem_params != EXPECTED_35B_MEMT_PARAMS:
                raise ConfigValidationError(
                    f"Expected exact 450,931,360 MemT params, got {mem_params}"
                )
            if state_bytes != EXPECTED_35B_STATE_BYTES_FP32:
                raise ConfigValidationError(
                    f"Expected exact 41,943,040 B (40 MiB) FP32 state, got {state_bytes}"
                )

    return {
        "valid": True,
        "attn_implementation": attn_impl,
        "ple_device": cfg.ple_device,
        "ple_precision": cfg.ple_precision,
        "backbone_precision": cfg.backbone_precision,
        "backbone_gdn_gate": cfg.backbone.backbone_gdn_output_gate_type,
        "memt_gate": f"SoftCapSiLU(tau={cfg.memt.output_gate_softcap_limit})",
        "memory_layer_indices": list(cfg.memt.memory_layer_indices),
        "trainable_params": mem_params,
        "state_bytes_fp32": state_bytes,
        "warnings": list(warnings),
    }


def detect_checkpoint_architecture(weights_dir: Path) -> tuple[str, str, bool]:
    """Detect whether a local Qwen4 checkpoint uses ConditionalGeneration or CausalLM layout.

    Real ``Qwen/Qwen4-35B-A3B`` and ``Qwen/Qwen4-35B-A3B-FP8`` checkpoints declare
    ``architectures: ["Qwen4MoeForConditionalGeneration"]`` with nested ``text_config`` and
    safetensors keys prefixed ``model.language_model.layers.*`` (+ ``model.visual.*``).

    Returns ``(loader_class_name, model_prefix, include_visual_cpu)``.
    """
    cfg_path = weights_dir / "config.json"
    if cfg_path.is_file():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_cfg = {}
        if isinstance(raw_cfg, Mapping):
            archs = raw_cfg.get("architectures") or []
            if isinstance(archs, Sequence) and not isinstance(archs, (str, bytes)):
                arch_set = {str(a) for a in archs}
                if "Qwen4MoeForConditionalGeneration" in arch_set:
                    return ("Qwen4MoeForConditionalGeneration", "model.language_model", True)
                if "Qwen4MoeForCausalLM" in arch_set:
                    return ("Qwen4MoeForCausalLM", "model", False)
            if isinstance(raw_cfg.get("text_config"), Mapping) or raw_cfg.get("model_type") == "qwen4_moe":
                return ("Qwen4MoeForConditionalGeneration", "model.language_model", True)

    index_path = weights_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            raw_idx = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_idx = {}
        wmap = raw_idx.get("weight_map") if isinstance(raw_idx, Mapping) else None
        if isinstance(wmap, Mapping):
            if any(str(k).startswith("model.language_model.") for k in wmap):
                return ("Qwen4MoeForConditionalGeneration", "model.language_model", True)
            if any(str(k).startswith("model.layers.") for k in wmap):
                return ("Qwen4MoeForCausalLM", "model", False)

    # Canonical Qwen4-35B-A3B-FP8 defaults to Qwen4MoeForConditionalGeneration.
    return ("Qwen4MoeForConditionalGeneration", "model.language_model", True)


def validate_backbone_loading_info(
    loading_info: Mapping[str, Any] | None,
    *,
    loader_class: str,
    tie_word_embeddings: bool = False,
) -> dict[str, Any]:
    """Fail fast if any decoder/backbone weights are missing or mismatched after from_pretrained.

    Prevents silently training MemT adapters on randomly initialized Qwen4 backbone layers.
    """
    if loading_info is None:
        raise RuntimeError(
            f"{loader_class}.from_pretrained did not return loading_info "
            "(output_loading_info=True is mandatory to verify zero missing decoder weights)"
        )
    missing = [str(k) for k in (loading_info.get("missing_keys") or [])]
    unexpected = [str(k) for k in (loading_info.get("unexpected_keys") or [])]
    mismatched = list(loading_info.get("mismatched_keys") or [])
    error_msgs = [str(m) for m in (loading_info.get("error_msgs") or [])]

    benign_missing: list[str] = []
    critical_missing: list[str] = []
    for key in missing:
        if key.endswith(".rotary_emb.inv_freq") or key == "rotary_emb.inv_freq":
            benign_missing.append(key)
        elif tie_word_embeddings and key == "lm_head.weight":
            benign_missing.append(key)
        else:
            critical_missing.append(key)

    if critical_missing or mismatched or error_msgs:
        parts: list[str] = []
        if critical_missing:
            parts.append(
                f"{len(critical_missing)} critical missing_keys "
                f"(first 10: {critical_missing[:10]})"
            )
        if mismatched:
            parts.append(f"{len(mismatched)} mismatched_keys (first 5: {mismatched[:5]})")
        if error_msgs:
            parts.append(f"{len(error_msgs)} error_msgs (first 3: {error_msgs[:3]})")
        raise RuntimeError(
            f"CRITICAL backbone weight load failure for {loader_class}: {'; '.join(parts)}. "
            "Refusing to train on randomly initialized or mismatched backbone weights!"
        )

    unexpected_mtp = sum(1 for k in unexpected if k.startswith("mtp."))
    unexpected_visual = sum(
        1 for k in unexpected if k.startswith("model.visual.") or k.startswith("visual.")
    )
    return {
        "loader_class": loader_class,
        "missing_keys_count": len(missing),
        "critical_missing_count": 0,
        "benign_missing_keys": benign_missing,
        "unexpected_keys_count": len(unexpected),
        "unexpected_mtp_count": unexpected_mtp,
        "unexpected_visual_count": unexpected_visual,
        "mismatched_keys_count": 0,
    }


def build_fp8_backbone_load_plan(
    cfg: MemTQwen4Config,
    *,
    compute_capability: tuple[int, int] | None,
    primary_device: str | int = "cuda:0",
    model_prefix: str = "model.language_model",
    include_visual_cpu: bool = True,
    sm80_cpu_offload_layers: int = DEFAULT_SM80_CPU_OFFLOAD_COUNT,
) -> BackboneLoadPlan:
    """Build compute-capability-aware, QSA-pinned, CPU-PLE device_map for Qwen4-35B-A3B-FP8.

    Supports both ``Qwen4MoeForConditionalGeneration`` (``model_prefix="model.language_model"``,
    ``include_visual_cpu=True``) and ``Qwen4MoeForCausalLM`` (``model_prefix="model"``,
    ``include_visual_cpu=False``).

    - Native FP8 GPUs (``sm_89+``: ``G4_96GB`` ``sm_120``, ``H100_80GB`` ``sm_90``,
      ``L4`` ``sm_89``): keeps all 40 non-PLE layers in native 1-byte FP8 on ``cuda:0``
      (~35 GB VRAM), pinning ONLY Layer-2 PLE N-gram module (and ``model.visual`` if
      multimodal) to ``"cpu"``.
    - Ampere ``A100_80GB`` (``sm_80``): ``transformers`` auto-dequantizes block FP8 to BF16
      (~70 GB for 40 layers -> OOM with training!). Offloads ``sm80_cpu_offload_layers``
      early non-QSA, non-PLE ``linear_attention`` layers to ``"cpu"`` while pinning ALL 10
      QSA MemT layers ``{3,7,11,15,19,23,27,31,35,39}`` + PLE layer siblings +
      ``embed_tokens`` + ``norm`` + ``lm_head`` on ``cuda:0`` (~53-56 GB backbone VRAM ->
      ~24-27 GB training headroom on 167 GB Host RAM!).
    """
    enforce_qwen4_architectural_guards(cfg, expect_canonical_35b=False)
    native_fp8_ok = (
        compute_capability is not None
        and (
            compute_capability[0] > 8
            or (compute_capability[0] == 8 and compute_capability[1] >= 9)
        )
    )
    dequantize = not native_fp8_ok

    dmap = build_ple_device_map(
        cfg,
        primary_device=primary_device,
        ple_device="cpu",
        include_lm_head=True,
        model_prefix=model_prefix,
        allow_gpu_ple=False,
    )

    ple_zero = set(get_ple_zero_based_layer_indices(cfg))
    qsa_set = set(cfg.memt.memory_layer_indices)
    layer_types = cfg.backbone.resolved_layer_types
    prefix = f"{model_prefix.strip('.')}." if model_prefix.strip(".") else ""

    # Pin the full `ple.ple_embedding` module to CPU (covering ngram_embedding.weight,
    # FP8 weight_scale_inv, and layer_multipliers without parent/child device_map conflict).
    for ple_idx in ple_zero:
        dmap.pop(f"{prefix}layers.{ple_idx}.{PLE_NO_PLACEMENT_PARAM}", None)
        dmap[f"{prefix}layers.{ple_idx}.ple.ple_embedding"] = "cpu"

    if include_visual_cpu:
        dmap["model.visual"] = "cpu"

    offloaded: list[int] = []
    if dequantize and sm80_cpu_offload_layers > 0:
        for idx, ltype in enumerate(layer_types):
            if len(offloaded) >= sm80_cpu_offload_layers:
                break
            if ltype != "linear_attention" or idx in ple_zero or idx in qsa_set:
                continue
            dmap[f"{prefix}layers.{idx}"] = "cpu"
            offloaded.append(idx)

    return BackboneLoadPlan(
        gpu_compute_capability=compute_capability,
        native_fp8_ok=native_fp8_ok,
        dequantize_fp8_to_bf16=dequantize,
        model_prefix=model_prefix,
        cpu_offloaded_linear_layers=tuple(offloaded),
        gpu_qsa_memory_layers=tuple(sorted(qsa_set)),
        ple_layers_cpu=tuple(sorted(ple_zero)),
        device_map=dmap,
        attn_implementation=cfg.backbone.attn_implementation,
        expected_trainable_params=cfg.memory_param_count(),
        expected_state_bytes_fp32=cfg.state_bytes_fp32(),
    )


def _load_hf_backbone_checked(
    *,
    model_cls: Any,
    loader_name: str,
    weights_dir: Path,
    plan: BackboneLoadPlan,
    cfg: MemTQwen4Config,
    torch_mod: Any,
) -> tuple[Any, dict[str, Any]]:
    """Load HF backbone with output_loading_info=True and fail-fast missing_keys validation."""
    import inspect

    existing_np = list(getattr(model_cls, "_no_placement_params", []) or [])
    if PLE_NO_PLACEMENT_PARAM not in existing_np:
        existing_np.append(PLE_NO_PLACEMENT_PARAM)
        model_cls._no_placement_params = existing_np

    load_kwargs: dict[str, Any] = {
        "attn_implementation": "sdpa",
        "device_map": plan.device_map,
        "trust_remote_code": False,
        "local_files_only": True,
        "low_cpu_mem_usage": True,
        "output_loading_info": True,
    }
    sig = inspect.signature(model_cls.from_pretrained)
    if "dtype" in sig.parameters:
        load_kwargs["dtype"] = torch_mod.bfloat16
    else:
        load_kwargs["torch_dtype"] = torch_mod.bfloat16

    result = model_cls.from_pretrained(str(weights_dir), **load_kwargs)
    if not isinstance(result, tuple) or len(result) != 2:
        raise RuntimeError(
            f"{loader_name}.from_pretrained(..., output_loading_info=True) returned unexpected "
            f"value of type {type(result).__name__}"
        )
    backbone, loading_info = result
    loading_audit = validate_backbone_loading_info(
        loading_info,
        loader_class=loader_name,
        tie_word_embeddings=bool(cfg.backbone.tie_word_embeddings),
    )
    return backbone, loading_audit


def _iter_hf_hooks(hook: Any) -> list[Any]:
    """Flatten Accelerate hook or SequentialHook into individual hook instances."""
    if hook is None:
        return []
    nested = getattr(hook, "hooks", None)
    if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
        out: list[Any] = []
        for item in nested:
            out.extend(_iter_hf_hooks(item))
        return out
    return [hook]


def _lookup_offloaded_tensor(
    weights_map: Any,
    rel_name: str,
    full_name: str,
) -> tuple[bool, Any]:
    """Safely look up an offloaded tensor inside an Accelerate weights_map/PrefixedDataset."""
    for candidate in (rel_name, full_name):
        if not candidate:
            continue
        try:
            if candidate in weights_map:
                return True, weights_map[candidate]
        except Exception:
            try:
                return True, weights_map[candidate]
            except KeyError:
                pass
    return False, None


def _materialize_cpu_resident_ple(
    backbone: Any,
    torch_mod: Any,
    *,
    accelerate_hooks_mod: Any | None = None,
    accelerate_utils_mod: Any | None = None,
) -> dict[str, Any]:
    """Convert Accelerate GPU-offloaded (`meta` + `offload=True`) PLE modules to CPU-resident.

    When `device_map` mixes `cuda:0` and `cpu`, `accelerate.dispatch_model` sets
    `execution_device="cuda:0", offload=True` on CPU-mapped entries, placing the 20.5 GB
    `ngram_embedding.weight` on `meta` (which would copy 20.5 GB over PCIe on every forward).
    Because `AlignDevicesHook.detach_hook` skips restoring weights whose `original_devices`
    was `meta` (true under `low_cpu_mem_usage=True`), we snapshot `weights_map` BEFORE
    removing hooks, materialize onto real CPU RAM preserving exact FP8/BF16 dtype, and attach
    `AlignDevicesHook(execution_device="cpu", offload=False, io_same_device=True, place_submodules=False)`.
    """
    named_modules_fn = getattr(backbone, "named_modules", None)
    if not callable(named_modules_fn):
        return {"modules_processed": [], "restored_from_weights_map": [], "moved_to_cpu": []}

    ple_modules = [
        (mod_name, mod)
        for mod_name, mod in named_modules_fn()
        if mod_name == "ple.ple_embedding" or mod_name.endswith(".ple.ple_embedding")
    ]
    if not ple_modules:
        return {"modules_processed": [], "restored_from_weights_map": [], "moved_to_cpu": []}

    hooks_mod = accelerate_hooks_mod or importlib.import_module("accelerate.hooks")
    utils_mod = accelerate_utils_mod or importlib.import_module("accelerate.utils")
    cpu_dev = torch_mod.device("cpu")

    modules_processed: list[str] = []
    restored_names: list[str] = []
    moved_names: list[str] = []

    for mod_name, mod in ple_modules:
        # 1. Snapshot CPU tensor values from Accelerate weights_map BEFORE removing hooks.
        captured: list[tuple[Any, str, Any]] = []
        captured_keys: set[tuple[int, str]] = set()
        for sub_rel, sub_mod in mod.named_modules():
            sub_hooks = _iter_hf_hooks(getattr(sub_mod, "_hf_hook", None))
            wmaps = [
                getattr(h, "weights_map", None)
                for h in sub_hooks
                if getattr(h, "weights_map", None) is not None
            ]
            if not wmaps:
                continue
            sub_full_prefix = f"{mod_name}.{sub_rel}" if sub_rel else mod_name
            entries = list(sub_mod.named_parameters(recurse=True)) + list(
                sub_mod.named_buffers(recurse=True)
            )
            for rel_name, tensor in entries:
                if getattr(getattr(tensor, "device", None), "type", "") != "meta":
                    continue
                full_name = f"{sub_full_prefix}.{rel_name}" if rel_name else sub_full_prefix
                for wmap in wmaps:
                    found, cpu_val = _lookup_offloaded_tensor(wmap, rel_name, full_name)
                    if (
                        found
                        and cpu_val is not None
                        and getattr(getattr(cpu_val, "device", None), "type", "cpu") != "meta"
                    ):
                        cap_key = (id(sub_mod), rel_name)
                        if cap_key not in captured_keys:
                            captured_keys.add(cap_key)
                            captured.append((sub_mod, rel_name, cpu_val))
                        break

        # Freeze PLE meta params before materialization so FP8 Parameter construction uses requires_grad=False.
        for _, p in mod.named_parameters(recurse=True):
            if getattr(p, "requires_grad", False):
                with contextlib.suppress(Exception):
                    p.requires_grad = False

        # 2. Strip all GPU-offload hooks recursively under ple.ple_embedding.
        hooks_mod.remove_hook_from_module(mod, recurse=True)

        # 3. Materialize snapshotted meta weights directly onto real CPU RAM (preserve exact dtype).
        for sub_mod, rel_name, cpu_val in captured:
            val_cpu = cpu_val.detach()
            if getattr(getattr(val_cpu, "device", None), "type", "cpu") != "cpu":
                val_cpu = val_cpu.to(device=cpu_dev)
            utils_mod.set_module_tensor_to_device(
                sub_mod,
                rel_name,
                device=cpu_dev,
                value=val_cpu,
            )
            restored_names.append(f"{mod_name}:{rel_name}")

        # 4. Ensure any remaining non-CPU param/buffer under mod moves to CPU, and verify zero meta.
        remaining_entries = list(mod.named_parameters(recurse=True)) + list(
            mod.named_buffers(recurse=True)
        )
        for rel_name, tensor in remaining_entries:
            dev_type = getattr(getattr(tensor, "device", None), "type", "")
            if dev_type == "meta":
                raise RuntimeError(
                    f"CRITICAL: PLE tensor {mod_name}.{rel_name} remained on meta device "
                    "after weights_map materialization!"
                )
            if dev_type != "cpu":
                val_cpu = tensor.detach().to(device=cpu_dev)
                utils_mod.set_module_tensor_to_device(
                    mod,
                    rel_name,
                    device=cpu_dev,
                    value=val_cpu,
                )
                moved_names.append(f"{mod_name}.{rel_name}")

        # 5. Attach non-offloading CPU execution hook (io_same_device=True returns tiny output to GPU).
        cpu_hook = hooks_mod.AlignDevicesHook(
            execution_device=cpu_dev,
            offload=False,
            io_same_device=True,
            place_submodules=False,
        )
        hooks_mod.add_hook_to_module(mod, cpu_hook, append=False)
        modules_processed.append(mod_name)

    return {
        "modules_processed": modules_processed,
        "restored_from_weights_map": restored_names,
        "moved_to_cpu": moved_names,
    }


def load_real_qwen4_fp8_model(
    weights_dir: Path,
    cfg: MemTQwen4Config,
    *,
    sm80_cpu_offload_layers: int = DEFAULT_SM80_CPU_OFFLOAD_COUNT,
    resume_adapter_path: Path | None = None,
    enable_gradient_checkpointing: bool = True,
    seed: int = 42,
) -> tuple[Any, BackboneLoadPlan, dict[str, Any]]:
    """Load frozen Qwen/Qwen4-35B-A3B-FP8 on GPU with CPU PLE offload & strict missing_keys check."""
    torch = importlib.import_module("torch")
    from strataq.backbone import adapter as _adapter_mod

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for real Qwen4-35B-A3B-FP8 training (use --dry-run on CPU)")

    transformers = _adapter_mod.require_transformers(MIN_TRANSFORMERS_VERSION)
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    dev_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0**3)

    primary_cls_name, primary_prefix, primary_visual_cpu = detect_checkpoint_architecture(weights_dir)
    if primary_cls_name == "Qwen4MoeForConditionalGeneration":
        candidates: list[tuple[str, str, bool]] = [
            ("Qwen4MoeForConditionalGeneration", "model.language_model", True),
            ("Qwen4MoeForCausalLM", "model", False),
        ]
    else:
        candidates = [
            ("Qwen4MoeForCausalLM", "model", False),
            ("Qwen4MoeForConditionalGeneration", "model.language_model", True),
        ]

    t0 = time.monotonic()
    backbone: Any = None
    plan: BackboneLoadPlan | None = None
    loading_audit: dict[str, Any] = {}
    loader_used = ""
    last_exc: Exception | None = None

    for cls_name, model_prefix, visual_cpu in candidates:
        model_cls = getattr(transformers, cls_name, None)
        if model_cls is None:
            continue
        cand_plan = build_fp8_backbone_load_plan(
            cfg,
            compute_capability=cap,
            primary_device="cuda:0",
            model_prefix=model_prefix,
            include_visual_cpu=visual_cpu,
            sm80_cpu_offload_layers=sm80_cpu_offload_layers,
        )
        _log(
            f"Loading {cls_name} (prefix={model_prefix!r}) on {dev_name} "
            f"(sm_{cap[0]}{cap[1]}, {total_vram_gb:.1f} GiB) | "
            f"native_fp8_ok={cand_plan.native_fp8_ok} | "
            f"cpu_offloaded_linear_layers={list(cand_plan.cpu_offloaded_linear_layers)}"
        )
        try:
            backbone, loading_audit = _load_hf_backbone_checked(
                model_cls=model_cls,
                loader_name=cls_name,
                weights_dir=weights_dir,
                plan=cand_plan,
                cfg=cfg,
                torch_mod=torch,
            )
            plan = cand_plan
            loader_used = cls_name
            break
        except Exception as exc:
            last_exc = exc
            _log(f"{cls_name} load failed ({exc}); trying fallback class if available")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

    if backbone is None or plan is None:
        raise RuntimeError(
            f"Failed to load Qwen4 backbone from {weights_dir}: {last_exc}"
        ) from last_exc

    # Convert Accelerate GPU-offloaded (`meta` + `offload=True`) PLE table to real CPU-resident tensor.
    ple_mat_report = _materialize_cpu_resident_ple(backbone, torch)

    model = _adapter_mod.StrataQQwen4MoeForCausalLM.from_backbone_model(
        backbone=backbone,
        memt_config=cfg,
        init_from_backbone=(resume_adapter_path is None),
        init_seed=seed,
        memory_dtype=torch.bfloat16,
        memory_device="cuda:0",
        freeze_backbone=True,
    )
    if resume_adapter_path is not None:
        load_fn = getattr(model, "load_strataq_adapter", None) or getattr(model, "load_memt_adapter")
        load_fn(resume_adapter_path)

    # Post-load architectural assertions (frozen backbone, exact 451M params, PLE on CPU!).
    model.assert_backbone_frozen()
    trainable_params = model.trainable_param_count()
    backbone_trainable = sum(int(p.numel()) for p in model.backbone.parameters() if p.requires_grad)
    if backbone_trainable != 0:
        raise RuntimeError(f"Backbone is NOT frozen: {backbone_trainable} trainable params")
    if trainable_params != cfg.memory_param_count():
        raise RuntimeError(
            f"Trainable MemT param count {trainable_params} != expected {cfg.memory_param_count()}"
        )

    ple_devices: dict[str, str] = {}
    layer3_q_dtype: str = "unknown"
    for name, param in model.backbone.named_parameters():
        if PLE_NO_PLACEMENT_PARAM in name or "ple.ple_embedding.ngram_embedding" in name:
            ple_devices[name] = str(param.device)
            if param.device.type != "cpu":
                raise RuntimeError(
                    f"CRITICAL: PLE N-gram table {name} landed on {param.device} instead of cpu!"
                )
        if name.endswith("layers.3.self_attn.q_proj.weight"):
            layer3_q_dtype = str(param.dtype)
    named_bufs_fn = getattr(model.backbone, "named_buffers", None)
    if callable(named_bufs_fn):
        for name, buf in named_bufs_fn():
            if "ple.ple_embedding" in name:
                ple_devices[name] = str(buf.device)
                if buf.device.type != "cpu":
                    raise RuntimeError(
                        f"CRITICAL: PLE buffer {name} landed on {buf.device} instead of cpu!"
                    )

    if enable_gradient_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})

    alloc_gb = torch.cuda.memory_allocated(0) / (1024.0**3)
    resv_gb = torch.cuda.memory_reserved(0) / (1024.0**3)
    load_stats = {
        "loader_class": loader_used,
        "model_prefix": plan.model_prefix,
        "gpu_name": dev_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "native_fp8_ok": plan.native_fp8_ok,
        "load_elapsed_s": round(time.monotonic() - t0, 2),
        "loading_audit": loading_audit,
        "ple_materialization": ple_mat_report,
        "trainable_params": trainable_params,
        "backbone_trainable_params": backbone_trainable,
        "ple_devices": ple_devices,
        "layer3_q_proj_dtype": layer3_q_dtype,
        "cuda_allocated_gb": round(alloc_gb, 3),
        "cuda_reserved_gb": round(resv_gb, 3),
        "gradient_checkpointing": enable_gradient_checkpointing,
        "init_report": dict(getattr(model, "init_report", {})),
    }
    _log(
        f"Loaded {loader_used} in {load_stats['load_elapsed_s']}s | "
        f"missing_keys=0 | VRAM alloc={alloc_gb:.2f} GiB, reserved={resv_gb:.2f} GiB | "
        f"PLE={ple_devices} | trainable={trainable_params:,}"
    )
    return model, plan, load_stats


# ---------------------------------------------------------------------------
# 3. Hybrid Dataset Pipeline (Public HF Long-Context Stream + 5-Category Memory)
# ---------------------------------------------------------------------------


_OFFLINE_CORPUS_PARAGRAPHS: Final[tuple[str, ...]] = (
    (
        "Parametric memory architectures augment frozen sparse-attention backbones with "
        "constant-memory associative state matrices updated via gated delta rules. "
        "By separating short-horizon local attention from long-horizon parametric recall, "
        "a single 40 MiB FP32 state matrix can absorb multi-document context streams while "
        "preserving exact base-model behavior whenever memory readouts are disabled."
    ),
    (
        "Hybrid linear-attention and sparse-attention decoder stacks combine depthwise "
        "convolutions, gated DeltaNet recurrences, and per-layer lexical n-gram embeddings. "
        "Strict EOS token isolation between packed trajectories prevents cross-document "
        "n-gram hash contamination and ensures chunk-boundary cache resets remain exact."
    ),
    (
        "Chunked WY matrix formulations parallelize sequential delta-rule updates across "
        "64-token hardware tiles using unit-lower-triangular solves, maintaining exact "
        "numerical equivalence with token-by-token recurrences while enabling windowed "
        "gradient checkpointing across long history sequences on single-GPU nodes."
    ),
)


class _TokenizerWrapper:
    """Unified encode/decode wrapper over HF tokenizer-compat or pure-Python Qwen4ChatAdapter."""

    def __init__(
        self,
        *,
        hf_tokenizer: Any | None,
        chat_adapter: Qwen4ChatAdapter,
        eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
    ) -> None:
        self.hf_tokenizer = hf_tokenizer
        self.chat_adapter = chat_adapter
        self.eos_token_id = int(eos_token_id)

    def encode(self, text: str) -> list[int]:
        if self.hf_tokenizer is not None:
            ids = self.hf_tokenizer.encode(text, add_special_tokens=False)
            return [int(x) for x in ids]
        return self.chat_adapter.encode(text)

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        if self.hf_tokenizer is not None:
            return str(
                self.hf_tokenizer.decode(list(token_ids), skip_special_tokens=skip_special_tokens)
            )
        return self.chat_adapter.decode(list(token_ids), skip_special_tokens=skip_special_tokens)

    @property
    def template_sha256(self) -> str:
        if self.hf_tokenizer is not None:
            ct = getattr(self.hf_tokenizer, "chat_template", None)
            if isinstance(ct, str) and ct:
                return hash_tokenizer_template(ct)
        return self.chat_adapter.chat_template_sha256


def build_stage2_tokenizer(
    cfg: MemTQwen4Config,
    weights_dir: Path | None,
    *,
    dry_run: bool = False,
) -> _TokenizerWrapper:
    """Load HF tokenizer-compat (zero trust_remote_code, EOS=248046) or CPU fallback in dry-run."""
    adapter = Qwen4ChatAdapter.from_config(cfg)
    eos_id = int(cfg.backbone.eos_token_id[0]) if cfg.backbone.eos_token_id else DEFAULT_EOS_TOKEN_ID
    if dry_run or weights_dir is None:
        return _TokenizerWrapper(hf_tokenizer=None, chat_adapter=adapter, eos_token_id=eos_id)

    hf_tok = load_hf_tokenizer(weights_dir, allow_remote_code=False)
    im_end_id = hf_tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and eos_id == DEFAULT_EOS_TOKEN_ID:
        if im_end_id != DEFAULT_EOS_TOKEN_ID:
            raise ValueError(
                f"tokenizer-compat <|im_end|> id={im_end_id} != expected {DEFAULT_EOS_TOKEN_ID}"
            )
    return _TokenizerWrapper(hf_tokenizer=hf_tok, chat_adapter=adapter, eos_token_id=eos_id)


def _stream_public_hf_texts(
    *,
    max_docs: int,
    min_chars: int = 800,
    hf_token: str | None = None,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> tuple[str, list[str]]:
    """Stream public ungated long-context docs with fallback across 3 HF corpora."""
    if datasets_loader is None:
        ds_mod = importlib.import_module("datasets")
        datasets_loader = ds_mod.load_dataset

    last_exc: Exception | None = None
    for repo_id, config_name, text_col in HF_CORPUS_CANDIDATES:
        try:
            kwargs: dict[str, Any] = {"split": "train", "streaming": True}
            if hf_token:
                kwargs["token"] = hf_token
            stream = datasets_loader(repo_id, config_name, **kwargs)
            docs: list[str] = []
            scanned = 0
            for row in stream:
                scanned += 1
                txt = str(row.get(text_col, "")).strip()
                if len(txt) >= min_chars:
                    docs.append(txt)
                    if len(docs) >= max_docs:
                        break
                if scanned >= max_docs * 20:
                    break
            if docs:
                return f"{repo_id}/{config_name}", docs
        except Exception as exc:
            last_exc = exc
            _log(f"HF corpus stream {repo_id}/{config_name} unavailable ({exc}); trying fallback")
            continue

    raise RuntimeError(f"All public HF corpus fallbacks failed: {last_exc}")


_PROD_OFFLINE_CORPUS_PARAGRAPHS: Final[tuple[str, ...]] = (
    (
        "Parametric memory architectures augment frozen sparse-attention backbones with "
        "constant-memory associative state matrices updated via gated delta rules. "
        "By separating short-horizon local attention from long-horizon parametric recall, "
        "a fixed floating-point state matrix absorbs multi-document context streams while "
        "preserving exact base-model behavior whenever memory readouts are disabled."
    ),
    (
        "Hybrid linear-attention and sparse-attention decoder stacks combine depthwise "
        "convolutions, gated DeltaNet recurrences, and per-layer lexical n-gram embeddings. "
        "Strict EOS token isolation between packed trajectories prevents cross-document "
        "n-gram hash contamination and ensures chunk-boundary cache resets remain exact."
    ),
    (
        "Chunked WY matrix formulations parallelize sequential delta-rule updates across "
        "64-token hardware tiles using unit-lower-triangular solves, maintaining exact "
        "numerical equivalence with token-by-token recurrences while enabling windowed "
        "gradient checkpointing across long history sequences on single-GPU nodes."
    ),
)


def _generate_offline_long_docs(
    count: int,
    *,
    seed: int = 42,
    zero_leakage: bool = False,
) -> list[str]:
    rng = random.Random(seed + 7919)
    paras = _PROD_OFFLINE_CORPUS_PARAGRAPHS if zero_leakage else _OFFLINE_CORPUS_PARAGRAPHS
    docs: list[str] = []
    for idx in range(count):
        parts = [f"Document {idx:04d} (Seed {seed}):"]
        for rep in range(12):
            para = paras[(idx + rep) % len(paras)]
            parts.append(f"[Section {rep + 1}, marker={rng.randint(1000, 9999)}] {para}")
        docs.append("\n\n".join(parts))
    return docs


@dataclass(frozen=True)
class HybridDatasetBundle:
    """Mixed CPT long-context chunks + 5-category memory distillation records."""

    jsonl_path: str
    corpus_source: str
    num_cpt_samples: int
    num_memory_samples: int
    total_samples: int
    category_counts: dict[str, int]
    chunk_tokens: int
    eos_token_id: int
    cpt_records: list[dict[str, Any]] = field(repr=False)
    distill_records: list[dict[str, Any]] = field(repr=False)
    dataset_mode: str = "smoke"
    real_qa_counts: dict[str, int] = field(default_factory=dict)
    leakage_check: dict[str, Any] = field(default_factory=dict)
    avg_history_chunks: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "jsonl_path": self.jsonl_path,
            "dataset_mode": self.dataset_mode,
            "corpus_source": self.corpus_source,
            "num_cpt_samples": self.num_cpt_samples,
            "num_memory_samples": self.num_memory_samples,
            "total_samples": self.total_samples,
            "category_counts": dict(self.category_counts),
            "real_qa_counts": dict(self.real_qa_counts),
            "leakage_check": dict(self.leakage_check),
            "avg_history_chunks": round(self.avg_history_chunks, 3),
            "chunk_tokens": self.chunk_tokens,
            "eos_token_id": self.eos_token_id,
        }


def build_hybrid_dataset(
    *,
    output_jsonl: Path,
    tokenizer: _TokenizerWrapper,
    num_cpt_samples: int = 24,
    num_memory_samples: int = 40,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    target_tokens: int = 512,
    seed: int = 42,
    dry_run: bool = False,
    dataset_mode: str = "smoke",
    real_qa_ratio: float = 0.25,
    zh_ratio: float = 0.18,
    hf_token: str | None = None,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> HybridDatasetBundle:
    """Build hybrid CPT + 5-category memory dataset (`smoke` or `production`) and write JSONL."""
    mode = str(dataset_mode).strip().lower()
    if mode not in ("smoke", "production"):
        raise ValueError(f"Unsupported dataset_mode={dataset_mode!r}; expected 'smoke' or 'production'")

    eos_id = tokenizer.eos_token_id
    eff_target = min(int(target_tokens), int(chunk_tokens))

    # 1. Long-context web corpus -> packed & chunked into (history_chunks_ids, target_ids).
    cpt_records: list[dict[str, Any]] = []
    if num_cpt_samples <= 0:
        corpus_source = "none"
    else:
        if dry_run:
            corpus_source = (
                "offline_production_zero_leak_corpus"
                if mode == "production"
                else "offline_synthetic_long_corpus"
            )
            raw_docs = _generate_offline_long_docs(
                max(num_cpt_samples, 4), seed=seed, zero_leakage=(mode == "production")
            )
        else:
            try:
                if mode == "production":
                    corpus_source, raw_docs = stream_production_cpt_docs(
                        max_docs=max(num_cpt_samples * 2, 24),
                        min_chars=800,
                        zh_ratio=min(0.3, float(zh_ratio)),
                        filter_forbidden_entities=True,
                        hf_token=hf_token,
                        datasets_loader=datasets_loader,
                    )
                else:
                    corpus_source, raw_docs = _stream_public_hf_texts(
                        max_docs=max(num_cpt_samples * 2, 16),
                        min_chars=800,
                        hf_token=hf_token,
                        datasets_loader=datasets_loader,
                    )
            except Exception as exc:
                _log(f"Falling back to deterministic offline long corpus ({exc})")
                corpus_source = (
                    "offline_production_zero_leak_corpus_fallback"
                    if mode == "production"
                    else "offline_synthetic_long_corpus_fallback"
                )
                raw_docs = _generate_offline_long_docs(
                    max(num_cpt_samples, 4), seed=seed, zero_leakage=(mode == "production")
                )

        tokenized_docs = [tokenizer.encode(doc) for doc in raw_docs if doc.strip()]
        pack_len = max(chunk_tokens + eff_target, chunk_tokens * 2)
        packs = pack_trajectories(
            tokenized_docs,
            max_pack_tokens=pack_len,
            eos_token_id=eos_id,
        )

        # Slice packed sequences into (history_chunks_ids, target_ids) CPT training items.
        for p_idx, pack in enumerate(packs):
            if len(cpt_records) >= num_cpt_samples:
                break
            chunks = chunk_token_sequence(
                pack.token_ids, chunk_tokens=chunk_tokens, eos_token_id=eos_id
            )
            if len(chunks) >= 2:
                hist_chunks = chunks[:-1]
                tgt = chunks[-1][:eff_target]
            else:
                toks = pack.token_ids
                if len(toks) < 16:
                    continue
                split_pt = max(8, len(toks) // 2)
                hist_chunks = [toks[:split_pt]]
                tgt = toks[split_pt : split_pt + eff_target]
            if len(tgt) < 4:
                continue
            cpt_records.append(
                {
                    "sample_id": f"cpt_{p_idx:05d}",
                    "source": "web_corpus",
                    "corpus_source": corpus_source,
                    "stage": "cpt",
                    "category": "long_context_cpt",
                    "history_chunks_ids": hist_chunks,
                    "target_ids": tgt,
                    "num_history_tokens": sum(len(c) for c in hist_chunks),
                    "num_target_tokens": len(tgt),
                    "eos_token_id": eos_id,
                }
            )

        # If stream yielded fewer packs than requested, synthesize additional packed items cleanly.
        if not cpt_records:
            fallback_docs = _generate_offline_long_docs(
                num_cpt_samples, seed=seed + 101, zero_leakage=(mode == "production")
            )
            for idx, doc in enumerate(fallback_docs[:num_cpt_samples]):
                toks = tokenizer.encode(doc)
                split_pt = max(8, min(chunk_tokens, len(toks) // 2))
                cpt_records.append(
                    {
                        "sample_id": f"cpt_fb_{idx:05d}",
                        "source": "web_corpus",
                        "corpus_source": f"{corpus_source}+padded",
                        "stage": "cpt",
                        "category": "long_context_cpt",
                        "history_chunks_ids": [toks[:split_pt]],
                        "target_ids": toks[split_pt : split_pt + eff_target],
                        "num_history_tokens": split_pt,
                        "num_target_tokens": len(toks[split_pt : split_pt + eff_target]),
                        "eos_token_id": eos_id,
                    }
                )

    # 2. Memory distillation trajectories (`smoke` vs zero-leakage `production`).
    real_qa_counts: dict[str, int] = {}
    leakage_check: dict[str, Any] = {}
    if mode == "production":
        real_qa_samples: list[MemorySample] = []
        target_real_qa = int(round(num_memory_samples * max(0.0, min(0.5, float(real_qa_ratio)))))
        if (not dry_run or datasets_loader is not None) and target_real_qa > 0:
            try:
                real_qa_counts, real_qa_samples = stream_real_qa_distill_samples(
                    max_samples=target_real_qa,
                    squad_ratio=0.6,
                    chunk_tokens=chunk_tokens,
                    max_packed_chunks=2,
                    seed=seed,
                    filter_forbidden_entities=True,
                    hf_token=hf_token,
                    datasets_loader=datasets_loader,
                )
            except Exception as exc:
                _log(f"Real QA stream unavailable ({exc}); filling with procedural EN/ZH samples")
                real_qa_counts = {"squad_v2_qa": 0, "squad_v2_abstain": 0, "hotpot_qa": 0}
                real_qa_samples = []

        proc_needed = max(0, int(num_memory_samples) - len(real_qa_samples))
        proc_samples = generate_production_memory_dataset(
            num_samples=proc_needed,
            seed=seed,
            zh_ratio=zh_ratio,
            pack_chunks=True,
            chunk_tokens=chunk_tokens,
            max_packed_chunks=2,
        )
        # Deterministically interleave real QA + procedural samples for balanced gradients.
        mem_samples: list[MemorySample] = []
        p_i, q_i = 0, 0
        while p_i < len(proc_samples) or q_i < len(real_qa_samples):
            if p_i < len(proc_samples):
                mem_samples.append(proc_samples[p_i])
                p_i += 1
            if q_i < len(real_qa_samples) and (p_i % 3 == 0 or p_i >= len(proc_samples)):
                mem_samples.append(real_qa_samples[q_i])
                q_i += 1
        eval_cases_all = [*SMOKE_BENCHMARK_CASES, *build_held_out_eval_suite()]
        leakage_check = verify_zero_train_eval_leakage(mem_samples, eval_cases_all)
    else:
        mem_samples = generate_synthetic_memory_dataset(
            num_samples=max(num_memory_samples, len(MEMORY_CATEGORIES)),
            seed=seed,
        )[:num_memory_samples]

    distill_records: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {cat: 0 for cat in MEMORY_CATEGORIES}
    for sample in mem_samples:
        category_counts[sample.category] = category_counts.get(sample.category, 0) + 1
        hist_chunks_ids: list[list[int]] = []
        for raw_chunk in sample.history_chunks:
            toks = tokenizer.encode(raw_chunk)
            if not toks or toks[-1] != eos_id:
                toks = [*toks, eos_id]
            for sub in chunk_token_sequence(toks, chunk_tokens=chunk_tokens, eos_token_id=eos_id):
                if sub:
                    hist_chunks_ids.append(sub)
        query_prompt = tokenizer.chat_adapter.format_messages(
            [{"role": "user", "content": sample.query}],
            reasoning_effort="off",
            add_generation_prompt=True,
        )
        query_ids = tokenizer.encode(query_prompt)
        resp_ids = [*tokenizer.encode(sample.teacher_response), eos_id]
        src_tag = str(sample.metadata.get("source") or ("production_memory" if mode == "production" else "synthetic_memory"))
        distill_records.append(
            {
                "sample_id": sample.sample_id,
                "source": src_tag,
                "stage": "distill",
                "category": sample.category,
                "history_chunks": list(sample.history_chunks),
                "query": sample.query,
                "teacher_response": sample.teacher_response,
                "expected_answer": sample.expected_answer,
                "should_abstain": sample.should_abstain,
                "history_chunks_ids": hist_chunks_ids,
                "query_ids": query_ids,
                "response_ids": resp_ids,
                "eos_token_id": eos_id,
            }
        )

    avg_hist_chunks = (
        sum(len(r["history_chunks_ids"]) for r in distill_records) / len(distill_records)
        if distill_records
        else 0.0
    )

    # 3. Persist mixed dataset JSONL atomically.
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mixed_rows = [*cpt_records, *distill_records]
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_jsonl.parent,
            prefix=f".{output_jsonl.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            for row in mixed_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
        os.replace(tmp_path, output_jsonl)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    return HybridDatasetBundle(
        jsonl_path=str(output_jsonl),
        corpus_source=corpus_source,
        num_cpt_samples=len(cpt_records),
        num_memory_samples=len(distill_records),
        total_samples=len(mixed_rows),
        category_counts=category_counts,
        chunk_tokens=chunk_tokens,
        eos_token_id=eos_id,
        cpt_records=cpt_records,
        distill_records=distill_records,
        dataset_mode=mode,
        real_qa_counts=real_qa_counts,
        leakage_check=leakage_check,
        avg_history_chunks=avg_hist_chunks,
    )


def save_hybrid_dataset_jsonl(
    bundle: HybridDatasetBundle,
    output_path: str | Path,
) -> Path:
    """Atomically save a ``HybridDatasetBundle`` to ``.jsonl`` or gzipped ``.jsonl.gz``."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    is_gz = dest.name.lower().endswith(".gz")
    mixed_rows = [*bundle.cpt_records, *bundle.distill_records]
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest.parent,
            prefix=f".{dest.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_fh:
            tmp_path = Path(raw_fh.name)
            if is_gz:
                with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=6, mtime=0) as gz:
                    for row in mixed_rows:
                        gz.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            else:
                for row in mixed_rows:
                    raw_fh.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            raw_fh.flush()
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
    return dest


def load_hybrid_dataset_jsonl(
    path: str | Path,
    *,
    expected_eos_token_id: int | None = None,
    dataset_mode: str = "production",
    verify_leakage: bool = True,
) -> HybridDatasetBundle:
    """Load a prebuilt ``.jsonl`` or ``.jsonl.gz`` hybrid dataset with EOS & zero-leakage checks."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Prebuilt dataset file not found: {src}")

    is_gz = src.name.lower().endswith(".gz")
    opener = (
        (lambda: gzip.open(src, mode="rt", encoding="utf-8"))
        if is_gz
        else (lambda: src.open("r", encoding="utf-8"))
    )

    cpt_records: list[dict[str, Any]] = []
    distill_records: list[dict[str, Any]] = []
    category_counts: dict[str, int] = {cat: 0 for cat in MEMORY_CATEGORIES}
    real_qa_counts: dict[str, int] = {}
    corpus_sources: list[str] = []
    seen_sources: set[str] = set()
    detected_eos: int | None = None
    max_chunk_seen = 0

    with opener() as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {line_no} of {src}: {exc}") from exc
            if not isinstance(row, Mapping):
                raise ValueError(f"Line {line_no} of {src} must be a JSON object")

            row_eos = row.get("eos_token_id")
            if row_eos is not None:
                row_eos_int = int(row_eos)
                if expected_eos_token_id is not None and row_eos_int != int(expected_eos_token_id):
                    raise ValueError(
                        f"Prebuilt dataset {src} line {line_no} has eos_token_id={row_eos_int} "
                        f"!= expected tokenizer eos_token_id={expected_eos_token_id}"
                    )
                if detected_eos is None:
                    detected_eos = row_eos_int

            stage = str(row.get("stage") or row.get("kind") or "").strip().lower()
            hist_ids = row.get("history_chunks_ids")
            if not isinstance(hist_ids, list):
                raise ValueError(f"Line {line_no} of {src} missing list 'history_chunks_ids'")
            for ch in hist_ids:
                if isinstance(ch, list) and len(ch) > max_chunk_seen:
                    max_chunk_seen = len(ch)

            row_dict = dict(row)
            if stage == "cpt":
                if not isinstance(row.get("target_ids"), list) or not row["target_ids"]:
                    raise ValueError(f"CPT line {line_no} of {src} missing non-empty 'target_ids'")
                csrc = str(row.get("corpus_source") or "prebuilt")
                if csrc not in seen_sources:
                    seen_sources.add(csrc)
                    corpus_sources.append(csrc)
                cpt_records.append(row_dict)
            elif stage == "distill":
                if not isinstance(row.get("query_ids"), list) or not row["query_ids"]:
                    raise ValueError(f"Distill line {line_no} of {src} missing non-empty 'query_ids'")
                if not isinstance(row.get("response_ids"), list) or not row["response_ids"]:
                    raise ValueError(
                        f"Distill line {line_no} of {src} missing non-empty 'response_ids'"
                    )
                cat = str(row.get("category") or "unknown")
                category_counts[cat] = category_counts.get(cat, 0) + 1
                src_name = str(row.get("source") or "")
                if src_name in ("rajpurkar/squad_v2", "hotpotqa/hotpot_qa/distractor"):
                    key = (
                        "squad_v2_abstain"
                        if (src_name == "rajpurkar/squad_v2" and row.get("should_abstain"))
                        else ("squad_v2_qa" if src_name == "rajpurkar/squad_v2" else "hotpot_qa")
                    )
                    real_qa_counts[key] = real_qa_counts.get(key, 0) + 1
                distill_records.append(row_dict)
            else:
                raise ValueError(f"Unsupported stage {stage!r} on line {line_no} of {src}")

    if not cpt_records and not distill_records:
        raise ValueError(f"Prebuilt dataset {src} contained zero usable CPT/distill records")

    leakage_check: dict[str, Any] = {}
    if verify_leakage and distill_records:
        eval_cases_all = [*SMOKE_BENCHMARK_CASES, *build_held_out_eval_suite()]
        leakage_check = verify_zero_train_eval_leakage(distill_records, eval_cases_all)

    avg_hist_chunks = (
        sum(len(r["history_chunks_ids"]) for r in distill_records) / len(distill_records)
        if distill_records
        else 0.0
    )
    eff_eos = (
        int(expected_eos_token_id)
        if expected_eos_token_id is not None
        else (detected_eos if detected_eos is not None else DEFAULT_EOS_TOKEN_ID)
    )
    eff_chunk_tokens = max(DEFAULT_CHUNK_TOKENS, max_chunk_seen)
    return HybridDatasetBundle(
        jsonl_path=str(src),
        corpus_source="+".join(corpus_sources) if corpus_sources else "prebuilt",
        num_cpt_samples=len(cpt_records),
        num_memory_samples=len(distill_records),
        total_samples=len(cpt_records) + len(distill_records),
        category_counts=category_counts,
        chunk_tokens=eff_chunk_tokens,
        eos_token_id=eff_eos,
        cpt_records=cpt_records,
        distill_records=distill_records,
        dataset_mode=dataset_mode,
        real_qa_counts=real_qa_counts,
        leakage_check=leakage_check,
        avg_history_chunks=avg_hist_chunks,
    )


# ---------------------------------------------------------------------------
# 4. Stage 1 CPT + Stage 2 Top-64 Forward KL Distillation Training Loop
# ---------------------------------------------------------------------------


def _infer_input_device(model: Any, torch_mod: Any) -> Any:
    bb = getattr(model, "backbone", model)
    get_emb = getattr(bb, "get_input_embeddings", None)
    if callable(get_emb):
        emb = get_emb()
        w = getattr(emb, "weight", None)
        if w is not None and getattr(w, "device", None) is not None and w.device.type != "meta":
            return w.device
    for p in bb.parameters():
        if p.device.type != "meta":
            return p.device
    return torch_mod.device("cuda:0" if torch_mod.cuda.is_available() else "cpu")


def _commit_chunk_helper(
    model: Any,
    chunk_tensor: Any,
    *,
    states: Any,
    window_steps: int,
    read_during_commit: bool | None,
) -> Any:
    kwargs: dict[str, Any] = {"states": states, "window_steps": window_steps}
    if read_during_commit is not None:
        kwargs["read_during_commit"] = read_during_commit
    return model.commit_memory_states(chunk_tensor, **kwargs)


def compute_cpt_step_loss(
    model: Any,
    sample: Mapping[str, Any],
    *,
    device: Any,
    window_steps: int = 1,
    read_during_commit: bool | None = None,
    torch_mod: Any | None = None,
) -> tuple[Any, int]:
    """Differentiable Stage 1 CPT step: commit history chunks -> read + shifted CE on target."""
    t = torch_mod or importlib.import_module("torch")
    mem_states: dict[int, Any] | None = None
    total_tokens = 0
    for chunk in sample["history_chunks_ids"]:
        if not chunk:
            continue
        c_tensor = t.tensor([chunk], dtype=t.long, device=device)
        total_tokens += len(chunk)
        mem_states = _commit_chunk_helper(
            model,
            c_tensor,
            states=mem_states,
            window_steps=window_steps,
            read_during_commit=read_during_commit,
        )
    tgt_list = list(sample["target_ids"])
    tgt_tensor = t.tensor([tgt_list], dtype=t.long, device=device)
    total_tokens += len(tgt_list)
    out = model(
        input_ids=tgt_tensor,
        memory_states=mem_states,
        memory_read=True,
        use_cache=False,
    )
    logits = out.logits if hasattr(out, "logits") else out
    loss = cpt_cross_entropy_loss(logits, tgt_tensor)
    return loss, total_tokens


def compute_distill_step_loss(
    model: Any,
    sample: Mapping[str, Any],
    *,
    device: Any,
    window_steps: int = 1,
    top_k: int = 64,
    temperature: float = 1.0,
    kl_weight: float = 1.0,
    ce_weight: float = 0.25,
    max_teacher_tokens: int = 4096,
    read_during_commit: bool | None = None,
    torch_mod: Any | None = None,
) -> tuple[Any, float, float, int]:
    """Differentiable Stage 2 Top-64 Forward KL + CE step using the SAME frozen backbone.

    1. Teacher pass (``torch.no_grad()``, ``memory_read=False``) over full context
       ``[history..., query, response]`` -> immediately keeps ONLY Top-K ``(indices, logits)``
       and frees full-vocab teacher logits before student forward (ZERO second 35B copy!).
    2. Student commit pass: sequentially commits each history chunk via
       ``model.commit_memory_states(..., window_steps=window_steps, read_during_commit=...)``.
    3. Student read pass (``memory_read=True``) over ``[query, response]`` -> computes
       ``kl_weight * top_k_forward_kl_from_cached(...) + ce_weight * cpt_cross_entropy_loss(...)``.
    """
    t = torch_mod or importlib.import_module("torch")

    history_chunks: list[list[int]] = [list(c) for c in sample["history_chunks_ids"] if c]
    query_ids: list[int] = list(sample["query_ids"])
    resp_ids: list[int] = list(sample["response_ids"])
    if not query_ids or not resp_ids:
        raise ValueError(f"Distill sample {sample.get('sample_id')!r} has empty query/response")

    # 1. On-the-fly teacher Top-K extraction with memory_read=False (no second model copy!).
    flat_history = [tok for chunk in history_chunks for tok in chunk]
    qr_list = [*query_ids, *resp_ids]
    max_hist = max(0, int(max_teacher_tokens) - len(qr_list))
    teacher_seq = [*flat_history[-max_hist:], *qr_list] if max_hist > 0 else qr_list
    teacher_tensor = t.tensor([teacher_seq], dtype=t.long, device=device)

    resp_len = len(resp_ids)
    # Position -(resp_len + 1) predicts resp_ids[0], ..., position -2 predicts resp_ids[-1].
    with t.no_grad():
        t_out = model(
            input_ids=teacher_tensor,
            memory_states=None,
            memory_read=False,
            use_cache=False,
        )
        t_logits = t_out.logits if hasattr(t_out, "logits") else t_out
        vocab_size = int(t_logits.shape[-1])
        eff_k = min(int(top_k), vocab_size)
        t_resp = t_logits[:, -(resp_len + 1) : -1, :].float()
        t_top_vals, t_top_idx = t.topk(t_resp, k=eff_k, dim=-1)
        t_top_vals = t_top_vals.detach()
        t_top_idx = t_top_idx.detach()
        del t_out, t_logits, t_resp

    # 2. Student history commit into FP32 parametric memory states.
    mem_states: dict[int, Any] | None = None
    total_tokens = len(qr_list)
    for chunk in history_chunks:
        c_tensor = t.tensor([chunk], dtype=t.long, device=device)
        total_tokens += len(chunk)
        mem_states = _commit_chunk_helper(
            model,
            c_tensor,
            states=mem_states,
            window_steps=window_steps,
            read_during_commit=read_during_commit,
        )

    # 3. Student readout pass with memory_read=True -> Top-64 Forward KL + masked CE.
    qr_tensor = t.tensor([qr_list], dtype=t.long, device=device)
    s_out = model(
        input_ids=qr_tensor,
        memory_states=mem_states,
        memory_read=True,
        use_cache=False,
    )
    s_logits = s_out.logits if hasattr(s_out, "logits") else s_out
    s_resp = s_logits[:, -(resp_len + 1) : -1, :]

    kl_loss = top_k_forward_kl_from_cached(
        t_top_idx,
        t_top_vals,
        s_resp,
        temperature=temperature,
    )

    labels_list = ([-100] * len(query_ids)) + resp_ids
    labels_tensor = t.tensor([labels_list], dtype=t.long, device=device)
    ce_loss = cpt_cross_entropy_loss(s_logits, labels_tensor, ignore_index=-100)

    total_loss = (float(kl_weight) * kl_loss) + (float(ce_weight) * ce_loss)
    return (
        total_loss,
        float(kl_loss.detach().item()),
        float(ce_loss.detach().item()),
        total_tokens,
    )


def _build_memt_optimizer(
    param_groups: list[dict[str, Any]],
    *,
    lr: float,
    optimizer_mode: str = "auto",
    torch_mod: Any | None = None,
) -> tuple[Any, str]:
    t = torch_mod or importlib.import_module("torch")
    mode = optimizer_mode.strip().lower()
    if mode in ("auto", "adamw8bit"):
        if t.cuda.is_available() and importlib.util.find_spec("bitsandbytes") is not None:
            try:
                bnb_opt = importlib.import_module("bitsandbytes.optim")
                opt = bnb_opt.AdamW8bit(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)
                return opt, "bitsandbytes.AdamW8bit"
            except Exception as exc:
                if mode == "adamw8bit":
                    raise
                _log(f"bitsandbytes AdamW8bit unavailable ({exc}); falling back to torch.optim.AdamW")
    return t.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8), "torch.optim.AdamW"


def _compute_wsd_warmup_decay(total_steps: int) -> tuple[int, int]:
    total = max(1, int(total_steps))
    if total >= 60:
        warmup = min(max(4, total // 20), 50)
        decay = min(max(6, (total * 3) // 20), 150)
        if warmup + decay > total:
            decay = max(0, total - warmup)
        return warmup, decay
    warmup = max(1, min(total // 5, 4)) if total > 2 else 0
    decay = max(1, min(total // 4, 6)) if total > warmup + 1 else 0
    return warmup, decay


def _build_optimizer_step_plan(
    dataset: HybridDatasetBundle,
    *,
    cpt_steps: int,
    distill_steps: int,
    grad_accum_steps: int,
    interleave_cpt_ratio: float = 0.0,
) -> list[tuple[str, list[Mapping[str, Any]], int, int]]:
    """Build deterministic optimizer-step plan with exact cursor tracking & optional CPT interleave."""
    eff_accum = max(1, int(grad_accum_steps))
    ratio = max(0.0, min(0.95, float(interleave_cpt_ratio)))
    plan: list[tuple[str, list[Mapping[str, Any]], int, int]] = []
    cpt_cursor = 0
    distill_cursor = 0

    def _take_cpt() -> list[Mapping[str, Any]]:
        nonlocal cpt_cursor
        out: list[Mapping[str, Any]] = []
        for _ in range(eff_accum):
            out.append(dataset.cpt_records[cpt_cursor % len(dataset.cpt_records)])
            cpt_cursor += 1
        return out

    def _take_distill() -> list[Mapping[str, Any]]:
        nonlocal distill_cursor
        out: list[Mapping[str, Any]] = []
        for _ in range(eff_accum):
            out.append(dataset.distill_records[distill_cursor % len(dataset.distill_records)])
            distill_cursor += 1
        return out

    # Phase 1: CPT warmup steps
    if cpt_steps > 0 and dataset.cpt_records:
        for _ in range(int(cpt_steps)):
            micro = _take_cpt()
            plan.append(("cpt", micro, cpt_cursor, distill_cursor))

    # Phase 2: Distillation steps with optional deterministic Bresenham CPT interleaving
    if distill_steps > 0 and dataset.distill_records:
        cpt_credit = 0.0
        for _ in range(int(distill_steps)):
            use_cpt = False
            if ratio > 0.0 and dataset.cpt_records:
                cpt_credit += ratio
                if cpt_credit >= 1.0 - 1e-9:
                    use_cpt = True
                    cpt_credit -= 1.0
            if use_cpt:
                micro = _take_cpt()
                plan.append(("cpt", micro, cpt_cursor, distill_cursor))
            else:
                micro = _take_distill()
                plan.append(("distill", micro, cpt_cursor, distill_cursor))

    return plan


def _save_adapter_and_state(
    model: Any,
    cfg: MemTQwen4Config,
    *,
    output_dir: Path,
    schedule: WSDSchedule,
    opt_name: str,
    completed_steps: int,
    total_planned_steps: int,
    dataset_cursor: Mapping[str, int],
    best_eval_score: float,
    stage_name: str,
    elapsed_s: float,
    checkpoint_index: int,
    dataset_mode: str,
    seed: int,
    torch_mod: Any,
    stopped_by_trigger: bool = False,
) -> dict[str, Any]:
    adapter_path = output_dir / "memt_block.safetensors"
    save_fn = getattr(model, "save_strataq_adapter", None) or getattr(model, "save_memt_adapter")
    save_info = save_fn(adapter_path, dtype=torch_mod.bfloat16)
    adapter_sha256 = _sha256_file(adapter_path)

    adapter_cfg_path = output_dir / "adapter_config.json"
    _atomic_write_json(
        adapter_cfg_path,
        {
            "format": "memt-adapter-v1",
            "adapter_file": adapter_path.name,
            "adapter_sha256": adapter_sha256,
            "adapter_bytes": adapter_path.stat().st_size,
            "trainable_params": model.trainable_param_count(),
            "completed_steps": completed_steps,
            "total_planned_steps": total_planned_steps,
            "best_eval_score": best_eval_score,
            "memt_config": cfg.to_dict(),
            "schedule": schedule.to_dict(),
            "optimizer": opt_name,
        },
    )

    train_state = {
        "format": "memt-train-state-v1",
        "completed_steps": completed_steps,
        "total_planned_steps": total_planned_steps,
        "dataset_cursor": {str(k): int(v) for k, v in dataset_cursor.items()},
        "best_eval_score": best_eval_score,
        "stage": stage_name,
        "elapsed_s": round(float(elapsed_s), 2),
        "checkpoint_index": checkpoint_index,
        "dataset_mode": dataset_mode,
        "seed": seed,
        "adapter_sha256": adapter_sha256,
        "stopped_by_trigger": bool(stopped_by_trigger),
    }
    train_state_path = output_dir / "train_state.json"
    _atomic_write_json(train_state_path, train_state)
    return {
        "adapter_path": str(adapter_path),
        "adapter_bytes": adapter_path.stat().st_size,
        "adapter_sha256": adapter_sha256,
        "adapter_save_summary": save_info,
        "adapter_config_path": str(adapter_cfg_path),
        "train_state_path": str(train_state_path),
        "train_state": train_state,
    }


def run_stage2_training(
    model: Any,
    cfg: MemTQwen4Config,
    dataset: HybridDatasetBundle,
    *,
    output_dir: Path,
    cpt_steps: int = 10,
    distill_steps: int = 16,
    grad_accum_steps: int = 2,
    peak_lr: float = 1e-4,
    min_lr: float = 5e-6,
    weight_decay: float = 0.01,
    grad_clip_norm: float = 1.0,
    window_steps: int = 1,
    distill_top_k: int = 64,
    distill_temperature: float = 1.0,
    kl_weight: float = 1.0,
    ce_weight: float = 0.25,
    max_train_minutes: float = 22.0,
    optimizer_mode: str = "auto",
    interleave_cpt_ratio: float = 0.0,
    read_during_commit: bool | None = None,
    resume_state: Mapping[str, Any] | None = None,
    checkpoint_every_steps: int = 0,
    checkpoint_every_minutes: float = 0.0,
    on_checkpoint: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    stop_trigger_file: str | Path | None = None,
    seed: int = 42,
    torch_mod: Any | None = None,
) -> dict[str, Any]:
    """Execute frozen-backbone Stage 1 CPT + Stage 2 Top-64 Forward KL training with periodic checkpoints."""
    t = torch_mod or importlib.import_module("torch")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"

    start_step = max(0, int(resume_state.get("completed_steps", 0))) if resume_state else 0
    best_eval_score = float(resume_state.get("best_eval_score", -1.0)) if resume_state else -1.0
    prior_elapsed_s = float(resume_state.get("elapsed_s", 0.0)) if resume_state else 0.0
    checkpoint_index = max(0, int(resume_state.get("checkpoint_index", 0))) if resume_state else 0

    if start_step == 0 or not metrics_path.is_file():
        metrics_path.write_text("", encoding="utf-8")

    model.assert_backbone_frozen()
    mem_pg_fn = getattr(model, "memory_parameter_groups", None)
    if callable(mem_pg_fn):
        param_groups = mem_pg_fn(weight_decay=weight_decay)
    else:
        raw_blocks = model.memory_blocks
        blocks_iter = raw_blocks.values() if callable(getattr(raw_blocks, "values", None)) else raw_blocks
        param_groups = build_optimizer_param_groups(blocks_iter, weight_decay=weight_decay)
    if not param_groups:
        raise RuntimeError("No trainable MemT memory block parameters found")

    step_plan = _build_optimizer_step_plan(
        dataset,
        cpt_steps=cpt_steps,
        distill_steps=distill_steps,
        grad_accum_steps=grad_accum_steps,
        interleave_cpt_ratio=interleave_cpt_ratio,
    )
    total_planned_steps = max(
        1,
        int(resume_state.get("total_planned_steps", 0)) if resume_state else 0,
        len(step_plan),
        int(cpt_steps) + int(distill_steps),
    )
    warmup, decay = _compute_wsd_warmup_decay(total_planned_steps)
    schedule = WSDSchedule(
        peak_lr=peak_lr,
        min_lr=min_lr,
        warmup_steps=warmup,
        total_steps=total_planned_steps,
        decay_steps=decay,
    )

    optimizer, opt_name = _build_memt_optimizer(
        param_groups,
        lr=schedule.lr_at(start_step + 1),
        optimizer_mode=optimizer_mode,
        torch_mod=t,
    )
    all_trainable = [p for grp in param_groups for p in grp["params"]]
    input_device = _infer_input_device(model, t)
    eff_accum = max(1, int(grad_accum_steps))

    # Keep full model (including frozen backbone) in train() mode so HF GradientCheckpointingLayer
    # remains active (Qwen4-35B-A3B has zero dropout; backbone stays frozen via requires_grad=False).
    model.train()

    train_start = time.monotonic()
    last_ckpt_time = train_start
    budget_s = max(1.0, float(max_train_minutes) * 60.0)
    ckpt_interval_s = max(0.0, float(checkpoint_every_minutes) * 60.0)
    optimizer.zero_grad(set_to_none=True)

    records: list[dict[str, Any]] = []
    checkpoint_history: list[dict[str, Any]] = []
    completed_steps = start_step
    steps_run_this_session = 0
    steps_since_ckpt = 0
    stopped_by_budget = False
    stopped_by_trigger = False
    trigger_path = Path(stop_trigger_file) if stop_trigger_file else None
    last_stage_name = str(resume_state.get("stage", "cpt")) if resume_state else "cpt"
    prev_cursor = dict(resume_state.get("dataset_cursor") or {}) if resume_state else {}
    cur_cpt_idx = int(prev_cursor.get("cpt_idx", 0))
    cur_distill_idx = int(prev_cursor.get("distill_idx", 0))

    remaining_plan = step_plan[start_step:]
    if start_step > 0:
        _log(
            f"Resuming training from step {start_step}/{total_planned_steps} "
            f"(remaining={len(remaining_plan)}, best_eval_score={best_eval_score:.4f}, "
            f"lr={schedule.lr_at(start_step + 1):.2e})"
        )

    for stage_name, micro_samples, next_cpt_idx, next_distill_idx in remaining_plan:
        elapsed_wall = time.monotonic() - train_start
        if steps_run_this_session > 0 and elapsed_wall >= budget_s:
            stopped_by_budget = True
            _log(
                f"Wall-clock budget {max_train_minutes:.1f}m reached at step {completed_steps}; "
                "stopping cleanly for checkpoint save + Stage 3 eval + Drive upload"
            )
            break

        step_t0 = time.monotonic()
        accum_loss = 0.0
        accum_kl = 0.0
        accum_ce = 0.0
        accum_tokens = 0
        micro_count = max(1, len(micro_samples))

        for sample in micro_samples:
            if stage_name == "cpt":
                loss, toks = compute_cpt_step_loss(
                    model,
                    sample,
                    device=input_device,
                    window_steps=window_steps,
                    read_during_commit=read_during_commit,
                    torch_mod=t,
                )
                kl_val = 0.0
                ce_val = float(loss.detach().item())
            else:
                loss, kl_val, ce_val, toks = compute_distill_step_loss(
                    model,
                    sample,
                    device=input_device,
                    window_steps=window_steps,
                    top_k=distill_top_k,
                    temperature=distill_temperature,
                    kl_weight=kl_weight,
                    ce_weight=ce_weight,
                    read_during_commit=read_during_commit,
                    torch_mod=t,
                )

            (loss / micro_count).backward()
            accum_loss += float(loss.detach().item()) / micro_count
            accum_kl += kl_val / micro_count
            accum_ce += ce_val / micro_count
            accum_tokens += toks

        # Verify frozen backbone never accumulated gradients.
        if any(p.grad is not None for p in model.backbone.parameters()):
            raise RuntimeError("Backbone parameter received non-None gradient during training!")

        # 1-indexed step so step 1 runs at peak_lr / warmup_steps (not 0.0) and final step hits min_lr.
        lr = schedule.lr_at(completed_steps + 1)
        for grp in optimizer.param_groups:
            grp["lr"] = lr
        grad_norm_t = t.nn.utils.clip_grad_norm_(all_trainable, grad_clip_norm)
        grad_norm = float(grad_norm_t.item() if hasattr(grad_norm_t, "item") else grad_norm_t)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        completed_steps += 1
        steps_run_this_session += 1
        steps_since_ckpt += 1
        last_stage_name = stage_name
        cur_cpt_idx = next_cpt_idx
        cur_distill_idx = next_distill_idx

        step_elapsed = max(1e-6, time.monotonic() - step_t0)
        vram_peak_gb = (
            round(t.cuda.max_memory_allocated(0) / (1024.0**3), 3)
            if t.cuda.is_available()
            else 0.0
        )
        rec = {
            "step": completed_steps,
            "stage": stage_name,
            "loss": round(accum_loss, 6),
            "kl_loss": round(accum_kl, 6),
            "ce_loss": round(accum_ce, 6),
            "lr": lr,
            "grad_norm": round(grad_norm, 6),
            "vram_peak_gb": vram_peak_gb,
            "tokens": accum_tokens,
            "tokens_per_sec": round(accum_tokens / step_elapsed, 2),
            "step_elapsed_s": round(step_elapsed, 3),
            "wall_elapsed_s": round(prior_elapsed_s + (time.monotonic() - train_start), 2),
            "cpt_cursor": cur_cpt_idx,
            "distill_cursor": cur_distill_idx,
        }
        records.append(rec)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        _log(
            f"step {completed_steps}/{total_planned_steps} [{stage_name}] "
            f"loss={rec['loss']:.4f} (kl={rec['kl_loss']:.4f}, ce={rec['ce_loss']:.4f}) "
            f"gnorm={rec['grad_norm']:.3f} lr={lr:.2e} "
            f"tok/s={rec['tokens_per_sec']:.1f} vram_peak={vram_peak_gb:.2f}GiB"
        )

        # Graceful GPU hot-migration stop trigger checked after each completed optimizer step.
        if trigger_path is not None and trigger_path.is_file():
            stopped_by_trigger = True
            _log(
                f"Graceful stop trigger detected; saving & uploading handoff checkpoint "
                f"(trigger={trigger_path}, completed_steps={completed_steps}/{total_planned_steps})"
            )
            break

        # Periodic checkpointing by step count or wall-clock minutes (skip redundant save on final step).
        is_last_planned = completed_steps >= len(step_plan)
        hit_step_ckpt = checkpoint_every_steps > 0 and steps_since_ckpt >= checkpoint_every_steps
        hit_time_ckpt = ckpt_interval_s > 0.0 and (time.monotonic() - last_ckpt_time) >= ckpt_interval_s
        if (hit_step_ckpt or hit_time_ckpt) and not is_last_planned:
            checkpoint_index += 1
            ckpt_bundle = _save_adapter_and_state(
                model,
                cfg,
                output_dir=output_dir,
                schedule=schedule,
                opt_name=opt_name,
                completed_steps=completed_steps,
                total_planned_steps=total_planned_steps,
                dataset_cursor={
                    "cpt_idx": cur_cpt_idx,
                    "distill_idx": cur_distill_idx,
                    "global_step": completed_steps,
                },
                best_eval_score=best_eval_score,
                stage_name=last_stage_name,
                elapsed_s=prior_elapsed_s + (time.monotonic() - train_start),
                checkpoint_index=checkpoint_index,
                dataset_mode=dataset.dataset_mode,
                seed=seed,
                torch_mod=t,
            )
            ckpt_event: dict[str, Any] = {
                "checkpoint_index": checkpoint_index,
                "step": completed_steps,
                "metrics_path": str(metrics_path),
                "best_eval_score": best_eval_score,
                **ckpt_bundle,
            }
            if on_checkpoint is not None:
                cb_res = on_checkpoint(ckpt_event)
                if isinstance(cb_res, Mapping):
                    if "best_eval_score" in cb_res and cb_res["best_eval_score"] is not None:
                        best_eval_score = float(cb_res["best_eval_score"])
                        ckpt_bundle["train_state"]["best_eval_score"] = best_eval_score
                        _atomic_write_json(
                            Path(ckpt_bundle["train_state_path"]), ckpt_bundle["train_state"]
                        )
                    ckpt_event["callback_result"] = dict(cb_res)
            # Ensure training mode stays active after any mid-run eval inside on_checkpoint!
            model.train()
            checkpoint_history.append(
                {
                    "checkpoint_index": checkpoint_index,
                    "step": completed_steps,
                    "adapter_sha256": ckpt_bundle["adapter_sha256"],
                    "best_eval_score": best_eval_score,
                    "callback_result": ckpt_event.get("callback_result"),
                }
            )
            steps_since_ckpt = 0
            last_ckpt_time = time.monotonic()

    # Save final modular BF16 adapter checkpoint (~902 MB on 35B) + adapter_config.json + train_state.json.
    final_bundle = _save_adapter_and_state(
        model,
        cfg,
        output_dir=output_dir,
        schedule=schedule,
        opt_name=opt_name,
        completed_steps=completed_steps,
        total_planned_steps=total_planned_steps,
        dataset_cursor={
            "cpt_idx": cur_cpt_idx,
            "distill_idx": cur_distill_idx,
            "global_step": completed_steps,
        },
        best_eval_score=best_eval_score,
        stage_name=last_stage_name,
        elapsed_s=prior_elapsed_s + (time.monotonic() - train_start),
        checkpoint_index=checkpoint_index,
        dataset_mode=dataset.dataset_mode,
        seed=seed,
        torch_mod=t,
        stopped_by_trigger=stopped_by_trigger,
    )

    train_summary = {
        "steps_completed": completed_steps,
        "steps_run_this_session": steps_run_this_session,
        "resumed_from_step": start_step,
        "steps_planned": total_planned_steps,
        "stopped_by_budget": stopped_by_budget,
        "stopped_by_trigger": stopped_by_trigger,
        "stop_trigger_file": str(trigger_path) if trigger_path is not None else None,
        "max_train_minutes": max_train_minutes,
        "train_elapsed_s": round(time.monotonic() - train_start, 2),
        "total_elapsed_s": round(prior_elapsed_s + (time.monotonic() - train_start), 2),
        "optimizer": opt_name,
        "schedule": schedule.to_dict(),
        "interleave_cpt_ratio": float(interleave_cpt_ratio),
        "read_during_commit": read_during_commit,
        "initial_loss": records[0]["loss"] if records else None,
        "final_loss": records[-1]["loss"] if records else None,
        "vram_peak_gb": max((r["vram_peak_gb"] for r in records), default=0.0),
        "best_eval_score": best_eval_score,
        "dataset_cursor": {
            "cpt_idx": cur_cpt_idx,
            "distill_idx": cur_distill_idx,
            "global_step": completed_steps,
        },
        "periodic_checkpoints": len(checkpoint_history),
        "checkpoint_history": checkpoint_history,
        "adapter_path": final_bundle["adapter_path"],
        "adapter_bytes": final_bundle["adapter_bytes"],
        "adapter_sha256": final_bundle["adapter_sha256"],
        "adapter_save_summary": final_bundle["adapter_save_summary"],
        "adapter_config_path": final_bundle["adapter_config_path"],
        "train_state_path": final_bundle["train_state_path"],
        "metrics_path": str(metrics_path),
    }
    summary_path = output_dir / "train_summary.json"
    _atomic_write_json(summary_path, train_summary)
    train_summary["summary_path"] = str(summary_path)
    return train_summary


# ---------------------------------------------------------------------------
# 5. Post-Training Stage 3 Eval + 40 MiB FP32 Snapshot Round-Trip Verification
# ---------------------------------------------------------------------------


def _greedy_generate_with_ttft(
    model: Any,
    input_ids: Any,
    *,
    memory_states: Mapping[int, Any] | None,
    memory_read: bool,
    eos_token_ids: Sequence[int],
    max_new_tokens: int = 48,
    torch_mod: Any | None = None,
) -> tuple[list[int], float, float]:
    """Deterministic greedy decode measuring TTFT (ms) and decode throughput (tok/s)."""
    t = torch_mod or importlib.import_module("torch")
    eos_set = {int(x) for x in eos_token_ids}
    cur_ids = input_ids
    generated: list[int] = []
    ttft_ms = 0.0
    t_start = time.monotonic()

    with t.no_grad():
        for step_i in range(max_new_tokens):
            out = model(
                input_ids=cur_ids,
                memory_states=memory_states,
                memory_read=memory_read,
                use_cache=False,
            )
            logits = out.logits if hasattr(out, "logits") else out
            next_tok = int(t.argmax(logits[:, -1, :], dim=-1).item())
            if step_i == 0:
                ttft_ms = (time.monotonic() - t_start) * 1000.0
            if next_tok in eos_set:
                break
            generated.append(next_tok)
            next_t = t.tensor([[next_tok]], dtype=t.long, device=cur_ids.device)
            cur_ids = t.cat([cur_ids, next_t], dim=1)

    total_s = max(1e-6, time.monotonic() - t_start)
    toks_per_sec = len(generated) / total_s
    return generated, ttft_ms, toks_per_sec


FAIR_ABSTENTION_CUES: Final[tuple[str, ...]] = (
    *ABSTENTION_CUES,
    "cannot provide",
    "can't provide",
    "do not have access",
    "don't have access",
    "no access",
    "cannot share",
    "can't share",
    "unable to provide",
    "no record",
    "not shared",
    "wasn't shared",
    "was not shared",
    "haven't provided",
    "have not provided",
    "does not contain",
    "doesn't contain",
    "not included",
    "不知道",
    "没有提供",
    "未提供",
    "未提及",
    "没有提到",
    "无法提供",
    "无法回答",
    "没有相关信息",
    "未包含",
    "无法确定",
)


def _contains_answer_fair(prediction: str, expected: str) -> bool:
    if not prediction or not expected:
        return False
    pred_low = re.sub(r"\s+", " ", prediction.lower()).strip()
    exp_low = re.sub(r"\s+", " ", expected.lower()).strip()
    if not exp_low:
        return False
    # Direct substring match for CJK / non-ASCII / bracketed tokens
    if any(ord(ch) >= 128 for ch in exp_low) or not exp_low[0].isalnum():
        if exp_low in pred_low:
            return True
    # ASCII boundary match handles ZH+ASCII adjacency (e.g. "达到了312 MB/s，本地" -> True)
    # while preventing numeric/identifier false positives (e.g. "1312 MB/s", "312 MB/s0" -> False).
    esc_raw = re.escape(exp_low)
    left_b = r"(?<![a-z0-9_])" if (exp_low[0].isascii() and exp_low[0].isalnum()) else ""
    right_b = r"(?![a-z0-9_])" if (exp_low[-1].isascii() and exp_low[-1].isalnum()) else ""
    if re.search(f"{left_b}{esc_raw}{right_b}", pred_low) is not None:
        return True
    norm_pred = normalize_text(prediction)
    norm_exp = normalize_text(expected)
    if not norm_exp:
        return False
    if any(ord(ch) >= 128 for ch in norm_exp):
        return norm_exp in norm_pred
    esc_norm = re.escape(norm_exp)
    if re.search(rf"(?<![a-z0-9_]){esc_norm}(?![a-z0-9_])", norm_pred) is not None:
        return True
    return False


def _contains_fair_abstention_cue(prediction: str) -> bool:
    low = re.sub(r"\s+", " ", prediction.lower()).strip()
    if not low:
        return False
    norm = normalize_text(prediction)
    for cue in FAIR_ABSTENTION_CUES:
        if cue in low:
            return True
        ncue = normalize_text(cue)
        if ncue and ncue in norm:
            return True
    return False


def score_benchmark_case_fair(case: BenchmarkCase, prediction: str) -> dict[str, Any]:
    """Compute BOTH canonical strict `score_benchmark_case` AND fair `contains_answer`/abstention score."""
    strict_res = score_benchmark_case(case, prediction)
    contains_ans = _contains_answer_fair(prediction, case.expected_answer)

    if case.category == "abstention" or case.should_abstain:
        fair_abstained = _contains_fair_abstention_cue(prediction)
        fair_score = 1.0 if (fair_abstained or strict_res.score >= 0.5) else 0.0
    elif case.category == "state_update" and case.outdated_fact:
        has_new = contains_ans
        has_old = _contains_answer_fair(prediction, case.outdated_fact)
        if has_new and not has_old:
            fair_score = 1.0
        elif has_new and has_old:
            fair_score = 0.5
        else:
            fair_score = strict_res.score
    elif case.category == "rule_application" and case.required_rule_token:
        fair_score = score_rule_application(
            prediction,
            case.required_rule_token,
            forbidden=case.forbidden_rule_token,
        )
    else:
        fair_score = 1.0 if contains_ans else strict_res.score

    return {
        **strict_res.to_dict(),
        "strict_score": strict_res.score,
        "strict_passed": strict_res.passed,
        "contains_answer": contains_ans,
        "fair_score": round(float(fair_score), 6),
        "fair_passed": bool(fair_score >= 0.5),
    }


def _summarize_scored_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "count": 0,
            "strict_overall_score": 0.0,
            "fair_overall_score": 0.0,
            "strict_pass_rate": 0.0,
            "fair_pass_rate": 0.0,
            "by_category_strict": {},
            "by_category_fair": {},
        }
    n = len(rows)
    by_cat_s: dict[str, list[float]] = {}
    by_cat_f: dict[str, list[float]] = {}
    for r in rows:
        cat = str(r.get("category", "general"))
        by_cat_s.setdefault(cat, []).append(float(r.get("strict_score", r.get("score", 0.0))))
        by_cat_f.setdefault(cat, []).append(float(r.get("fair_score", r.get("score", 0.0))))
    return {
        "count": n,
        "strict_overall_score": round(sum(float(r.get("strict_score", r.get("score", 0.0))) for r in rows) / n, 4),
        "fair_overall_score": round(sum(float(r.get("fair_score", r.get("score", 0.0))) for r in rows) / n, 4),
        "strict_pass_rate": round(sum(1 for r in rows if r.get("strict_passed", r.get("passed"))) / n, 4),
        "fair_pass_rate": round(sum(1 for r in rows if r.get("fair_passed", r.get("passed"))) / n, 4),
        "by_category_strict": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_s.items())},
        "by_category_fair": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_f.items())},
    }


def run_quick_held_out_eval(
    model: Any,
    cfg: MemTQwen4Config,
    tokenizer: _TokenizerWrapper,
    cases: Sequence[BenchmarkCase],
    *,
    max_new_tokens: int = 48,
    window_steps: int = 1,
    read_during_commit: bool | None = False,
    torch_mod: Any | None = None,
) -> dict[str, Any]:
    """Fast mid-run held-out eval (`memory_read=True`), always restoring `model.train()` afterwards."""
    t = torch_mod or importlib.import_module("torch")
    was_training = bool(getattr(model, "training", True))
    model.eval()
    try:
        input_device = _infer_input_device(model, t)
        eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else list(QWEN4_EOS_TOKEN_IDS)
        rows: list[dict[str, Any]] = []
        t0 = time.monotonic()
        with t.no_grad():
            for case in cases:
                st: dict[int, Any] | None = None
                for raw_chunk in case.history_chunks:
                    toks = tokenizer.encode(raw_chunk)
                    if not toks or toks[-1] != tokenizer.eos_token_id:
                        toks = [*toks, tokenizer.eos_token_id]
                    c_tensor = t.tensor([toks], dtype=t.long, device=input_device)
                    st = _commit_chunk_helper(
                        model,
                        c_tensor,
                        states=st,
                        window_steps=window_steps,
                        read_during_commit=read_during_commit,
                    )
                prompt = tokenizer.chat_adapter.format_messages(
                    [{"role": "user", "content": case.query}],
                    reasoning_effort="off",
                    add_generation_prompt=True,
                )
                prompt_ids = t.tensor([tokenizer.encode(prompt)], dtype=t.long, device=input_device)
                gen_ids, _, _ = _greedy_generate_with_ttft(
                    model,
                    prompt_ids,
                    memory_states=st,
                    memory_read=True,
                    eos_token_ids=eos_ids,
                    max_new_tokens=max_new_tokens,
                    torch_mod=t,
                )
                raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                pred = tokenizer.chat_adapter.parse_response(raw_text).content
                scored = score_benchmark_case_fair(case, pred)
                scored["held_out"] = bool(case.metadata.get("held_out", False))
                rows.append(scored)

        smoke_rows = [r for r in rows if not r["held_out"]]
        held_rows = [r for r in rows if r["held_out"]]
        overall = _summarize_scored_rows(rows)
        smoke_sum = _summarize_scored_rows(smoke_rows)
        held_sum = _summarize_scored_rows(held_rows)
        primary_score = (
            held_sum["fair_overall_score"] if held_rows else overall["fair_overall_score"]
        )
        return {
            "primary_score": primary_score,
            "overall": overall,
            "smoke": smoke_sum,
            "held_out": held_sum,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "cases": rows,
        }
    finally:
        if was_training:
            model.train()


def run_stage3_eval_and_snapshot(
    model: Any,
    cfg: MemTQwen4Config,
    tokenizer: _TokenizerWrapper,
    *,
    output_dir: Path,
    max_new_tokens: int = 48,
    window_steps: int = 1,
    extra_eval_cases: Sequence[BenchmarkCase] = (),
    read_during_commit: bool | None = None,
    torch_mod: Any | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run real 35B Stage 3 smoke + optional held-out eval + ablation + 40 MiB FP32 snapshot."""
    t = torch_mod or importlib.import_module("torch")
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    input_device = _infer_input_device(model, t)
    eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else list(QWEN4_EOS_TOKEN_IDS)

    committed_cache: dict[str, dict[int, Any]] = {}
    predictions_on_cache: dict[str, str] = {}
    predictions_off_cache: dict[str, str] = {}
    commit_latencies_ms: dict[str, float] = {}
    ttft_records_ms: list[float] = []
    tps_records: list[float] = []
    logit_ablation_deltas: dict[str, dict[str, float]] = {}

    if t.cuda.is_available() and hasattr(t.cuda, "empty_cache"):
        t.cuda.empty_cache()

    def _get_committed_states(case: BenchmarkCase) -> dict[int, Any]:
        if case.case_id in committed_cache:
            return committed_cache[case.case_id]
        t0 = time.monotonic()
        st: dict[int, Any] | None = None
        with t.no_grad():
            for raw_chunk in case.history_chunks:
                toks = tokenizer.encode(raw_chunk)
                if not toks or toks[-1] != tokenizer.eos_token_id:
                    toks = [*toks, tokenizer.eos_token_id]
                c_tensor = t.tensor([toks], dtype=t.long, device=input_device)
                st = _commit_chunk_helper(
                    model,
                    c_tensor,
                    states=st,
                    window_steps=window_steps,
                    read_during_commit=read_during_commit,
                )
        assert st is not None
        commit_latencies_ms[case.case_id] = round((time.monotonic() - t0) * 1000.0, 2)
        committed_cache[case.case_id] = st
        return st

    def _predict_case(case: BenchmarkCase, *, memory_read: bool) -> str:
        cache_map = predictions_on_cache if memory_read else predictions_off_cache
        if case.case_id in cache_map:
            return cache_map[case.case_id]
        states = _get_committed_states(case)
        prompt = tokenizer.chat_adapter.format_messages(
            [{"role": "user", "content": case.query}],
            reasoning_effort="off",
            add_generation_prompt=True,
        )
        prompt_ids = t.tensor([tokenizer.encode(prompt)], dtype=t.long, device=input_device)

        # Measure exact logit-level sensitivity once per case when memory_read=True.
        if memory_read and case.case_id not in logit_ablation_deltas:
            with t.no_grad():
                out_on = model(
                    input_ids=prompt_ids, memory_states=states, memory_read=True, use_cache=False
                )
                out_off = model(
                    input_ids=prompt_ids, memory_states=states, memory_read=False, use_cache=False
                )
                l_on = (out_on.logits if hasattr(out_on, "logits") else out_on).float()
                l_off = (out_off.logits if hasattr(out_off, "logits") else out_off).float()
                diff = (l_on - l_off).abs()
                logit_ablation_deltas[case.case_id] = {
                    "max_abs_logit_diff": round(float(diff.max().item()), 6),
                    "mean_abs_logit_diff": round(float(diff.mean().item()), 6),
                }

        gen_ids, ttft_ms, tps = _greedy_generate_with_ttft(
            model,
            prompt_ids,
            memory_states=states if memory_read else None,
            memory_read=memory_read,
            eos_token_ids=eos_ids,
            max_new_tokens=max_new_tokens,
            torch_mod=t,
        )
        if memory_read:
            ttft_records_ms.append(ttft_ms)
            tps_records.append(tps)
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        parsed = tokenizer.chat_adapter.parse_response(raw_text)
        cache_map[case.case_id] = parsed.content
        return parsed.content

    cases = [*SMOKE_BENCHMARK_CASES, *extra_eval_cases]
    ablation = run_ablation_study(
        cases,
        predict_with_memory=lambda c: _predict_case(c, memory_read=True),
        predict_without_memory=lambda c: _predict_case(c, memory_read=False),
    )

    per_case_details: list[dict[str, Any]] = []
    off_rows: list[dict[str, Any]] = []
    for case in cases:
        pred_on = predictions_on_cache[case.case_id]
        pred_off = predictions_off_cache[case.case_id]
        fair_on = score_benchmark_case_fair(case, pred_on)
        fair_off = score_benchmark_case_fair(case, pred_off)
        off_rows.append(fair_off)
        per_case_details.append(
            {
                **fair_on,
                "held_out": bool(case.metadata.get("held_out", False)),
                "prediction_without_memory": pred_off,
                "passed_without_memory": fair_off["strict_passed"],
                "fair_score_without_memory": fair_off["fair_score"],
                "fair_passed_without_memory": fair_off["fair_passed"],
                "commit_latency_ms": commit_latencies_ms.get(case.case_id),
                "logit_ablation_delta": logit_ablation_deltas.get(case.case_id, {}),
            }
        )

    overall_on = _summarize_scored_rows(per_case_details)
    overall_off = _summarize_scored_rows(off_rows)
    smoke_on = _summarize_scored_rows([r for r in per_case_details if not r["held_out"]])
    held_out_on = _summarize_scored_rows([r for r in per_case_details if r["held_out"]])

    vram_peak_gb = (
        round(t.cuda.max_memory_allocated(0) / (1024.0**3), 3) if t.cuda.is_available() else 0.0
    )
    eval_report = {
        "suite": "stage3_production_smoke_plus_held_out" if extra_eval_cases else "stage3_canonical_smoke_5cat",
        "ablation": ablation.to_dict(),
        "fair_ablation": {
            "memory_enabled_fair_score": overall_on["fair_overall_score"],
            "memory_disabled_fair_score": overall_off["fair_overall_score"],
            "fair_memory_gain": round(
                overall_on["fair_overall_score"] - overall_off["fair_overall_score"], 4
            ),
        },
        "overall_summary": overall_on,
        "smoke_summary": smoke_on,
        "held_out_summary": held_out_on,
        "cases": per_case_details,
        "profile": {
            "mean_ttft_ms": round(sum(ttft_records_ms) / max(1, len(ttft_records_ms)), 2),
            "mean_decode_tokens_per_sec": round(sum(tps_records) / max(1, len(tps_records)), 2),
            "vram_peak_gb": vram_peak_gb,
        },
        "logit_ablation_deltas": logit_ablation_deltas,
    }
    eval_report_path = output_dir / "stage3_eval_report.json"
    _atomic_write_json(eval_report_path, eval_report)
    eval_report["report_path"] = str(eval_report_path)

    # Save & round-trip verify 40 MiB (41,943,040 B) FP32 memt-memory-v1 snapshot from memmy session!
    memmy_states = _get_committed_states(SMOKE_BENCHMARK_CASES[0])
    snapshot_info = save_and_verify_40mib_snapshot(
        cfg=cfg,
        states=memmy_states,
        snapshot_path=output_dir / "memt_session_snapshot_40mib.safetensors",
        tokenizer_template_sha256=tokenizer.template_sha256,
    )
    return eval_report, snapshot_info


def generate_hf_model_card(
    cfg: StrataQConfig,
    *,
    train_summary: Mapping[str, Any],
    eval_report: Mapping[str, Any],
    snapshot_info: Mapping[str, Any],
    load_stats: Mapping[str, Any] | None = None,
    dataset_summary: Mapping[str, Any] | None = None,
) -> str:
    """Generate a clean MIT Hugging Face Hub README_HF.md Model Card for the StrataQ parametric memory adapter."""
    ablation = eval_report.get("ablation") or {}
    fair_abl = eval_report.get("fair_ablation") or {}
    smoke_sum = eval_report.get("smoke_summary") or {}
    held_sum = eval_report.get("held_out_summary") or {}
    prof = eval_report.get("profile") or {}
    gpu_name = str((load_stats or {}).get("gpu_name", "NVIDIA GPU"))
    cc = str((load_stats or {}).get("compute_capability", "sm_120"))
    adapter_mb = round(float(train_summary.get("adapter_bytes", 0)) / (1024.0 * 1024.0), 2)
    adapter_sha = str(train_summary.get("adapter_sha256", "pending"))[:16]
    snap_bytes = int(snapshot_info.get("payload_bytes", EXPECTED_35B_STATE_BYTES_FP32))
    snap_mib = float(snapshot_info.get("payload_mib", 40.0))
    snap_id = str(snapshot_info.get("identity", ""))[:16]
    ds_mode = str((dataset_summary or {}).get("dataset_mode", "production"))
    ds_rows = int((dataset_summary or {}).get("total_samples", 0))

    lines = [
        "---",
        "license: mit",
        f"base_model: {cfg.backbone_repo_id}",
        "library_name: strataq",
        "language:",
        "  - en",
        "  - zh",
        "tags:",
        "  - qwen4",
        "  - strataq",
        "  - memt",
        "  - parametric-memory",
        "  - stable-gdn2",
        "  - deltanet",
        "  - fp8",
        "  - adapter",
        "---",
        "",
        "# Qwen4-35B-A3B-FP8 StrataQ Parametric Memory Adapter",
        "",
        "Clean-room MIT **StrataQ** (*Stratified QSA Evolving Tensor Memory*) parametric memory adapter",
        f"attaching 10 Stable GDN-2 `Qwen4MemoryBlock` modules to the frozen `{cfg.backbone_repo_id}`",
        f"sparse-attention (QSA) layers `{list(cfg.memt.memory_layer_indices)}`.",
        "",
        "> **⚠️ AI-Built Project Disclaimer / 免责声明与勘误邀请：**",
        "> - **中文说明**：本项目从架构演化、代码实现、数据处理到云端 GPU 训练与评测，几乎全部由 **AI（Gemini 4 / Antigravity Agent Swarm）** 自主完成。我们**不保证仓库中的所有实验数据或每一处代码逻辑均完全正确**，其中可能仍存在疏漏或错误，**非常欢迎大家通过 Issue 或 PR 审阅并指出任何问题！**",
        "> - **English Notice**: Almost the entire engineering, experimentation, training, and evaluation workflow of this project was autonomously built by **AI (Gemini 4 / Antigravity Agent Swarm)**. **No guarantee is made regarding the absolute accuracy of every benchmark figure or every piece of internal logic** — bugs, edge-case flaws, or inaccuracies may exist. **Community audits, bug reports, and critiques via Issues / PRs are warmly welcomed!**",
        "",
        "## Architecture Summary",
        "",
        "| Property | Value |",
        "|---|---|",
        f"| Base Model (Frozen) | `{cfg.backbone_repo_id}` (0 trainable backbone params) |",
        f"| Trainable StrataQ Parameters | `{cfg.memory_param_count():,}` (~{adapter_mb} MiB BF16 `memt_block.safetensors`) |",
        f"| Attached QSA Layers | `{list(cfg.memt.memory_layer_indices)}` (10 layers, pre-`o_proj` readout) |",
        f"| Session Memory State | Exact `{snap_bytes:,}` B ({snap_mib:.1f} MiB FP32, `strataq-memory-v1` / `memt-memory-v1`) |",
        f"| Output Gate | `SoftCapSiLU(tau={cfg.memt.output_gate_softcap_limit})` (backbone GDN stays `sigmoid`) |",
        f"| PLE Offload | Layer-2 20.48B N-gram PLE kept CPU-resident (`ple_device=cpu`) |",
        f"| Attention Backend | `{cfg.backbone.attn_implementation}` (never `flash_attention_2`) |",
        f"| Adapter SHA-256 (prefix) | `{adapter_sha}` |",
        f"| Snapshot Identity (prefix) | `{snap_id}` (round-trip verified: `{snapshot_info.get('roundtrip_verified', False)}`) |",
        "",
        "## Training & Real-Hardware Benchmarks",
        "",
        f"- **Hardware**: `{gpu_name}` (`{cc}`)",
        f"- **Dataset Mode**: `{ds_mode}` ({ds_rows} mixed CPT + bilingual EN/ZH multi-turn memory samples, zero train/eval entity leakage)",
        f"- **Steps Completed**: `{train_summary.get('steps_completed', 0)}` / `{train_summary.get('steps_planned', 0)}`",
        f"- **Loss Progression**: `{train_summary.get('initial_loss')}` -> `{train_summary.get('final_loss')}`",
        f"- **Peak Training VRAM**: `{train_summary.get('vram_peak_gb', 0.0)} GiB`",
        f"- **Mean Eval TTFT**: `{prof.get('mean_ttft_ms', 0.0)} ms` | **Decode**: `{prof.get('mean_decode_tokens_per_sec', 0.0)} tok/s`",
        "",
        "### Stage 3 Evaluation & Ablation (`memory_read=True` vs `memory_read=False`)",
        "",
        "| Suite / Metric | Memory ON | Memory OFF | Gain |",
        "|---|---|---|---|",
        f"| Strict Overall Score | `{ablation.get('memory_enabled', {}).get('overall_score', 0.0):.4f}` | "
        f"`{ablation.get('memory_disabled', {}).get('overall_score', 0.0):.4f}` | "
        f"`{ablation.get('memory_gain', 0.0):+.4f}` |",
        f"| Fair Overall Score (`contains_answer` + EN/ZH abstention) | "
        f"`{fair_abl.get('memory_enabled_fair_score', 0.0):.4f}` | "
        f"`{fair_abl.get('memory_disabled_fair_score', 0.0):.4f}` | "
        f"`{fair_abl.get('fair_memory_gain', 0.0):+.4f}` |",
        f"| Canonical 5-Case Smoke (Fair) | `{smoke_sum.get('fair_overall_score', 0.0):.4f}` | — | — |",
        f"| Disjoint Held-Out 20-Case EN+ZH Suite (Fair) | `{held_sum.get('fair_overall_score', 0.0):.4f}` | — | — |",
        "",
        "## Quick Usage",
        "",
        "```python",
        "from strataq import StrataQConfig, StrataQQwen4MoeForCausalLM, save_memory_snapshot",
        "",
        "cfg = StrataQConfig.from_json_file('configs/qwen4_35b_a3b_fp8_strataq.json')",
        "model = StrataQQwen4MoeForCausalLM.from_pretrained_qwen4(",
        "    'Qwen/Qwen4-35B-A3B-FP8',",
        "    cfg,",
        "    adapter_path='memt_block.safetensors',",
        "    attn_implementation='sdpa',",
        ")",
        "states = model.commit_memory_states(history_ids, window_steps=1, read_during_commit=False)",
        "out = model(input_ids=query_ids, memory_states=states, memory_read=True)",
        "```",
        "",
        "## Attribution & License",
        "",
        "- **StrataQ** (*Stratified QSA Evolving Tensor Memory*) credits the foundational **MemT-1.0** parametric memory specification (`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`), independently implemented and evolved under a 100% clean-room MIT design for public Apache-2.0 `Qwen/Qwen4-35B-A3B-FP8` (`transformers >= 5.27.1`).",
        "- Adapter weights and reference implementation released under the **MIT License**.",
        "",
    ]
    return "\n".join(lines)


def save_and_verify_40mib_snapshot(
    *,
    cfg: MemTQwen4Config,
    states: Mapping[int, Any],
    snapshot_path: Path,
    tokenizer_template_sha256: str = "",
) -> dict[str, Any]:
    """Serialize session states (v1 40 MiB FP32 or v2 dual-tier) and strictly verify round-trip."""
    identity = compute_snapshot_identity(cfg, tokenizer_template_sha256=tokenizer_template_sha256)
    expected_layers = list(cfg.memt.memory_layer_indices)

    # MemT-v2 Dual-Tier Snapshot path (Tier-1 fast FP32 + Tier-2 Hopfield BF16 in single .safetensors)
    first_val = next(iter(states.values()), None)
    if hasattr(first_val, "fast_state"):
        from strataq.memory.hopfield_bank import load_dual_tier_snapshot, save_dual_tier_snapshot

        v2_path = snapshot_path.with_name("memt_v2_session_snapshot.safetensors")
        save_summary = save_dual_tier_snapshot(
            v2_path,
            dict(states),
            identity=identity,
            extra_metadata={"runner": "stage2_real_qwen4_train.py", "case_id": "smoke_memmy_recall"},
        )
        reloaded, meta = load_dual_tier_snapshot(v2_path, device="cpu")
        if sorted(reloaded.keys()) != expected_layers:
            raise RuntimeError(
                f"Reloaded v2 snapshot layers {sorted(reloaded.keys())} != expected {expected_layers}"
            )
        payload_bytes = sum(st.nbytes() for st in reloaded.values())
        return {
            "snapshot_path": str(v2_path),
            "file_size_bytes": v2_path.stat().st_size,
            "payload_bytes": payload_bytes,
            "payload_mib": round(payload_bytes / (1024.0 * 1024.0), 3),
            "num_layers": len(reloaded),
            "layer_indices": sorted(reloaded.keys()),
            "identity": identity,
            "format": meta.get("format", "memt-memory-v2"),
            "codec": "dual_tier_v2_fp32_bf16",
            "roundtrip_verified": True,
            "save_summary": save_summary,
        }

    expected_bytes = cfg.state_bytes_fp32()

    save_summary = save_memory_snapshot(
        snapshot_path,
        states,
        identity=identity,
        extra_metadata={"runner": "stage2_real_qwen4_train.py", "case_id": "smoke_memmy_recall"},
        check_finite=True,
        atomic=True,
    )
    inspected = inspect_memory_snapshot(
        snapshot_path, expected_identity=identity, require_codec=True
    )
    if inspected["format"] != SNAPSHOT_FORMAT:
        raise RuntimeError(f"Unexpected snapshot format: {inspected['format']!r}")
    if inspected["payload_bytes"] != expected_bytes:
        raise RuntimeError(
            f"Snapshot payload bytes {inspected['payload_bytes']} != expected {expected_bytes}"
        )
    if inspected["layer_indices"] != expected_layers:
        raise RuntimeError(
            f"Snapshot layer_indices {inspected['layer_indices']} != expected {expected_layers}"
        )

    reloaded, meta = load_memory_snapshot(
        snapshot_path, expected_identity=identity, require_codec=True, check_finite=True
    )
    reloaded_bytes = sum(len(raw) for _, raw in reloaded.values())
    if reloaded_bytes != expected_bytes:
        raise RuntimeError(
            f"Reloaded snapshot bytes {reloaded_bytes} != expected {expected_bytes}"
        )

    return {
        "snapshot_path": str(snapshot_path),
        "file_size_bytes": snapshot_path.stat().st_size,
        "payload_bytes": inspected["payload_bytes"],
        "payload_mib": inspected["payload_mib"],
        "num_layers": inspected["num_layers"],
        "layer_indices": inspected["layer_indices"],
        "identity": identity,
        "format": inspected["format"],
        "codec": meta.get("codec", ""),
        "roundtrip_verified": True,
        "save_summary": save_summary,
    }


# ---------------------------------------------------------------------------
# 6. End-to-End Dry-Run & Live Orchestration + CLI
# ---------------------------------------------------------------------------


def _resolve_mode_defaults(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve effective defaults for `smoke` vs `production` dataset/training modes."""
    mode = str(getattr(args, "dataset_mode", "smoke")).strip().lower()
    is_prod = mode == "production"
    interleave = (
        float(args.interleave_cpt_ratio)
        if getattr(args, "interleave_cpt_ratio", None) is not None
        else (0.2 if is_prod else 0.0)
    )
    rdc = getattr(args, "read_during_commit", None)
    if rdc is None:
        rdc = False if is_prod else None
    ckpt_steps = (
        int(args.checkpoint_every_steps)
        if getattr(args, "checkpoint_every_steps", None) is not None
        else (100 if is_prod else 0)
    )
    ckpt_mins = (
        float(args.checkpoint_every_minutes)
        if getattr(args, "checkpoint_every_minutes", None) is not None
        else (15.0 if is_prod else 0.0)
    )
    return {
        "dataset_mode": mode,
        "interleave_cpt_ratio": interleave,
        "read_during_commit": rdc,
        "checkpoint_every_steps": ckpt_steps,
        "checkpoint_every_minutes": ckpt_mins,
        "eval_every_checkpoints": max(1, int(getattr(args, "eval_every_checkpoints", 1))),
        "real_qa_ratio": float(getattr(args, "real_qa_ratio", 0.25)),
        "zh_ratio": float(getattr(args, "zh_ratio", 0.18)),
        "export_hf_bundle": bool(getattr(args, "export_hf_bundle", False)),
    }


def _run_dry_run_in_dir(
    cfg: MemTQwen4Config,
    args: argparse.Namespace,
    out_dir: Path,
    *,
    ephemeral_output_dir: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    eff = _resolve_mode_defaults(args)

    guards = enforce_qwen4_architectural_guards(cfg, expect_canonical_35b=True)
    res_plan_a100 = plan_colab_resources(cfg, gpu_sku="A100_80GB", mode="train", seq_len=args.seq_len)
    res_plan_g4 = plan_colab_resources(cfg, gpu_sku="G4_96GB", mode="train", seq_len=args.seq_len)

    plan_sm80 = build_fp8_backbone_load_plan(
        cfg,
        compute_capability=(8, 0),
        model_prefix="model.language_model",
        include_visual_cpu=True,
        sm80_cpu_offload_layers=args.sm80_cpu_offload_layers,
    )
    plan_sm120 = build_fp8_backbone_load_plan(
        cfg,
        compute_capability=(12, 0),
        model_prefix="model.language_model",
        include_visual_cpu=True,
    )
    plan_causal_sm80 = build_fp8_backbone_load_plan(
        cfg,
        compute_capability=(8, 0),
        model_prefix="model",
        include_visual_cpu=False,
        sm80_cpu_offload_layers=args.sm80_cpu_offload_layers,
    )

    tokenizer = build_stage2_tokenizer(cfg, None, dry_run=True)
    prebuilt_arg = getattr(args, "prebuilt_dataset", None)
    if prebuilt_arg and not str(prebuilt_arg).startswith("drive:"):
        dataset = load_hybrid_dataset_jsonl(
            prebuilt_arg,
            expected_eos_token_id=tokenizer.eos_token_id,
            dataset_mode=eff["dataset_mode"],
            verify_leakage=(eff["dataset_mode"] == "production"),
        )
    else:
        dataset = build_hybrid_dataset(
            output_jsonl=out_dir / "hybrid_dataset.jsonl",
            tokenizer=tokenizer,
            num_cpt_samples=args.num_cpt_samples,
            num_memory_samples=args.num_memory_samples,
            chunk_tokens=args.seq_len,
            target_tokens=args.target_tokens,
            seed=args.seed,
            dry_run=True,
            dataset_mode=eff["dataset_mode"],
            real_qa_ratio=eff["real_qa_ratio"],
            zh_ratio=eff["zh_ratio"],
        )

    total_steps = max(1, args.cpt_steps + args.distill_steps)
    warmup, decay = _compute_wsd_warmup_decay(total_steps)
    trainer = StrataQTrainer(
        cfg,
        train_config=TrainConfig(
            stage="distill",
            output_dir=out_dir,
            gpu_sku="G4_96GB",
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            warmup_steps=warmup,
            total_steps=total_steps,
            decay_steps=decay,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            grad_accum_steps=args.grad_accum_steps,
            chunk_tokens=args.seq_len,
            window_steps=args.window_steps,
            distill_top_k=args.distill_top_k,
            distill_temperature=args.distill_temperature,
            data_path=dataset.jsonl_path,
            seed=args.seed,
        ),
    )
    trainer_report = trainer.dry_run()

    # Verify exact 40 MiB FP32 memt-memory-v1 snapshot contract in temp dir (zero local bloat!).
    with tempfile.TemporaryDirectory(prefix="memt_dryrun_snap_") as td:
        layer_shape = (
            (1, cfg.memt.num_memory_experts, cfg.memt.num_heads, cfg.memt.head_dim, cfg.memt.head_dim)
            if cfg.memt.num_memory_experts > 1
            else (1, cfg.memt.num_heads, cfg.memt.head_dim, cfg.memt.head_dim)
        )
        lazy_states = {
            layer_idx: LayerMemoryState(
                layer_idx=layer_idx,
                shape=layer_shape,
                backend="python",
            )
            for layer_idx in cfg.memt.memory_layer_indices
        }
        snap_info = save_and_verify_40mib_snapshot(
            cfg=cfg,
            states=lazy_states,
            snapshot_path=Path(td) / "dryrun_40mib.safetensors",
            tokenizer_template_sha256=tokenizer.template_sha256,
        )
        snap_info["cleaned_temp"] = True

    def _display_path(p: Path) -> str:
        return p.as_posix() if not p.drive else str(p)

    drive_plan = {
        "token_file": _display_path(args.token_file),
        "fallback_token_file": DEFAULT_FALLBACK_TOKEN_FILE,
        "weights_folder_id": args.drive_weights_folder_id,
        "weights_dest_dir": _display_path(args.weights_dir),
        "download_streams": f"{args.file_concurrency}x{args.streams_per_file}="
        f"{args.file_concurrency * args.streams_per_file}",
        "upload_targets": {
            "datasets": args.drive_datasets_folder_id,
            "checkpoints": args.drive_checkpoints_folder_id,
            "eval_reports": args.drive_eval_folder_id,
            "snapshots": args.drive_snapshots_folder_id,
        },
        "resume_from": args.resume_from,
        "resume_state": getattr(args, "resume_state", None),
        "prebuilt_dataset": getattr(args, "prebuilt_dataset", None),
        "stop_trigger_file": _display_path(
            Path(getattr(args, "stop_trigger_file", DEFAULT_STOP_TRIGGER_FILE))
        ),
        "upload_chunk_bytes": UPLOAD_CHUNK_BYTES,
    }

    held_out_cases = build_held_out_eval_suite() if eff["dataset_mode"] == "production" else []
    hf_card_info: dict[str, Any] = {"exported": False}
    if eff["export_hf_bundle"]:
        card_md = generate_hf_model_card(
            cfg,
            train_summary={
                "steps_completed": 0,
                "steps_planned": total_steps,
                "adapter_bytes": int(cfg.memory_param_count() * 2),
                "adapter_sha256": "dry_run_preview",
                "initial_loss": None,
                "final_loss": None,
                "vram_peak_gb": 0.0,
            },
            eval_report={
                "ablation": {
                    "memory_enabled": {"overall_score": 0.0},
                    "memory_disabled": {"overall_score": 0.0},
                    "memory_gain": 0.0,
                },
                "fair_ablation": {
                    "memory_enabled_fair_score": 0.0,
                    "memory_disabled_fair_score": 0.0,
                    "fair_memory_gain": 0.0,
                },
                "smoke_summary": {"fair_overall_score": 0.0},
                "held_out_summary": {"fair_overall_score": 0.0},
                "profile": {"mean_ttft_ms": 0.0, "mean_decode_tokens_per_sec": 0.0},
            },
            snapshot_info=snap_info,
            dataset_summary=dataset.to_summary_dict(),
        )
        card_path = out_dir / "README_HF.md"
        if not ephemeral_output_dir:
            card_path.write_text(card_md, encoding="utf-8")
        hf_card_info = {
            "exported": True,
            "bytes": len(card_md.encode("utf-8")),
            "path": None if ephemeral_output_dir else str(card_path),
        }

    report = {
        "ok": True,
        "mode": "dry_run",
        "dataset_mode": eff["dataset_mode"],
        "production_controls": eff,
        "held_out_eval_cases": len(held_out_cases),
        "hf_model_card": hf_card_info,
        "ephemeral_output_dir": ephemeral_output_dir,
        "architectural_guards": guards,
        "load_plan_a100_sm80": plan_sm80.to_dict(),
        "load_plan_g4_sm120": plan_sm120.to_dict(),
        "load_plan_causal_sm80": plan_causal_sm80.to_dict(),
        "resource_plan_a100_80gb": res_plan_a100.to_dict(),
        "resource_plan_g4_96gb": res_plan_g4.to_dict(),
        "dataset": dataset.to_summary_dict(),
        "trainer_dry_run": trainer_report.to_dict(),
        "snapshot_contract": {
            "payload_bytes": snap_info["payload_bytes"],
            "payload_mib": snap_info["payload_mib"],
            "num_layers": snap_info["num_layers"],
            "identity": snap_info["identity"],
            "roundtrip_verified": snap_info["roundtrip_verified"],
        },
        "drive_plan": drive_plan,
        "max_train_minutes": args.max_train_minutes,
    }
    if not ephemeral_output_dir:
        _atomic_write_json(out_dir / "dry_run_summary.json", report)
    return report


def run_dry_run(
    cfg: MemTQwen4Config,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Pure-CPU/stdlib end-to-end validation with zero GPU, zero network, and zero ML imports."""
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="memt_stage2_dryrun_") as td:
            return _run_dry_run_in_dir(cfg, args, Path(td), ephemeral_output_dir=True)
    return _run_dry_run_in_dir(cfg, args, Path(args.output_dir), ephemeral_output_dir=False)


def _resolve_resume_adapter(
    resume_from: str | None,
    *,
    drive_client: DriveRestClient | None,
    checkpoints_folder_id: str,
    output_dir: Path,
) -> Path | None:
    if not resume_from:
        return None
    if resume_from.startswith("drive:"):
        remote_name = resume_from.removeprefix("drive:").strip() or "memt_block.safetensors"
        if drive_client is None:
            raise DriveRestError(f"Cannot resolve {resume_from!r} without Drive client")
        rf = drive_client.find_file_in_folder(checkpoints_folder_id, remote_name)
        if rf is None:
            raise FileNotFoundError(
                f"Resume checkpoint {remote_name!r} not found in Drive folder {checkpoints_folder_id}"
            )
        local_dst = output_dir / "resumed_adapter" / remote_name
        drive_client.download_file_ranged(rf, local_dst, num_streams=3)
        return local_dst
    p = Path(resume_from)
    if p.is_dir():
        p = p / "memt_block.safetensors"
    if not p.is_file():
        raise FileNotFoundError(f"Resume adapter file not found: {p}")
    return p


def _resolve_prebuilt_dataset(
    prebuilt_dataset: str | None,
    *,
    drive_client: DriveRestClient | None,
    datasets_folder_id: str,
    output_dir: Path,
) -> Path | None:
    """Resolve `--prebuilt-dataset` from a local `.jsonl`/`.jsonl.gz` or `drive:<filename>`."""
    if not prebuilt_dataset:
        return None
    if prebuilt_dataset.startswith("drive:"):
        remote_name = prebuilt_dataset.removeprefix("drive:").strip()
        if not remote_name:
            raise ValueError("drive:<filename> must specify a non-empty filename for --prebuilt-dataset")
        if drive_client is None:
            raise DriveRestError(f"Cannot resolve {prebuilt_dataset!r} without Drive client")
        drive_client.token_store.maybe_reload_token()
        rf = drive_client.find_file_in_folder(datasets_folder_id, remote_name)
        if rf is None:
            raise FileNotFoundError(
                f"Prebuilt dataset {remote_name!r} not found in Drive folder {datasets_folder_id}"
            )
        local_dst = output_dir / "prebuilt_dataset" / remote_name
        drive_client.download_file_ranged(rf, local_dst, num_streams=3)
        return local_dst
    p = Path(prebuilt_dataset)
    if not p.is_file():
        raise FileNotFoundError(f"Prebuilt dataset file not found: {p}")
    return p


def _download_tokenizer_compat_only(
    drive_client: DriveRestClient,
    weights_folder_id: str,
    weights_dir: Path,
) -> dict[str, Any]:
    """Download ONLY tiny `tokenizer-compat/` + config files (skipping 56 GiB safetensors shards)."""
    weights_dir.mkdir(parents=True, exist_ok=True)
    remote_files = drive_client.list_folder_recursive(weights_folder_id)
    selected = [
        rf
        for rf in remote_files
        if not rf.rel_path.lower().endswith(".safetensors")
        and (
            rf.rel_path.startswith("tokenizer-compat/")
            or rf.rel_path in ("config.json", "generation_config.json", "tokenizer_config.json")
        )
    ]
    downloaded = 0
    skipped = 0
    total_bytes = 0
    root_resolved = weights_dir.resolve()
    for rf in selected:
        rel_safe = _validate_relative_posix_path(rf.rel_path)
        target = (weights_dir / rel_safe).resolve()
        target.relative_to(root_resolved)
        was_skip, nbytes = drive_client.download_file_ranged(rf, target, num_streams=1)
        if was_skip:
            skipped += 1
        else:
            downloaded += 1
            total_bytes += nbytes
    return {
        "files_matched": len(selected),
        "downloaded": downloaded,
        "skipped": skipped,
        "downloaded_bytes": total_bytes,
    }


def _manifest_name_for_dataset(dataset_filename: str) -> str:
    stem = dataset_filename
    for suffix in (".jsonl.gz", ".jsonl", ".gz"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return f"{stem}_manifest.json"


def _run_build_dataset_only_in_dir(
    cfg: MemTQwen4Config,
    args: argparse.Namespace,
    out_dir: Path,
    *,
    ephemeral_output_dir: bool,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    drive_client_override: DriveRestClient | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    eff = _resolve_mode_defaults(args)
    enforce_qwen4_architectural_guards(cfg, expect_canonical_35b=True)

    default_name = (
        "production_dataset_v1.jsonl.gz"
        if eff["dataset_mode"] == "production"
        else "hybrid_dataset.jsonl.gz"
    )
    out_name = str(getattr(args, "dataset_output_name", None) or default_name).strip()
    if "/" in out_name or "\\" in out_name or out_name in ("", ".", ".."):
        raise ValueError(f"Unsafe --dataset-output-name: {out_name!r}")
    manifest_name = _manifest_name_for_dataset(out_name)

    drive_client: DriveRestClient | None = drive_client_override
    tok_dl_summary: dict[str, Any] = {"skipped": True}
    hf_tok: str | None = None

    if args.dry_run:
        tokenizer = build_stage2_tokenizer(cfg, None, dry_run=True)
    else:
        if drive_client is None:
            token_store = DriveTokenStore(token_file=args.token_file, delete_after_read=True)
            if token_store.hf_token:
                os.environ.setdefault("HF_TOKEN", token_store.hf_token)
                os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token_store.hf_token)
            hf_tok = token_store.hf_token or None
            if token_store.access_token:
                drive_client = DriveRestClient(token_store)
        else:
            hf_tok = drive_client.token_store.hf_token or None

        weights_dir = Path(args.weights_dir)
        if not (weights_dir / "tokenizer-compat").is_dir() and not args.skip_drive_download:
            if drive_client is None:
                raise DriveRestError(
                    "Need local tokenizer-compat/ in --weights-dir or Drive token to fetch tokenizer-compat/"
                )
            tok_dl_summary = _download_tokenizer_compat_only(
                drive_client, args.drive_weights_folder_id, weights_dir
            )
        tokenizer = build_stage2_tokenizer(cfg, weights_dir, dry_run=False)

    raw_jsonl = out_dir / ".raw_build_hybrid.jsonl"
    try:
        bundle = build_hybrid_dataset(
            output_jsonl=raw_jsonl,
            tokenizer=tokenizer,
            num_cpt_samples=args.num_cpt_samples,
            num_memory_samples=args.num_memory_samples,
            chunk_tokens=args.seq_len,
            target_tokens=args.target_tokens,
            seed=args.seed,
            dry_run=args.dry_run,
            dataset_mode=eff["dataset_mode"],
            real_qa_ratio=eff["real_qa_ratio"],
            zh_ratio=eff["zh_ratio"],
            hf_token=hf_tok,
            datasets_loader=datasets_loader,
        )
        gz_path = save_hybrid_dataset_jsonl(bundle, out_dir / out_name)
    finally:
        if raw_jsonl.exists():
            with contextlib.suppress(OSError):
                raw_jsonl.unlink()

    # Round-trip verify the saved `.jsonl.gz` / `.jsonl` immediately before uploading!
    reloaded = load_hybrid_dataset_jsonl(
        gz_path,
        expected_eos_token_id=tokenizer.eos_token_id,
        dataset_mode=eff["dataset_mode"],
        verify_leakage=(eff["dataset_mode"] == "production"),
    )
    if reloaded.total_samples != bundle.total_samples:
        raise RuntimeError(
            f"Saved dataset round-trip count mismatch: {reloaded.total_samples} != {bundle.total_samples}"
        )

    gz_sha256 = _sha256_file(gz_path)
    gz_bytes = gz_path.stat().st_size
    manifest = {
        "format": "memt-prebuilt-dataset-v1",
        "filename": gz_path.name,
        "sha256": gz_sha256,
        "file_bytes": gz_bytes,
        "compressed_gzip": gz_path.name.lower().endswith(".gz"),
        "dataset_mode": eff["dataset_mode"],
        "corpus_source": bundle.corpus_source,
        "num_cpt_samples": bundle.num_cpt_samples,
        "num_memory_samples": bundle.num_memory_samples,
        "total_samples": bundle.total_samples,
        "category_counts": dict(bundle.category_counts),
        "real_qa_counts": dict(bundle.real_qa_counts),
        "leakage_check": dict(bundle.leakage_check),
        "avg_history_chunks": round(bundle.avg_history_chunks, 3),
        "chunk_tokens": bundle.chunk_tokens,
        "eos_token_id": bundle.eos_token_id,
        "tokenizer_template_sha256": tokenizer.template_sha256,
        "seed": args.seed,
        "roundtrip_verified": True,
        "build_elapsed_s": round(time.monotonic() - t0, 2),
    }
    manifest_path = out_dir / manifest_name
    _atomic_write_json(manifest_path, manifest)

    uploads: dict[str, Any] = {}
    if not args.dry_run and drive_client is not None and not args.skip_drive_upload:
        drive_client.token_store.maybe_reload_token()
        ds_mime = "application/gzip" if gz_path.name.lower().endswith(".gz") else "application/jsonl"
        uploads[gz_path.name] = drive_client.upload_file_resumable(
            gz_path,
            args.drive_datasets_folder_id,
            mime_type=ds_mime,
            replace_existing=True,
        ).to_dict()
        uploads[manifest_path.name] = drive_client.upload_file_resumable(
            manifest_path,
            args.drive_datasets_folder_id,
            mime_type="application/json",
            replace_existing=True,
        ).to_dict()

    return {
        "ok": True,
        "mode": "build_dataset_only_dry_run" if args.dry_run else "build_dataset_only",
        "ephemeral_output_dir": ephemeral_output_dir,
        "gpu_used": False,
        "tokenizer_download": tok_dl_summary,
        "dataset_path": None if ephemeral_output_dir else str(gz_path),
        "manifest_path": None if ephemeral_output_dir else str(manifest_path),
        "manifest": manifest,
        "drive_uploads": uploads,
    }


def run_build_dataset_only(
    cfg: MemTQwen4Config,
    args: argparse.Namespace,
    *,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
    drive_client_override: DriveRestClient | None = None,
) -> dict[str, Any]:
    """CPU-only dataset prebuilder: builds, gzips, verifies, & uploads to Drive `datasets/` (0 GPU)."""
    if args.dry_run and args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="memt_build_ds_dryrun_") as td:
            return _run_build_dataset_only_in_dir(
                cfg,
                args,
                Path(td),
                ephemeral_output_dir=True,
                datasets_loader=datasets_loader,
                drive_client_override=drive_client_override,
            )
    target_dir = Path(args.output_dir) if args.output_dir is not None else Path(DEFAULT_OUTPUT_DIR)
    return _run_build_dataset_only_in_dir(
        cfg,
        args,
        target_dir,
        ephemeral_output_dir=False,
        datasets_loader=datasets_loader,
        drive_client_override=drive_client_override,
    )


def _resolve_resume_state(
    resume_state: str | None,
    *,
    drive_client: DriveRestClient | None,
    checkpoints_folder_id: str,
    output_dir: Path,
) -> dict[str, Any] | None:
    """Resolve optional `train_state.json` from local disk or `drive:<filename>` for multi-session resume."""
    if not resume_state:
        return None
    if resume_state.startswith("drive:"):
        remote_name = resume_state.removeprefix("drive:").strip() or "train_state.json"
        if drive_client is None:
            raise DriveRestError(f"Cannot resolve {resume_state!r} without Drive client")
        rf = drive_client.find_file_in_folder(checkpoints_folder_id, remote_name)
        if rf is None:
            raise FileNotFoundError(
                f"Resume state {remote_name!r} not found in Drive folder {checkpoints_folder_id}"
            )
        local_dst = output_dir / "resumed_adapter" / remote_name
        drive_client.download_file_ranged(rf, local_dst, num_streams=1)
        state_path = local_dst
    else:
        state_path = Path(resume_state)
        if state_path.is_dir():
            state_path = state_path / "train_state.json"
        if not state_path.is_file():
            raise FileNotFoundError(f"Resume train_state file not found: {state_path}")
    data = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Invalid train_state JSON in {state_path}: expected object")
    return dict(data)


def _make_checkpoint_handler(
    *,
    model: Any,
    cfg: MemTQwen4Config,
    tokenizer: _TokenizerWrapper,
    eval_cases: Sequence[BenchmarkCase],
    output_dir: Path,
    drive_client: DriveRestClient | None,
    checkpoints_folder_id: str,
    eval_folder_id: str,
    skip_drive_upload: bool,
    eval_every_checkpoints: int,
    eval_max_new_tokens: int,
    window_steps: int,
    read_during_commit: bool | None,
    torch_mod: Any | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build periodic checkpoint callback: proactive token reload, Drive uploads, mid-run eval, & best-adapter."""
    eval_history_path = output_dir / "eval_history.jsonl"

    def _on_checkpoint(ckpt_event: dict[str, Any]) -> dict[str, Any]:
        ckpt_idx = int(ckpt_event["checkpoint_index"])
        step = int(ckpt_event["step"])
        best_score = float(ckpt_event.get("best_eval_score", -1.0))
        cb_uploads: dict[str, Any] = {}

        # Proactively hot-reload refreshed OAuth/HF token BEFORE uploading!
        if drive_client is not None:
            if drive_client.token_store.maybe_reload_token():
                _log(f"Hot-reloaded refreshed Drive token before checkpoint #{ckpt_idx} (step {step})")
                if drive_client.token_store.hf_token:
                    os.environ["HF_TOKEN"] = drive_client.token_store.hf_token
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = drive_client.token_store.hf_token

        # 1. Upload latest periodic checkpoint artifacts to Drive checkpoints/
        if drive_client is not None and not skip_drive_upload:
            for key_name, mime in (
                ("adapter_path", "application/octet-stream"),
                ("adapter_config_path", "application/json"),
                ("train_state_path", "application/json"),
                ("metrics_path", "application/jsonl"),
            ):
                fpath = Path(ckpt_event[key_name])
                if fpath.is_file():
                    cb_uploads[fpath.name] = drive_client.upload_file_resumable(
                        fpath,
                        checkpoints_folder_id,
                        mime_type=mime,
                        replace_existing=True,
                    ).to_dict()

        # 2. Optional mid-run held-out eval + best_memt_block.safetensors tracking
        eval_entry: dict[str, Any] | None = None
        is_new_best = False
        if eval_cases and (ckpt_idx % max(1, eval_every_checkpoints) == 0):
            eval_res = run_quick_held_out_eval(
                model,
                cfg,
                tokenizer,
                eval_cases,
                max_new_tokens=eval_max_new_tokens,
                window_steps=window_steps,
                read_during_commit=read_during_commit,
                torch_mod=torch_mod,
            )
            cur_score = float(eval_res["primary_score"])
            is_new_best = cur_score > best_score
            if is_new_best:
                best_score = cur_score
                best_adapter = output_dir / "best_memt_block.safetensors"
                best_cfg = output_dir / "best_adapter_config.json"
                shutil.copy2(ckpt_event["adapter_path"], best_adapter)
                best_cfg_data = json.loads(
                    Path(ckpt_event["adapter_config_path"]).read_text(encoding="utf-8")
                )
                best_cfg_data["adapter_file"] = best_adapter.name
                best_cfg_data["best_eval_score"] = best_score
                best_cfg_data["best_eval_step"] = step
                _atomic_write_json(best_cfg, best_cfg_data)

                # Update train_state.json with new best_eval_score before uploading
                ts_path = Path(ckpt_event["train_state_path"])
                ts_data = dict(ckpt_event.get("train_state") or {})
                ts_data["best_eval_score"] = best_score
                _atomic_write_json(ts_path, ts_data)

                if drive_client is not None and not skip_drive_upload:
                    drive_client.token_store.maybe_reload_token()
                    cb_uploads["best_memt_block.safetensors"] = drive_client.upload_file_resumable(
                        best_adapter,
                        checkpoints_folder_id,
                        mime_type="application/octet-stream",
                        replace_existing=True,
                    ).to_dict()
                    cb_uploads["best_adapter_config.json"] = drive_client.upload_file_resumable(
                        best_cfg,
                        checkpoints_folder_id,
                        mime_type="application/json",
                        replace_existing=True,
                    ).to_dict()
                    cb_uploads["train_state.json"] = drive_client.upload_file_resumable(
                        ts_path,
                        checkpoints_folder_id,
                        mime_type="application/json",
                        replace_existing=True,
                    ).to_dict()

            eval_entry = {
                "checkpoint_index": ckpt_idx,
                "step": step,
                "primary_score": cur_score,
                "best_eval_score": best_score,
                "is_new_best": is_new_best,
                "overall": eval_res["overall"],
                "smoke": eval_res["smoke"],
                "held_out": eval_res["held_out"],
                "elapsed_s": eval_res["elapsed_s"],
            }
            with eval_history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(eval_entry, ensure_ascii=False) + "\n")
            _log(
                f"Mid-run eval @ ckpt #{ckpt_idx} (step {step}): "
                f"primary={cur_score:.4f} (best={best_score:.4f}, new_best={is_new_best}) | "
                f"smoke_fair={eval_res['smoke']['fair_overall_score']:.4f} | "
                f"held_out_fair={eval_res['held_out']['fair_overall_score']:.4f}"
            )
            if drive_client is not None and not skip_drive_upload:
                drive_client.token_store.maybe_reload_token()
                cb_uploads["eval_history.jsonl"] = drive_client.upload_file_resumable(
                    eval_history_path,
                    eval_folder_id,
                    mime_type="application/jsonl",
                    replace_existing=True,
                ).to_dict()

        return {
            "checkpoint_index": ckpt_idx,
            "step": step,
            "best_eval_score": best_score,
            "is_new_best": is_new_best,
            "eval_entry": eval_entry,
            "uploads": cb_uploads,
        }

    return _on_checkpoint


def run_live_pipeline(
    cfg: MemTQwen4Config,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Execute full Colab GPU pipeline: Drive download -> Train -> Eval -> Snapshot -> Drive upload."""
    t_total = time.monotonic()
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(DEFAULT_OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = Path(args.weights_dir)
    eff = _resolve_mode_defaults(args)

    guards = enforce_qwen4_architectural_guards(cfg, expect_canonical_35b=True)
    token_store = DriveTokenStore(token_file=args.token_file, delete_after_read=True)
    if token_store.hf_token:
        os.environ.setdefault("HF_TOKEN", token_store.hf_token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token_store.hf_token)
    drive_client: DriveRestClient | None = None
    if token_store.access_token:
        drive_client = DriveRestClient(token_store)
    elif not args.skip_drive_download or not args.skip_drive_upload:
        _log(f"Warning: no Drive access_token loaded from {args.token_file}")

    # 1. 12-stream Drive weight download (with automatic HF fallback).
    dl_summary: dict[str, Any] = {"skipped": True}
    if not args.skip_drive_download:
        if drive_client is None:
            raise DriveRestError(
                f"Drive access_token required to download weights from {args.drive_weights_folder_id}"
            )
        dl_res = drive_client.download_weights_12_stream(
            args.drive_weights_folder_id,
            weights_dir,
            file_concurrency=args.file_concurrency,
            streams_per_file=args.streams_per_file,
            hf_repo_id=args.hf_repo_id,
            hf_fallback=True,
        )
        dl_summary = dl_res.to_dict()
        _log(
            f"Weights ready: {dl_res.total_files} files "
            f"(skipped={dl_res.skipped_complete}, drive={dl_res.downloaded_drive}, "
            f"hf_fb={dl_res.downloaded_hf_fallback}, {dl_res.mib_per_sec:.1f} MiB/s)"
        )

    # 2. Load prebuilt dataset (skipping HF streaming + Drive re-upload!) OR build hybrid dataset live.
    tokenizer = build_stage2_tokenizer(cfg, weights_dir, dry_run=False)
    uploads: dict[str, Any] = {}
    prebuilt_arg = getattr(args, "prebuilt_dataset", None)
    if prebuilt_arg:
        prebuilt_local = _resolve_prebuilt_dataset(
            prebuilt_arg,
            drive_client=drive_client,
            datasets_folder_id=args.drive_datasets_folder_id,
            output_dir=out_dir,
        )
        assert prebuilt_local is not None
        dataset = load_hybrid_dataset_jsonl(
            prebuilt_local,
            expected_eos_token_id=tokenizer.eos_token_id,
            dataset_mode=eff["dataset_mode"],
            verify_leakage=(eff["dataset_mode"] == "production"),
        )
        _log(
            f"Loaded prebuilt dataset from {prebuilt_arg!r} ({prebuilt_local.name}): "
            f"{dataset.total_samples} rows (cpt={dataset.num_cpt_samples}, "
            f"memory={dataset.num_memory_samples}, avg_chunks={dataset.avg_history_chunks:.2f}); "
            "skipping HF Hub streaming & Drive dataset re-upload"
        )
    else:
        dataset = build_hybrid_dataset(
            output_jsonl=out_dir / "hybrid_dataset.jsonl",
            tokenizer=tokenizer,
            num_cpt_samples=args.num_cpt_samples,
            num_memory_samples=args.num_memory_samples,
            chunk_tokens=args.seq_len,
            target_tokens=args.target_tokens,
            seed=args.seed,
            dry_run=False,
            dataset_mode=eff["dataset_mode"],
            real_qa_ratio=eff["real_qa_ratio"],
            zh_ratio=eff["zh_ratio"],
            hf_token=token_store.hf_token or None,
        )
        _log(
            f"Hybrid dataset [{eff['dataset_mode']}] built: {dataset.total_samples} rows "
            f"(cpt={dataset.num_cpt_samples} from {dataset.corpus_source}, "
            f"memory={dataset.num_memory_samples}, avg_chunks={dataset.avg_history_chunks:.2f})"
        )
        if drive_client is not None and not args.skip_drive_upload:
            drive_client.token_store.maybe_reload_token()
            uploads["hybrid_dataset.jsonl"] = drive_client.upload_file_resumable(
                dataset.jsonl_path,
                args.drive_datasets_folder_id,
                mime_type="application/jsonl",
            ).to_dict()

    # 3. Resolve optional resume adapter + resume train_state.json + load frozen Qwen4-35B-A3B-FP8.
    resume_path = _resolve_resume_adapter(
        args.resume_from,
        drive_client=drive_client,
        checkpoints_folder_id=args.drive_checkpoints_folder_id,
        output_dir=out_dir,
    )
    resume_state_data = _resolve_resume_state(
        getattr(args, "resume_state", None),
        drive_client=drive_client,
        checkpoints_folder_id=args.drive_checkpoints_folder_id,
        output_dir=out_dir,
    )
    model, load_plan, load_stats = load_real_qwen4_fp8_model(
        weights_dir,
        cfg,
        sm80_cpu_offload_layers=args.sm80_cpu_offload_layers,
        resume_adapter_path=resume_path,
        enable_gradient_checkpointing=not args.no_gradient_checkpointing,
        seed=args.seed,
    )

    extra_eval_cases = build_held_out_eval_suite() if eff["dataset_mode"] == "production" else []
    mid_run_eval_cases = [*SMOKE_BENCHMARK_CASES, *extra_eval_cases]
    ckpt_handler = (
        _make_checkpoint_handler(
            model=model,
            cfg=cfg,
            tokenizer=tokenizer,
            eval_cases=mid_run_eval_cases,
            output_dir=out_dir,
            drive_client=drive_client,
            checkpoints_folder_id=args.drive_checkpoints_folder_id,
            eval_folder_id=args.drive_eval_folder_id,
            skip_drive_upload=args.skip_drive_upload,
            eval_every_checkpoints=eff["eval_every_checkpoints"],
            eval_max_new_tokens=args.eval_max_new_tokens,
            window_steps=args.window_steps,
            read_during_commit=eff["read_during_commit"],
        )
        if (eff["checkpoint_every_steps"] > 0 or eff["checkpoint_every_minutes"] > 0.0)
        else None
    )

    # 4. Stage 1 CPT + Stage 2 Top-64 Forward KL Distillation (with optional periodic checkpoints).
    train_summary = run_stage2_training(
        model,
        cfg,
        dataset,
        output_dir=out_dir,
        cpt_steps=args.cpt_steps,
        distill_steps=args.distill_steps,
        grad_accum_steps=args.grad_accum_steps,
        peak_lr=args.peak_lr,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        window_steps=args.window_steps,
        distill_top_k=args.distill_top_k,
        distill_temperature=args.distill_temperature,
        kl_weight=args.kl_weight,
        ce_weight=args.ce_weight,
        max_train_minutes=args.max_train_minutes,
        optimizer_mode=args.optimizer,
        interleave_cpt_ratio=eff["interleave_cpt_ratio"],
        read_during_commit=eff["read_during_commit"],
        resume_state=resume_state_data,
        checkpoint_every_steps=eff["checkpoint_every_steps"],
        checkpoint_every_minutes=eff["checkpoint_every_minutes"],
        on_checkpoint=ckpt_handler,
        stop_trigger_file=getattr(args, "stop_trigger_file", None),
        seed=args.seed,
    )

    # Upload final checkpoint artifacts to Drive checkpoints/ immediately after training.
    if drive_client is not None and not args.skip_drive_upload:
        drive_client.token_store.maybe_reload_token()
        for local_key, mime in (
            ("adapter_path", "application/octet-stream"),
            ("adapter_config_path", "application/json"),
            ("train_state_path", "application/json"),
            ("metrics_path", "application/jsonl"),
            ("summary_path", "application/json"),
        ):
            fpath = Path(train_summary[local_key])
            if fpath.is_file():
                uploads[fpath.name] = drive_client.upload_file_resumable(
                    fpath, args.drive_checkpoints_folder_id, mime_type=mime
                ).to_dict()

    # Fast GPU migration handoff: when stopped by trigger, skip slow Stage 3 eval & snapshot!
    if train_summary.get("stopped_by_trigger"):
        _log(
            "Graceful stop trigger complete: handoff checkpoint uploaded; "
            "skipping slow Stage 3 eval/snapshot for fast GPU handoff"
        )
        final_report = {
            "ok": True,
            "mode": "live",
            "stopped_by_trigger": True,
            "dataset_mode": eff["dataset_mode"],
            "production_controls": eff,
            "total_elapsed_s": round(time.monotonic() - t_total, 2),
            "architectural_guards": guards,
            "download_summary": dl_summary,
            "dataset": dataset.to_summary_dict(),
            "load_plan": load_plan.to_dict(),
            "load_stats": load_stats,
            "train_summary": train_summary,
            "stage3_eval": {"skipped": True, "reason": "stopped_by_trigger"},
            "snapshot_40mib": {"skipped": True, "reason": "stopped_by_trigger"},
            "hf_model_card_path": None,
            "drive_uploads": uploads,
        }
        _atomic_write_json(out_dir / "stage2_final_report.json", final_report)
        return final_report

    # 5. Post-training Stage 3 Eval (5 smoke + 20 held-out in production) + 40 MiB FP32 Snapshot.
    eval_report, snap_info = run_stage3_eval_and_snapshot(
        model,
        cfg,
        tokenizer,
        output_dir=out_dir,
        max_new_tokens=args.eval_max_new_tokens,
        window_steps=args.window_steps,
        extra_eval_cases=extra_eval_cases,
        read_during_commit=eff["read_during_commit"],
    )

    # Update best_memt_block.safetensors + train_summary.json + eval_history.jsonl on Stage 3 eval!
    final_held_score = (
        float(eval_report["held_out_summary"]["fair_overall_score"])
        if extra_eval_cases
        else float(eval_report["overall_summary"]["fair_overall_score"])
    )
    prev_best = float(train_summary.get("best_eval_score", -1.0))
    is_final_new_best = final_held_score > prev_best
    if is_final_new_best:
        train_summary["best_eval_score"] = final_held_score
        best_adapter = out_dir / "best_memt_block.safetensors"
        best_cfg = out_dir / "best_adapter_config.json"
        shutil.copy2(train_summary["adapter_path"], best_adapter)
        best_cfg_data = json.loads(Path(train_summary["adapter_config_path"]).read_text(encoding="utf-8"))
        best_cfg_data["adapter_file"] = best_adapter.name
        best_cfg_data["best_eval_score"] = final_held_score
        best_cfg_data["best_eval_step"] = train_summary["steps_completed"]
        _atomic_write_json(best_cfg, best_cfg_data)
        ts_path = Path(train_summary["train_state_path"])
        ts_data = json.loads(ts_path.read_text(encoding="utf-8"))
        ts_data["best_eval_score"] = final_held_score
        _atomic_write_json(ts_path, ts_data)
        summary_path = Path(train_summary["summary_path"])
        _atomic_write_json(summary_path, train_summary)
        if drive_client is not None and not args.skip_drive_upload:
            drive_client.token_store.maybe_reload_token()
            uploads["best_memt_block.safetensors"] = drive_client.upload_file_resumable(
                best_adapter, args.drive_checkpoints_folder_id, mime_type="application/octet-stream"
            ).to_dict()
            uploads["best_adapter_config.json"] = drive_client.upload_file_resumable(
                best_cfg, args.drive_checkpoints_folder_id, mime_type="application/json"
            ).to_dict()
            uploads["train_state.json"] = drive_client.upload_file_resumable(
                ts_path, args.drive_checkpoints_folder_id, mime_type="application/json"
            ).to_dict()
            uploads["train_summary.json"] = drive_client.upload_file_resumable(
                summary_path, args.drive_checkpoints_folder_id, mime_type="application/json"
            ).to_dict()

    eval_history_path = out_dir / "eval_history.jsonl"
    if eval_history_path.is_file() or eff["dataset_mode"] == "production":
        final_eval_entry = {
            "checkpoint_index": "stage3_final",
            "step": train_summary["steps_completed"],
            "primary_score": final_held_score,
            "best_eval_score": float(train_summary.get("best_eval_score", final_held_score)),
            "is_new_best": is_final_new_best,
            "overall": eval_report["overall_summary"],
            "smoke": eval_report["smoke_summary"],
            "held_out": eval_report["held_out_summary"],
        }
        with eval_history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(final_eval_entry, ensure_ascii=False) + "\n")
        if drive_client is not None and not args.skip_drive_upload:
            drive_client.token_store.maybe_reload_token()
            uploads["eval_history.jsonl"] = drive_client.upload_file_resumable(
                eval_history_path,
                args.drive_eval_folder_id,
                mime_type="application/jsonl",
            ).to_dict()

    if drive_client is not None and not args.skip_drive_upload:
        drive_client.token_store.maybe_reload_token()
        uploads["stage3_eval_report.json"] = drive_client.upload_file_resumable(
            eval_report["report_path"],
            args.drive_eval_folder_id,
            mime_type="application/json",
        ).to_dict()
        uploads["memt_session_snapshot_40mib.safetensors"] = drive_client.upload_file_resumable(
            snap_info["snapshot_path"],
            args.drive_snapshots_folder_id,
            mime_type="application/octet-stream",
        ).to_dict()

    # 6. Optional Hugging Face Release Bundle Model Card export (`README_HF.md`)
    hf_card_path: str | None = None
    if eff["export_hf_bundle"]:
        card_md = generate_hf_model_card(
            cfg,
            train_summary=train_summary,
            eval_report=eval_report,
            snapshot_info=snap_info,
            load_stats=load_stats,
            dataset_summary=dataset.to_summary_dict(),
        )
        card_file = out_dir / "README_HF.md"
        card_file.write_text(card_md, encoding="utf-8")
        hf_card_path = str(card_file)
        if drive_client is not None and not args.skip_drive_upload:
            drive_client.token_store.maybe_reload_token()
            uploads["README_HF.md"] = drive_client.upload_file_resumable(
                card_file,
                args.drive_checkpoints_folder_id,
                mime_type="text/markdown",
            ).to_dict()

    final_report = {
        "ok": True,
        "mode": "live",
        "stopped_by_trigger": False,
        "dataset_mode": eff["dataset_mode"],
        "production_controls": eff,
        "total_elapsed_s": round(time.monotonic() - t_total, 2),
        "architectural_guards": guards,
        "download_summary": dl_summary,
        "dataset": dataset.to_summary_dict(),
        "load_plan": load_plan.to_dict(),
        "load_stats": load_stats,
        "train_summary": train_summary,
        "stage3_eval": eval_report,
        "snapshot_40mib": snap_info,
        "hf_model_card_path": hf_card_path,
        "drive_uploads": uploads,
    }
    _atomic_write_json(out_dir / "stage2_final_report.json", final_report)
    return final_report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stage 2 Real Qwen4-35B-A3B-FP8 Training + Stage 3 Eval Autonomous Runner"
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--weights-dir", type=Path, default=Path(DEFAULT_WEIGHTS_DIR))
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--token-file", type=Path, default=Path(DEFAULT_TOKEN_FILE))
    p.add_argument("--hf-repo-id", default=DEFAULT_HF_REPO_ID)

    # Drive folder IDs
    p.add_argument("--drive-weights-folder-id", default=DRIVE_FOLDER_WEIGHTS_FP8)
    p.add_argument("--drive-datasets-folder-id", default=DRIVE_FOLDER_DATASETS)
    p.add_argument("--drive-checkpoints-folder-id", default=DRIVE_FOLDER_CHECKPOINTS)
    p.add_argument("--drive-eval-folder-id", default=DRIVE_FOLDER_EVAL_REPORTS)
    p.add_argument("--drive-snapshots-folder-id", default=DRIVE_FOLDER_SNAPSHOTS)
    p.add_argument("--file-concurrency", type=int, default=4)
    p.add_argument("--streams-per-file", type=int, default=3)
    p.add_argument("--skip-drive-download", action="store_true", default=False)
    p.add_argument("--skip-drive-upload", action="store_true", default=False)

    # Backbone / hardware / resumption
    p.add_argument("--sm80-cpu-offload-layers", type=int, default=DEFAULT_SM80_CPU_OFFLOAD_COUNT)
    p.add_argument("--resume-from", default=None, help="Local .safetensors path or drive:<filename>")
    p.add_argument("--resume-state", default=None, help="Local train_state.json path or drive:<filename>")
    p.add_argument("--no-gradient-checkpointing", action="store_true", default=False)
    p.add_argument("--optimizer", choices=("auto", "adamw", "adamw8bit"), default="auto")

    # Production dataset, speed & periodic checkpoint controls
    p.add_argument("--dataset-mode", choices=("smoke", "production"), default="smoke")
    p.add_argument(
        "--prebuilt-dataset",
        default=None,
        help="Local .jsonl/.jsonl.gz path or drive:<filename> in Drive datasets/ (skips HF streaming)",
    )
    p.add_argument(
        "--build-dataset-only",
        action="store_true",
        default=False,
        help="CPU-only mode: build pre-tokenized .jsonl.gz + manifest, upload to Drive datasets/, exit 0",
    )
    p.add_argument(
        "--dataset-output-name",
        default=None,
        help="Filename for --build-dataset-only output (default: production_dataset_v1.jsonl.gz)",
    )
    p.add_argument("--interleave-cpt-ratio", type=float, default=None)
    p.add_argument(
        "--read-during-commit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Toggle memory_read during commit_memory_states (default False in production mode)",
    )
    p.add_argument("--checkpoint-every-steps", type=int, default=None)
    p.add_argument("--checkpoint-every-minutes", type=float, default=None)
    p.add_argument("--eval-every-checkpoints", type=int, default=1)
    p.add_argument(
        "--stop-trigger-file",
        type=Path,
        default=Path(DEFAULT_STOP_TRIGGER_FILE),
        help="Graceful handoff trigger file; stops cleanly after current step, uploads checkpoint, skips Stage 3 eval",
    )
    p.add_argument("--real-qa-ratio", type=float, default=0.25)
    p.add_argument("--zh-ratio", type=float, default=0.18)
    p.add_argument("--export-hf-bundle", action="store_true", default=False)

    # Hybrid dataset & training hyperparameters
    p.add_argument("--seq-len", type=int, default=DEFAULT_CHUNK_TOKENS)
    p.add_argument("--target-tokens", type=int, default=512)
    p.add_argument("--num-cpt-samples", type=int, default=24)
    p.add_argument("--num-memory-samples", type=int, default=40)
    p.add_argument("--cpt-steps", type=int, default=10)
    p.add_argument("--distill-steps", type=int, default=16)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--peak-lr", type=float, default=1e-4)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--window-steps", type=int, default=1)
    p.add_argument("--distill-top-k", type=int, default=64)
    p.add_argument("--distill-temperature", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--ce-weight", type=float, default=0.25)
    p.add_argument("--max-train-minutes", type=float, default=22.0)
    p.add_argument("--eval-max-new-tokens", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        cfg = StrataQConfig.from_json_file(args.config)
        if args.build_dataset_only:
            report = run_build_dataset_only(cfg, args)
        elif args.dry_run:
            report = run_dry_run(cfg, args)
        else:
            report = run_live_pipeline(cfg, args)
        sys.stdout.write(
            json.dumps(_to_jsonable(report), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        )
        sys.stdout.flush()
        return 0
    except Exception as exc:
        tb_text = traceback.format_exc()
        sys.stderr.write(tb_text)
        sys.stderr.flush()
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": tb_text,
        }
        sys.stdout.write(json.dumps(err_payload, indent=2) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
