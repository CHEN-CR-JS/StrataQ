"""Google Drive FUSE/API vs GitHub vs Hugging Face Hub transfer benchmark & storage planner.

Pure Python 3.11+ standard-library implementation. Analyses measured Colab throughput
(MB/s) and DriveFS flush latency (seconds) to emit deterministic, quota-optimal storage
placement rules across GitHub, 30 TB Google Drive, Hugging Face Hub, and ephemeral ``/content``.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from strataq.colab import (
    COLAB_NOTEBOOK_MIME_TYPE,
    DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
    DEFAULT_DRIVE_PROJECT_FOLDER_ID,
    DRIVE_PROJECT_SUBDIRS,
)

__all__ = [
    "BASE_WEIGHT_TIE_ORDER",
    "BENCHMARK_SCHEMA_VERSION",
    "BenchmarkValidationError",
    "CANONICAL_CHANNEL_FIELDS",
    "CHANNEL_ALIASES",
    "CRITICAL_FLUSH_LATENCY_S",
    "HF_THROTTLE_WARN_MB_S",
    "HIGH_FLUSH_LATENCY_WARN_S",
    "SMALL_FILE_FUSE_RATIO_THRESHOLD",
    "StorageRecommendation",
    "TransferBenchmarkReport",
    "analyze_benchmark_file",
    "measure_transfer_mb_s",
    "recommend_storage_strategy",
    "run_local_transfer_microbench",
]

BENCHMARK_SCHEMA_VERSION: Final[str] = "strataq-colab-transfer-bench-v1"

CANONICAL_CHANNEL_FIELDS: Final[tuple[str, ...]] = (
    "github_clone_mb_s",
    "drive_fuse_cp_mb_s",
    "drive_fuse_tar_mb_s",
    "drive_api_mb_s",
    "hf_xet_mb_s",
    "hf_transfer_mb_s",
)

CHANNEL_ALIASES: Final[dict[str, str]] = {
    "github_clone": "github_clone_mb_s",
    "drive_fuse_cp": "drive_fuse_cp_mb_s",
    "drive_fuse_tar": "drive_fuse_tar_mb_s",
    "drive_api": "drive_api_mb_s",
    "hf_xet": "hf_xet_mb_s",
    "hf_transfer": "hf_transfer_mb_s",
}

BASE_WEIGHT_TIE_ORDER: Final[tuple[str, ...]] = (
    "hf_xet",
    "hf_transfer",
    "drive_api",
    "drive_fuse_tar",
    "drive_fuse_cp",
)

_CHANNEL_TO_PROVIDER_SOURCE: Final[dict[str, str]] = {
    "hf_xet": "huggingface_hub:hf_xet",
    "hf_transfer": "huggingface_hub:hf_transfer",
    "drive_api": "google_drive:drive_api",
    "drive_fuse_tar": "google_drive:drive_fuse_tar",
    "drive_fuse_cp": "google_drive:drive_fuse_cp",
}

HIGH_FLUSH_LATENCY_WARN_S: Final[float] = 15.0
CRITICAL_FLUSH_LATENCY_S: Final[float] = 30.0
HF_THROTTLE_WARN_MB_S: Final[float] = 80.0
SMALL_FILE_FUSE_RATIO_THRESHOLD: Final[float] = 0.7
_SLOW_FUSE_CP_MB_S: Final[float] = 50.0


class BenchmarkValidationError(ValueError):
    """Raised when transfer benchmark data or parameters fail strict validation."""


def _validate_non_negative_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkValidationError(
            f"{name} must be a non-negative finite number or None, got {type(value).__name__}"
        )
    try:
        fval = float(value)
    except OverflowError as exc:
        raise BenchmarkValidationError(f"{name} overflowed float range") from exc
    if not math.isfinite(fval):
        raise BenchmarkValidationError(f"{name} must be finite, got {value!r}")
    if fval < 0.0:
        raise BenchmarkValidationError(f"{name} must be >= 0.0, got {fval}")
    return fval


def _validate_positive_float(value: Any, name: str) -> float:
    fval = _validate_non_negative_float(value, name)
    if fval is None or fval <= 0.0:
        raise BenchmarkValidationError(f"{name} must be strictly > 0.0, got {value!r}")
    return fval


def _resolve_channel_pair(
    canonical_name: str,
    alias_name: str,
    canonical_val: Any,
    alias_val: Any,
) -> float | None:
    c_num = _validate_non_negative_float(canonical_val, canonical_name)
    a_num = _validate_non_negative_float(alias_val, alias_name)
    if c_num is not None and a_num is not None:
        if not math.isclose(c_num, a_num, rel_tol=1e-9, abs_tol=1e-12):
            raise BenchmarkValidationError(
                f"Conflicting values for '{canonical_name}' ({c_num}) and alias "
                f"'{alias_name}' ({a_num})"
            )
        return c_num
    return c_num if c_num is not None else a_num


def _extract_numeric_or_wrapped(raw: Any, name: str) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        for key in ("mb_s", "throughput_mb_s", "speed_mb_s", "value"):
            if key in raw:
                return _validate_non_negative_float(raw[key], f"{name}.{key}")
        raise BenchmarkValidationError(
            f"{name} mapping must contain one of 'mb_s', 'throughput_mb_s', 'speed_mb_s', 'value'"
        )
    return _validate_non_negative_float(raw, name)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise BenchmarkValidationError(f"Duplicate JSON key detected: {key!r}")
        out[key] = val
    return out


def _reject_non_standard_json_constant(token: str) -> Any:
    raise BenchmarkValidationError(f"Non-standard JSON constant is forbidden: {token!r}")


def _atomic_write_json(target: Path, payload: Mapping[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError("Short write (0 bytes written)")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(init=False)
class TransferBenchmarkReport:
    """Measured throughput & DriveFS flush-latency telemetry from Colab VM benchmark.

    Accepts both canonical ``*_mb_s`` field names and concise aliases (``github_clone``,
    ``drive_fuse_cp``, ``drive_fuse_tar``, ``drive_api``, ``hf_xet``, ``hf_transfer``) in
    ``__init__``, :meth:`from_dict`, :meth:`from_json_file`, and read-only properties while
    emitting canonical ``*_mb_s`` keys in :meth:`to_dict`.
    """

    github_clone_mb_s: float | None = None
    drive_fuse_cp_mb_s: float | None = None
    drive_fuse_tar_mb_s: float | None = None
    drive_api_mb_s: float | None = None
    hf_xet_mb_s: float | None = None
    hf_transfer_mb_s: float | None = None
    drive_flush_latency_s: float | None = None
    vm_info: dict[str, Any] = field(default_factory=dict)
    cold_read_verified: bool = False
    notes: tuple[str, ...] = ()
    timestamp_utc: str = ""
    schema_version: str = BENCHMARK_SCHEMA_VERSION

    def __init__(
        self,
        github_clone_mb_s: float | None = None,
        drive_fuse_cp_mb_s: float | None = None,
        drive_fuse_tar_mb_s: float | None = None,
        drive_api_mb_s: float | None = None,
        hf_xet_mb_s: float | None = None,
        hf_transfer_mb_s: float | None = None,
        drive_flush_latency_s: float | None = None,
        vm_info: Mapping[str, Any] | None = None,
        cold_read_verified: bool = False,
        notes: Sequence[str] | str = (),
        timestamp_utc: str = "",
        schema_version: str = BENCHMARK_SCHEMA_VERSION,
        *,
        github_clone: float | None = None,
        drive_fuse_cp: float | None = None,
        drive_fuse_tar: float | None = None,
        drive_api: float | None = None,
        hf_xet: float | None = None,
        hf_transfer: float | None = None,
    ) -> None:
        self.github_clone_mb_s = _resolve_channel_pair(
            "github_clone_mb_s", "github_clone", github_clone_mb_s, github_clone
        )
        self.drive_fuse_cp_mb_s = _resolve_channel_pair(
            "drive_fuse_cp_mb_s", "drive_fuse_cp", drive_fuse_cp_mb_s, drive_fuse_cp
        )
        self.drive_fuse_tar_mb_s = _resolve_channel_pair(
            "drive_fuse_tar_mb_s", "drive_fuse_tar", drive_fuse_tar_mb_s, drive_fuse_tar
        )
        self.drive_api_mb_s = _resolve_channel_pair(
            "drive_api_mb_s", "drive_api", drive_api_mb_s, drive_api
        )
        self.hf_xet_mb_s = _resolve_channel_pair(
            "hf_xet_mb_s", "hf_xet", hf_xet_mb_s, hf_xet
        )
        self.hf_transfer_mb_s = _resolve_channel_pair(
            "hf_transfer_mb_s", "hf_transfer", hf_transfer_mb_s, hf_transfer
        )
        self.drive_flush_latency_s = _validate_non_negative_float(
            drive_flush_latency_s, "drive_flush_latency_s"
        )

        if vm_info is None:
            self.vm_info = {}
        elif isinstance(vm_info, Mapping):
            self.vm_info = dict(vm_info)
        else:
            raise BenchmarkValidationError(
                f"vm_info must be a Mapping or None, got {type(vm_info).__name__}"
            )

        if not isinstance(cold_read_verified, bool):
            raise BenchmarkValidationError(
                f"cold_read_verified must be bool, got {type(cold_read_verified).__name__}"
            )
        self.cold_read_verified = cold_read_verified

        if isinstance(notes, str):
            self.notes = (notes,) if notes else ()
        elif isinstance(notes, Sequence) and not isinstance(notes, (bytes, bytearray)):
            parsed_notes: list[str] = []
            for idx, item in enumerate(notes):
                if not isinstance(item, str):
                    raise BenchmarkValidationError(
                        f"notes[{idx}] must be str, got {type(item).__name__}"
                    )
                parsed_notes.append(item)
            self.notes = tuple(parsed_notes)
        else:
            raise BenchmarkValidationError(
                f"notes must be a sequence of strings, got {type(notes).__name__}"
            )

        if not isinstance(timestamp_utc, str):
            raise BenchmarkValidationError(
                f"timestamp_utc must be str, got {type(timestamp_utc).__name__}"
            )
        self.timestamp_utc = timestamp_utc

        if not isinstance(schema_version, str) or schema_version.strip() == "":
            raise BenchmarkValidationError("schema_version must be a non-empty string")
        self.schema_version = schema_version

    @property
    def github_clone(self) -> float | None:
        return self.github_clone_mb_s

    @property
    def drive_fuse_cp(self) -> float | None:
        return self.drive_fuse_cp_mb_s

    @property
    def drive_fuse_tar(self) -> float | None:
        return self.drive_fuse_tar_mb_s

    @property
    def drive_api(self) -> float | None:
        return self.drive_api_mb_s

    @property
    def hf_xet(self) -> float | None:
        return self.hf_xet_mb_s

    @property
    def hf_transfer(self) -> float | None:
        return self.hf_transfer_mb_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "github_clone_mb_s": self.github_clone_mb_s,
            "drive_fuse_cp_mb_s": self.drive_fuse_cp_mb_s,
            "drive_fuse_tar_mb_s": self.drive_fuse_tar_mb_s,
            "drive_api_mb_s": self.drive_api_mb_s,
            "hf_xet_mb_s": self.hf_xet_mb_s,
            "hf_transfer_mb_s": self.hf_transfer_mb_s,
            "drive_flush_latency_s": self.drive_flush_latency_s,
            "channels": {
                "github_clone": self.github_clone_mb_s,
                "drive_fuse_cp": self.drive_fuse_cp_mb_s,
                "drive_fuse_tar": self.drive_fuse_tar_mb_s,
                "drive_api": self.drive_api_mb_s,
                "hf_xet": self.hf_xet_mb_s,
                "hf_transfer": self.hf_transfer_mb_s,
                "drive_flush_latency_s": self.drive_flush_latency_s,
            },
            "vm_info": dict(self.vm_info),
            "cold_read_verified": self.cold_read_verified,
            "notes": list(self.notes),
        }

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        _atomic_write_json(target, self.to_dict())
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TransferBenchmarkReport:
        if not isinstance(data, Mapping):
            raise BenchmarkValidationError(
                f"Benchmark report data must be a mapping, got {type(data).__name__}"
            )
        if len(data) == 0:
            raise BenchmarkValidationError(
                "Benchmark report mapping cannot be empty; provide at least one measured channel"
            )

        # Unwrap optional {"report": {...}, "recommendation": ...} bundle envelope
        # (emitted by 00_infra_benchmark.ipynb and analyze_benchmark_file) without masking conflicts.
        merged: dict[str, Any] = dict(data)
        numeric_keys = (
            set(CANONICAL_CHANNEL_FIELDS)
            | set(CHANNEL_ALIASES)
            | {"drive_flush_latency_s"}
        )
        nested_table_keys = ("channels", "measurements", "throughput_mb_s")

        report_envelope = data.get("report")
        sources_for_nested: list[tuple[str, Mapping[str, Any]]] = [("", data)]
        if report_envelope is not None:
            if not isinstance(report_envelope, Mapping):
                raise BenchmarkValidationError("'report' must be a mapping if provided")
            for k, v in report_envelope.items():
                if k in nested_table_keys:
                    continue
                if k in numeric_keys:
                    if k in merged and merged[k] is not None and v is not None:
                        v_outer = _extract_numeric_or_wrapped(merged[k], k)
                        v_inner = _extract_numeric_or_wrapped(v, f"report.{k}")
                        if (
                            v_outer is not None
                            and v_inner is not None
                            and not math.isclose(v_outer, v_inner, rel_tol=1e-9, abs_tol=1e-12)
                        ):
                            raise BenchmarkValidationError(
                                f"Conflicting values for '{k}' at top-level ({v_outer}) and "
                                f"'report.{k}' ({v_inner})"
                            )
                    elif k not in merged or merged[k] is None:
                        merged[k] = v
                else:
                    if k in merged and merged[k] is not None and v is not None and merged[k] != v:
                        raise BenchmarkValidationError(
                            f"Conflicting values for '{k}' at top-level and 'report.{k}'"
                        )
                    if k not in merged or merged[k] is None:
                        merged[k] = v
            sources_for_nested.append(("report.", report_envelope))

        # Merge optional nested channel tables if present (without masking conflicts).
        for prefix, src_mapping in sources_for_nested:
            for nested_key in nested_table_keys:
                nested = src_mapping.get(nested_key)
                if nested is None:
                    continue
                if not isinstance(nested, Mapping):
                    raise BenchmarkValidationError(
                        f"'{prefix}{nested_key}' must be a mapping if provided"
                    )
                for k, v in nested.items():
                    if k in merged and merged[k] is not None and v is not None:
                        v_outer = _extract_numeric_or_wrapped(merged[k], k)
                        v_inner = _extract_numeric_or_wrapped(v, f"{prefix}{nested_key}.{k}")
                        if (
                            v_outer is not None
                            and v_inner is not None
                            and not math.isclose(v_outer, v_inner, rel_tol=1e-9, abs_tol=1e-12)
                        ):
                            raise BenchmarkValidationError(
                                f"Conflicting values for '{k}' at top-level ({v_outer}) and "
                                f"'{prefix}{nested_key}.{k}' ({v_inner})"
                            )
                    elif k not in merged or merged[k] is None:
                        merged[k] = v

        resolved_channels: dict[str, float | None] = {}
        for alias_name, canonical_name in CHANNEL_ALIASES.items():
            c_val = (
                _extract_numeric_or_wrapped(merged.get(canonical_name), canonical_name)
                if canonical_name in merged
                else None
            )
            a_val = (
                _extract_numeric_or_wrapped(merged.get(alias_name), alias_name)
                if alias_name in merged
                else None
            )
            resolved_channels[canonical_name] = _resolve_channel_pair(
                canonical_name, alias_name, c_val, a_val
            )

        flush_val = _extract_numeric_or_wrapped(
            merged.get("drive_flush_latency_s"), "drive_flush_latency_s"
        )

        return cls(
            github_clone_mb_s=resolved_channels["github_clone_mb_s"],
            drive_fuse_cp_mb_s=resolved_channels["drive_fuse_cp_mb_s"],
            drive_fuse_tar_mb_s=resolved_channels["drive_fuse_tar_mb_s"],
            drive_api_mb_s=resolved_channels["drive_api_mb_s"],
            hf_xet_mb_s=resolved_channels["hf_xet_mb_s"],
            hf_transfer_mb_s=resolved_channels["hf_transfer_mb_s"],
            drive_flush_latency_s=flush_val,
            vm_info=merged.get("vm_info"),
            cold_read_verified=merged.get("cold_read_verified", False),
            notes=merged.get("notes", ()),
            timestamp_utc=merged.get("timestamp_utc", ""),
            schema_version=merged.get("schema_version", BENCHMARK_SCHEMA_VERSION),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> TransferBenchmarkReport:
        src = Path(path)
        try:
            raw_text = src.read_text(encoding="utf-8")
        except OSError as exc:
            raise BenchmarkValidationError(f"Failed to read benchmark file '{src}': {exc}") from exc
        try:
            parsed = json.loads(
                raw_text,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_non_standard_json_constant,
            )
        except json.JSONDecodeError as exc:
            raise BenchmarkValidationError(
                f"Malformed JSON in benchmark file '{src}': {exc}"
            ) from exc
        if not isinstance(parsed, Mapping):
            raise BenchmarkValidationError(
                f"Benchmark JSON file '{src}' root must be a JSON object"
            )
        return cls.from_dict(parsed)


@dataclass(frozen=True)
class StorageRecommendation:
    """Actionable storage-split plan synthesized from measured Colab transfer benchmarks."""

    base_weights_source: str
    base_weights_channel: str
    base_weights_speed_mb_s: float | None
    fallback_weights_source: str
    code_source: str
    datasets_strategy: str
    checkpoints_strategy: str
    checkpoint_commit_method: str
    use_drive_api_commit: bool
    drive_flush_latency_s: float | None
    estimated_70gb_load_minutes: float | None
    estimated_36gb_fp8_load_minutes: float | None
    ranked_channels: tuple[tuple[str, float], ...]
    placement_rules: dict[str, Any]
    warnings: tuple[str, ...]
    rationale: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_weights_source": self.base_weights_source,
            "base_weights_channel": self.base_weights_channel,
            "base_weights_speed_mb_s": self.base_weights_speed_mb_s,
            "fallback_weights_source": self.fallback_weights_source,
            "code_source": self.code_source,
            "datasets_strategy": self.datasets_strategy,
            "checkpoints_strategy": self.checkpoints_strategy,
            "checkpoint_commit_method": self.checkpoint_commit_method,
            "use_drive_api_commit": self.use_drive_api_commit,
            "drive_flush_latency_s": self.drive_flush_latency_s,
            "estimated_70gb_load_minutes": self.estimated_70gb_load_minutes,
            "estimated_36gb_fp8_load_minutes": self.estimated_36gb_fp8_load_minutes,
            "ranked_channels": [
                {"channel": ch, "mb_s": spd} for ch, spd in self.ranked_channels
            ],
            "placement_rules": dict(self.placement_rules),
            "warnings": list(self.warnings),
            "rationale": list(self.rationale),
        }


def measure_transfer_mb_s(byte_count: int, elapsed_seconds: float) -> float:
    """Compute transfer throughput in MiB/s (1 MiB = 1024*1024 bytes) with strict validation."""
    if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
        raise BenchmarkValidationError(
            f"byte_count must be a non-negative int, got {byte_count!r}"
        )
    elapsed = _validate_positive_float(elapsed_seconds, "elapsed_seconds")
    try:
        mib = float(byte_count) / (1024.0 * 1024.0)
        result = mib / elapsed
    except OverflowError as exc:
        raise BenchmarkValidationError(
            f"Throughput calculation overflowed float range for byte_count={byte_count!r}, "
            f"elapsed_seconds={elapsed!r}"
        ) from exc
    if not math.isfinite(result):
        raise BenchmarkValidationError(
            f"Throughput calculation produced non-finite value ({result!r}) for "
            f"byte_count={byte_count!r}, elapsed_seconds={elapsed!r}"
        )
    return result


def run_local_transfer_microbench(
    work_dir: str | Path,
    *,
    payload_bytes: int = 1_048_576,
    small_file_count: int = 32,
) -> dict[str, Any]:
    """Run an offline local SSD microbenchmark comparing individual file copy vs ``.tar`` stream."""
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes <= 0:
        raise BenchmarkValidationError(
            f"payload_bytes must be a positive int, got {payload_bytes!r}"
        )
    if (
        isinstance(small_file_count, bool)
        or not isinstance(small_file_count, int)
        or small_file_count <= 0
    ):
        raise BenchmarkValidationError(
            f"small_file_count must be a positive int, got {small_file_count!r}"
        )

    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    src_dir = root / "bench_src"
    cp_dir = root / "bench_cp_dst"
    tar_dir = root / "bench_tar_dst"
    tar_path = root / "bench_payload.tar"

    for d in (src_dir, cp_dir, tar_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    per_file = max(1, payload_bytes // small_file_count)
    block = bytes(i % 251 for i in range(4096))
    total_bytes = 0
    for idx in range(small_file_count):
        fp = src_dir / f"shard_{idx:04d}.bin"
        rem = per_file
        with fp.open("wb") as fh:
            while rem > 0:
                chunk = block[: min(len(block), rem)]
                fh.write(chunk)
                rem -= len(chunk)
        total_bytes += per_file

    # 1. File-by-file copy timing
    t_cp0 = time.perf_counter()
    for item in sorted(src_dir.iterdir()):
        shutil.copyfile(item, cp_dir / item.name)
    cp_elapsed = max(1e-9, time.perf_counter() - t_cp0)

    # 2. Uncompressed tar archive + stream extract timing
    with tarfile.open(tar_path, mode="w") as tf:
        for item in sorted(src_dir.iterdir()):
            tf.add(item, arcname=item.name)

    t_tar0 = time.perf_counter()
    with tarfile.open(tar_path, mode="r") as tf:
        tf.extractall(path=tar_dir, filter="data")
    tar_elapsed = max(1e-9, time.perf_counter() - t_tar0)

    return {
        "total_bytes": total_bytes,
        "small_file_count": small_file_count,
        "cp_elapsed_s": round(cp_elapsed, 6),
        "cp_mb_s": round(measure_transfer_mb_s(total_bytes, cp_elapsed), 3),
        "tar_extract_elapsed_s": round(tar_elapsed, 6),
        "tar_extract_mb_s": round(measure_transfer_mb_s(total_bytes, tar_elapsed), 3),
    }


def recommend_storage_strategy(
    report: TransferBenchmarkReport | Mapping[str, Any],
    *,
    base_weights_size_gb: float = 70.0,
    fp8_weights_size_gb: float = 36.0,
) -> StorageRecommendation:
    """Generate a deterministic Colab storage-placement plan from benchmark measurements."""
    if isinstance(report, TransferBenchmarkReport):
        rep = report
    elif isinstance(report, Mapping):
        rep = TransferBenchmarkReport.from_dict(report)
    else:
        raise BenchmarkValidationError(
            f"report must be TransferBenchmarkReport or Mapping, got {type(report).__name__}"
        )

    bf16_gb = _validate_positive_float(base_weights_size_gb, "base_weights_size_gb")
    fp8_gb = _validate_positive_float(fp8_weights_size_gb, "fp8_weights_size_gb")

    warnings: list[str] = []
    rationale: list[str] = []

    raw_base_channels: dict[str, float | None] = {
        "hf_xet": rep.hf_xet_mb_s,
        "hf_transfer": rep.hf_transfer_mb_s,
        "drive_api": rep.drive_api_mb_s,
        "drive_fuse_tar": rep.drive_fuse_tar_mb_s,
        "drive_fuse_cp": rep.drive_fuse_cp_mb_s,
    }

    positive_channels: list[tuple[str, float]] = []
    for ch in BASE_WEIGHT_TIE_ORDER:
        val = raw_base_channels[ch]
        if val is None:
            continue
        if val == 0.0:
            warnings.append(
                f"Channel '{ch}' reported 0.0 MB/s (stalled or unavailable) and was excluded "
                "from base-weight winner selection."
            )
            continue
        positive_channels.append((ch, val))

    if rep.github_clone_mb_s is not None and rep.github_clone_mb_s == 0.0:
        warnings.append(
            "Channel 'github_clone' reported 0.0 MB/s (network/auth error during git clone probe)."
        )

    ranked = tuple(
        sorted(
            positive_channels,
            key=lambda pair: (-pair[1], BASE_WEIGHT_TIE_ORDER.index(pair[0])),
        )
    )

    if ranked:
        winner_ch, winner_speed = ranked[0]
        winner_source = _CHANNEL_TO_PROVIDER_SOURCE[winner_ch]
        rationale.append(
            f"Selected '{winner_source}' for frozen Qwen4-35B-A3B base weights as fastest "
            f"measured positive channel ({winner_speed:.1f} MB/s)."
        )
    else:
        winner_ch = "hf_xet"
        winner_speed = None
        winner_source = _CHANNEL_TO_PROVIDER_SOURCE[winner_ch]
        warnings.append(
            "No positive base-weight transfer measurements were provided; defaulting to "
            "'huggingface_hub:hf_xet' until 00_infra_benchmark.ipynb is run on Colab CPU."
        )
        rationale.append(
            "Defaulting to 'huggingface_hub:hf_xet' (HF_XET_HIGH_PERFORMANCE=1) because no "
            "positive channel throughput was recorded."
        )

    winner_is_hf = winner_ch.startswith("hf_")
    if len(ranked) >= 2:
        fallback_source = _CHANNEL_TO_PROVIDER_SOURCE[ranked[1][0]]
    else:
        fallback_source = (
            "google_drive:drive_api" if winner_is_hf else "huggingface_hub:hf_xet"
        )

    cross_provider_candidates = [
        (ch, spd)
        for ch, spd in ranked
        if (not ch.startswith("hf_")) == winner_is_hf
    ]
    if cross_provider_candidates:
        cross_provider_fallback = _CHANNEL_TO_PROVIDER_SOURCE[cross_provider_candidates[0][0]]
    else:
        cross_provider_fallback = (
            "google_drive:drive_api" if winner_is_hf else "huggingface_hub:hf_xet"
        )

    eta_70gb: float | None = None
    eta_36gb: float | None = None
    if winner_speed is not None and winner_speed > 0.0:
        raw_eta_70 = (bf16_gb * 1024.0) / (winner_speed * 60.0)
        raw_eta_36 = (fp8_gb * 1024.0) / (winner_speed * 60.0)
        if math.isfinite(raw_eta_70):
            eta_70gb = round(raw_eta_70, 2)
        else:
            warnings.append(
                f"Estimated 70 GB load time overflowed finite float range at {winner_speed!r} "
                "MB/s; omitting estimated_70gb_load_minutes."
            )
        if math.isfinite(raw_eta_36):
            eta_36gb = round(raw_eta_36, 2)
        else:
            warnings.append(
                f"Estimated 36 GB FP8 load time overflowed finite float range at {winner_speed!r} "
                "MB/s; omitting estimated_36gb_fp8_load_minutes."
            )

    # DriveFS flush latency -> Drive API commit policy
    flush_s = rep.drive_flush_latency_s
    if flush_s is not None and flush_s >= HIGH_FLUSH_LATENCY_WARN_S:
        use_drive_api_commit = True
        checkpoint_commit_method = "drive_api"
        severity = (
            "CRITICAL" if flush_s >= CRITICAL_FLUSH_LATENCY_S else "HIGH"
        )
        warnings.append(
            f"{severity} DriveFS flush latency ({flush_s:.1f}s >= "
            f"{HIGH_FLUSH_LATENCY_WARN_S:.0f}s): DriveFS async upload queues can drop "
            "checkpoints before runtime.unassign(). Enable Drive REST API HTTP-200 commit "
            "(use_drive_api_commit=True) and increase flush_sleep_seconds."
        )
        rationale.append(
            f"Enabled Drive REST API checkpoint commit due to {flush_s:.1f}s DriveFS flush latency."
        )
    else:
        use_drive_api_commit = False
        checkpoint_commit_method = "drive_fuse_with_flush_and_unmount"
        rationale.append(
            "Using Drive FUSE checkpoint staging + explicit google.colab.drive.flush_and_unmount() "
            "(never os.sync()) prior to runtime.unassign()."
        )

    # Cold-read DriveFS page-cache warning
    if not rep.cold_read_verified:
        if not winner_is_hf and ranked:
            warnings.append(
                "Drive channel won without cold_read_verified=True: DriveFS local VM page cache "
                "can inflate repeated read measurements. Re-verify on a fresh Colab runtime "
                "before committing 70 GB base weights to Drive."
            )
        else:
            warnings.append(
                "cold_read_verified is False: DriveFS FUSE speeds may reflect local page-cache "
                "hits rather than cold network fetches."
            )

    # Small-file FUSE penalty check
    cp_spd = rep.drive_fuse_cp_mb_s
    tar_spd = rep.drive_fuse_tar_mb_s
    if cp_spd is not None and cp_spd > 0.0:
        if cp_spd < _SLOW_FUSE_CP_MB_S:
            warnings.append(
                f"Drive FUSE file-by-file cp is slow ({cp_spd:.1f} MB/s < "
                f"{_SLOW_FUSE_CP_MB_S:.0f} MB/s): always archive datasets/wheels as uncompressed "
                ".tar bundles on Drive and stream-extract into Colab /content local SSD."
            )
        elif (
            tar_spd is not None
            and tar_spd > 0.0
            and cp_spd < SMALL_FILE_FUSE_RATIO_THRESHOLD * tar_spd
        ):
            warnings.append(
                f"Drive FUSE cp ({cp_spd:.1f} MB/s) significantly lags .tar streaming "
                f"({tar_spd:.1f} MB/s): enforce drive_tar_stream_to_local_ssd for datasets "
                "and never iterate over thousands of small files directly on FUSE."
            )

    # Hugging Face throttling detection
    positive_hf = [spd for ch, spd in ranked if ch.startswith("hf_")]
    positive_drive = [spd for ch, spd in ranked if ch.startswith("drive_")]
    if (
        positive_hf
        and max(positive_hf) < HF_THROTTLE_WARN_MB_S
        and positive_drive
        and max(positive_drive) > max(positive_hf)
    ):
        warnings.append(
            f"Hugging Face Hub appears throttled (best HF={max(positive_hf):.1f} MB/s < "
            f"{HF_THROTTLE_WARN_MB_S:.0f} MB/s vs Drive={max(positive_drive):.1f} MB/s): "
            "set HF_TOKEN + HF_XET_HIGH_PERFORMANCE=1 or mirror raw shards / uncompressed .tar "
            "into MyDrive/StrataQ/weights/."
        )

    rationale.append(
        "Keep source code on GitHub (shallow git clone --depth 1), archive datasets/wheels as "
        "uncompressed .tar on 30 TB Google Drive streamed to Colab /content SSD, and persist only "
        "~902 MB BF16 memt_block.safetensors adapter checkpoints + 40 MiB snapshots to Drive."
    )

    placement_rules: dict[str, Any] = {
        "code": {
            "source": "github:shallow_clone",
            "strategy": "git clone --depth 1 into /content/StrataQ",
        },
        "base_weights": {
            "primary_source": winner_source,
            "primary_channel": winner_ch,
            "primary_speed_mb_s": winner_speed,
            "fallback_source": fallback_source,
            "cross_provider_fallback": cross_provider_fallback,
            "colab_staging_dir": "/content/hf_cache",
            "drive_mirror_subdir": "weights",
            "env_vars": {
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_HOME": "/content/hf_cache",
            },
        },
        "datasets": {
            "strategy": "drive_tar_stream_to_local_ssd",
            "drive_subdir": "datasets",
            "colab_staging_dir": "/content/work/datasets",
        },
        "checkpoints": {
            "strategy": "drive_adapter_only_902mb",
            "artifact_name": "memt_block.safetensors",
            "drive_subdir": "checkpoints",
            "commit_method": checkpoint_commit_method,
            "use_drive_api_commit": use_drive_api_commit,
        },
        "google_drive_30tb": {
            "project_folder_id": DEFAULT_DRIVE_PROJECT_FOLDER_ID,
            "colab_notebooks_folder_id": DEFAULT_COLAB_NOTEBOOKS_FOLDER_ID,
            "notebook_mime_type": COLAB_NOTEBOOK_MIME_TYPE,
            "subdirs": list(DRIVE_PROJECT_SUBDIRS),
        },
        "local_pc_policy": {
            "mode": "method_2a_zero_bloat",
            "allowed_local_assets": ["lightweight_git_repo", "google-colab-cli", "mcp_config"],
            "forbidden_local_assets": [
                "qwen4_base_weights",
                "pytorch_cuda_wheels",
                "datasets",
                "hf_cache",
                "checkpoints",
            ],
            "heavy_data_flow": "google_drive_30tb <-> colab_ephemeral_content_ssd",
        },
    }

    return StorageRecommendation(
        base_weights_source=winner_source,
        base_weights_channel=winner_ch,
        base_weights_speed_mb_s=winner_speed,
        fallback_weights_source=fallback_source,
        code_source="github:shallow_clone",
        datasets_strategy="drive_tar_stream_to_local_ssd",
        checkpoints_strategy="drive_adapter_only_902mb",
        checkpoint_commit_method=checkpoint_commit_method,
        use_drive_api_commit=use_drive_api_commit,
        drive_flush_latency_s=flush_s,
        estimated_70gb_load_minutes=eta_70gb,
        estimated_36gb_fp8_load_minutes=eta_36gb,
        ranked_channels=ranked,
        placement_rules=placement_rules,
        warnings=tuple(warnings),
        rationale=tuple(rationale),
    )


def analyze_benchmark_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a benchmark JSON file, compute storage recommendations, and optionally write output."""
    report = TransferBenchmarkReport.from_json_file(input_path)
    recommendation = recommend_storage_strategy(report)
    result: dict[str, Any] = {
        "report": report.to_dict(),
        "recommendation": recommendation.to_dict(),
    }
    if output_path is not None:
        _atomic_write_json(Path(output_path), result)
    return result
