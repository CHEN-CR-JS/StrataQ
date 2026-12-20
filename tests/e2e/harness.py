"""Shared opaque-box E2E test harness for StrataQ (StrataQ).

Zero top-level imports of ``strataq``, ``memt_qwen4``, ``torch``, ``transformers``,
``sglang``, ``numpy``, or ``safetensors`` are permitted in this module.
"""

from __future__ import annotations

import copy
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest

__all__ = [
    "CANONICAL_EOS_TOKEN_IDS",
    "CANONICAL_MEMORY_LAYERS",
    "CANONICAL_MEMT_PARAMS",
    "CANONICAL_STRATAQ_PARAMS",
    "CANONICAL_STATE_BYTES_FP32",
    "CLIResult",
    "COLAB_NOTEBOOKS_FOLDER_ID",
    "COLAB_NOTEBOOK_MIME_TYPE",
    "CONFIGS_DIR",
    "DRIVE_FOLDER_ID",
    "NOTEBOOKS_DIR",
    "REPO_ROOT",
    "RuntimeHookRecorder",
    "SCRIPTS_DIR",
    "SRC_DIR",
    "build_canonical_config_dict",
    "build_sample_benchmark_report_dict",
    "build_tiny_config_dict",
    "corrupt_safetensors_header_length",
    "extract_field",
    "make_deterministic_state_tensors",
    "read_safetensors_header",
    "require_torch",
    "require_transformers",
    "rewrite_safetensors_header",
    "run_cli",
    "truncate_file",
]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
SRC_DIR: Final[Path] = REPO_ROOT / "src"
CONFIGS_DIR: Final[Path] = REPO_ROOT / "configs"
NOTEBOOKS_DIR: Final[Path] = REPO_ROOT / "notebooks"
SCRIPTS_DIR: Final[Path] = REPO_ROOT / "scripts"

DRIVE_FOLDER_ID: Final[str] = os.environ.get(
    "STRATAQ_DRIVE_FOLDER_ID", "YOUR_STRATAQ_DRIVE_FOLDER_ID"
)
COLAB_NOTEBOOKS_FOLDER_ID: Final[str] = os.environ.get(
    "STRATAQ_COLAB_NOTEBOOKS_FOLDER_ID", "YOUR_COLAB_NOTEBOOKS_FOLDER_ID"
)
COLAB_NOTEBOOK_MIME_TYPE: Final[str] = "application/vnd.google.colaboratory"
CANONICAL_MEMORY_LAYERS: Final[tuple[int, ...]] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
CANONICAL_STRATAQ_PARAMS: Final[int] = 450_931_360
CANONICAL_MEMT_PARAMS: Final[int] = CANONICAL_STRATAQ_PARAMS
CANONICAL_STATE_BYTES_FP32: Final[int] = 41_943_040
CANONICAL_EOS_TOKEN_IDS: Final[tuple[int, int]] = (248046, 248044)

_MISSING: Final[object] = object()


@dataclass
class CLIResult:
    """Captured result of an opaque-box ``python -m strataq`` invocation."""

    returncode: int
    stdout: str
    stderr: str
    command: list[str]
    elapsed_seconds: float

    def json_output(self) -> Any:
        """Parse ``stdout`` as strict JSON, raising ValueError on failure."""
        text = self.stdout.strip()
        if not text:
            raise ValueError(
                f"CLI produced empty stdout; expected JSON (rc={self.returncode}, "
                f"cmd={self.command!r}, stderr={self.stderr[:1000]!r})"
            )
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"CLI stdout is not valid JSON (rc={self.returncode}, cmd={self.command!r}): "
                f"{exc}\n--- stdout ---\n{self.stdout[:2000]}\n--- stderr ---\n{self.stderr[:2000]}"
            ) from exc


def run_cli(
    args: Sequence[str | os.PathLike[str]],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> CLIResult:
    """Execute ``python -m strataq <args>`` as an isolated subprocess."""
    cmd = [sys.executable, "-m", "strataq", *(os.fspath(a) for a in args)]
    merged_env = os.environ.copy()
    if env is not None:
        merged_env.update({str(k): str(v) for k, v in env.items()})

    src_str = str(SRC_DIR)
    parts = [p for p in merged_env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if not parts or parts[0] != src_str:
        parts = [src_str, *[p for p in parts if p != src_str]]
    merged_env["PYTHONPATH"] = os.pathsep.join(parts)

    effective_cwd = Path(cwd) if cwd is not None else REPO_ROOT
    start = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=effective_cwd,
        env=merged_env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    return CLIResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        command=cmd,
        elapsed_seconds=time.monotonic() - start,
    )


class _HookAdapter(dict[str, Callable[..., Any]]):
    """Dual dict + attribute adapter for ``run_quota_safe_job`` hooks."""

    def __getattr__(self, name: str) -> Callable[..., Any]:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            ) from exc


class RuntimeHookRecorder:
    """Thread-safe recorder for Colab runtime hooks in ``run_quota_safe_job``."""

    _FLUSH_ALIASES: Final[frozenset[str]] = frozenset({"flush_and_unmount"})
    _UNASSIGN_ALIASES: Final[frozenset[str]] = frozenset({"unassign"})

    def __init__(self, fail_on_flush: bool = False, fail_on_unassign: bool = False) -> None:
        self.fail_on_flush: bool = fail_on_flush
        self.fail_on_unassign: bool = fail_on_unassign
        self._lock = threading.Lock()
        self.events: list[tuple[str, float]] = []
        self.call_details: list[tuple[str, float, tuple[Any, ...], dict[str, Any]]] = []

    def flush_drive(self, *args: Any, **kwargs: Any) -> None:
        """Record a ``flush_drive`` call before optional failure injection."""
        with self._lock:
            ts = time.monotonic()
            self.events.append(("flush_drive", ts))
            self.call_details.append(("flush_drive", ts, args, dict(kwargs)))
        if self.fail_on_flush:
            raise RuntimeError("Simulated flush_drive failure (fail_on_flush=True)")

    def unassign_runtime(self, *args: Any, **kwargs: Any) -> None:
        """Record an ``unassign_runtime`` call before optional failure injection."""
        with self._lock:
            ts = time.monotonic()
            self.events.append(("unassign_runtime", ts))
            self.call_details.append(("unassign_runtime", ts, args, dict(kwargs)))
        if self.fail_on_unassign:
            raise RuntimeError("Simulated unassign_runtime failure (fail_on_unassign=True)")

    @property
    def flush_count(self) -> int:
        with self._lock:
            return sum(1 for name, _ in self.events if name == "flush_drive")

    @property
    def unassign_count(self) -> int:
        with self._lock:
            return sum(1 for name, _ in self.events if name == "unassign_runtime")

    @property
    def flush_called(self) -> bool:
        return self.flush_count > 0

    @property
    def unassign_called(self) -> bool:
        return self.unassign_count > 0

    @property
    def flush_preceded_unassign(self) -> bool:
        """True iff both hooks fired and first flush index < first unassign index."""
        with self._lock:
            first_flush = next((i for i, (n, _) in enumerate(self.events) if n == "flush_drive"), None)
            first_unassign = next(
                (i for i, (n, _) in enumerate(self.events) if n == "unassign_runtime"), None
            )
        return first_flush is not None and first_unassign is not None and first_flush < first_unassign

    def as_dict(self) -> dict[str, Callable[..., Any]]:
        """Return a plain dict mapping canonical and alias hook names."""
        return {
            "flush_drive": self.flush_drive,
            "flush_and_unmount": self.flush_drive,
            "unassign_runtime": self.unassign_runtime,
            "unassign": self.unassign_runtime,
        }

    def as_hooks(self) -> dict[str, Callable[..., Any]]:
        """Return a dual dict/attribute adapter for ``runtime_hooks``."""
        return _HookAdapter(self.as_dict())

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name in self._FLUSH_ALIASES:
            return self.flush_drive
        if name in self._UNASSIGN_ALIASES:
            return self.unassign_runtime
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


def make_deterministic_state_tensors(
    layer_indices: Sequence[int],
    num_heads: int = 2,
    head_dim: int = 4,
    seed: int = 42,
) -> dict[int, list[list[list[list[float]]]]]:
    """Generate deterministic IEEE-754 FP32-exact state tensors ``[1, H, K, V]``."""
    for name, val in (("num_heads", num_heads), ("head_dim", head_dim)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{name} must be a positive int, got {val!r}")
    states: dict[int, list[list[list[list[float]]]]] = {}
    for raw_idx in layer_indices:
        layer_idx = int(raw_idx)
        rng = random.Random((int(seed) * 1_000_003) ^ (layer_idx * 97_531 + 17))
        heads = [
            [
                [struct.unpack("<f", struct.pack("<f", rng.uniform(-1.0, 1.0)))[0] for _ in range(head_dim)]
                for _ in range(head_dim)
            ]
            for _ in range(num_heads)
        ]
        states[layer_idx] = [heads]
    return states


def _deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _normalize_config_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    norm = dict(overrides)
    if "memt" in norm:
        memt_ov = norm.pop("memt")
        if "strataq" in norm and isinstance(norm["strataq"], Mapping) and isinstance(memt_ov, Mapping):
            norm["strataq"] = _deep_merge(dict(memt_ov), norm["strataq"])
        else:
            norm["strataq"] = memt_ov
    return norm


def build_canonical_config_dict(**overrides: Any) -> dict[str, Any]:
    """Return a valid canonical ``Qwen/Qwen4-35B-A3B`` ``StrataQConfig`` dict."""
    base: dict[str, Any] = {
        "model_type": "strataq_qwen4_moe",
        "architectures": ["StrataQQwen4MoeForCausalLM"],
        "backbone_precision": "bf16",
        "ple_device": "cpu",
        "ple_precision": "bf16",
        "sharded_ple_loader": True,
        "backbone": {
            "model_type": "qwen4_moe", "text_model_type": "qwen4_moe_text",
            "vocab_size": 248320, "hidden_size": 2048, "num_hidden_layers": 40,
            "full_attention_interval": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "indexer_n_heads": 4, "indexer_kv_heads": 1,
            "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "backbone_gdn_output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256, "ple_layer_ids": [2],
            "ngram_vocab_size_base": 10_000_000, "split_ngram_parts": 128,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "max_position_embeddings": 1048576, "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-6,
            "eos_token_id": [248046, 248044], "attn_implementation": "sdpa",
        },
        "strataq": {
            "memory_layer_indices": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
            "num_heads": 16, "head_dim": 256, "gate_rank": 256,
            "gdn_version": "stable_gdn2", "stable_gdn2_sqrt_erase_gate": True,
            "output_gate_type": "silu", "output_gate_softcap_limit": 2.0,
            "wy_tile_tokens": 64, "chunk_tokens": 2048, "num_memory_experts": 1,
            "linear_attention_state_policy": "reset_per_chunk",
            "half_life_min": 2048.0, "half_life_max": 32768.0, "window_steps": 1,
        },
    }
    return _deep_merge(base, _normalize_config_overrides(overrides))


_TINY_CONFIG_OVERRIDES: Final[dict[str, Any]] = {
    "backbone": {
        "hidden_size": 64, "num_hidden_layers": 8, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 32, "indexer_n_heads": 2,
        "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 64,
        "linear_num_key_heads": 4, "linear_num_value_heads": 8,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16,
        "hc_lowrank": 16, "ngram_vocab_size_base": 1024, "split_ngram_parts": 4,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32, "max_position_embeddings": 4096,
    },
    "strataq": {
        "memory_layer_indices": [3, 7], "num_heads": 4, "head_dim": 32,
        "gate_rank": 16, "chunk_tokens": 256,
    },
}


def build_tiny_config_dict(**overrides: Any) -> dict[str, Any]:
    """Return a compact, valid synthetic Qwen4 ``StrataQConfig`` dict."""
    return _deep_merge(
        build_canonical_config_dict(**_TINY_CONFIG_OVERRIDES),
        _normalize_config_overrides(overrides),
    )


def build_sample_benchmark_report_dict(**overrides: Any) -> dict[str, Any]:
    """Return a valid ``TransferBenchmarkReport`` JSON dict with 7 channels."""
    base: dict[str, Any] = {
        "github_clone": 45.0, "drive_fuse_cp": 65.0, "drive_fuse_tar": 110.0,
        "drive_api": 125.0, "hf_xet": 420.0, "hf_transfer": 280.0,
        "drive_flush_latency_s": 4.5,
    }
    return _deep_merge(base, overrides)


def read_safetensors_header(path: Path | str) -> tuple[int, dict[str, Any], int]:
    """Parse a binary ``.safetensors`` file into ``(header_len, header, payload_len)``."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Safetensors file too short (< 8 bytes): got {len(raw)} bytes")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError(f"Safetensors header_len ({header_len}) exceeds file size ({len(raw)})")
    try:
        header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed safetensors JSON header: {exc}") from exc
    if not isinstance(header_obj, dict):
        raise ValueError(f"Safetensors header must be a JSON object, got {type(header_obj).__name__}")
    return header_len, header_obj, len(raw) - (8 + header_len)


def corrupt_safetensors_header_length(path: Path | str, bad_len: int) -> None:
    """Overwrite the 8-byte ``<Q`` header-length prefix of a safetensors file."""
    if isinstance(bad_len, bool) or not isinstance(bad_len, int) or not (0 <= bad_len < (1 << 64)):
        raise ValueError(f"bad_len must be an unsigned 64-bit integer, got {bad_len!r}")
    target = Path(path)
    raw = target.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Safetensors file too short (< 8 bytes): got {len(raw)} bytes")
    target.write_bytes(struct.pack("<Q", bad_len) + raw[8:])


def rewrite_safetensors_header(
    path: Path | str,
    mutator: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """Mutate a safetensors JSON header while preserving exact raw payload bytes."""
    target = Path(path)
    header_len, header_dict, _ = read_safetensors_header(target)
    payload = target.read_bytes()[8 + header_len :]
    mutated = mutator(copy.deepcopy(header_dict))
    if not isinstance(mutated, dict):
        raise TypeError(f"Header mutator must return a dict, got {type(mutated).__name__}")
    new_header_bytes = json.dumps(mutated, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    target.write_bytes(struct.pack("<Q", len(new_header_bytes)) + new_header_bytes + payload)


def truncate_file(path: Path | str, keep_bytes: int) -> None:
    """Truncate a file in-place to at most ``keep_bytes`` bytes."""
    if isinstance(keep_bytes, bool) or not isinstance(keep_bytes, int) or keep_bytes < 0:
        raise ValueError(f"keep_bytes must be a non-negative int, got {keep_bytes!r}")
    target = Path(path)
    target.write_bytes(target.read_bytes()[:keep_bytes])


def extract_field(obj: Any, *names: str, default: Any = _MISSING) -> Any:
    """Read the first present field among ``names`` from a Mapping or object."""
    if not names:
        raise ValueError("extract_field requires at least one candidate field name")
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
    else:
        for name in names:
            value = getattr(obj, name, _MISSING)
            if value is not _MISSING:
                return value
    if default is not _MISSING:
        return default
    raise KeyError(f"None of fields {names!r} found on {type(obj).__name__!r}")


def require_torch(minversion: str | None = None) -> Any:
    """Lazily import ``torch`` or skip the current test if unavailable."""
    return pytest.importorskip("torch", minversion=minversion)


def require_transformers(minversion: str | None = None) -> Any:
    """Lazily import ``transformers`` or skip the current test if unavailable."""
    return pytest.importorskip("transformers", minversion=minversion)
