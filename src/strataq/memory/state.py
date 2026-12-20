"""Dual-backend Dynamic Local Memory State pool & FP32 [1, H, K, V] manager.

Clean-room MIT implementation supporting both zero-dependency pure-Python (lazy-zero
array.array('f') storage) and in-place PyTorch FP32 tensor storage for Colab GPU execution.
"""

from __future__ import annotations

import array
import math
import struct
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from strataq.snapshot import (
    SNAPSHOT_CODEC,
    SnapshotError,
    _as_contiguous_bytes_view,
    _assert_all_finite_fp32_le,
    _is_all_zero_bytes,
    _is_strict_int,
    _require_torch,
    _validate_memory_state_shape,
    compute_snapshot_identity,
    load_memory_snapshot,
    pack_fp32_tensor,
    save_memory_snapshot,
    unpack_fp32_tensor,
)

if TYPE_CHECKING:
    from strataq.config import MemTQwen4Config

__all__ = [
    "LayerMemoryState",
    "MemoryStateError",
    "MemoryStatePool",
    "PoolCapacityError",
    "SessionExistsError",
    "SessionMemoryState",
    "SessionNotFoundError",
    "compute_layer_state_shape",
]

BackendType = Literal["python", "torch"]


class MemoryStateError(RuntimeError):
    """Base error for dynamic local memory state management."""


class SessionNotFoundError(MemoryStateError, KeyError):
    """Raised when referencing a session_id not present in MemoryStatePool."""


class SessionExistsError(MemoryStateError, ValueError):
    """Raised when allocating a session_id that already exists without overwrite=True."""


class PoolCapacityError(MemoryStateError):
    """Raised when MemoryStatePool has reached max_sessions capacity."""


def compute_layer_state_shape(config: MemTQwen4Config) -> tuple[int, ...]:
    """Return canonical per-layer FP32 memory state shape: [1, H, K, V] (E=1) or [1, E, H, K, V]."""
    num_heads = config.memt.num_heads
    head_dim = config.memt.head_dim
    num_experts = config.memt.num_memory_experts
    if (
        not _is_strict_int(num_heads)
        or not _is_strict_int(head_dim)
        or not _is_strict_int(num_experts)
        or num_heads <= 0
        or head_dim <= 0
        or num_experts <= 0
    ):
        raise MemoryStateError(
            f"Invalid memory geometry: num_heads={num_heads!r}, "
            f"head_dim={head_dim!r}, num_memory_experts={num_experts!r}"
        )
    if num_experts == 1:
        return (1, int(num_heads), int(head_dim), int(head_dim))
    return (1, int(num_experts), int(num_heads), int(head_dim), int(head_dim))


def _compute_c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= shape[idx]
    return tuple(strides)


def _validate_memory_layer_indices(raw_indices: Any) -> tuple[int, ...]:
    if isinstance(raw_indices, (str, bytes)) or not isinstance(raw_indices, Sequence):
        raise MemoryStateError(
            f"config.memt.memory_layer_indices must be a non-empty sequence of ints, "
            f"got {raw_indices!r}"
        )
    if len(raw_indices) == 0:
        raise MemoryStateError("config.memt.memory_layer_indices must be non-empty")
    validated: list[int] = []
    seen: set[int] = set()
    for idx in raw_indices:
        if not _is_strict_int(idx) or idx < 0:
            raise MemoryStateError(
                f"config.memt.memory_layer_indices entries must be non-negative ints "
                f"(not bool), got {idx!r}"
            )
        idx_int = int(idx)
        if idx_int in seen:
            raise MemoryStateError(
                f"config.memt.memory_layer_indices contains duplicate layer index {idx_int}"
            )
        seen.add(idx_int)
        validated.append(idx_int)
    return tuple(sorted(validated))


class LayerMemoryState:
    """Per-layer FP32 dynamic local memory state M_t^(l).

    In 'python' backend mode, freshly allocated or reset zero states remain unmaterialized
    (0 bytes resident RAM) until a non-zero value is written, while reporting exact logical
    FP32 nbytes (4,194,304 bytes = 4 MiB per canonical Qwen4-35B-A3B layer).
    """

    def __init__(
        self,
        layer_idx: int,
        shape: tuple[int, ...],
        backend: BackendType = "python",
        device: str | None = None,
    ) -> None:
        if not _is_strict_int(layer_idx) or layer_idx < 0:
            raise MemoryStateError(f"layer_idx must be a non-negative integer, got {layer_idx!r}")
        if backend not in ("python", "torch"):
            raise MemoryStateError(f"backend must be 'python' or 'torch', got {backend!r}")
        try:
            validated_shape = _validate_memory_state_shape(shape, f"memory.{layer_idx}")
        except SnapshotError as exc:
            raise MemoryStateError(str(exc)) from exc

        self._layer_idx: int = int(layer_idx)
        self._shape: tuple[int, ...] = validated_shape
        self._strides: tuple[int, ...] = _compute_c_strides(validated_shape)
        self._numel: int = math.prod(validated_shape)
        self._backend: BackendType = backend
        self._array: array.array[float] | None = None
        self._tensor: Any = None

        if backend == "torch":
            torch = _require_torch()
            target_dev = device or "cpu"
            self._tensor = torch.zeros(self._shape, dtype=torch.float32, device=target_dev)
            self._device: str = str(self._tensor.device)
        else:
            self._device = device or "cpu"

    @property
    def layer_idx(self) -> int:
        return self._layer_idx

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def backend(self) -> BackendType:
        return self._backend

    @property
    def device(self) -> str:
        return self._device

    @property
    def numel(self) -> int:
        return self._numel

    @property
    def nbytes(self) -> int:
        return self._numel * 4

    @property
    def is_materialized(self) -> bool:
        if self._backend == "torch":
            return True
        return self._array is not None

    @property
    def resident_bytes(self) -> int:
        return self.nbytes if self.is_materialized else 0

    def _flat_index(self, indices: tuple[int, ...]) -> int:
        if not isinstance(indices, tuple) or len(indices) != len(self._shape):
            raise IndexError(
                f"Expected {len(self._shape)}-tuple index for shape {self._shape}, got {indices!r}"
            )
        flat = 0
        for dim_idx, (idx, dim) in enumerate(zip(indices, self._shape, strict=True)):
            if not _is_strict_int(idx):
                raise IndexError(f"Index at axis {dim_idx} must be an integer, got {idx!r}")
            if idx < 0 or idx >= dim:
                raise IndexError(
                    f"Index {idx} out of bounds for axis {dim_idx} with size {dim}"
                )
            flat += idx * self._strides[dim_idx]
        return flat

    def is_all_zero(self) -> bool:
        if self._backend == "torch":
            torch = _require_torch()
            return bool(torch.count_nonzero(self._tensor).item() == 0)
        if self._array is None:
            return True
        mv = memoryview(self._array)
        if self.nbytes % 8 == 0 and not any(mv.cast("B").cast("Q")):
            return True
        return not any(self._array)

    def reset(self) -> None:
        if self._backend == "torch":
            self._tensor.zero_()
        else:
            self._array = None

    def clone(self) -> LayerMemoryState:
        copied = LayerMemoryState(
            layer_idx=self._layer_idx,
            shape=self._shape,
            backend=self._backend,
            device=self._device,
        )
        if self._backend == "torch":
            copied._tensor.copy_(self._tensor.detach())
        elif self._array is not None:
            copied._array = array.array("f", self._array)
        return copied

    def get_value(self, indices: tuple[int, ...]) -> float:
        flat = self._flat_index(indices)
        if self._backend == "torch":
            return float(self._tensor[indices].item())
        if self._array is None:
            return 0.0
        return float(self._array[flat])

    def set_value(self, indices: tuple[int, ...], value: float) -> None:
        flat = self._flat_index(indices)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise MemoryStateError(f"State value must be finite float/int, got {value!r}")
        try:
            fval = float(value)
        except OverflowError as exc:
            raise MemoryStateError(
                f"State value {value!r} overflows IEEE-754 FP32 finite range"
            ) from exc
        if not math.isfinite(fval):
            raise MemoryStateError(f"State value must be finite (not NaN/Inf), got {value!r}")
        try:
            packed = struct.pack("<f", fval)
        except OverflowError as exc:
            raise MemoryStateError(
                f"State value {value!r} overflows IEEE-754 FP32 finite range"
            ) from exc
        (f32_val,) = struct.unpack("<f", packed)
        if not math.isfinite(f32_val):
            raise MemoryStateError(
                f"State value {value!r} overflows IEEE-754 FP32 finite range"
            )
        if self._backend == "torch":
            self._tensor[indices] = f32_val
            return
        if self._array is None:
            if f32_val == 0.0 and math.copysign(1.0, f32_val) > 0.0:
                return
            self._array = array.array("f", [0.0]) * self._numel
        self._array[flat] = f32_val

    def as_array(self) -> array.array[float]:
        if self._backend == "torch":
            raw = self.to_fp32_bytes()
            arr = array.array("f")
            arr.frombytes(raw)
            if sys.byteorder != "little":
                arr.byteswap()
            return arr
        if self._array is None:
            self._array = array.array("f", [0.0]) * self._numel
        return self._array

    def as_nested_list(self) -> list[Any]:
        result: list[Any] = unpack_fp32_tensor(self._shape, self.to_fp32_bytes(), as_torch=False)
        return result

    def as_torch(self, device: str | Any | None = None) -> Any:
        torch = _require_torch()
        if self._backend == "torch":
            if device is None:
                return self._tensor
            target = torch.device(device)
            if self._tensor.device == target:
                return self._tensor
            return self._tensor.to(device=target)
        target_dev = device or "cpu"
        if self._array is None:
            return torch.zeros(self._shape, dtype=torch.float32, device=target_dev)
        return unpack_fp32_tensor(self._shape, self.to_fp32_bytes(), as_torch=True).to(
            device=target_dev
        )

    def to_fp32_bytes(self) -> bytes:
        if self._backend == "torch":
            _, raw = pack_fp32_tensor(self._tensor)
            return raw
        if self._array is None:
            return bytes(self.nbytes)
        if sys.byteorder == "little":
            return self._array.tobytes()
        swapped = array.array("f", self._array)
        swapped.byteswap()
        return swapped.tobytes()

    def load_from_fp32_bytes(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        *,
        check_finite: bool = True,
    ) -> None:
        try:
            norm_bytes = _as_contiguous_bytes_view(raw_bytes, "raw_bytes")
        except SnapshotError as exc:
            raise MemoryStateError(str(exc)) from exc
        if len(norm_bytes) != self.nbytes:
            raise MemoryStateError(
                f"Layer {self._layer_idx} FP32 byte length ({len(norm_bytes)}) != "
                f"expected ({self.nbytes})"
            )
        if check_finite:
            _assert_all_finite_fp32_le(norm_bytes, f"memory.{self._layer_idx}")

        if self._backend == "torch":
            src = unpack_fp32_tensor(self._shape, norm_bytes, as_torch=True)
            self._tensor.copy_(src.to(device=self._tensor.device))
            return

        if _is_all_zero_bytes(norm_bytes):
            self._array = None
            return
        arr = array.array("f")
        arr.frombytes(norm_bytes)
        if sys.byteorder != "little":
            arr.byteswap()
        self._array = arr

    def set_from_nested_list(self, values: Any, *, check_finite: bool = True) -> None:
        shape_in, raw_bytes = pack_fp32_tensor(values)
        if shape_in != self._shape:
            raise MemoryStateError(
                f"Layer {self._layer_idx} shape mismatch: expected {self._shape}, got {shape_in}"
            )
        self.load_from_fp32_bytes(raw_bytes, check_finite=check_finite)

    def set_from_torch(self, tensor: Any, *, check_finite: bool = True) -> None:
        torch = _require_torch()
        if not isinstance(tensor, torch.Tensor):
            raise MemoryStateError(f"Expected torch.Tensor, got {type(tensor).__name__}")
        shape_in = tuple(int(d) for d in tensor.shape)
        if shape_in != self._shape:
            raise MemoryStateError(
                f"Layer {self._layer_idx} tensor shape mismatch: "
                f"expected {self._shape}, got {shape_in}"
            )
        if self._backend == "torch":
            t_fp32 = tensor.detach().to(device=self._tensor.device, dtype=torch.float32)
            if check_finite and not bool(torch.isfinite(t_fp32).all().item()):
                raise MemoryStateError(
                    f"Non-finite (NaN/Inf) value in torch tensor for layer {self._layer_idx}"
                )
            self._tensor.copy_(t_fp32)
            return
        _, raw_bytes = pack_fp32_tensor(tensor)
        self.load_from_fp32_bytes(raw_bytes, check_finite=check_finite)

    def l2_norm(self) -> float:
        if self._backend == "torch":
            return float(self._tensor.detach().float().norm().item())
        if self._array is None:
            return 0.0
        return math.sqrt(math.fsum(x * x for x in self._array))


class SessionMemoryState:
    """Holds per-layer FP32 memory states and lifecycle metadata for a single session."""

    def __init__(
        self,
        session_id: str,
        config: MemTQwen4Config,
        backend: BackendType = "python",
        device: str | None = None,
        *,
        _preallocated_layers: Mapping[int, LayerMemoryState] | None = None,
    ) -> None:
        if not isinstance(session_id, str) or session_id.strip() == "":
            raise MemoryStateError(f"session_id must be a non-empty string, got {session_id!r}")
        if backend not in ("python", "torch"):
            raise MemoryStateError(
                f"Unsupported memory state backend {backend!r}; expected 'python' or 'torch'"
            )

        self.session_id: str = session_id
        self.config: MemTQwen4Config = config
        self.backend: BackendType = backend

        if _preallocated_layers is not None:
            if not isinstance(_preallocated_layers, Mapping) or len(_preallocated_layers) == 0:
                raise MemoryStateError(
                    "_preallocated_layers must be a non-empty mapping of layer_idx -> "
                    "LayerMemoryState"
                )
            validated_layers: dict[int, LayerMemoryState] = {}
            expected_shape: tuple[int, ...] | None = None
            for k, layer in _preallocated_layers.items():
                if not _is_strict_int(k) or k < 0:
                    raise MemoryStateError(
                        f"_preallocated_layers keys must be non-negative ints (not bool), "
                        f"got {k!r}"
                    )
                if not isinstance(layer, LayerMemoryState):
                    raise MemoryStateError(
                        f"_preallocated_layers[{k}] must be a LayerMemoryState, "
                        f"got {type(layer).__name__}"
                    )
                if layer.layer_idx != int(k):
                    raise MemoryStateError(
                        f"_preallocated_layers key {k} != layer.layer_idx {layer.layer_idx}"
                    )
                if layer.backend != backend:
                    raise MemoryStateError(
                        f"_preallocated_layers[{k}] backend {layer.backend!r} != "
                        f"session backend {backend!r}"
                    )
                if expected_shape is None:
                    expected_shape = layer.shape
                elif layer.shape != expected_shape:
                    raise MemoryStateError(
                        f"_preallocated_layers[{k}] shape {layer.shape} != "
                        f"expected uniform shape {expected_shape}"
                    )
                validated_layers[int(k)] = layer
            assert expected_shape is not None
            self._shape: tuple[int, ...] = expected_shape
            self.layers: dict[int, LayerMemoryState] = validated_layers
        else:
            layer_indices = _validate_memory_layer_indices(config.memt.memory_layer_indices)
            self._shape = compute_layer_state_shape(config)
            self.layers = {
                idx: LayerMemoryState(
                    layer_idx=idx,
                    shape=self._shape,
                    backend=backend,
                    device=device,
                )
                for idx in layer_indices
            }
        first_layer = next(iter(self.layers.values()))
        self.device: str = first_layer.device
        self.epoch: int = 0
        self.commit_count: int = 0
        self.committed_tokens: int = 0
        self.has_written: bool = False
        self.memory_read_enabled: bool = True
        now = time.time()
        self.created_at: float = now
        self.updated_at: float = now

    def layer(self, layer_idx: int) -> LayerMemoryState:
        return self.layers[layer_idx]

    def layer_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.layers.keys()))

    def layer_shape(self) -> tuple[int, ...]:
        return self._shape

    def state_bytes_fp32(self) -> int:
        return sum(ls.nbytes for ls in self.layers.values())

    def resident_bytes(self) -> int:
        return sum(ls.resident_bytes for ls in self.layers.values())

    def is_empty(self) -> bool:
        return (not self.has_written) and all(ls.is_all_zero() for ls in self.layers.values())

    def reset(self) -> None:
        for ls in self.layers.values():
            ls.reset()
        self.has_written = False
        self.commit_count = 0
        self.committed_tokens = 0
        self.epoch += 1
        self.updated_at = time.time()

    def mark_committed(self, num_tokens: int = 0) -> None:
        if not _is_strict_int(num_tokens) or num_tokens < 0:
            raise MemoryStateError(f"num_tokens must be a non-negative integer, got {num_tokens!r}")
        self.has_written = True
        self.commit_count += 1
        self.committed_tokens += int(num_tokens)
        self.epoch += 1
        self.updated_at = time.time()

    def clone(self, new_session_id: str) -> SessionMemoryState:
        if not isinstance(new_session_id, str) or new_session_id.strip() == "":
            raise MemoryStateError(
                f"session_id must be a non-empty string, got {new_session_id!r}"
            )
        cloned_layers = {idx: ls.clone() for idx, ls in self.layers.items()}
        cloned = SessionMemoryState(
            session_id=new_session_id,
            config=self.config,
            backend=self.backend,
            device=self.device,
            _preallocated_layers=cloned_layers,
        )
        cloned.commit_count = self.commit_count
        cloned.committed_tokens = self.committed_tokens
        cloned.has_written = self.has_written
        cloned.memory_read_enabled = self.memory_read_enabled
        cloned.epoch = 0
        now = time.time()
        cloned.created_at = now
        cloned.updated_at = now
        return cloned

    def to_dict_for_snapshot(
        self,
        *,
        include_zero_layers: bool = False,
    ) -> dict[int, LayerMemoryState]:
        if not include_zero_layers and self.is_empty():
            return {}
        return {idx: self.layers[idx] for idx in sorted(self.layers)}

    def to_torch_dict(self, device: str | Any | None = None) -> dict[int, Any]:
        return {idx: self.layers[idx].as_torch(device=device) for idx in sorted(self.layers)}

    def update_from_torch_dict(
        self,
        tensors: Mapping[int, Any],
        *,
        num_tokens: int = 0,
        check_finite: bool = True,
    ) -> None:
        torch = _require_torch()
        if not _is_strict_int(num_tokens) or num_tokens < 0:
            raise MemoryStateError(f"num_tokens must be non-negative int, got {num_tokens!r}")
        expected_keys = set(self.layers.keys())
        provided_keys = set(tensors.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise MemoryStateError(
                f"Layer key mismatch in update_from_torch_dict: missing={missing}, extra={extra}"
            )
        # Transactional validation BEFORE mutating any layer.
        staged: dict[int, Any] = {}
        for idx in sorted(self.layers):
            tensor = tensors[idx]
            if not isinstance(tensor, torch.Tensor):
                raise MemoryStateError(
                    f"Layer {idx} value must be torch.Tensor, got {type(tensor).__name__}"
                )
            if tuple(int(d) for d in tensor.shape) != self._shape:
                raise MemoryStateError(
                    f"Layer {idx} tensor shape mismatch: "
                    f"expected {self._shape}, got {tuple(tensor.shape)}"
                )
            t_fp32 = tensor.detach().to(dtype=torch.float32)
            if check_finite and not bool(torch.isfinite(t_fp32).all().item()):
                raise MemoryStateError(f"Non-finite (NaN/Inf) value in torch tensor for layer {idx}")
            staged[idx] = t_fp32

        for idx, t_fp32 in staged.items():
            self.layers[idx].set_from_torch(t_fp32, check_finite=False)
        self.mark_committed(num_tokens=num_tokens)

    def stats(self) -> dict[str, Any]:
        logical_bytes = self.state_bytes_fp32()
        return {
            "session_id": self.session_id,
            "backend": self.backend,
            "device": self.device,
            "num_layers": len(self.layers),
            "layer_indices": list(self.layer_indices()),
            "layer_shape": list(self._shape),
            "state_bytes_fp32": logical_bytes,
            "state_mib_fp32": round(logical_bytes / (1024.0 * 1024.0), 4),
            "resident_bytes": self.resident_bytes(),
            "epoch": self.epoch,
            "commit_count": self.commit_count,
            "committed_tokens": self.committed_tokens,
            "has_written": self.has_written,
            "is_empty": self.is_empty(),
            "memory_read_enabled": self.memory_read_enabled,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class MemoryStatePool:
    """Session-keyed dynamic local memory state pool with transactional snapshot I/O."""

    def __init__(
        self,
        config: MemTQwen4Config,
        max_sessions: int = 8,
        default_backend: BackendType = "python",
        default_device: str | None = None,
    ) -> None:
        if not _is_strict_int(max_sessions) or max_sessions < 1:
            raise MemoryStateError(
                f"max_sessions must be an integer >= 1, got {max_sessions!r}"
            )
        if default_backend not in ("python", "torch"):
            raise MemoryStateError(
                f"default_backend must be 'python' or 'torch', got {default_backend!r}"
            )
        layer_indices = _validate_memory_layer_indices(config.memt.memory_layer_indices)

        self.config: MemTQwen4Config = config
        self.max_sessions: int = int(max_sessions)
        self.default_backend: BackendType = default_backend
        self.default_device: str | None = default_device
        self._layer_indices: tuple[int, ...] = layer_indices
        self._layer_shape: tuple[int, ...] = compute_layer_state_shape(config)
        self._sessions: dict[str, SessionMemoryState] = {}

    def allocate(
        self,
        session_id: str,
        backend: BackendType | None = None,
        device: str | None = None,
        *,
        overwrite: bool = False,
    ) -> SessionMemoryState:
        if not isinstance(session_id, str) or session_id.strip() == "":
            raise MemoryStateError(f"session_id must be a non-empty string, got {session_id!r}")
        if session_id in self._sessions and not overwrite:
            raise SessionExistsError(f"Session {session_id!r} already exists in MemoryStatePool")
        if session_id not in self._sessions and len(self._sessions) >= self.max_sessions:
            raise PoolCapacityError(
                f"MemoryStatePool capacity reached ({self.max_sessions} sessions)"
            )
        chosen_backend = self.default_backend if backend is None else backend
        chosen_device = self.default_device if device is None else device
        session = SessionMemoryState(
            session_id=session_id,
            config=self.config,
            backend=chosen_backend,
            device=chosen_device,
        )
        self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> SessionMemoryState:
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Session {session_id!r} not found in MemoryStatePool")
        return session

    def has(self, session_id: str) -> bool:
        return session_id in self._sessions

    def __contains__(self, session_id: object) -> bool:
        return isinstance(session_id, str) and session_id in self._sessions

    def __len__(self) -> int:
        return len(self._sessions)

    def list_sessions(self) -> list[str]:
        return sorted(self._sessions.keys())

    def reset(self, session_id: str) -> SessionMemoryState:
        session = self.get(session_id)
        session.reset()
        return session

    def clone(
        self,
        src_id: str,
        dst_id: str,
        *,
        overwrite: bool = False,
    ) -> SessionMemoryState:
        src = self.get(src_id)
        if not isinstance(dst_id, str) or dst_id.strip() == "":
            raise MemoryStateError(f"dst_id must be a non-empty string, got {dst_id!r}")
        if dst_id in self._sessions and not overwrite:
            raise SessionExistsError(f"Destination session {dst_id!r} already exists")
        if dst_id not in self._sessions and len(self._sessions) >= self.max_sessions:
            raise PoolCapacityError(
                f"MemoryStatePool capacity reached ({self.max_sessions} sessions)"
            )
        cloned = src.clone(dst_id)
        self._sessions[dst_id] = cloned
        return cloned

    def release(self, session_id: str) -> None:
        session = self.get(session_id)
        session.reset()
        del self._sessions[session_id]

    def clear(self) -> None:
        for session in self._sessions.values():
            session.reset()
        self._sessions.clear()

    def state_bytes_per_session(self) -> int:
        return len(self._layer_indices) * math.prod(self._layer_shape) * 4

    def capacity_stats(self) -> dict[str, Any]:
        per_session = self.state_bytes_per_session()
        active = len(self._sessions)
        max_pool_bytes = per_session * self.max_sessions
        allocated_logical = sum(s.state_bytes_fp32() for s in self._sessions.values())
        allocated_resident = sum(s.resident_bytes() for s in self._sessions.values())
        return {
            "active_sessions": active,
            "max_sessions": self.max_sessions,
            "available_slots": self.max_sessions - active,
            "bytes_per_session_fp32": per_session,
            "mib_per_session_fp32": round(per_session / (1024.0 * 1024.0), 4),
            "allocated_logical_bytes_fp32": allocated_logical,
            "allocated_resident_bytes": allocated_resident,
            "max_pool_bytes_fp32": max_pool_bytes,
            "max_pool_mib_fp32": round(max_pool_bytes / (1024.0 * 1024.0), 4),
            "session_ids": self.list_sessions(),
        }

    def export_snapshot(
        self,
        session_id: str,
        path: str | Path,
        identity: str | None = None,
        *,
        tokenizer_template_sha256: str = "",
        extra_metadata: Mapping[str, str] | None = None,
        include_zero_layers: bool = False,
        check_finite: bool = True,
    ) -> dict[str, Any]:
        session = self.get(session_id)
        resolved_identity = (
            compute_snapshot_identity(
                self.config, tokenizer_template_sha256=tokenizer_template_sha256
            )
            if identity is None
            else identity
        )
        states_map = session.to_dict_for_snapshot(include_zero_layers=include_zero_layers)
        return save_memory_snapshot(
            path=path,
            states=states_map,
            identity=resolved_identity,
            extra_metadata=extra_metadata,
            check_finite=check_finite,
        )

    def import_snapshot(
        self,
        session_id: str,
        path: str | Path,
        expected_identity: str | Sequence[str] | None = None,
        *,
        expected_codec: str | None = SNAPSHOT_CODEC,
        check_finite: bool = True,
        strict_layers: bool = True,
    ) -> dict[str, str]:
        """Transactionally validate and import a memt-memory-v1 snapshot into a session."""
        session = self.get(session_id)
        raw_states, metadata = load_memory_snapshot(
            path=path,
            expected_identity=expected_identity,
            expected_codec=expected_codec,
            check_finite=check_finite,
        )

        # Empty-session snapshot resets target cleanly.
        if len(raw_states) == 0:
            session.reset()
            return metadata

        expected_layers = set(session.layers.keys())
        loaded_layers = set(raw_states.keys())
        extra_layers = sorted(loaded_layers - expected_layers)
        if extra_layers:
            raise SnapshotError(
                f"Snapshot contains unexpected memory layers {extra_layers} "
                f"(expected subset of {sorted(expected_layers)})"
            )
        if strict_layers:
            missing_layers = sorted(expected_layers - loaded_layers)
            if missing_layers:
                raise SnapshotError(
                    f"Snapshot is missing required memory layers {missing_layers}"
                )

        # Validate EVERY layer shape BEFORE mutating any layer in session.
        for idx, (shape_in, raw_bytes) in raw_states.items():
            target_layer = session.layers[idx]
            if shape_in != target_layer.shape:
                raise SnapshotError(
                    f"Snapshot layer memory.{idx} shape {shape_in} does not match "
                    f"session shape {target_layer.shape}"
                )
            if len(raw_bytes) != target_layer.nbytes:
                raise SnapshotError(
                    f"Snapshot layer memory.{idx} byte length {len(raw_bytes)} does not match "
                    f"session nbytes {target_layer.nbytes}"
                )

        # Commit validated layers into session.
        for idx, layer_state in session.layers.items():
            if idx in raw_states:
                _, raw_bytes = raw_states[idx]
                layer_state.load_from_fp32_bytes(raw_bytes, check_finite=False)
            else:
                layer_state.reset()

        session.has_written = True
        session.epoch += 1
        session.updated_at = time.time()
        return metadata
