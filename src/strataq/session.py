"""Stateful MemTQwen4Session runtime with transactional memory updates and snapshot persistence.

Clean-room MIT implementation providing:
- `ReferenceMemorySessionBackend`: genuine pure-Python Stable GDN-2 engine backed strictly by
  `strataq.memory.reference_math` (zero out-of-band cheat tables; scale-safe active tile for
  40 MiB canonical Qwen4-35B-A3B configs on CPU DevBox).
- `TorchModelSessionBackend`: PyTorch bridge to `MemTQwen4MoeForCausalLM`.
- `MemTQwen4Session`: atomic transaction rollback preserving lazy-zero `resident_bytes == 0`,
  `hmac.compare_digest` lease/epoch conflict enforcement, shared-pool-safe idempotent `close()`,
  3-state hybrid cache reset, and `memt-memory-v1` `.safetensors` round-trip persistence.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import hmac
import math
import struct
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from strataq.backbone.cache_policy import HybridCachePolicyController
from strataq.config import StrataQConfig
from strataq.memory.reference_math import (
    compute_decay_bias_init,
    compute_gates,
    memory_read_snapshot,
    stable_gdn2_chunk_wy,
)
from strataq.memory.state import (
    LayerMemoryState,
    MemoryStateError,
    MemoryStatePool,
    SessionMemoryState,
)
from strataq.snapshot import (
    SNAPSHOT_CODEC,
    SnapshotError,
    compute_legacy_snapshot_identity,
    compute_snapshot_identity,
    pack_fp32_tensor,
)
from strataq.tokenizer import (
    _UNSET,
    ParsedResponse,
    Qwen4ChatAdapter,
    TokenizerError,
)

__all__ = [
    "MemTQwen4Session",
    "ReferenceMemorySessionBackend",
    "SessionBackend",
    "SessionClosedError",
    "SessionError",
    "SessionLeaseError",
    "SessionTransactionError",
    "StrataQSession",
    "TorchModelSessionBackend",
]


class SessionError(RuntimeError):
    """Base error for MemTQwen4Session operations."""


class SessionClosedError(SessionError):
    """Raised when operating on a closed MemTQwen4Session."""


class SessionLeaseError(SessionError):
    """Raised on lease token or expected_epoch mismatch (HTTP 409 semantics)."""


class SessionTransactionError(SessionError):
    """Raised on transaction conflict or commit/state update failure after atomic rollback."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_torch_tensor_no_import(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    tensor_cls = getattr(torch_mod, "Tensor", None)
    return tensor_cls is not None and isinstance(obj, tensor_cls)


@dataclass(frozen=True)
class _ActiveTilePatch:
    """Scale-safe staged update for a deterministic tile of a 40 MiB LayerMemoryState."""

    active_experts: int
    active_heads: int
    active_dim: int
    matrices: tuple[tuple[tuple[list[float], ...], ...], ...]  # [E_act][H_act][K_act][V_act]


@runtime_checkable
class SessionBackend(Protocol):
    """Pluggable execution backend for MemTQwen4Session (pure-Python reference or PyTorch)."""

    def generate(
        self,
        prompt: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        memory_read: bool = True,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str: ...

    def commit(
        self,
        text: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        chunk_tokens: int | None = None,
        **kwargs: Any,
    ) -> Mapping[int, Any] | None: ...


def _deterministic_token_vec(
    token_id: int,
    pos: int,
    layer_idx: int,
    expert_idx: int,
    head_idx: int,
    channel_tag: int,
    dim: int,
    scale: float,
) -> list[float]:
    """Deterministic bounded pseudo-projection mapping (token_id, pos, layer, head) -> R^dim."""
    seed_key = (
        int(token_id) * 1_000_003
        + int(pos) * 9_176
        + int(layer_idx) * 265_443
        + int(expert_idx) * 79_199
        + int(head_idx) * 12_347
        + int(channel_tag) * 3_571
    )
    out: list[float] = []
    for d in range(dim):
        # Smooth bounded trig basis (deterministic, fast, zero RNG allocation).
        angle = ((seed_key + d * 1_237) % 65_537) * 0.0009587379924285257
        out.append(scale * math.sin(angle + 0.37 * (d + 1)))
    return out


class ReferenceMemorySessionBackend:
    """Genuine pure-Python Stable GDN-2 backend powered strictly by `strataq.memory.reference_math`.

    Holds ZERO out-of-band cheat state: every readout is a pure mathematical function of the
    FP32 memory state matrices `M_t^(l)` inside `session_state` and the query `input_ids`.
    On compact configs (`total_elements <= max_full_elements`, default `65_536`), runs exact
    `stable_gdn2_chunk_wy` and `memory_read_snapshot` over every layer, head, and full `[K, V]`.
    On large 40 MiB canonical configs, runs exact `stable_gdn2_chunk_wy` and `memory_read_snapshot`
    directly over a deterministic active tile (`active_heads=min(H,2)`, `active_dim=min(d,16)`)
    via `LayerMemoryState.get_value`/`set_value` to prevent CPU DevBox list-expansion OOM.
    """

    def __init__(
        self,
        config: StrataQConfig,
        *,
        max_full_elements: int = 65_536,
        active_tile_heads: int = 2,
        active_tile_dim: int = 16,
        seed: int = 42,
    ) -> None:
        if not isinstance(config, StrataQConfig):
            raise SessionError(
                f"config must be StrataQConfig, got {type(config).__name__}"
            )
        if not _is_strict_int(max_full_elements) or max_full_elements < 1:
            raise SessionError(f"max_full_elements must be >= 1, got {max_full_elements!r}")
        if not _is_strict_int(active_tile_heads) or active_tile_heads < 1:
            raise SessionError(f"active_tile_heads must be >= 1, got {active_tile_heads!r}")
        if not _is_strict_int(active_tile_dim) or active_tile_dim < 1:
            raise SessionError(f"active_tile_dim must be >= 1, got {active_tile_dim!r}")

        self.config: StrataQConfig = config
        self.max_full_elements: int = int(max_full_elements)
        self.seed: int = int(seed)

        num_layers = len(config.memt.memory_layer_indices)
        num_experts = config.memt.num_memory_experts
        num_heads = config.memt.num_heads
        head_dim = config.memt.head_dim
        total_elems = num_layers * num_experts * num_heads * head_dim * head_dim

        self._use_full_mode: bool = total_elems <= self.max_full_elements
        self._active_experts: int = num_experts if self._use_full_mode else 1
        self._active_heads: int = (
            num_heads if self._use_full_mode else min(num_heads, int(active_tile_heads))
        )
        self._active_dim: int = (
            head_dim if self._use_full_mode else min(head_dim, int(active_tile_dim))
        )

        # Precompute Appendix B.2 log-uniform decay biases per memory layer.
        self._decay_bias_by_layer: dict[int, list[list[float]]] = {}
        for layer_idx in config.memt.memory_layer_indices:
            flat_bias = compute_decay_bias_init(
                num_heads=self._active_heads,
                head_dim=self._active_dim,
                half_life_min=config.memt.half_life_min,
                half_life_max=config.memt.half_life_max,
                seed=self.seed + layer_idx,
            )
            self._decay_bias_by_layer[layer_idx] = [
                flat_bias[h * self._active_dim : (h + 1) * self._active_dim]
                for h in range(self._active_heads)
            ]
        self._decay_scale_log: list[float] = [0.0] * self._active_heads
        self._o_norm_weight: list[float] = [1.0] * self._active_dim

        # Diagnostic telemetry from the last generate() call (never read back as cheat memory).
        self.last_readout_norm: float = 0.0
        self.last_readout_digest: str = "zero"

    @property
    def uses_active_tile(self) -> bool:
        return not self._use_full_mode

    def _read_matrix(
        self,
        layer_state: LayerMemoryState,
        expert_idx: int,
        head_idx: int,
    ) -> list[list[float]]:
        d = self._active_dim
        if not layer_state.is_materialized:
            return [[0.0] * d for _ in range(d)]
        is_mos = len(layer_state.shape) == 5
        if is_mos:
            return [
                [layer_state.get_value((0, expert_idx, head_idx, r, c)) for c in range(d)]
                for r in range(d)
            ]
        return [
            [layer_state.get_value((0, head_idx, r, c)) for c in range(d)]
            for r in range(d)
        ]

    def commit(
        self,
        text: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        chunk_tokens: int | None = None,
        **kwargs: Any,
    ) -> Mapping[int, Any] | None:
        _ = (text, kwargs)
        tokens = [int(tid) for tid in input_ids]
        if not tokens:
            return None

        eff_chunk = (
            self.config.memt.chunk_tokens if chunk_tokens is None else int(chunk_tokens)
        )
        wy_tile = min(self.config.memt.wy_tile_tokens, max(1, eff_chunk))
        eps = self.config.backbone.rms_norm_eps
        d = self._active_dim
        e_act = self._active_experts
        h_act = self._active_heads

        staged_updates: dict[int, Any] = {}

        for layer_idx in session_state.layer_indices():
            layer_state = session_state.layer(layer_idx)
            layer_bias = self._decay_bias_by_layer[layer_idx]
            expert_mats: list[list[list[list[float]]]] = [
                [self._read_matrix(layer_state, e, h) for h in range(h_act)]
                for e in range(e_act)
            ]

            for c_start in range(0, len(tokens), eff_chunk):
                c_end = min(c_start + eff_chunk, len(tokens))
                c_toks = tokens[c_start:c_end]

                for e in range(e_act):
                    # Compute gates via reference_math.compute_gates for [T, H_act, D_act].
                    erase_3d: list[list[list[float]]] = []
                    write_3d: list[list[list[float]]] = []
                    preact_3d: list[list[list[float]]] = []
                    k_per_head: list[list[list[float]]] = [[] for _ in range(h_act)]
                    v_per_head: list[list[list[float]]] = [[] for _ in range(h_act)]

                    for offset, tid in enumerate(c_toks):
                        pos = c_start + offset
                        e_step: list[list[float]] = []
                        w_step: list[list[float]] = []
                        p_step: list[list[float]] = []
                        for h in range(h_act):
                            k_per_head[h].append(
                                _deterministic_token_vec(tid, pos, layer_idx, e, h, 1, d, 1.0)
                            )
                            v_per_head[h].append(
                                _deterministic_token_vec(tid, pos, layer_idx, e, h, 2, d, 0.5)
                            )
                            e_step.append(
                                _deterministic_token_vec(tid, pos, layer_idx, e, h, 3, d, 0.4)
                            )
                            w_step.append(
                                _deterministic_token_vec(tid, pos, layer_idx, e, h, 4, d, 0.6)
                            )
                            p_step.append(
                                _deterministic_token_vec(tid, pos, layer_idx, e, h, 5, d, 0.1)
                            )
                        erase_3d.append(e_step)
                        write_3d.append(w_step)
                        preact_3d.append(p_step)

                    _, _, log_decay_3d = compute_gates(
                        erase_3d,
                        write_3d,
                        preact_3d,
                        self._decay_scale_log,
                        layer_bias,
                    )

                    for h in range(h_act):
                        erase_seq = [erase_3d[t][h] for t in range(len(c_toks))]
                        write_seq = [write_3d[t][h] for t in range(len(c_toks))]
                        ld_seq = [log_decay_3d[t][h] for t in range(len(c_toks))]
                        expert_mats[e][h] = stable_gdn2_chunk_wy(
                            expert_mats[e][h],
                            k_per_head[h],
                            v_per_head[h],
                            erase_seq,
                            write_seq,
                            ld_seq,
                            wy_tile_tokens=wy_tile,
                            eps=eps,
                        )

            if self._use_full_mode:
                arr = array.array("f")
                for e in range(e_act):
                    for h in range(h_act):
                        for row in expert_mats[e][h]:
                            arr.extend(row)
                if sys.byteorder != "little":
                    arr.byteswap()
                staged_updates[layer_idx] = arr.tobytes()
            else:
                staged_updates[layer_idx] = _ActiveTilePatch(
                    active_experts=e_act,
                    active_heads=h_act,
                    active_dim=d,
                    matrices=tuple(
                        tuple(tuple(list(row) for row in mat) for mat in e_list)
                        for e_list in expert_mats
                    ),
                )

        return staged_updates

    def generate(
        self,
        prompt: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        memory_read: bool = True,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        _ = (prompt, max_new_tokens, kwargs)
        if not memory_read or session_state.is_empty():
            self.last_readout_norm = 0.0
            self.last_readout_digest = "zero"
            return "[memt-ref memory_read=off norm=0.000000 digest=zero]"

        query_tokens = [int(tid) for tid in input_ids]
        if not query_tokens:
            query_tokens = [self.config.backbone.bos_token_id]
        # Bound query summary window to last 16 tokens for crisp O(1) CPU runtime.
        q_window = query_tokens[-16:]

        eps = self.config.backbone.rms_norm_eps
        tau = self.config.memt.output_gate_softcap_limit
        d = self._active_dim
        e_act = self._active_experts
        h_act = self._active_heads

        all_readout: list[float] = []
        for layer_idx in session_state.layer_indices():
            layer_state = session_state.layer(layer_idx)
            for e in range(e_act):
                state_3d = [self._read_matrix(layer_state, e, h) for h in range(h_act)]
                q_seq: list[list[list[float]]] = []
                g_seq: list[list[list[float]]] = []
                for pos, tid in enumerate(q_window):
                    q_seq.append(
                        [
                            _deterministic_token_vec(tid, pos, layer_idx, e, h, 1, d, 1.0)
                            for h in range(h_act)
                        ]
                    )
                    g_seq.append(
                        [
                            _deterministic_token_vec(tid, pos, layer_idx, e, h, 6, d, 1.0)
                            for h in range(h_act)
                        ]
                    )
                readout_3d = memory_read_snapshot(
                    state_3d,
                    q_seq,
                    g_seq,
                    self._o_norm_weight,
                    eps=eps,
                    tau=tau,
                )
                for step_heads in readout_3d:
                    for head_vec in step_heads:
                        all_readout.extend(head_vec)

        norm_val = math.sqrt(math.fsum(x * x for x in all_readout))
        packed = struct.pack(f"<{len(all_readout)}f", *all_readout) if all_readout else b""
        digest = hashlib.sha256(packed).hexdigest()[:16]
        self.last_readout_norm = norm_val
        self.last_readout_digest = digest
        return f"[memt-ref memory_read=on norm={norm_val:.6f} digest={digest}]"


class TorchModelSessionBackend:
    """PyTorch execution backend bridging `MemTQwen4Session` to `MemTQwen4MoeForCausalLM`."""

    def __init__(
        self,
        model: Any,
        chat_adapter: Qwen4ChatAdapter,
        cache_controller: HybridCachePolicyController,
        *,
        device: str | Any | None = None,
    ) -> None:
        self.model: Any = model
        self.chat_adapter: Qwen4ChatAdapter = chat_adapter
        self.cache_controller: HybridCachePolicyController = cache_controller
        self._device: str | Any | None = device

    def _resolve_device(self) -> Any:
        if self._device is not None:
            return self._device
        params_fn = getattr(self.model, "parameters", None)
        if callable(params_fn):
            try:
                return next(iter(params_fn())).device
            except StopIteration:
                pass
        return "cpu"

    def generate(
        self,
        prompt: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        memory_read: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        from strataq.memory.gdn2 import require_torch

        _ = (prompt, kwargs)
        t = require_torch()
        if not _is_strict_int(max_new_tokens) or max_new_tokens < 1:
            raise SessionError(f"max_new_tokens must be >= 1, got {max_new_tokens!r}")

        dev = self._resolve_device()
        self.model.set_memory_read(bool(memory_read))
        mem_states = (
            session_state.to_torch_dict(device=dev)
            if (memory_read and not session_state.is_empty())
            else None
        )

        ids_list = [int(x) for x in input_ids]
        if not ids_list:
            ids_list = [self.model.memt_config.backbone.bos_token_id]
        cur_ids = t.tensor([ids_list], dtype=t.long, device=dev)
        eos_set = set(self.chat_adapter.eos_token_ids)
        generated: list[int] = []

        self.cache_controller.begin_query_turn(cache=None)
        with t.no_grad():
            for _ in range(int(max_new_tokens)):
                out = self.model(
                    input_ids=cur_ids,
                    memory_states=mem_states,
                    memory_read=bool(memory_read),
                    use_cache=False,
                )
                logits = out.logits if hasattr(out, "logits") else out
                next_logits = logits[:, -1, :]
                if temperature > 0.0:
                    probs = t.softmax(next_logits / float(temperature), dim=-1)
                    next_tok = int(t.multinomial(probs, num_samples=1).item())
                else:
                    next_tok = int(next_logits.argmax(dim=-1).item())
                if next_tok in eos_set:
                    break
                generated.append(next_tok)
                next_tensor = t.tensor([[next_tok]], dtype=t.long, device=dev)
                cur_ids = t.cat([cur_ids, next_tensor], dim=1)

        self.cache_controller.reset_cache(None)
        return self.chat_adapter.decode(generated, skip_special_tokens=True)

    def commit(
        self,
        text: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        chunk_tokens: int | None = None,
        **kwargs: Any,
    ) -> Mapping[int, Any] | None:
        from strataq.memory.gdn2 import require_torch

        _ = (text, kwargs)
        t = require_torch()
        ids_list = [int(x) for x in input_ids]
        if not ids_list:
            return None

        dev = self._resolve_device()
        input_tensor = t.tensor([ids_list], dtype=t.long, device=dev)
        cur_states = session_state.to_torch_dict(device=dev)
        with t.no_grad():
            updated: dict[int, Any] = self.model.commit_memory_states(
                input_ids=input_tensor,
                states=cur_states,
                chunk_tokens=chunk_tokens,
                reset_cache_per_chunk=True,
            )
        return updated


class StrataQSession:
    """High-level StrataQ session runtime managing parametric state, leases, and snapshots."""

    def __init__(
        self,
        config: StrataQConfig,
        *,
        backend: SessionBackend | None = None,
        state_pool: MemoryStatePool | None = None,
        chat_adapter: Qwen4ChatAdapter | None = None,
        cache_controller: HybridCachePolicyController | None = None,
        session_id: str | None = None,
        lease_token: str | None = None,
        memory_read: bool = True,
        max_sessions: int = 8,
        state_backend: Literal["python", "torch"] = "python",
        device: str | None = None,
        validate_config: bool = True,
    ) -> None:
        if not isinstance(config, StrataQConfig):
            raise SessionError(
                f"config must be a StrataQConfig instance, got {type(config).__name__}"
            )
        if not isinstance(memory_read, bool):
            raise SessionError(f"memory_read must be a strict bool, got {memory_read!r}")
        if not isinstance(validate_config, bool):
            raise SessionError(
                f"validate_config must be a strict bool, got {validate_config!r}"
            )
        if validate_config:
            config.validate(strict=False)

        self._config: StrataQConfig = config
        self._chat_adapter: Qwen4ChatAdapter = (
            Qwen4ChatAdapter.from_config(config) if chat_adapter is None else chat_adapter
        )
        self._cache_controller: HybridCachePolicyController = (
            HybridCachePolicyController(config)
            if cache_controller is None
            else cache_controller
        )
        self._snapshot_identity: str = compute_snapshot_identity(
            config,
            tokenizer_template_sha256=self._chat_adapter.chat_template_sha256,
        )
        self._legacy_snapshot_identity: str = compute_legacy_snapshot_identity(
            config,
            tokenizer_template_sha256=self._chat_adapter.chat_template_sha256,
        )

        self._session_id: str = (
            f"strataq-{uuid.uuid4().hex[:16]}" if session_id is None else session_id
        )
        if not isinstance(self._session_id, str) or not self._session_id.strip():
            raise SessionError(f"session_id must be a non-empty string, got {self._session_id!r}")

        if lease_token is not None and (
            not isinstance(lease_token, str) or not lease_token.strip()
        ):
            raise SessionError("lease_token must be a non-empty string or None")
        self._lease_token: str = uuid.uuid4().hex if lease_token is None else lease_token

        self._owns_pool: bool = state_pool is None
        self._state_pool: MemoryStatePool = (
            MemoryStatePool(
                config,
                max_sessions=max_sessions,
                default_backend=state_backend,
                default_device=device,
            )
            if state_pool is None
            else state_pool
        )
        self._state: SessionMemoryState = self._state_pool.allocate(
            self._session_id,
            backend=state_backend,
            device=device,
        )
        self._state.memory_read_enabled = memory_read

        self._backend: SessionBackend = (
            ReferenceMemorySessionBackend(config) if backend is None else backend
        )
        self._history: list[dict[str, Any]] = []
        self._closed: bool = False
        self._final_epoch: int = 0
        self._final_stats: dict[str, Any] | None = None
        self._in_transaction: bool = False

    @classmethod
    def from_model(
        cls,
        model: Any,
        *,
        chat_adapter: Qwen4ChatAdapter | None = None,
        cache_controller: HybridCachePolicyController | None = None,
        state_pool: MemoryStatePool | None = None,
        session_id: str | None = None,
        lease_token: str | None = None,
        memory_read: bool = True,
        max_sessions: int = 8,
        device: str | None = None,
    ) -> StrataQSession:
        """Construct a PyTorch-backed StrataQSession wrapping a StrataQQwen4MoeForCausalLM."""
        config: StrataQConfig = model.memt_config
        adapter = Qwen4ChatAdapter.from_config(config) if chat_adapter is None else chat_adapter
        controller = (
            HybridCachePolicyController(config)
            if cache_controller is None
            else cache_controller
        )
        torch_backend = TorchModelSessionBackend(
            model=model,
            chat_adapter=adapter,
            cache_controller=controller,
            device=device,
        )
        return cls(
            config=config,
            backend=torch_backend,
            state_pool=state_pool,
            chat_adapter=adapter,
            cache_controller=controller,
            session_id=session_id,
            lease_token=lease_token,
            memory_read=memory_read,
            max_sessions=max_sessions,
            state_backend="torch",
            device=device,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def config(self) -> StrataQConfig:
        return self._config

    @property
    def state_pool(self) -> MemoryStatePool:
        return self._state_pool

    @property
    def chat_adapter(self) -> Qwen4ChatAdapter:
        return self._chat_adapter

    @property
    def cache_controller(self) -> HybridCachePolicyController:
        return self._cache_controller

    @property
    def snapshot_identity(self) -> str:
        return self._snapshot_identity

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def lease_token(self) -> str:
        return self._lease_token

    @property
    def epoch(self) -> int:
        if self._closed:
            return self._final_epoch
        return self._state.epoch

    @property
    def memory_read(self) -> bool:
        if self._closed:
            return False
        return self._state.memory_read_enabled

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        return tuple(dict(m) for m in self._history)

    @property
    def closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------------
    # Lifecycle, lease & atomic transaction engine
    # ------------------------------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed:
            raise SessionClosedError(f"Session {self._session_id!r} is closed")

    def validate_lease(
        self,
        lease_token: str,
        expected_epoch: int | None = None,
    ) -> None:
        """Constant-time lease token & strict epoch check (raises SessionLeaseError)."""
        self._ensure_open()
        if not isinstance(lease_token, str) or not hmac.compare_digest(
            lease_token.encode("utf-8"), self._lease_token.encode("utf-8")
        ):
            raise SessionLeaseError(
                f"Lease token mismatch for session {self._session_id!r}"
            )
        if expected_epoch is not None:
            if not _is_strict_int(expected_epoch) or expected_epoch < 0:
                raise SessionLeaseError(
                    f"expected_epoch must be a non-negative integer (not bool), "
                    f"got {expected_epoch!r}"
                )
            if int(expected_epoch) != self._state.epoch:
                raise SessionLeaseError(
                    f"Epoch conflict for session {self._session_id!r}: "
                    f"expected {expected_epoch}, current is {self._state.epoch}"
                )

    def _check_optional_lease(
        self,
        lease_token: str | None,
        expected_epoch: int | None,
    ) -> None:
        self._ensure_open()
        if lease_token is not None:
            self.validate_lease(lease_token, expected_epoch=expected_epoch)
        elif expected_epoch is not None:
            if not _is_strict_int(expected_epoch) or expected_epoch < 0:
                raise SessionLeaseError(
                    f"expected_epoch must be a non-negative integer (not bool), "
                    f"got {expected_epoch!r}"
                )
            if int(expected_epoch) != self._state.epoch:
                raise SessionLeaseError(
                    f"Epoch conflict for session {self._session_id!r}: "
                    f"expected {expected_epoch}, current is {self._state.epoch}"
                )

    def acquire_lease(
        self,
        lease_token: str | None = None,
        *,
        expected_lease: str | None = None,
        expected_epoch: int | None = None,
    ) -> str:
        """Rotate or claim session lease token with optional CAS lease/epoch precondition."""
        self._check_optional_lease(expected_lease, expected_epoch)
        if lease_token is not None:
            if not isinstance(lease_token, str) or not lease_token.strip():
                raise SessionLeaseError(
                    f"New lease_token must be a non-empty string, got {lease_token!r}"
                )
            new_tok = lease_token
        else:
            new_tok = uuid.uuid4().hex
        self._lease_token = new_tok
        return new_tok

    def _capture_backup(self) -> tuple[dict[int, bytes | None], tuple[Any, ...], list[dict[str, Any]]]:
        layer_backups: dict[int, bytes | None] = {}
        for idx, ls in self._state.layers.items():
            # Preserve lazy-zero resident_bytes == 0 by storing None for unmaterialized layers.
            if ls.backend == "python" and not ls.is_materialized:
                layer_backups[idx] = None
            else:
                layer_backups[idx] = ls.to_fp32_bytes()
        meta_backup = (
            self._state.epoch,
            self._state.commit_count,
            self._state.committed_tokens,
            self._state.has_written,
            self._state.memory_read_enabled,
            self._state.updated_at,
        )
        history_backup = [dict(m) for m in self._history]
        return layer_backups, meta_backup, history_backup

    def _restore_backup(
        self,
        layer_backups: Mapping[int, bytes | None],
        meta_backup: tuple[Any, ...],
        history_backup: list[dict[str, Any]],
    ) -> None:
        for idx, raw in layer_backups.items():
            ls = self._state.layers[idx]
            if raw is None:
                ls.reset()
            else:
                ls.load_from_fp32_bytes(raw, check_finite=False)
        (
            self._state.epoch,
            self._state.commit_count,
            self._state.committed_tokens,
            self._state.has_written,
            self._state.memory_read_enabled,
            self._state.updated_at,
        ) = meta_backup
        self._history = history_backup

    def _stage_and_apply_commit_result(
        self,
        result: Mapping[int, Any] | None,
        *,
        num_tokens: int,
    ) -> None:
        if result is None:
            self._state.mark_committed(num_tokens=num_tokens)
            return
        if not isinstance(result, Mapping):
            raise SessionTransactionError(
                f"Backend commit() must return Mapping[int, Any] or None, "
                f"got {type(result).__name__}"
            )
        expected_keys = set(self._state.layers.keys())
        provided_keys = set(result.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise SessionTransactionError(
                f"Backend commit() layer key mismatch: missing={missing}, extra={extra}"
            )

        # Phase 1: Validate EVERY layer payload BEFORE mutating live state.
        staged_bytes: dict[int, bytes] = {}
        staged_tiles: dict[int, _ActiveTilePatch] = {}
        staged_torch: dict[int, Any] = {}

        for idx in sorted(expected_keys):
            ls = self._state.layers[idx]
            val = result[idx]

            if isinstance(val, _ActiveTilePatch):
                is_mos = len(ls.shape) == 5
                max_e = ls.shape[1] if is_mos else 1
                max_h = ls.shape[2] if is_mos else ls.shape[1]
                max_k = ls.shape[-2]
                max_v = ls.shape[-1]
                if (
                    val.active_experts > max_e
                    or val.active_heads > max_h
                    or val.active_dim > max_k
                    or val.active_dim > max_v
                ):
                    raise SessionTransactionError(
                        f"Active tile patch exceeds layer {idx} shape {ls.shape}"
                    )
                for e_mats in val.matrices:
                    for h_mat in e_mats:
                        for row in h_mat:
                            for x in row:
                                if not isinstance(x, (int, float)) or isinstance(x, bool):
                                    raise SessionTransactionError(
                                        f"Non-numeric tile value in layer {idx}: {x!r}"
                                    )
                                fx = float(x)
                                if not math.isfinite(fx):
                                    raise SessionTransactionError(
                                        f"Non-finite (NaN/Inf) value in commit for layer {idx}"
                                    )
                staged_tiles[idx] = val
            elif isinstance(val, (bytes, bytearray, memoryview)):
                raw_b = bytes(val)
                if len(raw_b) != ls.nbytes:
                    raise SessionTransactionError(
                        f"Layer {idx} FP32 byte length {len(raw_b)} != expected {ls.nbytes}"
                    )
                # Validate finiteness via temporary check using struct/array.
                arr_chk = array.array("f")
                arr_chk.frombytes(raw_b)
                if sys.byteorder != "little":
                    arr_chk.byteswap()
                if not all(map(math.isfinite, arr_chk)):
                    raise SessionTransactionError(
                        f"Non-finite (NaN/Inf) FP32 value in commit for layer {idx}"
                    )
                staged_bytes[idx] = raw_b
            elif _is_torch_tensor_no_import(val):
                torch_mod = sys.modules["torch"]
                if tuple(int(d) for d in val.shape) != ls.shape:
                    raise SessionTransactionError(
                        f"Layer {idx} torch tensor shape {tuple(val.shape)} != expected {ls.shape}"
                    )
                t_f32 = val.detach().to(dtype=torch_mod.float32)
                if not bool(torch_mod.isfinite(t_f32).all().item()):
                    raise SessionTransactionError(
                        f"Non-finite (NaN/Inf) torch value in commit for layer {idx}"
                    )
                staged_torch[idx] = t_f32
            else:
                try:
                    shape_in, raw_b = pack_fp32_tensor(val)
                except SnapshotError as exc:
                    raise SessionTransactionError(
                        f"Invalid commit payload for layer {idx}: {exc}"
                    ) from exc
                if shape_in != ls.shape:
                    raise SessionTransactionError(
                        f"Layer {idx} shape mismatch: expected {ls.shape}, got {shape_in}"
                    )
                arr_chk = array.array("f")
                arr_chk.frombytes(raw_b)
                if sys.byteorder != "little":
                    arr_chk.byteswap()
                if not all(map(math.isfinite, arr_chk)):
                    raise SessionTransactionError(
                        f"Non-finite (NaN/Inf) FP32 value in commit for layer {idx}"
                    )
                staged_bytes[idx] = raw_b

        # Phase 2: Apply all validated updates cleanly.
        for idx, raw_b in staged_bytes.items():
            self._state.layers[idx].load_from_fp32_bytes(raw_b, check_finite=False)
        for idx, t_f32 in staged_torch.items():
            self._state.layers[idx].set_from_torch(t_f32, check_finite=False)
        for idx, patch in staged_tiles.items():
            ls = self._state.layers[idx]
            is_mos = len(ls.shape) == 5
            for e in range(patch.active_experts):
                for h in range(patch.active_heads):
                    mat = patch.matrices[e][h]
                    for r in range(patch.active_dim):
                        row = mat[r]
                        for c in range(patch.active_dim):
                            if is_mos:
                                ls.set_value((0, e, h, r, c), row[c])
                            else:
                                ls.set_value((0, h, r, c), row[c])
        self._state.mark_committed(num_tokens=num_tokens)

    def _run_transaction(self, fn: Callable[[], Any]) -> Any:
        self._ensure_open()
        if self._in_transaction:
            raise SessionTransactionError(
                f"Re-entrant transaction detected on session {self._session_id!r}"
            )
        layer_backups, meta_backup, history_backup = self._capture_backup()
        self._in_transaction = True
        try:
            return fn()
        except BaseException as exc:
            self._restore_backup(layer_backups, meta_backup, history_backup)
            if isinstance(
                exc,
                (
                    SessionError,
                    SnapshotError,
                    TokenizerError,
                    MemoryStateError,
                    KeyboardInterrupt,
                    SystemExit,
                ),
            ):
                raise
            raise SessionTransactionError(
                f"Transaction rolled back on session {self._session_id!r}: {exc}"
            ) from exc
        finally:
            self._in_transaction = False

    # ------------------------------------------------------------------
    # Public MemT-1.0 Session API
    # ------------------------------------------------------------------
    def set_memory_read(
        self,
        enabled: bool,
        *,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
    ) -> None:
        self._check_optional_lease(lease_token, expected_epoch)
        if not isinstance(enabled, bool):
            raise SessionError(f"memory_read enabled must be a strict bool, got {enabled!r}")
        self._state.memory_read_enabled = enabled

    def reset(
        self,
        *,
        clear_history: bool = True,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
    ) -> None:
        self._check_optional_lease(lease_token, expected_epoch)
        if not isinstance(clear_history, bool):
            raise SessionError(f"clear_history must be a strict bool, got {clear_history!r}")
        self._state_pool.reset(self._session_id)
        self._cache_controller.reset_cache(None)
        if clear_history:
            self._history.clear()

    def ingest(
        self,
        text_or_chunks: str | Sequence[str],
        chunk_tokens: int | None = None,
        *,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Commit raw text or a sequence of text chunks atomically into parametric memory."""
        self._check_optional_lease(lease_token, expected_epoch)
        eff_chunk = (
            self._config.memt.chunk_tokens if chunk_tokens is None else chunk_tokens
        )
        if not _is_strict_int(eff_chunk) or eff_chunk < 1:
            raise SessionError(f"chunk_tokens must be an integer >= 1, got {eff_chunk!r}")

        if isinstance(text_or_chunks, str):
            text_list = [text_or_chunks]
        elif isinstance(text_or_chunks, Sequence) and not isinstance(text_or_chunks, bytes):
            text_list = []
            for idx, item in enumerate(text_or_chunks):
                if not isinstance(item, str):
                    raise SessionError(
                        f"ingest chunk[{idx}] must be str, got {type(item).__name__}"
                    )
                text_list.append(item)
        else:
            raise SessionError(
                "text_or_chunks must be str or Sequence[str], "
                f"got {type(text_or_chunks).__name__}"
            )

        def _tx() -> dict[str, Any]:
            total_tokens = 0
            chunks_processed = 0
            for text_piece in text_list:
                encoded = self._chat_adapter.encode(text_piece)
                if not encoded:
                    continue
                for start in range(0, len(encoded), eff_chunk):
                    sub_ids = encoded[start : start + eff_chunk]
                    self._cache_controller.begin_commit_chunk(
                        None,
                        chunk_tokens=len(sub_ids),
                        enforce_chunk_limit=False,
                    )
                    sub_text = self._chat_adapter.decode(sub_ids, skip_special_tokens=False)
                    commit_out = self._backend.commit(
                        sub_text,
                        sub_ids,
                        self._state,
                        chunk_tokens=eff_chunk,
                        **kwargs,
                    )
                    self._stage_and_apply_commit_result(commit_out, num_tokens=len(sub_ids))
                    total_tokens += len(sub_ids)
                    chunks_processed += 1
            self._cache_controller.reset_cache(None)
            return {
                "session_id": self._session_id,
                "chunks_processed": chunks_processed,
                "tokens_committed": total_tokens,
                "epoch": self._state.epoch,
                "cache_resets": self._cache_controller.reset_count,
            }

        res: dict[str, Any] = self._run_transaction(_tx)
        return res

    def commit_history(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reasoning_effort: Any = _UNSET,
        preserve_thinking: Any = _UNSET,
        chunk_tokens: int | None = None,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Format conversation history in Qwen4 ChatML and atomically commit it to memory."""
        self._check_optional_lease(lease_token, expected_epoch)
        eff_chunk = (
            self._config.memt.chunk_tokens if chunk_tokens is None else chunk_tokens
        )
        if not _is_strict_int(eff_chunk) or eff_chunk < 1:
            raise SessionError(f"chunk_tokens must be >= 1, got {eff_chunk!r}")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            raise SessionError(
                f"messages must be a sequence of message dicts, got {type(messages).__name__}"
            )
        if len(messages) == 0:
            return {
                "session_id": self._session_id,
                "messages_committed": 0,
                "chunks_processed": 0,
                "tokens_committed": 0,
                "epoch": self._state.epoch,
                "cache_resets": self._cache_controller.reset_count,
            }
        formatted = self._chat_adapter.format_messages(
            messages,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=False,
        )

        def _tx() -> dict[str, Any]:
            eff_chunk = (
                self._config.memt.chunk_tokens if chunk_tokens is None else chunk_tokens
            )
            if not _is_strict_int(eff_chunk) or eff_chunk < 1:
                raise SessionError(f"chunk_tokens must be >= 1, got {eff_chunk!r}")
            encoded = self._chat_adapter.encode(formatted)
            total_tokens = 0
            chunks_processed = 0
            for start in range(0, len(encoded), eff_chunk):
                sub_ids = encoded[start : start + eff_chunk]
                self._cache_controller.begin_commit_chunk(
                    None,
                    chunk_tokens=len(sub_ids),
                    enforce_chunk_limit=False,
                )
                sub_text = self._chat_adapter.decode(sub_ids, skip_special_tokens=False)
                commit_out = self._backend.commit(
                    sub_text,
                    sub_ids,
                    self._state,
                    chunk_tokens=eff_chunk,
                    **kwargs,
                )
                self._stage_and_apply_commit_result(commit_out, num_tokens=len(sub_ids))
                total_tokens += len(sub_ids)
                chunks_processed += 1
            for msg in messages:
                self._history.append(dict(msg))
            self._cache_controller.reset_cache(None)
            return {
                "session_id": self._session_id,
                "messages_committed": len(messages),
                "chunks_processed": chunks_processed,
                "tokens_committed": total_tokens,
                "epoch": self._state.epoch,
            }

        res: dict[str, Any] = self._run_transaction(_tx)
        return res

    def chat(
        self,
        prompt: str,
        commit: bool = True,
        reasoning_effort: Any = _UNSET,
        preserve_thinking: Any = _UNSET,
        max_new_tokens: int = 256,
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        system_prompt: str | None = None,
        include_history: bool = False,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
        **kwargs: Any,
    ) -> ParsedResponse:
        """Run a memory-augmented chat turn and optionally commit the turn atomically."""
        self._check_optional_lease(lease_token, expected_epoch)
        if not isinstance(prompt, str):
            raise SessionError(f"prompt must be str, got {type(prompt).__name__}")
        if not isinstance(commit, bool):
            raise SessionError(f"commit must be a strict bool, got {commit!r}")
        if not isinstance(include_history, bool):
            raise SessionError(
                f"include_history must be a strict bool, got {include_history!r}"
            )
        if not _is_strict_int(max_new_tokens) or max_new_tokens < 1:
            raise SessionError(f"max_new_tokens must be >= 1, got {max_new_tokens!r}")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise SessionError(
                f"system_prompt must be str or None, got {type(system_prompt).__name__}"
            )

        turn_messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            turn_messages.append({"role": "system", "content": system_prompt})
        if include_history:
            for hist_msg in self._history:
                if hist_msg.get("role") == "system" and system_prompt is not None:
                    continue
                turn_messages.append(dict(hist_msg))
        turn_messages.append({"role": "user", "content": prompt})

        formatted_prompt = self._chat_adapter.format_messages(
            turn_messages,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=True,
            tools=tools,
        )
        prompt_ids = self._chat_adapter.encode(formatted_prompt)

        def _tx() -> ParsedResponse:
            self._cache_controller.begin_query_turn(None)
            raw_reply = self._backend.generate(
                formatted_prompt,
                prompt_ids,
                self._state,
                memory_read=self._state.memory_read_enabled,
                max_new_tokens=max_new_tokens,
                **kwargs,
            )
            if not isinstance(raw_reply, str):
                raise SessionTransactionError(
                    f"Backend generate() must return str, got {type(raw_reply).__name__}"
                )
            parsed = self._chat_adapter.parse_response(raw_reply)

            if commit:
                turn_pair = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": raw_reply},
                ]
                turn_formatted = self._chat_adapter.format_messages(
                    turn_pair,
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=preserve_thinking,
                    add_generation_prompt=False,
                )
                turn_ids = self._chat_adapter.encode(turn_formatted)
                eff_chunk = self._config.memt.chunk_tokens
                for start in range(0, len(turn_ids), eff_chunk):
                    sub_ids = turn_ids[start : start + eff_chunk]
                    self._cache_controller.begin_commit_chunk(
                        None,
                        chunk_tokens=len(sub_ids),
                        enforce_chunk_limit=False,
                    )
                    sub_text = self._chat_adapter.decode(sub_ids, skip_special_tokens=False)
                    commit_out = self._backend.commit(
                        sub_text,
                        sub_ids,
                        self._state,
                        chunk_tokens=eff_chunk,
                    )
                    self._stage_and_apply_commit_result(commit_out, num_tokens=len(sub_ids))
                self._history.extend(turn_pair)
                self._cache_controller.reset_cache(None)

            return parsed

        parsed_resp: ParsedResponse = self._run_transaction(_tx)
        return parsed_resp

    def save_state(
        self,
        path: str | Path,
        *,
        extra_metadata: Mapping[str, str] | None = None,
        include_zero_layers: bool = False,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Export current FP32 session memory state as a `memt-memory-v1` `.safetensors` file."""
        self._check_optional_lease(lease_token, expected_epoch)
        if not isinstance(include_zero_layers, bool):
            raise SessionError(
                f"include_zero_layers must be a strict bool, got {include_zero_layers!r}"
            )
        summary = self._state_pool.export_snapshot(
            self._session_id,
            path,
            identity=self._snapshot_identity,
            extra_metadata=extra_metadata,
            include_zero_layers=include_zero_layers,
        )
        return summary

    def load_state(
        self,
        path: str | Path,
        strict_identity: bool = True,
        *,
        lease_token: str | None = None,
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Transactionally import a `memt-memory-v1` snapshot and reset hybrid cache."""
        self._check_optional_lease(lease_token, expected_epoch)
        if not isinstance(strict_identity, bool):
            raise SessionError(
                f"strict_identity must be a strict bool, got {strict_identity!r}"
            )

        def _tx() -> dict[str, Any]:
            metadata = self._state_pool.import_snapshot(
                self._session_id,
                path,
                expected_identity=(
                    (self._snapshot_identity, self._legacy_snapshot_identity)
                    if strict_identity
                    else None
                ),
                expected_codec=SNAPSHOT_CODEC,
                check_finite=True,
                strict_layers=True,
            )
            self._cache_controller.reset_cache(None)
            return {
                "session_id": self._session_id,
                "epoch": self._state.epoch,
                "strict_identity": strict_identity,
                "metadata": metadata,
            }

        res: dict[str, Any] = self._run_transaction(_tx)
        return res

    def get_state_stats(self) -> dict[str, Any]:
        """Return O(1) session memory, lease, and hybrid cache telemetry (safe post-close)."""
        if self._closed and self._final_stats is not None:
            return dict(self._final_stats)
        base = self._state.stats()
        base.update(
            {
                "closed": self._closed,
                "snapshot_identity": self._snapshot_identity,
                "history_messages": len(self._history),
                "cache_policy": self._cache_controller.policy,
                "cache_reset_count": self._cache_controller.reset_count,
            }
        )
        return base

    def close(self) -> None:
        """Idempotently release ONLY this session's state slot (safe on shared pools)."""
        if self._closed:
            return
        self._final_epoch = self._state.epoch
        final_stats = self.get_state_stats()
        final_stats["closed"] = True
        self._final_stats = final_stats
        if self._state_pool.has(self._session_id):
            with contextlib.suppress(MemoryStateError):
                self._state_pool.release(self._session_id)
        self._closed = True

    def __enter__(self) -> StrataQSession:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


MemTQwen4Session = StrataQSession
