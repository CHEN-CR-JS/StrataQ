"""MemT-v2 Differentiable Modern Hopfield Episodic Memory Bank & Dual-Tier State.

Clean-room MIT implementation, safely importable without PyTorch on CPU DevBox.
Pairs with Tier-1 upgraded Stable GDN-2 (MoS + Match-Energy Confidence Gate) to break the
linear O(d_k) associative capacity ceiling on 100K-10M token horizons while staying 100%
pure in-model tensor memory (zero external RAG database or external plugin calls).

Key architectural mechanisms:
1. **Qwen4 Native GQA-2 Slot Geometry**: Stores compact episodic KV slots with
   ``kv_heads=2, head_dim=256`` (only 20 KiB/slot across all 10 QSA layers in BF16 ->
   4,096 slots = 80 MiB, 8,192 slots = 160 MiB), initialized directly from Qwen4's own
   pretrained QSA ``q_proj``, ``k_proj``, ``v_proj`` for Step-0 manifold alignment.
2. **Hybrid Salient-Token + Perceiver Compression**:
   - Top-K learned token-salience selection preserves rare exact needles (numbers, dates,
     proper nouns, exact rule tags) with zero blurring, trained end-to-end via log-salience
     attention logit bias.
   - Learned Perceiver latent queries compress multi-sentence semantic episodes & personas.
3. **Monotonic Session Timestamps + Conflict-Supersede Gate**:
   - Injects chunk/session sinusoidal+learned time encodings into written keys/values.
   - When new slots collide with older slots (high cosine similarity), softly attenuates the
     old slot's salience and adds a learned ``superseded_tag`` so current-state queries read
     the updated value while historical timeline queries can still see prior states.
4. **Null-Sink Modern Hopfield Softmax Readout**:
   - Appends a learned zero-value Null-Sink key to softmax attention so unmatched queries
     (HaluMem / abstention / adversarial) route probability mass to zero with ZERO
     RMSNorm noise amplification.
5. **Hierarchical Session Centroids (O(1) Routing for 1M-10M Token BEAM Horizons)**:
   - Stores one normalized centroid key per committed chunk/session; when total stored slots
     exceed ``active_read_slots``, routes to the top-K relevant chunks in <1 ms before
     exact Modern Hopfield readout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from strataq.memory.gdn2 import (
    _HAS_TORCH,
    _compute_dtype,
    _disable_autocast,
    _ModuleBase,
    _validate_eps_torch,
    _validate_tau_torch,
    l2norm_torch,
    require_torch,
    softcap_silu_torch,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
    "ALLOWED_DUAL_TIER_SNAPSHOT_FORMATS",
    "DUAL_TIER_SNAPSHOT_FORMAT",
    "DualTierLayerState",
    "HopfieldMemoryBank",
    "HopfieldMemoryState",
    "expected_hopfield_bank_param_count",
    "load_dual_tier_snapshot",
    "save_dual_tier_snapshot",
]

DUAL_TIER_SNAPSHOT_FORMAT: Final[str] = "strataq-memory-v2"
ALLOWED_DUAL_TIER_SNAPSHOT_FORMATS: Final[frozenset[str]] = frozenset(
    {"strataq-memory-v2", "memt-memory-v2", ""}
)


@dataclass
class HopfieldMemoryState:
    """Differentiable per-layer Tier-2 Modern Hopfield episodic tensor state.

    Shapes:
    - ``keys``: ``[B, H_kv, S, d]`` (L2-normalized semantic + temporal keys)
    - ``values``: ``[B, H_kv, S, d]`` (stored value vectors)
    - ``salience``: ``[B, 1, S]`` in ``(0, 1]`` (higher = retained & boosted in read)
    - ``chunk_ids``: ``[B, S]`` int32 (monotonic chunk/session index for each slot)
    - ``centroids``: ``[B, H_kv, C, d]`` (one normalized centroid per committed chunk)
    - ``centroid_ids``: ``[B, C]`` int32 (chunk index per centroid)
    - ``next_chunk_idx``: int (monotonic chunk counter)
    """

    keys: Tensor
    values: Tensor
    salience: Tensor
    chunk_ids: Tensor
    centroids: Tensor
    centroid_ids: Tensor
    next_chunk_idx: int = 0

    @property
    def num_slots(self) -> int:
        return int(self.keys.shape[-2])

    @property
    def num_chunks(self) -> int:
        return int(self.centroids.shape[-2])

    def detach(self) -> HopfieldMemoryState:
        return HopfieldMemoryState(
            keys=self.keys.detach(),
            values=self.values.detach(),
            salience=self.salience.detach(),
            chunk_ids=self.chunk_ids.detach(),
            centroids=self.centroids.detach(),
            centroid_ids=self.centroid_ids.detach(),
            next_chunk_idx=self.next_chunk_idx,
        )

    def to(self, *, device: Any = None, dtype: Any = None) -> HopfieldMemoryState:
        kw_f: dict[str, Any] = {}
        kw_d: dict[str, Any] = {}
        if device is not None:
            kw_f["device"] = device
            kw_d["device"] = device
        if dtype is not None:
            kw_f["dtype"] = dtype
        return HopfieldMemoryState(
            keys=self.keys.to(**kw_f) if kw_f else self.keys,
            values=self.values.to(**kw_f) if kw_f else self.values,
            salience=self.salience.to(**kw_d) if kw_d else self.salience,
            chunk_ids=self.chunk_ids.to(**kw_d) if kw_d else self.chunk_ids,
            centroids=self.centroids.to(**kw_f) if kw_f else self.centroids,
            centroid_ids=self.centroid_ids.to(**kw_d) if kw_d else self.centroid_ids,
            next_chunk_idx=self.next_chunk_idx,
        )

    def nbytes(self) -> int:
        total = 0
        for ten in (self.keys, self.values, self.salience, self.chunk_ids, self.centroids, self.centroid_ids):
            total += int(ten.numel() * ten.element_size())
        return total


@dataclass
class DualTierLayerState:
    """Combined per-layer MemT-v2 session state: Tier-1 fast GDN-2 matrix + Tier-2 Hopfield bank."""

    fast_state: Tensor
    hopfield: HopfieldMemoryState | None = None

    def detach(self) -> DualTierLayerState:
        return DualTierLayerState(
            fast_state=self.fast_state.detach(),
            hopfield=self.hopfield.detach() if self.hopfield is not None else None,
        )

    def to(self, *, device: Any = None, dtype: Any = None) -> DualTierLayerState:
        kw_d: dict[str, Any] = {}
        if device is not None:
            kw_d["device"] = device
        return DualTierLayerState(
            fast_state=self.fast_state.to(**kw_d) if kw_d else self.fast_state,
            hopfield=self.hopfield.to(device=device, dtype=dtype) if self.hopfield is not None else None,
        )

    def nbytes(self) -> int:
        fast_b = int(self.fast_state.numel() * self.fast_state.element_size())
        hop_b = self.hopfield.nbytes() if self.hopfield is not None else 0
        return fast_b + hop_b


def expected_hopfield_bank_param_count(
    hidden_size: int = 2048,
    num_heads: int = 16,
    kv_heads: int = 2,
    head_dim: int = 256,
    gate_rank: int = 256,
    proto_per_chunk: int = 16,
) -> int:
    """Exact trainable parameter count for one HopfieldMemoryBank layer."""
    q_width = num_heads * head_dim
    kv_width = kv_heads * head_dim
    eff_proto = max(1, int(proto_per_chunk))
    return (
        hidden_size * q_width  # q_proj
        + hidden_size * kv_width  # k_proj
        + hidden_size * kv_width  # v_proj
        + hidden_size * gate_rank  # g_up
        + gate_rank * q_width  # g_down
        + hidden_size + 1  # salience_proj (weight + bias)
        + eff_proto * kv_width  # proto_queries
        + hidden_size * num_heads + num_heads  # null_sink_proj (weight + bias)
        + num_heads  # log_beta
        + 1  # salience_logit_scale
        + 32 * kv_width  # time_proj (_TIME_FREQ_DIM = 32)
        + 1  # time_scale
        + 1  # conflict_thresh
        + 1  # conflict_strength_logit
        + kv_width  # superseded_v_tag
    )


def save_dual_tier_snapshot(
    path: str | Any,
    states: dict[int, DualTierLayerState],
    *,
    identity: str = "",
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Atomically serialize all DualTierLayerState layers into a single portable .safetensors file."""
    import contextlib
    import os
    import tempfile
    from pathlib import Path
    from safetensors.torch import save_file as st_save_file  # type: ignore[import-not-found]

    require_torch()
    tensors: dict[str, Tensor] = {}
    sorted_layers = sorted(states.keys())
    chunk_counts: dict[str, int] = {}
    for layer_idx in sorted_layers:
        st = states[layer_idx]
        tensors[f"layer.{layer_idx}.fast"] = st.fast_state.detach().to(device="cpu", dtype=torch.float32).contiguous()
        if st.hopfield is not None:
            hb = st.hopfield
            tensors[f"layer.{layer_idx}.hop.keys"] = hb.keys.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"layer.{layer_idx}.hop.values"] = hb.values.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"layer.{layer_idx}.hop.salience"] = hb.salience.detach().to(device="cpu", dtype=torch.float32).contiguous()
            tensors[f"layer.{layer_idx}.hop.chunk_ids"] = hb.chunk_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
            tensors[f"layer.{layer_idx}.hop.centroids"] = hb.centroids.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            tensors[f"layer.{layer_idx}.hop.centroid_ids"] = hb.centroid_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()
            chunk_counts[str(layer_idx)] = int(hb.next_chunk_idx)

    import json as _json
    meta: dict[str, str] = {
        "format": DUAL_TIER_SNAPSHOT_FORMAT,
        "identity": str(identity),
        "layer_indices": ",".join(str(i) for i in sorted_layers),
        "next_chunk_idx": _json.dumps(chunk_counts),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as tf:
            tmp_path = Path(tf.name)
        st_save_file(tensors, str(tmp_path), metadata=meta)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    return {
        "path": str(target),
        "format": DUAL_TIER_SNAPSHOT_FORMAT,
        "layers": sorted_layers,
        "num_tensors": len(tensors),
        "total_bytes": target.stat().st_size,
        "total_mib": round(target.stat().st_size / (1024.0 * 1024.0), 3),
    }


def load_dual_tier_snapshot(
    path: str | Any,
    *,
    device: str | Any = "cpu",
) -> tuple[dict[int, DualTierLayerState], dict[str, str]]:
    """Load a portable memt-memory-v2 .safetensors dual-tier session snapshot."""
    import json as _json
    from safetensors import safe_open  # type: ignore[import-not-found]

    require_torch()
    raw: dict[str, Tensor] = {}
    meta: dict[str, str] = {}
    with safe_open(str(path), framework="pt", device=str(device)) as handle:
        raw_meta = handle.metadata() or {}
        meta = {str(k): str(v) for k, v in raw_meta.items()}
        fmt = meta.get("format", "")
        if fmt not in ALLOWED_DUAL_TIER_SNAPSHOT_FORMATS:
            raise ValueError(
                f"Unsupported dual-tier snapshot format {fmt!r}; "
                f"expected one of {sorted(ALLOWED_DUAL_TIER_SNAPSHOT_FORMATS)}"
            )
        for k in handle.keys():
            raw[str(k)] = handle.get_tensor(k)

    layers = [int(x) for x in meta.get("layer_indices", "").split(",") if x.strip()]
    chunk_counts = _json.loads(meta.get("next_chunk_idx", "{}"))
    states: dict[int, DualTierLayerState] = {}
    for layer_idx in layers:
        fast = raw[f"layer.{layer_idx}.fast"]
        hop: HopfieldMemoryState | None = None
        if f"layer.{layer_idx}.hop.keys" in raw:
            hop = HopfieldMemoryState(
                keys=raw[f"layer.{layer_idx}.hop.keys"],
                values=raw[f"layer.{layer_idx}.hop.values"],
                salience=raw[f"layer.{layer_idx}.hop.salience"],
                chunk_ids=raw[f"layer.{layer_idx}.hop.chunk_ids"],
                centroids=raw[f"layer.{layer_idx}.hop.centroids"],
                centroid_ids=raw[f"layer.{layer_idx}.hop.centroid_ids"],
                next_chunk_idx=int(chunk_counts.get(str(layer_idx), 0)),
            )
        states[layer_idx] = DualTierLayerState(fast_state=fast, hopfield=hop)
    return states, meta


class HopfieldMemoryBank(_ModuleBase):
    """Differentiable Tier-2 Modern Hopfield Episodic Memory Matrix for one QSA layer."""

    _TIME_FREQ_DIM: Final[int] = 32

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        kv_heads: int = 2,
        head_dim: int = 256,
        gate_rank: int = 256,
        salient_per_chunk: int = 48,
        proto_per_chunk: int = 16,
        max_slots: int = 8192,
        active_read_slots: int = 4096,
        rms_norm_eps: float = 1e-6,
        output_gate_softcap_limit: float = 2.0,
        init_seed: int = 42,
    ) -> None:
        t = require_torch()
        super().__init__()
        if num_heads % kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by kv_heads ({kv_heads})")
        self.hidden_size: int = int(hidden_size)
        self.num_heads: int = int(num_heads)
        self.kv_heads: int = int(kv_heads)
        self.num_kv_groups: int = self.num_heads // self.kv_heads
        self.head_dim: int = int(head_dim)
        self.q_width: int = self.num_heads * self.head_dim
        self.kv_width: int = self.kv_heads * self.head_dim
        self.gate_rank: int = int(gate_rank)
        self.salient_per_chunk: int = max(0, int(salient_per_chunk))
        self.proto_per_chunk: int = max(0, int(proto_per_chunk))
        if self.salient_per_chunk + self.proto_per_chunk < 1:
            raise ValueError("salient_per_chunk + proto_per_chunk must be >= 1")
        self.max_slots: int = max(1, int(max_slots))
        self.active_read_slots: int = max(1, int(active_read_slots))
        self.rms_norm_eps: float = _validate_eps_torch(rms_norm_eps, "HopfieldMemoryBank")
        self.output_gate_softcap_limit: float = _validate_tau_torch(
            output_gate_softcap_limit, "HopfieldMemoryBank"
        )

        # Projections (Q/K/V initialized from Qwen4 QSA attention for Step-0 alignment)
        self.q_proj = nn.Linear(self.hidden_size, self.q_width, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.kv_width, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.kv_width, bias=False)

        # Low-rank SoftCapSiLU readout gate (near-zero init preserves Step-0 backbone logits)
        self.g_up = nn.Linear(self.hidden_size, self.gate_rank, bias=False)
        self.g_down = nn.Linear(self.gate_rank, self.q_width, bias=False)

        # Learned token-salience scorer & Perceiver prototype queries
        self.salience_proj = nn.Linear(self.hidden_size, 1, bias=True)
        self.proto_queries = nn.Parameter(
            t.empty(max(1, self.proto_per_chunk), self.kv_heads, self.head_dim)
        )

        # Learned Null-Sink key logits (zero value vector -> exact abstention with zero hallucination!)
        self.null_sink_proj = nn.Linear(self.hidden_size, self.num_heads, bias=True)

        # Learned per-head Modern Hopfield inverse temperature (init sqrt(d) = 16.0)
        self.log_beta = nn.Parameter(t.full((self.num_heads,), math.log(math.sqrt(self.head_dim))))
        # Learned log-salience boost in Hopfield attention logits (sends exact gradient into salience_proj!)
        self.salience_logit_scale = nn.Parameter(t.tensor(1.0))

        # Monotonic chunk/session sinusoidal timestamp encoder -> K space
        self.time_proj = nn.Linear(self._TIME_FREQ_DIM, self.kv_width, bias=False)
        self.time_scale = nn.Parameter(t.tensor(0.05))

        # Conflict / superseding knowledge-update gate (softly marks overwritten facts)
        self.conflict_thresh = nn.Parameter(t.tensor(0.85))
        self.conflict_strength_logit = nn.Parameter(t.tensor(0.0))  # sigmoid(0)=0.5 decay on exact key collision
        self.superseded_v_tag = nn.Parameter(t.zeros(self.kv_heads, self.head_dim))

        self.reset_parameters(seed=init_seed)

    def reset_parameters(self, seed: int = 42) -> None:
        t = require_torch()
        dev = self.q_proj.weight.device
        if dev.type == "meta":
            return
        dtype = self.q_proj.weight.dtype
        gen = t.Generator(device="cpu").manual_seed(int(seed) + 31_337)
        with t.no_grad():
            for lin, std in (
                (self.q_proj, 0.02),
                (self.k_proj, 0.02),
                (self.v_proj, 0.02),
                (self.g_up, 0.02),
                (self.g_down, 0.002),
                (self.salience_proj, 0.02),
                (self.null_sink_proj, 0.01),
                (self.time_proj, 0.02),
            ):
                w = t.empty(lin.weight.shape, dtype=t.float32, device="cpu").normal_(0.0, std, generator=gen)
                lin.weight.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
            nn.init.constant_(self.salience_proj.bias, 0.5)
            # Null-sink bias initialized slightly positive (~3.5 in cosine*16 logit space -> ignores noise <0.22 cos)
            nn.init.constant_(self.null_sink_proj.bias, 3.5)
            pq = t.empty(self.proto_queries.shape, dtype=t.float32, device="cpu").normal_(0.0, 0.02, generator=gen)
            self.proto_queries.copy_(pq.to(device=dev, dtype=dtype))
            self.log_beta.fill_(math.log(math.sqrt(self.head_dim)))
            self.salience_logit_scale.fill_(1.0)
            self.time_scale.fill_(0.05)
            self.conflict_thresh.fill_(0.85)
            self.conflict_strength_logit.fill_(0.0)
            self.superseded_v_tag.zero_()

    def init_from_qwen4_attention(
        self,
        q_proj_weight: Tensor,
        k_proj_weight: Tensor,
        v_proj_weight: Tensor,
        seed: int = 42,
    ) -> None:
        """Warm-start Hopfield Q/K/V directly from Qwen4 QSA attention weights (Step-0 manifold alignment!)."""
        t = require_torch()
        self.reset_parameters(seed=seed)
        h = self.num_heads
        d = self.head_dim
        w = self.q_width
        hidden = self.hidden_size
        dev = self.q_proj.weight.device
        dtype = self.q_proj.weight.dtype

        if q_proj_weight.shape[0] == 2 * w:
            q_ext = q_proj_weight.detach().reshape(h, 2, d, hidden)[:, 0, :, :].reshape(w, hidden)
        elif q_proj_weight.shape[0] == w:
            q_ext = q_proj_weight.detach()
        else:
            return

        def _fit_kv(kv_w: Tensor) -> Tensor | None:
            rows = int(kv_w.shape[0])
            if rows == self.kv_width:
                return kv_w.detach()
            if rows % d == 0:
                src_h = rows // d
                if src_h > self.kv_heads and src_h % self.kv_heads == 0:
                    return kv_w.detach().reshape(self.kv_heads, src_h // self.kv_heads, d, hidden).mean(dim=1).reshape(self.kv_width, hidden)
                if self.kv_heads % src_h == 0:
                    return kv_w.detach().reshape(src_h, d, hidden).repeat_interleave(self.kv_heads // src_h, dim=0).reshape(self.kv_width, hidden)
            return None

        k_fit = _fit_kv(k_proj_weight)
        v_fit = _fit_kv(v_proj_weight)
        if k_fit is None or v_fit is None:
            return

        with t.no_grad():
            self.q_proj.weight.copy_(q_ext.to(device=dev, dtype=dtype))
            self.k_proj.weight.copy_(k_fit.to(device=dev, dtype=dtype))
            self.v_proj.weight.copy_(v_fit.to(device=dev, dtype=dtype))

    def _timestamp_key_delta(self, chunk_idx: int, device: Any, comp_dtype: Any) -> Tensor:
        """Compute sinusoidal + learned chunk timestamp encoding [1, H_kv, 1, d]."""
        t = require_torch()
        half = self._TIME_FREQ_DIM // 2
        freqs = t.exp(
            t.arange(half, device=device, dtype=t.float32) * (-math.log(10000.0) / max(1, half - 1))
        )
        pos = float(max(0, int(chunk_idx)))
        angles = pos * freqs
        emb = t.cat([t.sin(angles), t.cos(angles)], dim=-1).to(dtype=self.time_proj.weight.dtype)
        proj = self.time_proj(emb).to(comp_dtype).view(1, self.kv_heads, 1, self.head_dim)
        return proj * self.time_scale.to(comp_dtype)

    def _normalize_hidden(self, hidden_states: Tensor) -> tuple[Tensor, bool]:
        if hidden_states.ndim == 2:
            return hidden_states.unsqueeze(0), True
        if hidden_states.ndim == 3:
            return hidden_states, False
        raise ValueError(f"Expected 2D or 3D hidden_states, got {tuple(hidden_states.shape)}")

    def forward_commit(
        self,
        hidden_states: Tensor,
        bank_state: HopfieldMemoryState | None,
        *,
        chunk_index: int | None = None,
    ) -> HopfieldMemoryState:
        """Compress an incoming chunk into salient + Perceiver Hopfield slots and update the bank."""
        t = require_torch()
        x, _ = self._normalize_hidden(hidden_states)
        bsz, seq_len, _ = x.shape
        dev = self.k_proj.weight.device
        w_dtype = self.k_proj.weight.dtype
        comp_dtype = _compute_dtype(x.dtype)
        x_in = x.to(device=dev, dtype=w_dtype)

        cur_chunk_idx = (
            int(chunk_index)
            if chunk_index is not None
            else (bank_state.next_chunk_idx if bank_state is not None else 0)
        )

        # Project raw K, V and token salience scores
        k_raw = self.k_proj(x_in).reshape(bsz, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.v_proj(x_in).reshape(bsz, seq_len, self.kv_heads, self.head_dim).transpose(1, 2)
        sal_logits = self.salience_proj(x_in).squeeze(-1)  # [B, T]
        sal_probs = t.sigmoid(sal_logits.to(comp_dtype)).clamp(min=1e-4, max=1.0)  # [B, T]

        with _disable_autocast(dev):
            k_f = l2norm_torch(k_raw.to(comp_dtype), eps=self.rms_norm_eps)
            v_f = v_raw.to(comp_dtype)

            slot_k_parts: list[Tensor] = []
            slot_v_parts: list[Tensor] = []
            slot_s_parts: list[Tensor] = []

            # 1. Salient-Token Branch: exact top-K needle preservation (straight-through differentiable!)
            if self.salient_per_chunk > 0 and seq_len > 0:
                k_sel = min(self.salient_per_chunk, seq_len)
                top_s, top_idx = t.topk(sal_probs, k=k_sel, dim=-1, largest=True, sorted=False)  # [B, k_sel]
                idx_exp = top_idx.view(bsz, 1, k_sel, 1).expand(bsz, self.kv_heads, k_sel, self.head_dim)
                k_sal = t.gather(k_f, dim=2, index=idx_exp)
                v_sal = t.gather(v_f, dim=2, index=idx_exp)
                # Straight-through salience weight so even without logit bias, value path carries grad
                st_w = (1.0 + (top_s - top_s.detach())).view(bsz, 1, k_sel, 1)
                slot_k_parts.append(k_sal)
                slot_v_parts.append(v_sal * st_w)
                slot_s_parts.append(top_s.unsqueeze(1))  # [B, 1, k_sel]

            # 2. Perceiver Summary Branch: learned latent prototypes compress global chunk semantics
            if self.proto_per_chunk > 0 and seq_len > 0:
                pq = l2norm_torch(
                    self.proto_queries[: self.proto_per_chunk].to(device=dev, dtype=comp_dtype),
                    eps=self.rms_norm_eps,
                )  # [P, H_kv, d]
                pq_b = pq.transpose(0, 1).unsqueeze(0).expand(bsz, -1, -1, -1)  # [B, H_kv, P, d]
                scale = math.sqrt(self.head_dim)
                attn_logits = t.matmul(pq_b, k_f.transpose(-1, -2)) * scale  # [B, H_kv, P, T]
                # Weight Perceiver compression by learned token salience
                attn_logits = attn_logits + t.log(sal_probs.view(bsz, 1, 1, seq_len) + 1e-4)
                attn_w = F.softmax(attn_logits, dim=-1)
                k_proto = l2norm_torch(t.matmul(attn_w, k_f), eps=self.rms_norm_eps)
                v_proto = t.matmul(attn_w, v_f)
                s_proto = t.full((bsz, 1, self.proto_per_chunk), 0.75, device=dev, dtype=comp_dtype)
                slot_k_parts.append(k_proto)
                slot_v_parts.append(v_proto)
                slot_s_parts.append(s_proto)

            new_k = t.cat(slot_k_parts, dim=2)
            new_v = t.cat(slot_v_parts, dim=2)
            new_s = t.cat(slot_s_parts, dim=2)
            n_new = int(new_k.shape[2])

            # Inject monotonic session/chunk timestamp delta into keys & re-normalize
            ts_delta = self._timestamp_key_delta(cur_chunk_idx, dev, comp_dtype)
            new_k = l2norm_torch(new_k + ts_delta, eps=self.rms_norm_eps)
            new_cids = t.full((bsz, n_new), cur_chunk_idx, device=dev, dtype=t.int32)

            # Compute 1 normalized session centroid key for coarse-to-fine O(1) routing
            w_cent = sal_probs.view(bsz, 1, seq_len, 1)
            centroid = l2norm_torch((k_f * w_cent).sum(dim=2, keepdim=True), eps=self.rms_norm_eps)
            centroid_id = t.full((bsz, 1), cur_chunk_idx, device=dev, dtype=t.int32)

            if bank_state is None:
                merged_k = new_k
                merged_v = new_v
                merged_s = new_s
                merged_cids = new_cids
                merged_cent = centroid
                merged_cent_ids = centroid_id
            else:
                old_k = bank_state.keys.to(device=dev, dtype=comp_dtype)
                old_v = bank_state.values.to(device=dev, dtype=comp_dtype)
                old_s = bank_state.salience.to(device=dev, dtype=comp_dtype)
                old_cids = bank_state.chunk_ids.to(device=dev)
                old_cent = bank_state.centroids.to(device=dev, dtype=comp_dtype)
                old_cent_ids = bank_state.centroid_ids.to(device=dev)

                # Expand batch dim if bank_state had batch=1 and current batch>1
                if old_k.shape[0] == 1 and bsz > 1:
                    old_k = old_k.expand(bsz, -1, -1, -1)
                    old_v = old_v.expand(bsz, -1, -1, -1)
                    old_s = old_s.expand(bsz, -1, -1)
                    old_cids = old_cids.expand(bsz, -1)
                    old_cent = old_cent.expand(bsz, -1, -1, -1)
                    old_cent_ids = old_cent_ids.expand(bsz, -1)

                # Conflict / Knowledge-Update Gate: attenuate superseded old slots softly
                # Mean cosine similarity across kv_heads: [B, S_old, n_new]
                sim = t.matmul(old_k, new_k.transpose(-1, -2)).mean(dim=1)
                max_sim = sim.amax(dim=-1, keepdim=False)  # [B, S_old]
                thresh = self.conflict_thresh.to(comp_dtype).clamp(min=0.5, max=0.99)
                sup_prob = t.sigmoid(12.0 * (max_sim - thresh))  # [B, S_old]
                sup_strength = t.sigmoid(self.conflict_strength_logit.to(comp_dtype))
                # Attenuate salience of superseded slot so current-state reads favor new slot,
                # while keeping old slot tagged with `superseded_v_tag` for timeline ("before") queries!
                old_s = (old_s * (1.0 - sup_strength * sup_prob.unsqueeze(1))).clamp(min=1e-4)
                tag = self.superseded_v_tag.to(device=dev, dtype=comp_dtype).view(1, self.kv_heads, 1, self.head_dim)
                old_v = old_v + (sup_prob.view(bsz, 1, -1, 1) * tag)

                merged_k = t.cat([old_k, new_k], dim=2)
                merged_v = t.cat([old_v, new_v], dim=2)
                merged_s = t.cat([old_s, new_s], dim=2)
                merged_cids = t.cat([old_cids, new_cids], dim=1)
                merged_cent = t.cat([old_cent, centroid], dim=2)
                merged_cent_ids = t.cat([old_cent_ids, centroid_id], dim=1)

            # Salience-priority eviction only when exceeding max_slots (keeps peak state strictly bounded!)
            total_s = int(merged_k.shape[2])
            if total_s > self.max_slots:
                _, keep_idx = t.topk(merged_s.squeeze(1), k=self.max_slots, dim=-1, largest=True, sorted=False)
                # Preserve chronological order among kept slots
                keep_idx, _ = t.sort(keep_idx, dim=-1)
                idx_kv = keep_idx.view(bsz, 1, self.max_slots, 1).expand(bsz, self.kv_heads, self.max_slots, self.head_dim)
                merged_k = t.gather(merged_k, dim=2, index=idx_kv)
                merged_v = t.gather(merged_v, dim=2, index=idx_kv)
                merged_s = t.gather(merged_s, dim=2, index=keep_idx.unsqueeze(1))
                merged_cids = t.gather(merged_cids, dim=1, index=keep_idx)

        # Store compactly in BF16 (at inference) or compute dtype (during grad-enabled training)
        store_dtype = comp_dtype if t.is_grad_enabled() else t.bfloat16
        return HopfieldMemoryState(
            keys=merged_k.to(dtype=store_dtype),
            values=merged_v.to(dtype=store_dtype),
            salience=merged_s.to(dtype=t.float32),
            chunk_ids=merged_cids,
            centroids=merged_cent.to(dtype=store_dtype),
            centroid_ids=merged_cent_ids,
            next_chunk_idx=cur_chunk_idx + 1,
        )

    def forward_read(
        self,
        hidden_states: Tensor,
        bank_state: HopfieldMemoryState | None,
    ) -> Tensor:
        """Read episodic memories via Null-Sink Modern Hopfield attention with optional centroid routing."""
        t = require_torch()
        x, squeeze_batch = self._normalize_hidden(hidden_states)
        bsz, seq_len, _ = x.shape
        if bank_state is None or bank_state.num_slots == 0:
            zeros = t.zeros((bsz, seq_len, self.q_width), dtype=x.dtype, device=x.device)
            return zeros.squeeze(0) if squeeze_batch else zeros

        dev = self.q_proj.weight.device
        w_dtype = self.q_proj.weight.dtype
        comp_dtype = _compute_dtype(x.dtype)
        x_in = x.to(device=dev, dtype=w_dtype)

        q = self.q_proj(x_in).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, d]
        g_lat = self.g_up(x_in)
        g = self.g_down(g_lat).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        null_logits = self.null_sink_proj(x_in).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]

        with _disable_autocast(dev):
            q_norm = l2norm_torch(q.to(comp_dtype), eps=self.rms_norm_eps)
            k_mem = bank_state.keys.to(device=dev, dtype=comp_dtype)
            v_mem = bank_state.values.to(device=dev, dtype=comp_dtype)
            s_mem = bank_state.salience.to(device=dev, dtype=comp_dtype)

            if k_mem.shape[0] == 1 and bsz > 1:
                k_mem = k_mem.expand(bsz, -1, -1, -1)
                v_mem = v_mem.expand(bsz, -1, -1, -1)
                s_mem = s_mem.expand(bsz, -1, -1)

            # Coarse-to-Fine Session Centroid Routing when stored slots > active_read_slots (1M-10M BEAM!)
            n_slots = int(k_mem.shape[2])
            if n_slots > self.active_read_slots and bank_state.num_chunks > 1:
                cent = bank_state.centroids.to(device=dev, dtype=comp_dtype)
                cent_ids = bank_state.centroid_ids.to(device=dev)
                cids = bank_state.chunk_ids.to(device=dev)
                if cent.shape[0] == 1 and bsz > 1:
                    cent = cent.expand(bsz, -1, -1, -1)
                    cent_ids = cent_ids.expand(bsz, -1)
                    cids = cids.expand(bsz, -1)
                # Group query heads down to kv_heads and average over query sequence
                q_kv = q_norm.reshape(bsz, self.kv_heads, self.num_kv_groups, seq_len, self.head_dim).mean(dim=(2, 3))
                q_kv = l2norm_torch(q_kv, eps=self.rms_norm_eps)  # [B, H_kv, d]
                c_scores = t.matmul(q_kv.unsqueeze(2), cent.transpose(-1, -2)).squeeze(2).mean(dim=1)  # [B, C]
                slots_per_chunk = max(1, self.salient_per_chunk + self.proto_per_chunk)
                top_c = min(bank_state.num_chunks, max(1, self.active_read_slots // slots_per_chunk))
                _, top_c_idx = t.topk(c_scores, k=top_c, dim=-1, largest=True, sorted=False)
                # Score each slot by whether its chunk is in top_c + its salience
                sel_cids = t.gather(cent_ids, dim=1, index=top_c_idx)  # [B, top_c]
                in_top = (cids.unsqueeze(-1) == sel_cids.unsqueeze(1)).any(dim=-1).to(comp_dtype)  # [B, S]
                slot_rank = in_top * 10.0 + s_mem.squeeze(1)
                _, active_idx = t.topk(slot_rank, k=self.active_read_slots, dim=-1, largest=True, sorted=False)
                idx_kv = active_idx.view(bsz, 1, self.active_read_slots, 1).expand(
                    bsz, self.kv_heads, self.active_read_slots, self.head_dim
                )
                k_mem = t.gather(k_mem, dim=2, index=idx_kv)
                v_mem = t.gather(v_mem, dim=2, index=idx_kv)
                s_mem = t.gather(s_mem, dim=2, index=active_idx.unsqueeze(1))

            # Expand GQA kv_heads -> num_heads
            if self.num_kv_groups > 1:
                k_exp = k_mem.repeat_interleave(self.num_kv_groups, dim=1)
                v_exp = v_mem.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_exp, v_exp = k_mem, v_mem

            beta = t.exp(self.log_beta.to(comp_dtype).clamp(min=-2.0, max=4.5)).view(1, self.num_heads, 1, 1)
            logits = t.matmul(q_norm, k_exp.transpose(-1, -2)) * beta  # [B, H, T, S]

            # Add differentiable log-salience bias (trains salience_proj directly from QA/KL loss!)
            sal_scale = self.salience_logit_scale.to(comp_dtype).clamp(min=0.0, max=4.0)
            logits = logits + sal_scale * t.log(s_mem.unsqueeze(1).clamp(min=1e-4))

            # Append Null-Sink logit (associated with exact ZERO vector -> no hallucination on misses!)
            all_logits = t.cat([logits, null_logits.to(comp_dtype)], dim=-1)  # [B, H, T, S+1]
            probs = F.softmax(all_logits, dim=-1)[..., :-1]  # drop null-sink column -> sums to (1 - p_null)
            readout = t.matmul(probs, v_exp)  # [B, H, T, d] -> cleanly approaches 0 when p_null -> 1!

            # SoftCapSiLU gated injection WITHOUT dividing by readout RMS (zero noise amplification!)
            gate = softcap_silu_torch(g.to(comp_dtype), tau=self.output_gate_softcap_limit)
            out = (readout * gate).transpose(1, 2).reshape(bsz, seq_len, self.q_width).to(dtype=x.dtype, device=x.device)

        return out.squeeze(0) if squeeze_batch else out
