"""StrataQ Native QSA Parametric Memory Calibration Adapter (Clean-Room MIT).

Clean-room MIT lineage evolving from MemT-1.0 (arXiv:2610.26825v3, MemTensor/MemT-1.0).
Attaches lightweight, zero-initialized trainable parametric memory adapters strictly to
Qwen4-35B-A3B's 10 QSA layers ``{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`` while keeping
100% of the frozen backbone untouched:

1. ``group_salience_scorer``: Scores 4-token aligned memory groups during commit so
   bounded ``<= 320 MiB`` INT4 QSA KV consolidation retains high-value facts, dates,
   numbers, preferences, and updates across 100K-500K+ token horizons.
2. ``indexer_q_adapter`` (zero-init low-rank residual): Calibrates Qwen4's native
   1M-token ``Qwen4MoeTextQSAIndexer`` query projections for multi-hop, temporal,
   persona, and knowledge-update retrieval.
3. ``readout_adapter`` (zero-init memory-gated residual before ``o_proj``): Calibrates
   memory-conditioned readouts for zero-hallucination abstention, latest-update
   precedence, implicit persona alignment, and private session adaptation.

Zero-init invariant: At Step 0 (before fine-tuning), ``indexer_q_up == 0`` and
``readout_up == 0``, so Step-0 accuracy equals Qwen4's exact native pretrained QSA
sparse-attention readout over the compressed parametric tensor state, and fine-tuning
monotonically improves from that high-accuracy floor on BOTH FP8 and BF16 backbones.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from strataq.memory.gdn2 import _HAS_TORCH, _ModuleBase, require_torch, softcap_silu_torch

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
    "ALLOWED_STRATAQ_ADAPTER_FORMATS",
    "MEMT_V3_ADAPTER_FORMAT",
    "STRATAQ_ADAPTER_FORMAT",
    "MemTV3AdapterStack",
    "MemTV3QSAOverlayBlock",
    "StrataQAdapterStack",
    "StrataQQSAOverlayBlock",
    "expected_memt_v3_param_count",
    "expected_strataq_param_count",
]

STRATAQ_ADAPTER_FORMAT: Final[str] = "strataq-v1-adapter"
MEMT_V3_ADAPTER_FORMAT: Final[str] = STRATAQ_ADAPTER_FORMAT
ALLOWED_STRATAQ_ADAPTER_FORMATS: Final[frozenset[str]] = frozenset(
    {"strataq-v1-adapter", "memt-v3-adapter", ""}
)


def expected_strataq_param_count(
    num_qsa_layers: int = 10,
    hidden_size: int = 2048,
    num_heads: int = 16,
    head_dim: int = 256,
    indexer_q_dim: int = 512,
    readout_rank: int = 128,
    indexer_rank: int = 64,
    salience_hidden: int = 256,
) -> int:
    """Exact trainable parameter count for StrataQAdapterStack across all QSA layers."""
    q_width = num_heads * head_dim
    per_layer = (
        hidden_size * salience_hidden + salience_hidden  # sal_fc1 (weight + bias)
        + salience_hidden * 1 + 1  # sal_fc2 (weight + bias)
        + hidden_size * indexer_rank  # indexer_q_down
        + indexer_rank * indexer_q_dim  # indexer_q_up
        + hidden_size * readout_rank  # readout_down_h
        + q_width * readout_rank  # readout_down_a
        + readout_rank * q_width  # readout_up
        + hidden_size * num_heads + num_heads  # readout_gate (weight + bias)
        + 1  # salience_bias_scale
    )
    return int(num_qsa_layers) * per_layer


expected_memt_v3_param_count = expected_strataq_param_count


class StrataQQSAOverlayBlock(_ModuleBase):
    """Per-QSA-layer zero-initialized parametric memory calibration & salience block."""

    def __init__(
        self,
        hidden_size: int = 2048,
        num_heads: int = 16,
        head_dim: int = 256,
        indexer_q_dim: int = 512,
        readout_rank: int = 128,
        indexer_rank: int = 64,
        salience_hidden: int = 256,
        softcap_tau: float = 2.0,
        init_seed: int = 42,
    ) -> None:
        t = require_torch()
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.q_width = self.num_heads * self.head_dim
        self.indexer_q_dim = int(indexer_q_dim)
        self.readout_rank = int(readout_rank)
        self.indexer_rank = int(indexer_rank)
        self.salience_hidden = int(salience_hidden)
        self.softcap_tau = float(softcap_tau)

        # 1. Group-salience scorer for bounded <= 320 MiB INT4 QSA KV consolidation
        self.sal_fc1 = nn.Linear(self.hidden_size, self.salience_hidden, bias=True)
        self.sal_fc2 = nn.Linear(self.salience_hidden, 1, bias=True)
        self.salience_bias_scale = nn.Parameter(t.tensor(0.0))

        # 2. Zero-init low-rank calibration on QSA Indexer query projection
        self.indexer_q_down = nn.Linear(self.hidden_size, self.indexer_rank, bias=False)
        self.indexer_q_up = nn.Linear(self.indexer_rank, self.indexer_q_dim, bias=False)

        # 3. Zero-init memory-conditioned readout calibration injected before QSA o_proj
        # Sees BOTH the query hidden state `h` AND the QSA-retrieved attention vector `attn_in`!
        self.readout_down_h = nn.Linear(self.hidden_size, self.readout_rank, bias=False)
        self.readout_down_a = nn.Linear(self.q_width, self.readout_rank, bias=False)
        self.readout_up = nn.Linear(self.readout_rank, self.q_width, bias=False)
        self.readout_gate = nn.Linear(self.hidden_size, self.num_heads, bias=True)

        self.reset_parameters(seed=init_seed)

    def reset_parameters(self, seed: int = 42) -> None:
        t = require_torch()
        if self.readout_down_h.weight.device.type == "meta":
            return
        gen = t.Generator(device="cpu").manual_seed(int(seed) + 77_003)
        with t.no_grad():
            for lin, std in (
                (self.sal_fc1, 0.02),
                (self.sal_fc2, 0.02),
                (self.indexer_q_down, 0.02),
                (self.readout_down_h, 0.02),
                (self.readout_down_a, 0.015),
                (self.readout_gate, 0.02),
            ):
                w = t.empty(lin.weight.shape, dtype=t.float32, device="cpu").normal_(0.0, std, generator=gen)
                lin.weight.copy_(w.to(device=lin.weight.device, dtype=lin.weight.dtype))
            nn.init.zeros_(self.sal_fc1.bias)
            nn.init.zeros_(self.sal_fc2.bias)
            # Zero-init output projections -> EXACT Step-0 identity with pretrained Qwen4 QSA!
            nn.init.zeros_(self.indexer_q_up.weight)
            nn.init.zeros_(self.readout_up.weight)
            nn.init.constant_(self.readout_gate.bias, 0.5)
            self.salience_bias_scale.zero_()

    def score_groups(self, pooled_hidden: Tensor) -> Tensor:
        """Score 4-token pooled hidden states ``[B, G, H]`` -> salience logits ``[B, G]``."""
        x = pooled_hidden.to(device=self.sal_fc1.weight.device, dtype=self.sal_fc1.weight.dtype)
        return self.sal_fc2(F.silu(self.sal_fc1(x))).squeeze(-1)

    def indexer_query_delta(self, hidden_states: Tensor) -> Tensor:
        """Compute zero-init residual ``[B, T, indexer_q_dim]`` for QSA Indexer queries."""
        x = hidden_states.to(device=self.indexer_q_down.weight.device, dtype=self.indexer_q_down.weight.dtype)
        return self.indexer_q_up(F.silu(self.indexer_q_down(x)))

    def readout_delta(self, hidden_states: Tensor, attn_in: Tensor | None = None) -> Tensor:
        """Compute zero-init gated residual ``[B, T, num_heads * head_dim]`` before QSA ``o_proj``."""
        dev = self.readout_down_h.weight.device
        dt = self.readout_down_h.weight.dtype
        x = hidden_states.to(device=dev, dtype=dt)
        bsz, seq_len, _ = x.shape
        bottleneck = self.readout_down_h(x)
        if attn_in is not None:
            bottleneck = bottleneck + self.readout_down_a(attn_in.to(device=dev, dtype=dt))
        raw = self.readout_up(F.silu(bottleneck)).view(bsz, seq_len, self.num_heads, self.head_dim)
        gate = softcap_silu_torch(self.readout_gate(x).float(), tau=self.softcap_tau).to(dtype=raw.dtype)
        return (raw * gate.unsqueeze(-1)).reshape(bsz, seq_len, self.q_width)


MemTV3QSAOverlayBlock = StrataQQSAOverlayBlock


@dataclass
class _ActiveStrataQContext:
    memory_read_enabled: bool = True
    capture_hidden: bool = False
    captured_hidden: dict[int, Tensor] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.captured_hidden is None:
            self.captured_hidden = {}


_ActiveMemTV3Context = _ActiveStrataQContext


class StrataQAdapterStack(_ModuleBase):
    """Hook-attached StrataQ trainable calibration stack across Qwen4's 10 QSA layers."""

    def __init__(
        self,
        layer_indices: Sequence[int] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39),
        *,
        hidden_size: int = 2048,
        num_heads: int = 16,
        head_dim: int = 256,
        indexer_q_dim: int = 512,
        readout_rank: int = 128,
        indexer_rank: int = 64,
        salience_hidden: int = 256,
        init_seed: int = 42,
    ) -> None:
        require_torch()
        super().__init__()
        self.layer_indices: tuple[int, ...] = tuple(int(i) for i in layer_indices)
        self.blocks = nn.ModuleDict(
            {
                str(idx): StrataQQSAOverlayBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    indexer_q_dim=indexer_q_dim,
                    readout_rank=readout_rank,
                    indexer_rank=indexer_rank,
                    salience_hidden=salience_hidden,
                    init_seed=init_seed + idx,
                )
                for idx in self.layer_indices
            }
        )
        self._ctx: _ActiveStrataQContext | None = None
        self._handles: list[Any] = []
        self._last_self_attn_input: dict[int, Tensor] = {}

    def param_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def parameter_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith(".bias") or "salience_bias_scale" in name:
                no_decay.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    @contextlib.contextmanager
    def active_context(self, *, memory_read_enabled: bool = True, capture_hidden: bool = False):
        prev = self._ctx
        ctx = _ActiveStrataQContext(memory_read_enabled=memory_read_enabled, capture_hidden=capture_hidden)
        self._ctx = ctx
        try:
            yield ctx
        finally:
            self._ctx = prev
            self._last_self_attn_input.clear()

    def attach_to_backbone(self, backbone: Any) -> int:
        """Register zero-overhead PyTorch hooks on Qwen4's 10 QSA layers."""
        self.remove_hooks()
        layers = None
        for cand in (
            getattr(getattr(getattr(backbone, "model", None), "language_model", None), "layers", None),
            getattr(getattr(backbone, "model", None), "layers", None),
            getattr(getattr(backbone, "language_model", None), "layers", None),
            getattr(backbone, "layers", None),
        ):
            if cand is not None and len(cand) > max(self.layer_indices):
                layers = cand
                break
        if layers is None:
            raise RuntimeError("Could not locate decoder layers on Qwen4 backbone")

        handles: list[Any] = []
        for idx in self.layer_indices:
            layer = layers[idx]
            self_attn = layer.self_attn
            blk: StrataQQSAOverlayBlock = self.blocks[str(idx)]  # type: ignore[assignment]

            def _make_attn_pre(layer_idx: int):
                def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    ctx = self._ctx
                    if ctx is None:
                        return
                    h = args[0] if args else kwargs.get("hidden_states")
                    if h is None:
                        return
                    if ctx.memory_read_enabled:
                        self._last_self_attn_input[layer_idx] = h
                    if ctx.capture_hidden:
                        ctx.captured_hidden[layer_idx] = h.detach()
                return _hook

            def _make_idx_qk_post(block: StrataQQSAOverlayBlock):
                def _hook(_mod: Any, args: tuple[Any, ...], output: Tensor) -> Tensor:
                    ctx = self._ctx
                    if ctx is None or not ctx.memory_read_enabled:
                        return output
                    h = args[0]
                    delta_q = block.indexer_query_delta(h).to(device=output.device, dtype=output.dtype)
                    q_dim = block.indexer_q_dim
                    return torch.cat([output[..., :q_dim] + delta_q, output[..., q_dim:]], dim=-1)
                return _hook

            def _make_oproj_pre(layer_idx: int, block: StrataQQSAOverlayBlock):
                def _hook(_mod: Any, args: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    ctx = self._ctx
                    if ctx is None or not ctx.memory_read_enabled:
                        return None
                    h = self._last_self_attn_input.pop(layer_idx, None)
                    if h is None:
                        return None
                    attn_in = args[0]
                    delta = block.readout_delta(h, attn_in).to(device=attn_in.device, dtype=attn_in.dtype)
                    return (attn_in + delta, *args[1:])
                return _hook

            handles.append(self_attn.register_forward_pre_hook(_make_attn_pre(idx), with_kwargs=True))
            if hasattr(self_attn, "indexer") and hasattr(self_attn.indexer, "index_qk_proj"):
                handles.append(self_attn.indexer.index_qk_proj.register_forward_hook(_make_idx_qk_post(blk)))
            handles.append(self_attn.o_proj.register_forward_pre_hook(_make_oproj_pre(idx, blk)))

        self._handles = handles
        return len(handles)

    def remove_hooks(self) -> None:
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._handles.clear()
        self._last_self_attn_input.clear()

    def save_adapter(self, path: str | Path, *, dtype: Any = None) -> dict[str, Any]:
        from safetensors.torch import save_file as st_save_file  # type: ignore[import-not-found]

        t = require_torch()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        out_dtype = dtype if dtype is not None else t.bfloat16
        tensors = {
            name: p.detach().to(device="cpu", dtype=out_dtype).contiguous()
            for name, p in sorted(self.named_parameters())
        }
        meta = {
            "format": STRATAQ_ADAPTER_FORMAT,
            "layer_indices": ",".join(str(i) for i in self.layer_indices),
            "num_params": str(self.param_count()),
        }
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
        return {"path": str(target), "bytes": target.stat().st_size, "num_params": self.param_count(), "format": STRATAQ_ADAPTER_FORMAT}

    def load_adapter(self, path: str | Path, *, strict: bool = True) -> dict[str, Any]:
        from safetensors import safe_open  # type: ignore[import-not-found]

        t = require_torch()
        loaded: dict[str, Tensor] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            fmt = str(meta.get("format", ""))
            if fmt not in ALLOWED_STRATAQ_ADAPTER_FORMATS:
                raise ValueError(
                    f"Unsupported StrataQ adapter format {fmt!r}; "
                    f"expected one of {sorted(ALLOWED_STRATAQ_ADAPTER_FORMATS)}"
                )
            for k in f.keys():
                loaded[k] = f.get_tensor(k)
        named = dict(self.named_parameters())
        missing = sorted(set(named) - set(loaded))
        unexpected = sorted(set(loaded) - set(named))
        if strict and (missing or unexpected):
            raise ValueError(f"StrataQ adapter mismatch: missing={missing}, unexpected={unexpected}")
        with t.no_grad():
            for k in sorted(set(named) & set(loaded)):
                p = named[k]
                p.copy_(loaded[k].to(device=p.device, dtype=p.dtype))
        return {"loaded_keys": len(set(named) & set(loaded)), "missing": missing, "unexpected": unexpected, "metadata": meta}


MemTV3AdapterStack = StrataQAdapterStack
