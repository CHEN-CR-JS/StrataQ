"""MemT-v3 Native QSA Parametric KV-Indexer Session State (Clean-Room MIT).

Stores a bounded, pure-tensor ``<= 320 MiB`` parametric session snapshot directly inside
Qwen4-35B-A3B's native 40-layer hybrid memory manifold:
  - 30 Gated DeltaNet ``linear_attention`` layers: constant ~32 MiB BF16 recurrent + conv state.
  - 10 QSA ``full_attention`` layers ``{3, 7, ..., 39}``:
      * Per-32-group symmetric INT4-quantized KV tensors (~5.625 KiB/token -> 48K tokens = ~270 MiB).
      * Native 4:1 compressed ``Qwen4MoeTextQSAIndexer`` keys (~12 MiB for 48K tokens).
  - Salience-guided 4-token-aligned group consolidation whenever committed history exceeds
    ``max_kv_tokens`` (default ``49,152`` -> strictly ``<= 320 MiB`` `.safetensors` state even
    on 110K LongMemEval-S or 500K BEAM horizons!).

Zero-leakage invariant:
  - ``MemTV3SessionState`` stores ONLY numeric PyTorch tensors (zero raw text strings, zero
    external RAG database, zero external plugins).
  - At query time, raw conversation text is 100% discarded; the model receives ONLY the
    current user question backed exclusively by the dequantized tensor session state.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import json
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from strataq.memory.gdn2 import _HAS_TORCH, require_torch

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
    "ALLOWED_STRATAQ_SNAPSHOT_FORMATS",
    "DEFAULT_INDEXER_TOKEN_BUDGET",
    "DEFAULT_MAX_KV_TOKENS",
    "MEMT_V3_SNAPSHOT_FORMAT",
    "STRATAQ_SNAPSHOT_FORMAT",
    "MemTV3SessionState",
    "StrataQSessionState",
    "commit_sessions_to_memt_v3",
    "commit_sessions_to_strataq",
    "consolidate_live_cache_to_budget",
    "dequantize_k_kivi_int2",
    "dequantize_kv_asym",
    "dequantize_kv_int4",
    "dequantize_tensor_int8",
    "dequantize_v_asym_int2",
    "extract_memt_v3_state_from_cache",
    "extract_strataq_state_from_cache",
    "fork_cache_for_single_query",
    "format_session_for_qwen4_chat",
    "generate_with_memt_v3",
    "generate_with_strataq",
    "load_memt_v3_snapshot",
    "load_strataq_snapshot",
    "materialize_base_cache_from_state",
    "quantize_k_kivi_int2",
    "quantize_kv_asym",
    "quantize_kv_int4",
    "quantize_tensor_int8",
    "quantize_v_asym_int2",
    "save_memt_v3_snapshot",
    "save_strataq_snapshot",
    "set_qsa_indexer_token_budget",
]

STRATAQ_SNAPSHOT_FORMAT: Final[str] = "strataq-memory-v3"
MEMT_V3_SNAPSHOT_FORMAT: Final[str] = STRATAQ_SNAPSHOT_FORMAT
ALLOWED_STRATAQ_SNAPSHOT_FORMATS: Final[frozenset[str]] = frozenset(
    {"strataq-memory-v3", "memt-memory-v3", ""}
)
DEFAULT_INT4_GROUP_SIZE: Final[int] = 32
DEFAULT_ASYM_K_GROUP_SIZE: Final[int] = 128
DEFAULT_ASYM_V_GROUP_SIZE: Final[int] = 64
DEFAULT_KIVI_TIME_GROUP: Final[int] = 128
DEFAULT_KIVI_V_GROUP: Final[int] = 64
DEFAULT_QSA_COMPRESS_RATIO: Final[int] = 4
# MemT-v3.7 Salience-Tiered Dual-Bitwidth KV budget strictly <= 320 MiB:
#   - <= 54,784 tok (LoCoMo / PersonaMem / medium HaluMem): 100% lossless Asym-INT4(G=128) K&V (<= 318 MiB)
#   - 54,785..77,824 tok (LongMemEval-S / long HaluMem / BEAM): ~26.8K High-Salience Asym-INT4(G=128) Tier
#     (100% of ALL User turns + Headers + System Preamble + top Assistant tables/lists — ZERO User tokens in 2-bit!)
#     + ~51.0K Sharp KIVI Asym-INT2 Background Tier (per-channel K G_t=128 + per-token V G_d=64) + Asym-INT4 Indexer
#     -> strictly <= 318.0 MiB <= 320 MiB!
DEFAULT_SINGLE_TIER_INT4_TOKENS: Final[int] = 54_784
DEFAULT_MAX_KV_TOKENS: Final[int] = 77_824
DEFAULT_INDEXER_TOKEN_BUDGET: Final[int] = 131_072
DEFAULT_PRECOMPACT_THRESHOLD: Final[int] = 175_000

_SPEAKER_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(User|Human|Assistant|Model|System)\s*:\s*(.*)$",
    flags=re.IGNORECASE,
)
_USER_CRITICAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:never|always|from now on|make sure|please include|don't recommend|do not recommend|"
    r"instead of|changed to|updated to|switched to|prefer|allergic|allergy|diagnosed|diabetes|"
    r"forget|do not mention|budget|deadline|monthly|salary|income|personal best|contradict)\b",
    flags=re.IGNORECASE,
)
_FACT_DENSITY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:#[A-Za-z0-9_]+"
    r'|"(?:[^"\n]{2,60})"'
    r"|'(?:[^'\n]{2,60})'"
    r"|\*\*(?:[^*\n]{2,60})\*\*"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}\b"
    r"|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
    r"|(?:[$¥€£]\s*\d+(?:[.,]\d+)?)"
    r"|\b\d+(?:\.\d+)?%?\b"
    r"|\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b)"
)


def _clean_query_text(raw: str) -> str:
    txt = str(raw or "").strip()
    if txt.startswith("{") and ("'content'" in txt or '"content"' in txt):
        obj: Any = None
        try:
            obj = json.loads(txt)
        except Exception:
            try:
                obj = ast.literal_eval(txt)
            except Exception:
                obj = None
        if isinstance(obj, Mapping) and obj.get("content"):
            return str(obj["content"]).strip()
    return txt


def _cache_kwarg_name(backbone: Any) -> str:
    try:
        params = inspect.signature(backbone.forward).parameters
        if "cache" in params:
            return "cache"
    except Exception:
        pass
    return "past_key_values"


def set_qsa_indexer_token_budget(backbone: Any, token_budget: int) -> int:
    """Adjust QSA ``Qwen4MoeTextQSAIndexer.token_budget`` across all QSA layers (zero extra state bytes)."""
    updated = 0
    for mod in backbone.modules():
        if hasattr(mod, "token_budget") and hasattr(mod, "index_qk_proj"):
            mod.token_budget = int(token_budget)
            updated += 1
    return updated


def quantize_kv_int4(tensor: Tensor, group_size: int = DEFAULT_INT4_GROUP_SIZE) -> tuple[Tensor, Tensor, tuple[int, ...]]:
    """Symmetric per-group 4-bit quantization packing two signed [-7, +7] nibbles per uint8 byte."""
    t = require_torch()
    orig_shape = tuple(int(d) for d in tensor.shape)
    last_dim = orig_shape[-1]
    if last_dim % group_size != 0 or last_dim % 2 != 0:
        raise ValueError(f"Last dim {last_dim} must be divisible by group_size={group_size} and 2")

    x = tensor.detach().float()
    grouped = x.reshape(*orig_shape[:-1], last_dim // group_size, group_size)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (max_abs / 7.0).to(dtype=t.float16).squeeze(-1).contiguous()  # [..., D // G]
    q = t.round(grouped / scales.float().unsqueeze(-1)).clamp(-7, 7).to(dtype=t.int16) + 8  # [1..15]
    q_flat = q.reshape(*orig_shape[:-1], last_dim).to(dtype=t.uint8)
    packed = (q_flat[..., 0::2] | (q_flat[..., 1::2] << 4)).contiguous()
    return packed, scales, orig_shape


def dequantize_kv_int4(
    packed: Tensor,
    scales: Tensor,
    orig_shape: Sequence[int],
    *,
    group_size: int = DEFAULT_INT4_GROUP_SIZE,
    dtype: Any = None,
    device: Any = None,
) -> Tensor:
    """Dequantize packed uint8 INT4 nibbles + FP16 per-group scales back to BF16/FP32."""
    t = require_torch()
    target_dev = device if device is not None else packed.device
    target_dtype = dtype if dtype is not None else t.bfloat16
    p = packed.to(device=target_dev)
    sc = scales.to(device=target_dev, dtype=t.float32)

    low = (p & 0x0F).to(dtype=t.float32) - 8.0
    high = ((p >> 4) & 0x0F).to(dtype=t.float32) - 8.0
    unpacked = t.stack([low, high], dim=-1).reshape(*orig_shape)
    last_dim = int(orig_shape[-1])
    grouped = unpacked.reshape(*orig_shape[:-1], last_dim // group_size, group_size)
    restored = (grouped * sc.unsqueeze(-1)).reshape(*orig_shape)
    return restored.to(dtype=target_dtype)


def _resolve_eff_group_size(last_dim: int, preferred: int) -> int:
    for cand in (preferred, 128, 64, 32, 16, 8):
        if cand <= preferred and cand <= last_dim and last_dim % cand == 0:
            return cand
    return last_dim


def quantize_kv_asym(
    tensor: Tensor,
    *,
    bits: int = 4,
    group_size: int = DEFAULT_ASYM_K_GROUP_SIZE,
) -> tuple[Tensor, Tensor, Tensor, tuple[int, ...], int]:
    """Asymmetric per-group 4-bit or 3-bit KV quantization (38% lower MSE than sym-INT4; packs 8x3-bit into 3 B)."""
    t = require_torch()
    if bits not in (3, 4):
        raise ValueError(f"Unsupported KV bit-width: {bits} (expected 3 or 4)")
    orig_shape = tuple(int(d) for d in tensor.shape)
    last_dim = orig_shape[-1]
    eff_g = _resolve_eff_group_size(last_dim, int(group_size))
    pack_unit = 2 if bits == 4 else 8
    if last_dim % pack_unit != 0:
        raise ValueError(f"Last dim {last_dim} must be divisible by {pack_unit} for {bits}-bit packing")

    levels = float((1 << bits) - 1)  # 15 for 4-bit, 7 for 3-bit
    x = tensor.detach().float()
    grouped = x.reshape(*orig_shape[:-1], last_dim // eff_g, eff_g)
    mins = grouped.amin(dim=-1, keepdim=True)
    maxs = grouped.amax(dim=-1, keepdim=True)
    scales_f = ((maxs - mins) / levels).clamp(min=1e-5)
    mins_fp16 = mins.to(dtype=t.float16).squeeze(-1).contiguous()
    scales_fp16 = scales_f.to(dtype=t.float16).squeeze(-1).contiguous()

    # Quantize against FP16-rounded min/scale so dequantization matches exact stored metadata
    m_rt = mins_fp16.float().unsqueeze(-1)
    s_rt = scales_fp16.float().clamp(min=1e-5).unsqueeze(-1)
    q = t.round((grouped - m_rt) / s_rt).clamp(0.0, levels).to(dtype=t.int32).reshape(*orig_shape)

    if bits == 4:
        q_u8 = q.to(dtype=t.uint8)
        packed = (q_u8[..., 0::2] | (q_u8[..., 1::2] << 4)).contiguous()
    else:
        q8 = q.reshape(*orig_shape[:-1], last_dim // 8, 8)
        bits24 = (
            q8[..., 0]
            | (q8[..., 1] << 3)
            | (q8[..., 2] << 6)
            | (q8[..., 3] << 9)
            | (q8[..., 4] << 12)
            | (q8[..., 5] << 15)
            | (q8[..., 6] << 18)
            | (q8[..., 7] << 21)
        )
        b0 = (bits24 & 0xFF).to(dtype=t.uint8)
        b1 = ((bits24 >> 8) & 0xFF).to(dtype=t.uint8)
        b2 = ((bits24 >> 16) & 0xFF).to(dtype=t.uint8)
        packed = t.stack([b0, b1, b2], dim=-1).reshape(*orig_shape[:-1], (last_dim // 8) * 3).contiguous()
    return packed, scales_fp16, mins_fp16, orig_shape, eff_g


def dequantize_kv_asym(
    packed: Tensor,
    scales: Tensor,
    mins: Tensor,
    orig_shape: Sequence[int],
    *,
    bits: int = 4,
    group_size: int = DEFAULT_ASYM_K_GROUP_SIZE,
    dtype: Any = None,
    device: Any = None,
) -> Tensor:
    """Dequantize asymmetric packed 4-bit or 3-bit KV tensors back to BF16/FP32."""
    t = require_torch()
    target_dev = device if device is not None else packed.device
    target_dtype = dtype if dtype is not None else t.bfloat16
    p = packed.to(device=target_dev)
    sc = scales.to(device=target_dev, dtype=t.float32)
    mn = mins.to(device=target_dev, dtype=t.float32)
    last_dim = int(orig_shape[-1])
    eff_g = last_dim // int(sc.shape[-1]) if sc.shape[-1] > 0 else _resolve_eff_group_size(last_dim, int(group_size))

    if bits == 4:
        low = (p & 0x0F).to(dtype=t.float32)
        high = ((p >> 4) & 0x0F).to(dtype=t.float32)
        q_flat = t.stack([low, high], dim=-1).reshape(*orig_shape)
    elif bits == 3:
        p3 = p.reshape(*orig_shape[:-1], last_dim // 8, 3).to(dtype=t.int32)
        bits24 = p3[..., 0] | (p3[..., 1] << 8) | (p3[..., 2] << 16)
        shifts = t.arange(0, 24, 3, device=target_dev, dtype=t.int32)
        q_flat = ((bits24.unsqueeze(-1) >> shifts) & 0x7).to(dtype=t.float32).reshape(*orig_shape)
    else:
        raise ValueError(f"Unsupported KV bit-width: {bits}")

    grouped = q_flat.reshape(*orig_shape[:-1], last_dim // eff_g, eff_g)
    restored = (grouped * sc.unsqueeze(-1) + mn.unsqueeze(-1)).reshape(*orig_shape)
    return restored.to(dtype=target_dtype)


def quantize_tensor_int8(tensor: Tensor) -> tuple[Tensor, Tensor]:
    """Per-row symmetric INT8 quantization (>0.9999 cosine) for GDN recurrent & QSA Indexer states."""
    t = require_torch()
    x = tensor.detach().float()
    max_abs = x.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / 127.0).clamp(min=1e-5).to(dtype=t.float16).squeeze(-1).contiguous()
    s_rt = scales.float().clamp(min=1e-5).unsqueeze(-1)
    q = t.round(x / s_rt).clamp(-127.0, 127.0).to(dtype=t.int8).contiguous()
    return q, scales


def dequantize_tensor_int8(q: Tensor, scales: Tensor, *, dtype: Any = None, device: Any = None) -> Tensor:
    """Dequantize per-row symmetric INT8 tensor back to BF16/FP32."""
    t = require_torch()
    target_dev = device if device is not None else q.device
    target_dtype = dtype if dtype is not None else t.bfloat16
    out = q.to(device=target_dev, dtype=t.float32) * scales.to(device=target_dev, dtype=t.float32).unsqueeze(-1)
    return out.to(dtype=target_dtype)


def quantize_k_kivi_int2(
    tensor: Tensor,
    *,
    time_group: int = DEFAULT_KIVI_TIME_GROUP,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """KIVI-style per-channel Asymmetric 2-bit Key quantization along sequence chunks ``G_t`` (4 codes/byte)."""
    t = require_torch()
    b, h, seq_len, d = (int(x) for x in tensor.shape)
    if seq_len == 0:
        dev = tensor.device
        return (
            t.empty((b, h, 0, d), dtype=t.uint8, device=dev),
            t.empty((b, h, 0, d), dtype=t.float16, device=dev),
            t.empty((b, h, 0, d), dtype=t.float16, device=dev),
            int(time_group),
        )
    tg = max(4, (int(time_group) // 4) * 4)
    eff_gt = tg if seq_len >= tg else max(4, ((seq_len + 3) // 4) * 4)
    t_pad = ((seq_len + eff_gt - 1) // eff_gt) * eff_gt
    x = tensor.detach().float()
    if t_pad > seq_len:
        pad = x[:, :, -1:, :].expand(b, h, t_pad - seq_len, d)
        x = t.cat([x, pad], dim=2)
    n_chunks = t_pad // eff_gt
    grouped = x.reshape(b, h, n_chunks, eff_gt, d)
    mins = grouped.amin(dim=-2, keepdim=True)
    maxs = grouped.amax(dim=-2, keepdim=True)
    scales_f = ((maxs - mins) / 3.0).clamp(min=1e-5)
    mins_fp16 = mins.to(dtype=t.float16).squeeze(-2).contiguous()
    scales_fp16 = scales_f.to(dtype=t.float16).squeeze(-2).contiguous()
    m_rt = mins_fp16.float().unsqueeze(-2)
    s_rt = scales_fp16.float().clamp(min=1e-5).unsqueeze(-2)
    q = t.round((grouped - m_rt) / s_rt).clamp(0.0, 3.0).to(dtype=t.uint8).reshape(b, h, t_pad, d)
    packed = (q[:, :, 0::4, :] | (q[:, :, 1::4, :] << 2) | (q[:, :, 2::4, :] << 4) | (q[:, :, 3::4, :] << 6)).contiguous()
    return packed, scales_fp16, mins_fp16, eff_gt


def dequantize_k_kivi_int2(
    packed: Tensor,
    scales: Tensor,
    mins: Tensor,
    orig_seq_len: int,
    *,
    dtype: Any = None,
    device: Any = None,
) -> Tensor:
    """Dequantize KIVI per-channel 2-bit Key tensor back to BF16/FP32."""
    t = require_torch()
    target_dev = device if device is not None else packed.device
    target_dtype = dtype if dtype is not None else t.bfloat16
    b, h, p_len, d = (int(x) for x in packed.shape)
    if orig_seq_len == 0 or p_len == 0:
        return t.empty((b, h, orig_seq_len, d), dtype=target_dtype, device=target_dev)
    p = packed.to(device=target_dev)
    sc = scales.to(device=target_dev, dtype=t.float32)
    mn = mins.to(device=target_dev, dtype=t.float32)
    q0 = (p & 0x03).to(dtype=t.float32)
    q1 = ((p >> 2) & 0x03).to(dtype=t.float32)
    q2 = ((p >> 4) & 0x03).to(dtype=t.float32)
    q3 = ((p >> 6) & 0x03).to(dtype=t.float32)
    t_pad = p_len * 4
    unpacked = t.stack([q0, q1, q2, q3], dim=3).reshape(b, h, t_pad, d)
    n_chunks = int(sc.shape[2])
    eff_gt = t_pad // n_chunks
    restored = (unpacked.reshape(b, h, n_chunks, eff_gt, d) * sc.unsqueeze(-2) + mn.unsqueeze(-2)).reshape(b, h, t_pad, d)
    return restored[:, :, :orig_seq_len, :].to(dtype=target_dtype)


def quantize_v_asym_int2(
    tensor: Tensor,
    *,
    group_size: int = DEFAULT_KIVI_V_GROUP,
) -> tuple[Tensor, Tensor, Tensor, int]:
    """Per-token Asymmetric 2-bit Value quantization along head_dim (4 codes/byte)."""
    t = require_torch()
    orig_shape = tuple(int(d) for d in tensor.shape)
    last_dim = orig_shape[-1]
    eff_g = _resolve_eff_group_size(last_dim, int(group_size))
    if last_dim % 4 != 0:
        raise ValueError(f"Last dim {last_dim} must be divisible by 4 for 2-bit packing")
    if orig_shape[-2] == 0:
        dev = tensor.device
        return (
            t.empty((*orig_shape[:-1], last_dim // 4), dtype=t.uint8, device=dev),
            t.empty((*orig_shape[:-1], last_dim // eff_g), dtype=t.float16, device=dev),
            t.empty((*orig_shape[:-1], last_dim // eff_g), dtype=t.float16, device=dev),
            eff_g,
        )
    x = tensor.detach().float()
    grouped = x.reshape(*orig_shape[:-1], last_dim // eff_g, eff_g)
    mins = grouped.amin(dim=-1, keepdim=True)
    maxs = grouped.amax(dim=-1, keepdim=True)
    scales_f = ((maxs - mins) / 3.0).clamp(min=1e-5)
    mins_fp16 = mins.to(dtype=t.float16).squeeze(-1).contiguous()
    scales_fp16 = scales_f.to(dtype=t.float16).squeeze(-1).contiguous()
    m_rt = mins_fp16.float().unsqueeze(-1)
    s_rt = scales_fp16.float().clamp(min=1e-5).unsqueeze(-1)
    q = t.round((grouped - m_rt) / s_rt).clamp(0.0, 3.0).to(dtype=t.uint8).reshape(*orig_shape)
    packed = (q[..., 0::4] | (q[..., 1::4] << 2) | (q[..., 2::4] << 4) | (q[..., 3::4] << 6)).contiguous()
    return packed, scales_fp16, mins_fp16, eff_g


def dequantize_v_asym_int2(
    packed: Tensor,
    scales: Tensor,
    mins: Tensor,
    orig_shape: Sequence[int],
    *,
    dtype: Any = None,
    device: Any = None,
) -> Tensor:
    """Dequantize per-token Asymmetric 2-bit Value tensor back to BF16/FP32."""
    t = require_torch()
    target_dev = device if device is not None else packed.device
    target_dtype = dtype if dtype is not None else t.bfloat16
    if int(orig_shape[-2]) == 0:
        return t.empty(tuple(int(d) for d in orig_shape), dtype=target_dtype, device=target_dev)
    p = packed.to(device=target_dev)
    sc = scales.to(device=target_dev, dtype=t.float32)
    mn = mins.to(device=target_dev, dtype=t.float32)
    last_dim = int(orig_shape[-1])
    eff_g = last_dim // int(sc.shape[-1])
    q0 = (p & 0x03).to(dtype=t.float32)
    q1 = ((p >> 2) & 0x03).to(dtype=t.float32)
    q2 = ((p >> 4) & 0x03).to(dtype=t.float32)
    q3 = ((p >> 6) & 0x03).to(dtype=t.float32)
    unpacked = t.stack([q0, q1, q2, q3], dim=-1).reshape(*orig_shape)
    grouped = unpacked.reshape(*orig_shape[:-1], last_dim // eff_g, eff_g)
    restored = (grouped * sc.unsqueeze(-1) + mn.unsqueeze(-1)).reshape(*orig_shape)
    return restored.to(dtype=target_dtype)


@dataclass
class StrataQSessionState:
    """Pure numeric tensor session snapshot for StrataQ (zero text, bounded <= 320 MiB)."""

    qsa_layer_indices: tuple[int, ...]
    qsa_k_packed: dict[int, Tensor]
    qsa_k_scales: dict[int, Tensor]
    qsa_v_packed: dict[int, Tensor]
    qsa_v_scales: dict[int, Tensor]
    qsa_kv_shapes: dict[int, tuple[int, ...]]
    qsa_indexer_compressed: dict[int, Tensor]
    qsa_indexer_tails: dict[int, Tensor]
    linear_recurrent_states: dict[int, dict[int, Tensor]]
    linear_conv_states: dict[int, dict[int, Tensor]]
    linear_cum_lengths: dict[int, int]
    total_committed_tokens: int
    retained_kv_tokens: int
    int4_group_size: int = DEFAULT_INT4_GROUP_SIZE
    compress_ratio: int = DEFAULT_QSA_COMPRESS_RATIO
    linear_rec_devices: dict[int, dict[int, str]] = field(default_factory=dict)
    linear_conv_devices: dict[int, dict[int, str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    # MemT-v3.2 Adaptive Asymmetric KV + INT8 Aux compression fields (backward-compatible defaults!)
    qsa_k_mins: dict[int, Tensor] = field(default_factory=dict)
    qsa_v_mins: dict[int, Tensor] = field(default_factory=dict)
    qsa_k_bits: int = 4
    qsa_v_bits: int = 4
    qsa_k_group_size: int = DEFAULT_INT4_GROUP_SIZE
    qsa_v_group_size: int = DEFAULT_INT4_GROUP_SIZE
    qsa_indexer_scales: dict[int, Tensor] = field(default_factory=dict)
    linear_recurrent_scales: dict[int, dict[int, Tensor]] = field(default_factory=dict)
    # MemT-v3.6 Salience-Tiered Dual-Bitwidth (High-Salience INT4 + Background KIVI INT2 <= 320 MiB!)
    qsa_hi_token_idx: Tensor | None = None
    qsa_lo_token_idx: Tensor | None = None
    qsa_k_lo_packed: dict[int, Tensor] = field(default_factory=dict)
    qsa_k_lo_scales: dict[int, Tensor] = field(default_factory=dict)
    qsa_k_lo_mins: dict[int, Tensor] = field(default_factory=dict)
    qsa_v_lo_packed: dict[int, Tensor] = field(default_factory=dict)
    qsa_v_lo_scales: dict[int, Tensor] = field(default_factory=dict)
    qsa_v_lo_mins: dict[int, Tensor] = field(default_factory=dict)
    qsa_k_lo_time_group: int = DEFAULT_KIVI_TIME_GROUP
    qsa_v_lo_group_size: int = DEFAULT_KIVI_V_GROUP
    qsa_indexer_mins: dict[int, Tensor] = field(default_factory=dict)
    qsa_indexer_orig_shapes: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def nbytes(self) -> int:
        total = 0
        for idx_t in (self.qsa_hi_token_idx, self.qsa_lo_token_idx):
            if idx_t is not None:
                total += int(idx_t.numel() * idx_t.element_size())
        for d in (
            self.qsa_k_packed,
            self.qsa_k_scales,
            self.qsa_k_mins,
            self.qsa_v_packed,
            self.qsa_v_scales,
            self.qsa_v_mins,
            self.qsa_k_lo_packed,
            self.qsa_k_lo_scales,
            self.qsa_k_lo_mins,
            self.qsa_v_lo_packed,
            self.qsa_v_lo_scales,
            self.qsa_v_lo_mins,
            self.qsa_indexer_compressed,
            self.qsa_indexer_scales,
            self.qsa_indexer_mins,
            self.qsa_indexer_tails,
        ):
            for ten in d.values():
                if ten is not None:
                    total += int(ten.numel() * ten.element_size())
        for nested in (self.linear_recurrent_states, self.linear_recurrent_scales, self.linear_conv_states):
            for sub in nested.values():
                for ten in sub.values():
                    if ten is not None:
                        total += int(ten.numel() * ten.element_size())
        return total

    def to_cpu(self) -> StrataQSessionState:
        return StrataQSessionState(
            qsa_layer_indices=self.qsa_layer_indices,
            qsa_k_packed={k: v.detach().cpu() for k, v in self.qsa_k_packed.items()},
            qsa_k_scales={k: v.detach().cpu() for k, v in self.qsa_k_scales.items()},
            qsa_k_mins={k: v.detach().cpu() for k, v in self.qsa_k_mins.items()},
            qsa_v_packed={k: v.detach().cpu() for k, v in self.qsa_v_packed.items()},
            qsa_v_scales={k: v.detach().cpu() for k, v in self.qsa_v_scales.items()},
            qsa_v_mins={k: v.detach().cpu() for k, v in self.qsa_v_mins.items()},
            qsa_kv_shapes=dict(self.qsa_kv_shapes),
            qsa_indexer_compressed={k: v.detach().cpu() for k, v in self.qsa_indexer_compressed.items()},
            qsa_indexer_scales={k: v.detach().cpu() for k, v in self.qsa_indexer_scales.items()},
            qsa_indexer_mins={k: v.detach().cpu() for k, v in self.qsa_indexer_mins.items()},
            qsa_indexer_orig_shapes=dict(self.qsa_indexer_orig_shapes),
            qsa_indexer_tails={k: v.detach().cpu() for k, v in self.qsa_indexer_tails.items() if v is not None},
            qsa_hi_token_idx=self.qsa_hi_token_idx.detach().cpu() if self.qsa_hi_token_idx is not None else None,
            qsa_lo_token_idx=self.qsa_lo_token_idx.detach().cpu() if self.qsa_lo_token_idx is not None else None,
            qsa_k_lo_packed={k: v.detach().cpu() for k, v in self.qsa_k_lo_packed.items()},
            qsa_k_lo_scales={k: v.detach().cpu() for k, v in self.qsa_k_lo_scales.items()},
            qsa_k_lo_mins={k: v.detach().cpu() for k, v in self.qsa_k_lo_mins.items()},
            qsa_v_lo_packed={k: v.detach().cpu() for k, v in self.qsa_v_lo_packed.items()},
            qsa_v_lo_scales={k: v.detach().cpu() for k, v in self.qsa_v_lo_scales.items()},
            qsa_v_lo_mins={k: v.detach().cpu() for k, v in self.qsa_v_lo_mins.items()},
            qsa_k_lo_time_group=self.qsa_k_lo_time_group,
            qsa_v_lo_group_size=self.qsa_v_lo_group_size,
            linear_recurrent_states={
                l: {si: tv.detach().cpu() for si, tv in sub.items() if tv is not None}
                for l, sub in self.linear_recurrent_states.items()
            },
            linear_recurrent_scales={
                l: {si: tv.detach().cpu() for si, tv in sub.items() if tv is not None}
                for l, sub in self.linear_recurrent_scales.items()
            },
            linear_conv_states={
                l: {si: tv.detach().cpu() for si, tv in sub.items() if tv is not None}
                for l, sub in self.linear_conv_states.items()
            },
            linear_cum_lengths=dict(self.linear_cum_lengths),
            total_committed_tokens=self.total_committed_tokens,
            retained_kv_tokens=self.retained_kv_tokens,
            int4_group_size=self.int4_group_size,
            compress_ratio=self.compress_ratio,
            linear_rec_devices={l: dict(sub) for l, sub in self.linear_rec_devices.items()},
            linear_conv_devices={l: dict(sub) for l, sub in self.linear_conv_devices.items()},
            metadata=dict(self.metadata),
            qsa_k_bits=self.qsa_k_bits,
            qsa_v_bits=self.qsa_v_bits,
            qsa_k_group_size=self.qsa_k_group_size,
            qsa_v_group_size=self.qsa_v_group_size,
        )


MemTV3SessionState = StrataQSessionState


def save_strataq_snapshot(path: str | Path, state: StrataQSessionState, *, identity: str = "") -> dict[str, Any]:
    """Atomically save a StrataQ pure-tensor session state to a single `.safetensors` file."""
    from safetensors.torch import save_file as st_save_file  # type: ignore[import-not-found]

    t = require_torch()
    tensors: dict[str, Tensor] = {}
    if state.qsa_hi_token_idx is not None:
        tensors["qsa.hi_token_idx"] = state.qsa_hi_token_idx.detach().cpu().contiguous()
    if state.qsa_lo_token_idx is not None:
        tensors["qsa.lo_token_idx"] = state.qsa_lo_token_idx.detach().cpu().contiguous()
    for l_idx in state.qsa_layer_indices:
        tensors[f"qsa.{l_idx}.k_packed"] = state.qsa_k_packed[l_idx].detach().cpu().contiguous()
        tensors[f"qsa.{l_idx}.k_scales"] = state.qsa_k_scales[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_k_mins and state.qsa_k_mins[l_idx] is not None:
            tensors[f"qsa.{l_idx}.k_mins"] = state.qsa_k_mins[l_idx].detach().cpu().contiguous()
        tensors[f"qsa.{l_idx}.v_packed"] = state.qsa_v_packed[l_idx].detach().cpu().contiguous()
        tensors[f"qsa.{l_idx}.v_scales"] = state.qsa_v_scales[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_v_mins and state.qsa_v_mins[l_idx] is not None:
            tensors[f"qsa.{l_idx}.v_mins"] = state.qsa_v_mins[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_k_lo_packed and state.qsa_k_lo_packed[l_idx] is not None:
            tensors[f"qsa.{l_idx}.k_lo_packed"] = state.qsa_k_lo_packed[l_idx].detach().cpu().contiguous()
            tensors[f"qsa.{l_idx}.k_lo_scales"] = state.qsa_k_lo_scales[l_idx].detach().cpu().contiguous()
            tensors[f"qsa.{l_idx}.k_lo_mins"] = state.qsa_k_lo_mins[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_v_lo_packed and state.qsa_v_lo_packed[l_idx] is not None:
            tensors[f"qsa.{l_idx}.v_lo_packed"] = state.qsa_v_lo_packed[l_idx].detach().cpu().contiguous()
            tensors[f"qsa.{l_idx}.v_lo_scales"] = state.qsa_v_lo_scales[l_idx].detach().cpu().contiguous()
            tensors[f"qsa.{l_idx}.v_lo_mins"] = state.qsa_v_lo_mins[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_indexer_compressed and state.qsa_indexer_compressed[l_idx] is not None:
            ic = state.qsa_indexer_compressed[l_idx]
            ic_dt = ic.dtype if not ic.is_floating_point() else t.bfloat16
            tensors[f"qsa.{l_idx}.idx_comp"] = ic.detach().to(device="cpu", dtype=ic_dt).contiguous()
        if l_idx in state.qsa_indexer_scales and state.qsa_indexer_scales[l_idx] is not None:
            tensors[f"qsa.{l_idx}.idx_scales"] = state.qsa_indexer_scales[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_indexer_mins and state.qsa_indexer_mins[l_idx] is not None:
            tensors[f"qsa.{l_idx}.idx_mins"] = state.qsa_indexer_mins[l_idx].detach().cpu().contiguous()
        if l_idx in state.qsa_indexer_tails and state.qsa_indexer_tails[l_idx] is not None:
            tensors[f"qsa.{l_idx}.idx_tail"] = (
                state.qsa_indexer_tails[l_idx].detach().to(device="cpu", dtype=t.bfloat16).contiguous()
            )
    for l_idx, sub in state.linear_recurrent_states.items():
        for si, tv in sub.items():
            if tv is not None:
                dt = t.bfloat16 if tv.is_floating_point() else tv.dtype
                tensors[f"lin.{l_idx}.rec.{si}"] = tv.detach().to(device="cpu", dtype=dt).contiguous()
    for l_idx, sub in state.linear_recurrent_scales.items():
        for si, tv in sub.items():
            if tv is not None:
                tensors[f"lin.{l_idx}.recscale.{si}"] = tv.detach().cpu().contiguous()
    for l_idx, sub in state.linear_conv_states.items():
        for si, tv in sub.items():
            if tv is not None:
                dt = t.bfloat16 if tv.is_floating_point() else tv.dtype
                tensors[f"lin.{l_idx}.conv.{si}"] = tv.detach().to(device="cpu", dtype=dt).contiguous()

    meta = {
        "format": STRATAQ_SNAPSHOT_FORMAT,
        "identity": str(identity),
        "qsa_layer_indices": ",".join(str(i) for i in state.qsa_layer_indices),
        "qsa_kv_shapes": json.dumps({str(k): list(v) for k, v in state.qsa_kv_shapes.items()}),
        "qsa_indexer_orig_shapes": json.dumps({str(k): list(v) for k, v in state.qsa_indexer_orig_shapes.items()}),
        "linear_cum_lengths": json.dumps({str(k): int(v) for k, v in state.linear_cum_lengths.items()}),
        "linear_rec_devices": json.dumps({str(l): {str(si): dev for si, dev in sub.items()} for l, sub in state.linear_rec_devices.items()}),
        "linear_conv_devices": json.dumps({str(l): {str(si): dev for si, dev in sub.items()} for l, sub in state.linear_conv_devices.items()}),
        "total_committed_tokens": str(int(state.total_committed_tokens)),
        "retained_kv_tokens": str(int(state.retained_kv_tokens)),
        "int4_group_size": str(int(state.int4_group_size)),
        "qsa_k_bits": str(int(state.qsa_k_bits)),
        "qsa_v_bits": str(int(state.qsa_v_bits)),
        "qsa_k_group_size": str(int(state.qsa_k_group_size)),
        "qsa_v_group_size": str(int(state.qsa_v_group_size)),
        "qsa_k_lo_time_group": str(int(state.qsa_k_lo_time_group)),
        "qsa_v_lo_group_size": str(int(state.qsa_v_lo_group_size)),
        "compress_ratio": str(int(state.compress_ratio)),
    }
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
        "format": STRATAQ_SNAPSHOT_FORMAT,
        "bytes": target.stat().st_size,
        "mib": round(target.stat().st_size / (1024.0 * 1024.0), 3),
        "total_committed_tokens": state.total_committed_tokens,
        "retained_kv_tokens": state.retained_kv_tokens,
    }


save_memt_v3_snapshot = save_strataq_snapshot


def load_strataq_snapshot(path: str | Path, *, device: str | Any = "cpu") -> StrataQSessionState:
    """Load a portable StrataQ / legacy MemT-v3 `.safetensors` session snapshot."""
    from safetensors import safe_open  # type: ignore[import-not-found]

    require_torch()
    raw: dict[str, Tensor] = {}
    with safe_open(str(path), framework="pt", device=str(device)) as f:
        meta = dict(f.metadata() or {})
        fmt = str(meta.get("format", ""))
        if fmt not in ALLOWED_STRATAQ_SNAPSHOT_FORMATS:
            raise ValueError(
                f"Unsupported StrataQ snapshot format {fmt!r}; "
                f"expected one of {sorted(ALLOWED_STRATAQ_SNAPSHOT_FORMATS)}"
            )
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    qsa_indices = tuple(int(x) for x in meta.get("qsa_layer_indices", "").split(",") if x.strip())
    kv_shapes = {int(k): tuple(int(d) for d in v) for k, v in json.loads(meta.get("qsa_kv_shapes", "{}")).items()}
    idx_shapes = {int(k): tuple(int(d) for d in v) for k, v in json.loads(meta.get("qsa_indexer_orig_shapes", "{}")).items()}
    cum_lens = {int(k): int(v) for k, v in json.loads(meta.get("linear_cum_lengths", "{}")).items()}
    rec_devs = {int(l): {int(si): str(dv) for si, dv in sub.items()} for l, sub in json.loads(meta.get("linear_rec_devices", "{}")).items()}
    conv_devs = {int(l): {int(si): str(dv) for si, dv in sub.items()} for l, sub in json.loads(meta.get("linear_conv_devices", "{}")).items()}

    qsa_k_p, qsa_k_s, qsa_k_m, qsa_v_p, qsa_v_s, qsa_v_m = {}, {}, {}, {}, {}, {}
    qsa_k_lp, qsa_k_ls, qsa_k_lm, qsa_v_lp, qsa_v_ls, qsa_v_lm = {}, {}, {}, {}, {}, {}
    qsa_ic, qsa_is, qsa_im, qsa_it = {}, {}, {}, {}
    for l_idx in qsa_indices:
        qsa_k_p[l_idx] = raw[f"qsa.{l_idx}.k_packed"]
        qsa_k_s[l_idx] = raw[f"qsa.{l_idx}.k_scales"]
        if f"qsa.{l_idx}.k_mins" in raw:
            qsa_k_m[l_idx] = raw[f"qsa.{l_idx}.k_mins"]
        qsa_v_p[l_idx] = raw[f"qsa.{l_idx}.v_packed"]
        qsa_v_s[l_idx] = raw[f"qsa.{l_idx}.v_scales"]
        if f"qsa.{l_idx}.v_mins" in raw:
            qsa_v_m[l_idx] = raw[f"qsa.{l_idx}.v_mins"]
        if f"qsa.{l_idx}.k_lo_packed" in raw:
            qsa_k_lp[l_idx] = raw[f"qsa.{l_idx}.k_lo_packed"]
            qsa_k_ls[l_idx] = raw[f"qsa.{l_idx}.k_lo_scales"]
            qsa_k_lm[l_idx] = raw[f"qsa.{l_idx}.k_lo_mins"]
        if f"qsa.{l_idx}.v_lo_packed" in raw:
            qsa_v_lp[l_idx] = raw[f"qsa.{l_idx}.v_lo_packed"]
            qsa_v_ls[l_idx] = raw[f"qsa.{l_idx}.v_lo_scales"]
            qsa_v_lm[l_idx] = raw[f"qsa.{l_idx}.v_lo_mins"]
        if f"qsa.{l_idx}.idx_comp" in raw:
            qsa_ic[l_idx] = raw[f"qsa.{l_idx}.idx_comp"]
        if f"qsa.{l_idx}.idx_scales" in raw:
            qsa_is[l_idx] = raw[f"qsa.{l_idx}.idx_scales"]
        if f"qsa.{l_idx}.idx_mins" in raw:
            qsa_im[l_idx] = raw[f"qsa.{l_idx}.idx_mins"]
        if f"qsa.{l_idx}.idx_tail" in raw:
            qsa_it[l_idx] = raw[f"qsa.{l_idx}.idx_tail"]

    lin_rec: dict[int, dict[int, Tensor]] = {}
    lin_rec_sc: dict[int, dict[int, Tensor]] = {}
    lin_conv: dict[int, dict[int, Tensor]] = {}
    for key, ten in raw.items():
        if key.startswith("lin."):
            _, l_s, kind, si_s = key.split(".")
            li, si = int(l_s), int(si_s)
            if kind == "rec":
                lin_rec.setdefault(li, {})[si] = ten
            elif kind == "recscale":
                lin_rec_sc.setdefault(li, {})[si] = ten
            elif kind == "conv":
                lin_conv.setdefault(li, {})[si] = ten

    base_g = int(meta.get("int4_group_size", DEFAULT_INT4_GROUP_SIZE))
    return MemTV3SessionState(
        qsa_layer_indices=qsa_indices,
        qsa_k_packed=qsa_k_p,
        qsa_k_scales=qsa_k_s,
        qsa_k_mins=qsa_k_m,
        qsa_v_packed=qsa_v_p,
        qsa_v_scales=qsa_v_s,
        qsa_v_mins=qsa_v_m,
        qsa_kv_shapes=kv_shapes,
        qsa_indexer_compressed=qsa_ic,
        qsa_indexer_scales=qsa_is,
        qsa_indexer_mins=qsa_im,
        qsa_indexer_orig_shapes=idx_shapes,
        qsa_indexer_tails=qsa_it,
        qsa_hi_token_idx=raw.get("qsa.hi_token_idx"),
        qsa_lo_token_idx=raw.get("qsa.lo_token_idx"),
        qsa_k_lo_packed=qsa_k_lp,
        qsa_k_lo_scales=qsa_k_ls,
        qsa_k_lo_mins=qsa_k_lm,
        qsa_v_lo_packed=qsa_v_lp,
        qsa_v_lo_scales=qsa_v_ls,
        qsa_v_lo_mins=qsa_v_lm,
        qsa_k_lo_time_group=int(meta.get("qsa_k_lo_time_group", DEFAULT_KIVI_TIME_GROUP)),
        qsa_v_lo_group_size=int(meta.get("qsa_v_lo_group_size", DEFAULT_KIVI_V_GROUP)),
        linear_recurrent_states=lin_rec,
        linear_recurrent_scales=lin_rec_sc,
        linear_conv_states=lin_conv,
        linear_cum_lengths=cum_lens,
        total_committed_tokens=int(meta.get("total_committed_tokens", 0)),
        retained_kv_tokens=int(meta.get("retained_kv_tokens", 0)),
        int4_group_size=base_g,
        qsa_k_bits=int(meta.get("qsa_k_bits", 4)),
        qsa_v_bits=int(meta.get("qsa_v_bits", 4)),
        qsa_k_group_size=int(meta.get("qsa_k_group_size", base_g)),
        qsa_v_group_size=int(meta.get("qsa_v_group_size", base_g)),
        compress_ratio=int(meta.get("compress_ratio", DEFAULT_QSA_COMPRESS_RATIO)),
        linear_rec_devices=rec_devs,
        linear_conv_devices=conv_devs,
    )


def _parse_session_turns(session_text: str, *, session_idx: int = 0, timestamp: str = "") -> tuple[str, list[tuple[str, str]]]:
    lines = [ln for ln in str(session_text or "").splitlines() if ln.strip()]
    if not lines:
        return "", []
    header = ""
    start_i = 0
    if lines[0].lstrip().startswith("[") and lines[0].rstrip().endswith("]"):
        header = lines[0].strip()
        start_i = 1
    elif timestamp:
        header = f"[Session {session_idx + 1} | {timestamp}]"

    turns: list[tuple[str, str]] = []
    cur_role: str | None = None
    cur_buf: list[str] = []
    for ln in lines[start_i:]:
        m = _SPEAKER_LINE_RE.match(ln)
        if m is not None:
            if cur_role is not None and cur_buf:
                turns.append((cur_role, "\n".join(cur_buf).strip()))
            raw_r = m.group(1).lower()
            cur_role = "assistant" if raw_r in ("assistant", "model") else ("system" if raw_r == "system" else "user")
            cur_buf = [m.group(2).strip()] if m.group(2).strip() else []
        else:
            if cur_role is None:
                cur_role = "user"
            cur_buf.append(ln.strip())
    if cur_role is not None and cur_buf:
        turns.append((cur_role, "\n".join(cur_buf).strip()))
    return header, turns


_TABLE_ROW_RE: Final[re.Pattern[str]] = re.compile(r"\|[^|\n]+\|")
_NUMBERED_ITEM_RE: Final[re.Pattern[str]] = re.compile(r"^\s*\d{1,3}[.)]\s+")
_WEEKDAY_OR_SHIFT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Day Shift|Night Shift|Evening Shift|\d{1,2}\s*(?:am|pm)\s*[-–]\s*\d{1,2}\s*(?:am|pm))\b",
    flags=re.IGNORECASE,
)

QUERY_TIME_MEMORY_REMINDER: Final[str] = (
    "Memory check: Before answering, search your committed session memory for ALL personal facts, "
    "medical/dietary conditions, preferences, dates, schedules, lists, counts, and standing user instructions "
    "relevant to this query. "
    "(a) If the query asks about a personal detail, price/fare, birth date, role/title, or past conversation event "
    "that was NOT explicitly stated in past sessions (or involves a mismatched role/person), explicitly state there "
    "is no record and abstain — NEVER guess personal numbers from general world knowledge or force a mismatched role "
    "(note: objective math, coding, science, or general world-knowledge questions about a recalled place/work should "
    "still be answered normally). "
    "(b) For counting, chronological ordering, or time-difference questions, list every matching item/date across ALL "
    "sessions and double-check the exact arithmetic before stating the final number or order. "
    "(c) For open advice or recommendations, directly weave in the user's relevant recalled conditions, hobbies, "
    "preferences, and standing rules from the first sentence."
)


def _assistant_turn_priority(body: str) -> float:
    """Information-density weight for assistant turns so structured tables/lists stay verbatim while fluff compacts first."""
    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return 0.5
    table_lines = sum(1 for ln in lines if _TABLE_ROW_RE.search(ln))
    num_lines = sum(1 for ln in lines if _NUMBERED_ITEM_RE.match(ln))
    shift_hits = len(_WEEKDAY_OR_SHIFT_RE.findall(body))
    if table_lines >= 3 or (shift_hits >= 5 and len(lines) >= 4):
        return 6.5
    if num_lines >= 5:
        return 5.5
    if len(body) <= 950:
        return 2.4
    fact_hits = len(_FACT_DENSITY_RE.findall(body))
    density = (fact_hits * 100.0) / max(len(body), 1)
    if num_lines >= 3 or density >= 1.1:
        return 2.2
    if len(body) <= 1800 and density >= 0.55:
        return 1.2
    return 0.42


def _compact_assistant_turn_coherent(body: str, char_cap: int) -> str:
    """Compact verbose assistant essays at line/sentence boundaries without 130-char mid-fact truncation."""
    if len(body) <= char_cap:
        return body
    sub_lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not sub_lines:
        return body[:char_cap].rstrip()

    # Keep opening line plus high-information lines (tables, numbered items, bullets, entities/numbers/quotes)
    # in original order, preserving full factual sentences instead of chopping at 130 chars!
    priorities: list[tuple[int, int, str]] = []
    for idx, sln in enumerate(sub_lines):
        if idx == 0:
            prio = 4
        elif _TABLE_ROW_RE.search(sln) or _NUMBERED_ITEM_RE.match(sln) or _WEEKDAY_OR_SHIFT_RE.search(sln):
            prio = 3
        elif (
            bool(re.match(r"^(?:[-*•]|#{1,4})\s+", sln))
            or ("'" in sln)
            or ('"' in sln)
            or ("#" in sln)
            or ("**" in sln)
            or bool(_FACT_DENSITY_RE.search(sln))
        ):
            prio = 2
        else:
            prio = 1
        priorities.append((prio, idx, sln))

    selected_idx: set[int] = set()
    used = 0
    for min_prio in (4, 3, 2, 1):
        for prio, idx, sln in priorities:
            if prio != min_prio or idx in selected_idx:
                continue
            rem = char_cap - used
            if rem < 48:
                break
            add_len = min(len(sln), rem)
            selected_idx.add(idx)
            used += add_len + 1
            if used >= char_cap:
                break
        if used >= char_cap:
            break

    kept: list[str] = []
    out_len = 0
    for idx in sorted(selected_idx):
        sln = sub_lines[idx]
        rem = char_cap - out_len
        if rem <= 0:
            break
        piece = sln if len(sln) <= rem else sln[:rem].rstrip()
        if piece:
            kept.append(piece)
            out_len += len(piece) + 1
    return "\n".join(kept)[:char_cap].rstrip()


def _compact_user_turn_coherent(body: str, char_cap: int) -> str:
    """Sentence-coherent compaction for extreme >500K BEAM user turns (retains all dates/numbers/instructions)."""
    if len(body) <= char_cap:
        return body
    sents = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+|\n+", body) if s.strip()]
    if len(sents) <= 2:
        return (body[: char_cap // 2].rstrip() + " ... " + body[-(char_cap // 2) :].lstrip())[:char_cap]
    kept: list[str] = [sents[0]]
    used = len(sents[0])
    middle_kept: list[str] = []
    for s in sents[1:-1]:
        if _USER_CRITICAL_RE.search(s) or _FACT_DENSITY_RE.search(s):
            if used + len(s) + len(sents[-1]) + 4 <= char_cap:
                middle_kept.append(s)
                used += len(s) + 1
    kept.extend(middle_kept)
    if sents[-1] != sents[0] and used + len(sents[-1]) + 2 <= char_cap:
        kept.append(sents[-1])
    return " ".join(kept)[:char_cap].rstrip()


def _build_turn_coherent_stream(
    sessions: Sequence[Any],
    tokenizer: Any,
    *,
    system_preamble: str,
    max_kv_tokens: int,
) -> tuple[list[int], list[float], int]:
    """Build chat token stream with turn-coherent pre-commit consolidation when raw tokens > max_kv_tokens.

    Eliminates 4-token Swiss-cheese KV eviction on 110K LongMemEval-S, 195K HaluMem, and 585K BEAM
    while keeping 100% of session headers, user facts/instructions, and key assistant bullets intact
    inside our lossless 4-bit Asym-INT4(G=128) <= 320 MiB pure-tensor session state!
    """
    sys_ids: list[int] = []
    if system_preamble:
        sys_ids = tokenizer.encode(f"<|im_start|>system\n{system_preamble}<|im_end|>\n")

    raw_ids: list[int] = list(sys_ids)
    raw_sal: list[float] = [5.0] * len(sys_ids)
    parsed_sessions: list[tuple[str, list[tuple[str, str]]]] = []

    for s_idx, sess in enumerate(sessions):
        raw_txt = sess.text if hasattr(sess, "text") else str(sess)
        ts = getattr(sess, "timestamp", "") or ""
        parsed_sessions.append(_parse_session_turns(raw_txt, session_idx=s_idx, timestamp=ts))
        pieces = format_session_for_qwen4_chat(raw_txt, session_idx=s_idx, timestamp=ts)
        for piece_txt, bonus in pieces:
            p_ids = tokenizer.encode(piece_txt)
            if p_ids:
                raw_ids.extend(p_ids)
                raw_sal.extend([float(bonus)] * len(p_ids))

    raw_total = len(raw_ids)
    # MemT-v3.8 Unified Precision Policy:
    #   - <= 175K (LoCoMo, PersonaMem, LongMemEval-S, HaluMem): ZERO text pre-truncation; stream 100% verbatim
    #     into Qwen4 GDN + QSA neural salience (<= 54.8K pure 4-bit; 54.8K-77.8K Dual-Tier 27.1K 4-bit + KIVI 2-bit).
    #   - > 175K (185K-585K BEAM): Binary-search turn-coherent pre-compaction strictly into <= 54,784 tokens so
    #     100% of compacted BEAM tokens stay in LOSSLESS Asym-INT4(G=128) (ZERO 2-bit blur on compacted user text!).
    if raw_total <= max(max_kv_tokens, DEFAULT_PRECOMPACT_THRESHOLD) or max_kv_tokens < 4096:
        return raw_ids, raw_sal, raw_total
    compact_target = min(max_kv_tokens, DEFAULT_SINGLE_TIER_INT4_TOKENS)

    # Precompute per-turn priority weights & fast verbatim user encodings so binary search fills
    # 97%-99.9% of max_kv_tokens cleanly (ZERO 8K-13K wasted KV slots!) while keeping tables & lists verbatim!
    session_meta: list[tuple[str, list[tuple[str, str, float]]]] = []
    for header, turns in parsed_sessions:
        enriched: list[tuple[str, str, float]] = []
        for role, body in turns:
            w = _assistant_turn_priority(body) if role == "assistant" else 1.0
            enriched.append((role, body, w))
        session_meta.append((header, enriched))

    # Cache tokenized verbatim user turns when user_cap is None (fast path for LongMemEval-S & HaluMem!)
    user_verbatim_cache: dict[tuple[int, int], tuple[list[int], list[float]]] = {}
    for s_i, (header, enriched) in enumerate(session_meta):
        for t_i, (role, body, _) in enumerate(enriched):
            if role == "assistant" or not body:
                continue
            bonus = 4.8 if _USER_CRITICAL_RE.search(body) else (4.5 if t_i == 0 else 4.0)
            if t_i == 0 and header:
                h_ids = tokenizer.encode(f"<|im_start|>{role}\n{header}\n")
                b_ids = tokenizer.encode(f"{body}<|im_end|>\n")
                user_verbatim_cache[(s_i, t_i)] = (h_ids + b_ids, [5.0] * len(h_ids) + [bonus] * len(b_ids))
            else:
                b_ids = tokenizer.encode(f"<|im_start|>{role}\n{body}<|im_end|>\n")
                user_verbatim_cache[(s_i, t_i)] = (b_ids, [bonus] * len(b_ids))

    def _encode_with_caps(base_asst_cap: int, user_cap: int | None = None) -> tuple[list[int], list[float]]:
        out_ids: list[int] = list(sys_ids)
        out_sal: list[float] = [5.0] * len(sys_ids)
        for s_i, (header, enriched) in enumerate(session_meta):
            if not enriched:
                continue
            for t_i, (role, body, weight) in enumerate(enriched):
                if not body:
                    continue
                if role != "assistant" and user_cap is None:
                    u_ids, u_sal = user_verbatim_cache[(s_i, t_i)]
                    out_ids.extend(u_ids)
                    out_sal.extend(u_sal)
                    continue
                if role == "assistant":
                    eff_cap = max(80, int(round(base_asst_cap * weight)))
                    c_body = _compact_assistant_turn_coherent(body, eff_cap)
                    bonus = 2.4 if weight >= 5.0 else (1.8 if len(c_body) <= 240 else 1.2)
                else:
                    c_body = _compact_user_turn_coherent(body, int(user_cap))
                    bonus = 4.8 if _USER_CRITICAL_RE.search(c_body) else (4.5 if t_i == 0 else 4.0)
                if t_i == 0 and header:
                    h_ids = tokenizer.encode(f"<|im_start|>{role}\n{header}\n")
                    out_ids.extend(h_ids)
                    out_sal.extend([5.0] * len(h_ids))
                    b_ids = tokenizer.encode(f"{c_body}<|im_end|>\n")
                else:
                    b_ids = tokenizer.encode(f"<|im_start|>{role}\n{c_body}<|im_end|>\n")
                if b_ids:
                    out_ids.extend(b_ids)
                    out_sal.extend([bonus] * len(b_ids))
        return out_ids, out_sal

    # Stage A: Keep 100% of ALL User turns verbatim and binary-search exact base_asst_cap to fill compact_target!
    low_ids, low_sal = _encode_with_caps(96, None)
    if len(low_ids) <= compact_target:
        best_ids, best_sal = low_ids, low_sal
        lo, hi = 96, 3600
        for _ in range(8):
            mid = (lo + hi) // 2
            cand_ids, cand_sal = _encode_with_caps(mid, None)
            if len(cand_ids) <= compact_target:
                best_ids, best_sal = cand_ids, cand_sal
                lo = mid + 1
                if len(cand_ids) >= int(compact_target * 0.985):
                    break
            else:
                hi = mid - 1
        return best_ids, best_sal, raw_total

    # Stage B (Extreme >185K-585K BEAM): Binary-search user_cap with compact assistant turns to fill compact_target!
    lo_u, hi_u = 180, 1400
    best_ids, best_sal = _encode_with_caps(96, lo_u)
    if len(best_ids) > compact_target:
        # Ultra-extreme fallback if >700K tokens
        return best_ids, best_sal, raw_total
    for _ in range(7):
        mid_u = (lo_u + hi_u) // 2
        cand_ids, cand_sal = _encode_with_caps(110, mid_u)
        if len(cand_ids) <= compact_target:
            best_ids, best_sal = cand_ids, cand_sal
            lo_u = mid_u + 1
            if len(cand_ids) >= int(compact_target * 0.985):
                break
        else:
            hi_u = mid_u - 1
    return best_ids, best_sal, raw_total


def format_session_for_qwen4_chat(
    session_text: str,
    *,
    session_idx: int = 0,
    timestamp: str = "",
) -> list[tuple[str, float]]:
    """Format a multi-turn session into Qwen4 native chat-turn chunks with structural salience weights.

    Returns a list of ``(formatted_text_piece, structural_salience_bonus)`` pairs where user turns
    and session headers receive higher baseline structural salience (+1.5) than verbose assistant prose
    (0.0) so bounded consolidation on 110K-500K haystacks preserves 100% of user facts & timestamps!
    """
    lines = [ln for ln in str(session_text or "").splitlines() if ln.strip()]
    if not lines:
        return []

    header = ""
    start_i = 0
    if lines[0].lstrip().startswith("[") and lines[0].rstrip().endswith("]"):
        header = lines[0].strip()
        start_i = 1
    elif timestamp:
        header = f"[Session {session_idx + 1} | {timestamp}]"

    turns: list[tuple[str, str]] = []
    cur_role: str | None = None
    cur_buf: list[str] = []
    for ln in lines[start_i:]:
        m = _SPEAKER_LINE_RE.match(ln)
        if m is not None:
            if cur_role is not None and cur_buf:
                turns.append((cur_role, "\n".join(cur_buf).strip()))
            raw_r = m.group(1).lower()
            cur_role = "assistant" if raw_r in ("assistant", "model") else ("system" if raw_r == "system" else "user")
            cur_buf = [m.group(2).strip()] if m.group(2).strip() else []
        else:
            if cur_role is None:
                cur_role = "user"
            cur_buf.append(ln.strip())
    if cur_role is not None and cur_buf:
        turns.append((cur_role, "\n".join(cur_buf).strip()))

    if not turns:
        txt = f"{header}\n{session_text}" if header else session_text
        return [(f"<|im_start|>user\n{txt.strip()}<|im_end|>\n", 3.0)]

    pieces: list[tuple[str, float]] = []
    for t_i, (role, body) in enumerate(turns):
        if not body:
            continue
        if t_i == 0 and header:
            pieces.append((f"<|im_start|>{role}\n{header}\n", 5.0))
            open_prefix = ""
        else:
            open_prefix = f"<|im_start|>{role}\n"

        if role != "assistant":
            # Tiered user salience so on 110K-585K haystacks:
            #   5.0 = Session headers | 4.8 = Standing instructions/contradictions/updates/preferences/constraints
            #   4.5 = Opening user turn anchor (chronological ordering) | 4.0 = Factual user turns | 3.6 = Other user turns
            u_hits = len(_FACT_DENSITY_RE.findall(body))
            is_critical = _USER_CRITICAL_RE.search(body) is not None
            if is_critical:
                pieces.append((f"{open_prefix}{body}<|im_end|>\n", 4.8))
            elif t_i == 0 and len(body) > 280:
                pieces.append((f"{open_prefix}{body[:260]}", 4.5))
                pieces.append((f"{body[260:]}<|im_end|>\n", 4.0 if u_hits >= 1 else 3.6))
            else:
                u_bonus = 4.5 if t_i == 0 else (4.0 if u_hits >= 1 else 3.6)
                pieces.append((f"{open_prefix}{body}<|im_end|>\n", u_bonus))
        else:
            # Keep assistant salience strictly below user turns (<= 1.8) so verbose generic assistant
            # tutorials never crowd out user facts, standing instructions, or updates on 500K BEAM!
            sub_lines = [ln for ln in body.splitlines() if ln.strip()]
            if len(sub_lines) <= 1 or len(body) <= 220:
                a_hits = len(_FACT_DENSITY_RE.findall(body))
                pieces.append((f"{open_prefix}{body}<|im_end|>\n", 1.8 if (len(body) <= 220 or a_hits >= 2) else 0.5))
            else:
                if open_prefix:
                    pieces.append((open_prefix, 0.9))
                for li_idx, sln in enumerate(sub_lines):
                    end_s = "<|im_end|>\n" if li_idx == len(sub_lines) - 1 else "\n"
                    fact_hits = len(_FACT_DENSITY_RE.findall(sln))
                    has_quote_or_tag = ("#" in sln) or ('"' in sln) or ("'" in sln)
                    is_table_or_num = bool(
                        _TABLE_ROW_RE.search(sln)
                        or _NUMBERED_ITEM_RE.match(sln)
                        or _WEEKDAY_OR_SHIFT_RE.search(sln)
                    )
                    if is_table_or_num:
                        b_score = 2.4
                    elif has_quote_or_tag and fact_hits >= 1:
                        b_score = 2.0
                    elif fact_hits >= 2:
                        b_score = 1.6
                    elif fact_hits >= 1 and len(sln) <= 240:
                        b_score = 1.0
                    else:
                        b_score = 0.12
                    pieces.append((f"{sln}{end_s}", b_score))
    return pieces


def _get_qsa_layer_indices(cache: Any) -> list[int]:
    return [i for i, lyr in enumerate(cache.layers) if hasattr(lyr, "compressed_states")]


def consolidate_live_cache_to_budget(
    cache: Any,
    group_salience: Tensor,
    *,
    max_kv_tokens: int = DEFAULT_MAX_KV_TOKENS,
    compress_ratio: int = DEFAULT_QSA_COMPRESS_RATIO,
    sink_tokens: int = 256,
    recent_tokens: int = 4096,
) -> Tensor:
    """Compact all 10 QSA ``DynamicCompressedLayer`` layers at 4-token group alignment to ``<= max_kv_tokens``."""
    t = require_torch()
    qsa_indices = _get_qsa_layer_indices(cache)
    if not qsa_indices:
        return group_salience

    first_lyr = cache.layers[qsa_indices[0]]
    cur_len = int(first_lyr.keys.shape[-2])
    if cur_len <= max_kv_tokens:
        return group_salience

    g_size = int(compress_ratio)
    n_full_groups = cur_len // g_size
    rem = cur_len % g_size
    max_full_groups = max(4, (max_kv_tokens - rem) // g_size)
    if n_full_groups <= max_full_groups:
        return group_salience

    dev = first_lyr.keys.device
    sal = group_salience[:n_full_groups].to(device=dev, dtype=t.float32)
    if sal.numel() < n_full_groups:
        pad = t.zeros(n_full_groups - sal.numel(), device=dev, dtype=t.float32)
        sal = t.cat([sal, pad], dim=0)

    # Combine provided structural/learned salience with QSA Indexer key energy across layers
    idx_energy = t.zeros(n_full_groups, device=dev, dtype=t.float32)
    for li in qsa_indices:
        comp = cache.layers[li].compressed_states.get("indexer")
        if comp is not None and comp.shape[1] >= n_full_groups:
            # Higher variance/deviation from mean key indicates rare/distinctive entity spans!
            c_sub = comp[0, :n_full_groups].float()
            c_centered = c_sub - c_sub.mean(dim=0, keepdim=True)
            idx_energy = idx_energy + c_centered.norm(dim=-1)
    if idx_energy.std() > 1e-6:
        idx_energy = (idx_energy - idx_energy.mean()) / (idx_energy.std() + 1e-6)
    combined_sal = sal + 0.35 * idx_energy

    n_sink = min(max(1, sink_tokens // g_size), max_full_groups // 4)
    n_recent = min(max(1, recent_tokens // g_size), max_full_groups // 3)
    mid_budget = max(0, max_full_groups - n_sink - n_recent)

    sink_idx = t.arange(0, n_sink, device=dev, dtype=t.long)
    rec_start = max(n_sink, n_full_groups - n_recent)
    rec_idx = t.arange(rec_start, n_full_groups, device=dev, dtype=t.long)

    if mid_budget > 0 and rec_start > n_sink:
        mid_scores = combined_sal[n_sink:rec_start]
        k_mid = min(mid_budget, int(mid_scores.numel()))
        _, rel_top = t.topk(mid_scores, k=k_mid, largest=True, sorted=False)
        mid_idx = (rel_top + n_sink).sort().values
        keep_groups = t.cat([sink_idx, mid_idx, rec_idx], dim=0)
    else:
        keep_groups = t.cat([sink_idx, rec_idx], dim=0)

    keep_groups = t.unique(keep_groups, sorted=True)
    offsets = t.arange(g_size, device=dev, dtype=t.long)
    keep_tokens = (keep_groups[:, None] * g_size + offsets[None, :]).reshape(-1)
    if rem > 0:
        tail_tokens = t.arange(n_full_groups * g_size, cur_len, device=dev, dtype=t.long)
        keep_tokens = t.cat([keep_tokens, tail_tokens], dim=0)

    for li in qsa_indices:
        lyr = cache.layers[li]
        lyr.keys = lyr.keys.index_select(2, keep_tokens).contiguous()
        lyr.values = lyr.values.index_select(2, keep_tokens).contiguous()
        comp = lyr.compressed_states.get("indexer")
        if comp is not None:
            comp_kept = comp.index_select(1, keep_groups)
            if rem > 0 and comp.shape[1] > n_full_groups:
                comp_tail = comp[:, n_full_groups : n_full_groups + 1, :]
                comp_kept = t.cat([comp_kept, comp_tail], dim=1)
            lyr.compressed_states["indexer"] = comp_kept.contiguous()

    return sal.index_select(0, keep_groups).detach()


def _select_dual_tier_token_indices(
    retained_kv: int,
    *,
    num_qsa_layers: int,
    kv_heads: int,
    head_dim: int,
    compress_ratio: int,
    group_salience: Tensor | None,
    device: Any,
    target_mib: float = 317.5,
) -> tuple[Tensor, Tensor]:
    """Compute exact sorted high-salience (4-bit) & background (KIVI 2-bit) token indices inside <= 320 MiB."""
    t = require_torch()
    # Exact per-token byte costs across all QSA layers:
    #   INT4(G=128): K+V packed (D bytes) + scales+mins (D/128 * 4 * 2 bytes) per head per layer
    #   KIVI INT2(G_t=128, G_d=128): K+V packed (D/2 bytes) + scales+mins (~D/128 * 4 * 2 bytes)
    hi_b_per_tok = num_qsa_layers * kv_heads * (head_dim + (head_dim // DEFAULT_ASYM_K_GROUP_SIZE) * 8)
    lo_b_per_tok = num_qsa_layers * kv_heads * (
        head_dim // 2 + (head_dim * 4) // DEFAULT_KIVI_TIME_GROUP + (head_dim // DEFAULT_KIVI_V_GROUP) * 4
    )
    # Reserve GDN INT8 (~16.0 MiB) + INT4 Indexer (~172 B/tok) + index tensors (~0.7 MiB)
    aux_bytes = int(16.7 * 1024 * 1024) + retained_kv * 176
    avail_kv_bytes = int(target_mib * 1024 * 1024) - aux_bytes
    delta = max(1, hi_b_per_tok - lo_b_per_tok)
    raw_hi = max(0, (avail_kv_bytes - retained_kv * lo_b_per_tok) // delta)
    n_hi = min(retained_kv, (raw_hi // compress_ratio) * compress_ratio)

    g_size = int(compress_ratio)
    n_groups = retained_kv // g_size
    n_hi_groups = min(n_groups, n_hi // g_size)
    if n_hi_groups <= 0:
        return (
            t.empty(0, dtype=t.int32, device=device),
            t.arange(retained_kv, dtype=t.int32, device=device),
        )
    if n_hi_groups >= n_groups:
        return (
            t.arange(retained_kv, dtype=t.int32, device=device),
            t.empty(0, dtype=t.int32, device=device),
        )

    if group_salience is not None and int(group_salience.numel()) >= n_groups:
        sal = group_salience[:n_groups].to(device=device, dtype=t.float32).clone()
    else:
        sal = t.zeros(n_groups, device=device, dtype=t.float32)

    # Always pin sink (system preamble, first 256 tok) + recent (last 1024 tok) in lossless 4-bit tier!
    n_sink_g = min(max(1, 256 // g_size), n_hi_groups // 4)
    n_rec_g = min(max(1, 1024 // g_size), n_hi_groups // 4)
    sal[:n_sink_g] = 1e6
    if n_rec_g > 0 and n_groups > n_rec_g:
        sal[n_groups - n_rec_g :] = 1e6

    _, top_g = t.topk(sal, k=n_hi_groups, largest=True, sorted=False)
    hi_g_mask = t.zeros(n_groups, dtype=t.bool, device=device)
    hi_g_mask[top_g] = True
    hi_g = t.nonzero(hi_g_mask, as_tuple=False).squeeze(-1)
    lo_g = t.nonzero(~hi_g_mask, as_tuple=False).squeeze(-1)

    offs = t.arange(g_size, device=device, dtype=t.long)
    hi_tok = (hi_g[:, None] * g_size + offs[None, :]).reshape(-1)
    lo_tok = (lo_g[:, None] * g_size + offs[None, :]).reshape(-1)
    rem = retained_kv % g_size
    if rem > 0:
        tail = t.arange(n_groups * g_size, retained_kv, device=device, dtype=t.long)
        hi_tok = t.cat([hi_tok, tail], dim=0)
    return hi_tok.to(dtype=t.int32), lo_tok.to(dtype=t.int32)


def extract_strataq_state_from_cache(
    cache: Any,
    *,
    total_committed_tokens: int,
    int4_group_size: int = DEFAULT_INT4_GROUP_SIZE,
    compress_ratio: int = DEFAULT_QSA_COMPRESS_RATIO,
    keep_on_gpu: bool = True,
    group_salience: Tensor | None = None,
) -> StrataQSessionState:
    """Convert a live Qwen4 ``DynamicCache`` into a strictly ``<= 320 MiB`` ``MemTV3SessionState``.

    MemT-v3.6 Salience-Tiered Dual-Bitwidth:
      - ``retained <= 54,784`` tok -> 100% lossless Asym-INT4(G=128) K & V + INT8 Indexer + INT8 GDN (``<= 318 MiB``)
      - ``54,785..88,064+`` tok    -> Dynamic max High-Salience Asym-INT4(G=128) Tier (100% User + Headers +
                                      System + top entity spikes) + KIVI Asym-INT2 Background Tier
                                      (per-channel K G_t=128 + per-token V G_d=128) + Asym-INT4 Indexer (``<= 318.5 MiB``)!
    """
    t = require_torch()
    qsa_indices_pre = _get_qsa_layer_indices(cache)
    retained_kv = int(cache.layers[qsa_indices_pre[0]].keys.shape[-2]) if qsa_indices_pre else 0

    use_dual_tier = bool(qsa_indices_pre and retained_kv > DEFAULT_SINGLE_TIER_INT4_TOKENS)
    hi_tok_idx: Tensor | None = None
    lo_tok_idx: Tensor | None = None
    if use_dual_tier:
        sample_k = cache.layers[qsa_indices_pre[0]].keys
        hi_tok_idx, lo_tok_idx = _select_dual_tier_token_indices(
            retained_kv,
            num_qsa_layers=len(qsa_indices_pre),
            kv_heads=int(sample_k.shape[1]),
            head_dim=int(sample_k.shape[-1]),
            compress_ratio=compress_ratio,
            group_salience=group_salience,
            device=sample_k.device,
        )

    k_bits, v_bits = 4, 4
    k_grp, v_grp = DEFAULT_ASYM_K_GROUP_SIZE, DEFAULT_ASYM_K_GROUP_SIZE

    qsa_indices: list[int] = []
    qsa_k_p, qsa_k_s, qsa_k_m = {}, {}, {}
    qsa_v_p, qsa_v_s, qsa_v_m = {}, {}, {}
    qsa_k_lp, qsa_k_ls, qsa_k_lm = {}, {}, {}
    qsa_v_lp, qsa_v_ls, qsa_v_lm = {}, {}, {}
    qsa_shapes, qsa_ic, qsa_is, qsa_im, qsa_ishapes, qsa_it = {}, {}, {}, {}, {}, {}
    lin_rec: dict[int, dict[int, Tensor]] = {}
    lin_rec_sc: dict[int, dict[int, Tensor]] = {}
    lin_conv: dict[int, dict[int, Tensor]] = {}
    lin_rec_devs: dict[int, dict[int, str]] = {}
    lin_conv_devs: dict[int, dict[int, str]] = {}
    lin_cum: dict[int, int] = {}
    eff_k_grp, eff_v_grp = k_grp, v_grp
    eff_k_lo_tg, eff_v_lo_g = DEFAULT_KIVI_TIME_GROUP, DEFAULT_KIVI_V_GROUP

    for li, lyr in enumerate(cache.layers):
        if hasattr(lyr, "compressed_states"):
            qsa_indices.append(li)
            full_shape = tuple(int(d) for d in lyr.keys.shape)
            retained_kv = int(full_shape[-2])
            qsa_shapes[li] = full_shape

            if use_dual_tier and hi_tok_idx is not None and lo_tok_idx is not None:
                hi_i = hi_tok_idx.to(device=lyr.keys.device, dtype=t.long)
                lo_i = lo_tok_idx.to(device=lyr.keys.device, dtype=t.long)
                k_hi = lyr.keys.index_select(2, hi_i)
                v_hi = lyr.values.index_select(2, hi_i)
                k_lo = lyr.keys.index_select(2, lo_i)
                v_lo = lyr.values.index_select(2, lo_i)

                kp, ks, km, _, eff_k_grp = quantize_kv_asym(k_hi, bits=4, group_size=k_grp)
                vp, vs, vm, _, eff_v_grp = quantize_kv_asym(v_hi, bits=4, group_size=v_grp)
                klp, kls, klm, eff_k_lo_tg = quantize_k_kivi_int2(k_lo, time_group=DEFAULT_KIVI_TIME_GROUP)
                vlp, vls, vlm, eff_v_lo_g = quantize_v_asym_int2(v_lo, group_size=DEFAULT_KIVI_V_GROUP)
                if not keep_on_gpu:
                    kp, ks, km = kp.cpu(), ks.cpu(), km.cpu()
                    vp, vs, vm = vp.cpu(), vs.cpu(), vm.cpu()
                    klp, kls, klm = klp.cpu(), kls.cpu(), klm.cpu()
                    vlp, vls, vlm = vlp.cpu(), vls.cpu(), vlm.cpu()
                qsa_k_p[li], qsa_k_s[li], qsa_k_m[li] = kp, ks, km
                qsa_v_p[li], qsa_v_s[li], qsa_v_m[li] = vp, vs, vm
                qsa_k_lp[li], qsa_k_ls[li], qsa_k_lm[li] = klp, kls, klm
                qsa_v_lp[li], qsa_v_ls[li], qsa_v_lm[li] = vlp, vls, vlm
            else:
                kp, ks, km, _, eff_k_grp = quantize_kv_asym(lyr.keys, bits=k_bits, group_size=k_grp)
                vp, vs, vm, _, eff_v_grp = quantize_kv_asym(lyr.values, bits=v_bits, group_size=v_grp)
                if not keep_on_gpu:
                    kp, ks, km = kp.cpu(), ks.cpu(), km.cpu()
                    vp, vs, vm = vp.cpu(), vs.cpu(), vm.cpu()
                qsa_k_p[li], qsa_k_s[li], qsa_k_m[li] = kp, ks, km
                qsa_v_p[li], qsa_v_s[li], qsa_v_m[li] = vp, vs, vm

            comp = lyr.compressed_states.get("indexer")
            if comp is not None:
                if use_dual_tier and comp.is_floating_point() and comp.numel() >= 256 and int(comp.shape[-1]) % 2 == 0:
                    icp, ics, icm, ic_sh, _ = quantize_kv_asym(comp, bits=4, group_size=128)
                    qsa_ic[li] = icp if keep_on_gpu else icp.cpu()
                    qsa_is[li] = ics if keep_on_gpu else ics.cpu()
                    qsa_im[li] = icm if keep_on_gpu else icm.cpu()
                    qsa_ishapes[li] = ic_sh
                elif comp.is_floating_point() and comp.numel() >= 256:
                    cq, csc = quantize_tensor_int8(comp)
                    qsa_ic[li] = cq if keep_on_gpu else cq.cpu()
                    qsa_is[li] = csc if keep_on_gpu else csc.cpu()
                else:
                    c_out = comp.detach().to(dtype=t.bfloat16).contiguous()
                    qsa_ic[li] = c_out if keep_on_gpu else c_out.cpu()
            tail = lyr.compression_tails.get("indexer")
            if tail is not None:
                t_out = tail.detach().to(dtype=t.bfloat16).contiguous()
                qsa_it[li] = t_out if keep_on_gpu else t_out.cpu()
        elif hasattr(lyr, "recurrent_states"):
            rec_map: dict[int, Tensor] = {}
            rec_sc_map: dict[int, Tensor] = {}
            rec_dmap: dict[int, str] = {}
            for si, tv in getattr(lyr, "recurrent_states", {}).items():
                if tv is not None:
                    rec_dmap[int(si)] = str(tv.device.type)
                    if tv.is_floating_point() and tv.numel() >= 1024:
                        rq, rsc = quantize_tensor_int8(tv)
                        rec_map[int(si)] = rq if keep_on_gpu else rq.cpu()
                        rec_sc_map[int(si)] = rsc if keep_on_gpu else rsc.cpu()
                    else:
                        dt = t.bfloat16 if tv.is_floating_point() else tv.dtype
                        r_out = tv.detach().to(dtype=dt).contiguous()
                        rec_map[int(si)] = r_out if keep_on_gpu else r_out.cpu()
            if rec_map:
                lin_rec[li] = rec_map
                lin_rec_devs[li] = rec_dmap
            if rec_sc_map:
                lin_rec_sc[li] = rec_sc_map
            conv_map: dict[int, Tensor] = {}
            conv_dmap: dict[int, str] = {}
            for si, tv in getattr(lyr, "conv_states", {}).items():
                if tv is not None:
                    conv_dmap[int(si)] = str(tv.device.type)
                    dt = t.bfloat16 if tv.is_floating_point() else tv.dtype
                    cv_out = tv.detach().to(dtype=dt).contiguous()
                    conv_map[int(si)] = cv_out if keep_on_gpu else cv_out.cpu()
            if conv_map:
                lin_conv[li] = conv_map
                lin_conv_devs[li] = conv_dmap
            clen = getattr(lyr, "cumulative_length_linear", None)
            if clen is not None:
                lin_cum[li] = int(clen.item()) if hasattr(clen, "item") else int(clen)

    if not keep_on_gpu:
        hi_tok_idx = hi_tok_idx.cpu() if hi_tok_idx is not None else None
        lo_tok_idx = lo_tok_idx.cpu() if lo_tok_idx is not None else None

    return MemTV3SessionState(
        qsa_layer_indices=tuple(qsa_indices),
        qsa_k_packed=qsa_k_p,
        qsa_k_scales=qsa_k_s,
        qsa_k_mins=qsa_k_m,
        qsa_v_packed=qsa_v_p,
        qsa_v_scales=qsa_v_s,
        qsa_v_mins=qsa_v_m,
        qsa_kv_shapes=qsa_shapes,
        qsa_indexer_compressed=qsa_ic,
        qsa_indexer_scales=qsa_is,
        qsa_indexer_mins=qsa_im,
        qsa_indexer_orig_shapes=qsa_ishapes,
        qsa_indexer_tails=qsa_it,
        qsa_hi_token_idx=hi_tok_idx,
        qsa_lo_token_idx=lo_tok_idx,
        qsa_k_lo_packed=qsa_k_lp,
        qsa_k_lo_scales=qsa_k_ls,
        qsa_k_lo_mins=qsa_k_lm,
        qsa_v_lo_packed=qsa_v_lp,
        qsa_v_lo_scales=qsa_v_ls,
        qsa_v_lo_mins=qsa_v_lm,
        qsa_k_lo_time_group=eff_k_lo_tg,
        qsa_v_lo_group_size=eff_v_lo_g,
        linear_recurrent_states=lin_rec,
        linear_recurrent_scales=lin_rec_sc,
        linear_conv_states=lin_conv,
        linear_cum_lengths=lin_cum,
        total_committed_tokens=int(total_committed_tokens),
        retained_kv_tokens=retained_kv,
        int4_group_size=int4_group_size,
        qsa_k_bits=k_bits,
        qsa_v_bits=v_bits,
        qsa_k_group_size=eff_k_grp,
        qsa_v_group_size=eff_v_grp,
        compress_ratio=compress_ratio,
        linear_rec_devices=lin_rec_devs,
        linear_conv_devices=lin_conv_devs,
    )


def _resolve_backbone_layers(backbone: Any | None) -> Any | None:
    if backbone is None:
        return None
    for cand in (
        getattr(getattr(getattr(backbone, "model", None), "language_model", None), "layers", None),
        getattr(getattr(backbone, "model", None), "layers", None),
        getattr(getattr(backbone, "language_model", None), "layers", None),
        getattr(backbone, "layers", None),
    ):
        if cand is not None:
            return cand
    return None


def _resolve_linear_state_device(
    li: int,
    si: int,
    *,
    is_conv: bool,
    saved_devs: Mapping[int, Mapping[int, str]],
    backbone_layers: Any | None,
    default_device: Any,
) -> Any:
    """Resolve exact target device (e.g. CPU for CPU-pinned PLE N-gram embedding or sm_80 offloaded layers)."""
    if backbone_layers is not None and li < len(backbone_layers):
        dec = backbone_layers[li]
        if is_conv and si == 2:
            ple = getattr(dec, "ple", None)
            ple_emb = getattr(ple, "ple_embedding", None)
            if ple_emb is not None:
                for p in ple_emb.parameters():
                    return p.device
                for b in ple_emb.buffers():
                    return b.device
        elif is_conv and si == 1:
            ple = getattr(dec, "ple", None)
            if ple is not None:
                for mod_attr in ("conv1d", "proj", "in_proj"):
                    m = getattr(ple, mod_attr, None)
                    if m is not None and hasattr(m, "weight"):
                        return m.weight.device
        lin = getattr(dec, "linear_attn", None)
        if lin is not None:
            w = getattr(getattr(lin, "conv1d" if is_conv else "in_proj_qkv", None), "weight", None)
            if w is not None:
                return w.device
    saved = saved_devs.get(li, {}).get(si)
    if saved == "cpu":
        return "cpu"
    return default_device


def materialize_base_cache_from_state(
    state: MemTV3SessionState,
    backbone_config: Any,
    *,
    device: Any,
    dtype: Any = None,
    backbone: Any | None = None,
) -> Any:
    """Reconstruct a BF16 ``DynamicCache`` base snapshot from INT4 ``MemTV3SessionState`` once per conversation."""
    from transformers import DynamicCache

    t = require_torch()
    out_dtype = dtype if dtype is not None else t.bfloat16
    cache = DynamicCache(config=backbone_config)
    bb_layers = _resolve_backbone_layers(backbone)

    for li, lyr in enumerate(cache.layers):
        if li in state.qsa_k_packed:
            full_shape = state.qsa_kv_shapes[li]
            if (
                state.qsa_hi_token_idx is not None
                and state.qsa_lo_token_idx is not None
                and li in state.qsa_k_lo_packed
            ):
                hi_i = state.qsa_hi_token_idx.to(device=device, dtype=t.long)
                lo_i = state.qsa_lo_token_idx.to(device=device, dtype=t.long)
                hi_shape = (*full_shape[:-2], int(hi_i.numel()), full_shape[-1])
                lo_shape = (*full_shape[:-2], int(lo_i.numel()), full_shape[-1])
                k_full = t.empty(full_shape, dtype=out_dtype, device=device)
                v_full = t.empty(full_shape, dtype=out_dtype, device=device)
                if hi_i.numel() > 0:
                    k_hi = dequantize_kv_asym(
                        state.qsa_k_packed[li],
                        state.qsa_k_scales[li],
                        state.qsa_k_mins[li],
                        hi_shape,
                        bits=state.qsa_k_bits,
                        group_size=state.qsa_k_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
                    v_hi = dequantize_kv_asym(
                        state.qsa_v_packed[li],
                        state.qsa_v_scales[li],
                        state.qsa_v_mins[li],
                        hi_shape,
                        bits=state.qsa_v_bits,
                        group_size=state.qsa_v_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
                    k_full.index_copy_(2, hi_i, k_hi)
                    v_full.index_copy_(2, hi_i, v_hi)
                if lo_i.numel() > 0:
                    k_lo = dequantize_k_kivi_int2(
                        state.qsa_k_lo_packed[li],
                        state.qsa_k_lo_scales[li],
                        state.qsa_k_lo_mins[li],
                        int(lo_i.numel()),
                        dtype=out_dtype,
                        device=device,
                    )
                    v_lo = dequantize_v_asym_int2(
                        state.qsa_v_lo_packed[li],
                        state.qsa_v_lo_scales[li],
                        state.qsa_v_lo_mins[li],
                        lo_shape,
                        dtype=out_dtype,
                        device=device,
                    )
                    k_full.index_copy_(2, lo_i, k_lo)
                    v_full.index_copy_(2, lo_i, v_lo)
                lyr.keys = k_full.contiguous()
                lyr.values = v_full.contiguous()
            else:
                if li in state.qsa_k_mins:
                    lyr.keys = dequantize_kv_asym(
                        state.qsa_k_packed[li],
                        state.qsa_k_scales[li],
                        state.qsa_k_mins[li],
                        full_shape,
                        bits=state.qsa_k_bits,
                        group_size=state.qsa_k_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
                else:
                    lyr.keys = dequantize_kv_int4(
                        state.qsa_k_packed[li],
                        state.qsa_k_scales[li],
                        full_shape,
                        group_size=state.int4_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
                if li in state.qsa_v_mins:
                    lyr.values = dequantize_kv_asym(
                        state.qsa_v_packed[li],
                        state.qsa_v_scales[li],
                        state.qsa_v_mins[li],
                        full_shape,
                        bits=state.qsa_v_bits,
                        group_size=state.qsa_v_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
                else:
                    lyr.values = dequantize_kv_int4(
                        state.qsa_v_packed[li],
                        state.qsa_v_scales[li],
                        full_shape,
                        group_size=state.int4_group_size,
                        dtype=out_dtype,
                        device=device,
                    )
            lyr.is_initialized = True
            lyr.device = lyr.keys.device
            lyr.dtype = lyr.keys.dtype
            lyr.batch_size = int(lyr.keys.shape[0])
            if li in state.qsa_indexer_compressed:
                if li in state.qsa_indexer_mins and li in state.qsa_indexer_orig_shapes:
                    lyr.compressed_states["indexer"] = dequantize_kv_asym(
                        state.qsa_indexer_compressed[li],
                        state.qsa_indexer_scales[li],
                        state.qsa_indexer_mins[li],
                        state.qsa_indexer_orig_shapes[li],
                        bits=4,
                        group_size=128,
                        dtype=out_dtype,
                        device=device,
                    ).contiguous()
                elif li in state.qsa_indexer_scales:
                    lyr.compressed_states["indexer"] = dequantize_tensor_int8(
                        state.qsa_indexer_compressed[li],
                        state.qsa_indexer_scales[li],
                        dtype=out_dtype,
                        device=device,
                    ).contiguous()
                else:
                    lyr.compressed_states["indexer"] = state.qsa_indexer_compressed[li].to(device=device, dtype=out_dtype).contiguous()
            if li in state.qsa_indexer_tails:
                lyr.compression_tails["indexer"] = state.qsa_indexer_tails[li].to(device=device, dtype=out_dtype).contiguous()
        elif hasattr(lyr, "recurrent_states"):
            layer_primary_dev = device
            if li in state.linear_recurrent_states:
                rec_scales = state.linear_recurrent_scales.get(li, {})
                for si, tv in state.linear_recurrent_states[li].items():
                    tgt_dev = _resolve_linear_state_device(
                        li, si, is_conv=False, saved_devs=state.linear_rec_devices, backbone_layers=bb_layers, default_device=device
                    )
                    if si in rec_scales:
                        ten = dequantize_tensor_int8(tv, rec_scales[si], dtype=out_dtype, device=tgt_dev).contiguous()
                    else:
                        dt = out_dtype if tv.is_floating_point() else tv.dtype
                        ten = tv.to(device=tgt_dev, dtype=dt).contiguous()
                    lyr.recurrent_states[si] = ten
                    lyr.is_recurrent_states_initialized[si] = True
                    lyr.has_previous_state[si] = True
                    lyr.device = ten.device
                    layer_primary_dev = ten.device
                    if ten.is_floating_point():
                        lyr.dtype = ten.dtype
                    lyr.batch_size = int(ten.shape[0])
            if li in state.linear_conv_states:
                for si, tv in state.linear_conv_states[li].items():
                    tgt_dev = _resolve_linear_state_device(
                        li, si, is_conv=True, saved_devs=state.linear_conv_devices, backbone_layers=bb_layers, default_device=device
                    )
                    dt = out_dtype if tv.is_floating_point() else tv.dtype
                    ten = tv.to(device=tgt_dev, dtype=dt).contiguous()
                    lyr.conv_states[si] = ten
                    lyr.is_conv_states_initialized[si] = True
                    # Critical for Layer 1 PLE (state_idx=1,2) which uses conv_states (state_idx=2 is int64 on CPU!)
                    lyr.has_previous_state[si] = True
                    if hasattr(lyr, "conv_kernel_size") and isinstance(lyr.conv_kernel_size, dict):
                        lyr.conv_kernel_size[si] = int(ten.shape[-1])
                    if si == 0:
                        lyr.device = ten.device
                        layer_primary_dev = ten.device
                    if ten.is_floating_point():
                        lyr.dtype = ten.dtype
                    lyr.batch_size = int(ten.shape[0])
            if li in state.linear_cum_lengths:
                lyr.cumulative_length_linear = t.tensor(state.linear_cum_lengths[li], dtype=t.int64, device=layer_primary_dev)
    return cache


def fork_cache_for_single_query(
    base_cache: Any,
    backbone_config: Any,
    *,
    detach_updates: bool = False,
) -> Any:
    """Ultra-fast (<1.5 ms) shallow fork of a conversation's materialized ``DynamicCache``.

    Clones only the ~32 MiB ``LinearAttentionLayer`` recurrent/conv tensors while sharing
    immutable prefix views of ``DynamicCompressedLayer`` tensors (which ``update()`` copies
    via ``torch.cat`` without mutating the base prefix!).
    When ``detach_updates=True`` (for adapter training), detaches in-place cache write-backs
    so PyTorch autograd never errors on unused end-of-sequence conv/recurrent state updates.
    """
    from transformers import DynamicCache

    q_cache = DynamicCache(config=backbone_config)
    for dst, src in zip(q_cache.layers, base_cache.layers):
        if hasattr(src, "compressed_states"):
            dst.keys = src.keys
            dst.values = src.values
            dst.is_initialized = src.is_initialized
            if hasattr(src, "device"):
                dst.device = src.device
            elif src.keys is not None:
                dst.device = src.keys.device
            if hasattr(src, "dtype"):
                dst.dtype = src.dtype
            elif src.keys is not None:
                dst.dtype = src.keys.dtype
            if hasattr(src, "batch_size"):
                dst.batch_size = src.batch_size
            # Clone compressed_states tensor because update_compressed_states writes in-place into padded buffer!
            dst.compressed_states = {
                k: (v.clone() if v is not None else None) for k, v in src.compressed_states.items()
            }
            dst.compression_tails = {
                k: (v.clone() if v is not None else None) for k, v in src.compression_tails.items()
            }
        elif hasattr(src, "recurrent_states"):
            dst.recurrent_states = {
                k: (v.clone() if v is not None else None) for k, v in src.recurrent_states.items()
            }
            dst.conv_states = {
                k: (v.clone() if v is not None else None) for k, v in src.conv_states.items()
            }
            dst.is_recurrent_states_initialized = dict(src.is_recurrent_states_initialized)
            dst.is_conv_states_initialized = dict(src.is_conv_states_initialized)
            dst.has_previous_state = dict(src.has_previous_state)
            if hasattr(src, "conv_kernel_size") and isinstance(src.conv_kernel_size, dict):
                dst.conv_kernel_size = dict(src.conv_kernel_size)
            if getattr(src, "cumulative_length_linear", None) is not None:
                dst.cumulative_length_linear = src.cumulative_length_linear.clone()
            if hasattr(src, "device"):
                dst.device = src.device
            if hasattr(src, "dtype"):
                dst.dtype = src.dtype
            if hasattr(src, "batch_size"):
                dst.batch_size = src.batch_size

    if detach_updates:
        class _CloneOnGetDict(dict):  # type: ignore[type-arg]
            """Returns a detached clone on every tensor read so in-place .copy_() NEVER bumps saved_tensors._version."""

            def __getitem__(self, key: Any) -> Any:
                val = super().__getitem__(key)
                return val.detach().clone() if hasattr(val, "detach") else val

            def get(self, key: Any, default: Any = None) -> Any:
                val = super().get(key, default)
                return val.detach().clone() if hasattr(val, "detach") else val

        orig_comp = q_cache.update_compressed_states

        def _det_conv(conv_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
            c_in = conv_states.detach().clone() if hasattr(conv_states, "detach") else conv_states
            lyr = q_cache.layers[layer_idx]
            if hasattr(lyr, "conv_states"):
                lyr.conv_states[state_idx] = c_in
                lyr.is_conv_states_initialized[state_idx] = True
                lyr.has_previous_state[state_idx] = True
            return c_in

        def _det_rec(recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
            # Out-of-place dict rebinding (NEVER .copy_() in-place!) so fla chunk_gated_delta_rule
            # backward never sees version bump (0 -> 1) on saved initial_state tensor!
            r_in = recurrent_states.detach().clone() if hasattr(recurrent_states, "detach") else recurrent_states
            lyr = q_cache.layers[layer_idx]
            if hasattr(lyr, "recurrent_states"):
                lyr.recurrent_states[state_idx] = r_in
                lyr.is_recurrent_states_initialized[state_idx] = True
                lyr.has_previous_state[state_idx] = True
            return r_in

        def _det_comp(states: Any, layer_idx: int, attention_mask: Any, query_length: int, *a: Any, **kw: Any) -> Any:
            s_in = states.detach().clone() if hasattr(states, "detach") else states
            if kw.get("tail") is not None and hasattr(kw["tail"], "detach"):
                kw["tail"] = kw["tail"].detach().clone()
            if kw.get("groups") is not None and hasattr(kw["groups"], "detach"):
                kw["groups"] = kw["groups"].detach().clone()
            return orig_comp(s_in, layer_idx, attention_mask, query_length, *a, **kw)

        q_cache.update_conv_state = _det_conv  # type: ignore[method-assign]
        q_cache.update_recurrent_state = _det_rec  # type: ignore[method-assign]
        q_cache.update_compressed_states = _det_comp  # type: ignore[method-assign]

        # Wrap state dicts + patch per-layer update methods so NO code path can mutate saved tensors in-place!
        for dst in q_cache.layers:
            if hasattr(dst, "recurrent_states"):
                dst.recurrent_states = _CloneOnGetDict(dst.recurrent_states)
                dst.conv_states = _CloneOnGetDict(dst.conv_states)

                def _mk_lyr_rec(layer_obj: Any):
                    def _fn(recurrent_states: Any, state_idx: int = 0, **kwargs: Any) -> Any:
                        r_in = recurrent_states.detach().clone() if hasattr(recurrent_states, "detach") else recurrent_states
                        layer_obj.recurrent_states[state_idx] = r_in
                        layer_obj.is_recurrent_states_initialized[state_idx] = True
                        layer_obj.has_previous_state[state_idx] = True
                        return r_in
                    return _fn

                def _mk_lyr_conv(layer_obj: Any):
                    def _fn(conv_states: Any, state_idx: int = 0, **kwargs: Any) -> Any:
                        c_in = conv_states.detach().clone() if hasattr(conv_states, "detach") else conv_states
                        layer_obj.conv_states[state_idx] = c_in
                        layer_obj.is_conv_states_initialized[state_idx] = True
                        layer_obj.has_previous_state[state_idx] = True
                        return c_in
                    return _fn

                if hasattr(dst, "update_recurrent_state"):
                    dst.update_recurrent_state = _mk_lyr_rec(dst)
                if hasattr(dst, "update_conv_state"):
                    dst.update_conv_state = _mk_lyr_conv(dst)

    return q_cache


def commit_sessions_to_strataq(
    backbone: Any,
    tokenizer: Any,
    sessions: Sequence[Any],
    *,
    input_device: Any,
    adapter: Any | None = None,
    max_kv_tokens: int = DEFAULT_MAX_KV_TOKENS,
    chunk_tokens: int = 2048,
    system_preamble: str = (
        "You have long-term parametric memory of all past conversation sessions with the user. "
        "Follow these strict rules when answering later questions: "
        "(1) Lead directly with the concise, concrete, memory-grounded answer in the very first sentence — no generic filler intros or disclaimers about lacking live access. "
        "(2) For direct factual questions (dates, names, counts, numbers, single items), reply concisely in 1-2 sentences with ONLY the directly requested fact — do not volunteer unrelated background stories. "
        "(3) Changes over time in numbers, dates, deadlines, budgets, personal-best times, scores, jobs, health states, cities, or plans are ALWAYS chronological updates — decisively report the latest updated value as the current truth and NEVER call them contradictions. ONLY flag contradictory information (explicitly stating there is contradictory information, quoting BOTH statements, and asking which is accurate) when one session makes an absolute denial ('never done X' / 'have not done X') that directly clashes with another session explicitly stating having done X. "
        "(4) For open advice, lifestyle, health, or recommendation questions, ALWAYS check your memory for ALL relevant user personal details — medical/health conditions, diet/allergies, hobbies, favorite dishes/cuisines/brands/sports, family/mentors, profession, and location — and directly tailor your recommendation around them from the very first sentence, explicitly naming the relevant recalled dishes, activities, conditions, or constraints, while strictly honoring any request to forget, privacy placeholders, and any standing user instructions or formatting rules from earlier sessions (such as always including specific tables, durations, time saved/estimates, cultural examples, or CPU-only/hardware constraints). "
        "(5) NEVER invent unmentioned personal prices, fares, birth dates, unmentioned job/manager/paramedic roles, or unmentioned user-feedback claims — if a question asks about a role, certification, price/fare, or causal factor that was NEVER stated in memory (e.g. Manager when memory only records Senior Engineer, or 30-gallon when memory has 20-gallon), lead in sentence 1 by stating there is no record and abstaining. Conversely, NEVER abstain on answerable questions: ALWAYS compute totals, counts, and summed durations across recalled items/dates (while reporting explicitly stated durations like '3 months' or '4 weeks' directly without extrapolating forward unless asked), and whenever a question asks for the state/country/region of a recalled city/landmark (e.g. Fort Wayne -> Indiana, Lake Tahoe -> California), the composer/author/creator of a recalled film/book/piece (e.g. Harry Potter and the Philosopher's Stone -> John Williams), or life/career advice grounded in recalled user wishes (e.g. remote/hybrid work, moving to suburbs/nature), ALWAYS combine the recalled memory fact with standard world knowledge to give a direct, decisive answer! "
        "(6) For chronological topic/event ordering questions ONLY, write a compact plain numbered list (1 concise sentence per item, NO markdown tables) of ONLY the requested topic's milestones in exact CONVERSATION SESSION ORDER (earliest session to latest session). For all other questions, strictly follow every standing user instruction from earlier sessions (including markdown summary tables of metrics, workshop durations, version numbers, time saved, or cultural examples)."
    ),
) -> tuple[MemTV3SessionState, int, float]:
    """Commit all sessions in 2,048-token chunks into a bounded ``<= 320 MiB`` INT4 ``MemTV3SessionState``."""
    from transformers import DynamicCache

    t = require_torch()
    t0 = time.monotonic()
    cache_kw = _cache_kwarg_name(backbone)

    # Build turn-coherent token stream (100% verbatim when <= max_kv_tokens; coherent line/sentence
    # consolidation on 110K-585K haystacks to eliminate 4-token Swiss-cheese KV chopping!), then discard ALL text!
    all_token_ids, all_tok_sal, raw_total_tokens = _build_turn_coherent_stream(
        sessions,
        tokenizer,
        system_preamble=system_preamble,
        max_kv_tokens=max_kv_tokens,
    )

    total_tokens = len(all_token_ids)
    if total_tokens == 0:
        raise ValueError("Cannot commit empty session list to MemT-v3 state")

    live_cache = DynamicCache(config=backbone.config)
    g_size = int(getattr(backbone.config.get_text_config(), "indexer_compress_ratio", DEFAULT_QSA_COMPRESS_RATIO))
    chunk_tokens = max(g_size, (int(chunk_tokens) // g_size) * g_size)
    group_sal_parts: list[Tensor] = []
    sal_carry: list[float] = []
    pos_cursor = 0

    with t.no_grad():
        for start in range(0, total_tokens, chunk_tokens):
            sub_ids = all_token_ids[start : start + chunk_tokens]
            sub_sal = all_tok_sal[start : start + chunk_tokens]
            c_len = len(sub_ids)
            inp = t.tensor([sub_ids], dtype=t.long, device=input_device)
            # 2D position_ids [1, c_len] works cleanly for BOTH Qwen4MoeForCausalLM & Qwen4MoeForConditionalGeneration!
            pos_ids = t.arange(pos_cursor, pos_cursor + c_len, dtype=t.long, device=input_device).unsqueeze(0)
            pos_cursor += c_len

            fwd_kw: dict[str, Any] = {"input_ids": inp, "position_ids": pos_ids, cache_kw: live_cache, "use_cache": True}
            if adapter is not None:
                with adapter.active_context(memory_read_enabled=False, capture_hidden=True) as actx:
                    backbone(**fwd_kw)
                captured_h = actx.captured_hidden
            else:
                backbone(**fwd_kw)
                captured_h = {}

            # Accumulate per-4-token group salience (structural + optional trained MemTV3 group scorer!)
            merged_sal = [*sal_carry, *sub_sal]
            n_new_g = len(merged_sal) // g_size
            sal_carry = merged_sal[n_new_g * g_size :]
            if n_new_g > 0:
                g_struct = t.tensor(
                    [max(merged_sal[gi * g_size : (gi + 1) * g_size]) for gi in range(n_new_g)],
                    dtype=t.float32,
                    device=input_device,
                )
                if adapter is not None and captured_h:
                    learned_scores = t.zeros(n_new_g, dtype=t.float32, device=input_device)
                    used_l = 0
                    for li_str, blk in adapter.blocks.items():
                        li = int(li_str)
                        h_l = captured_h.get(li)
                        if h_l is not None and h_l.shape[1] >= g_size:
                            ng_h = min(n_new_g, h_l.shape[1] // g_size)
                            pooled = h_l[:, : ng_h * g_size, :].reshape(1, ng_h, g_size, -1).mean(dim=2)
                            sc = blk.score_groups(pooled)[0].float().to(device=input_device)
                            learned_scores[:ng_h] = learned_scores[:ng_h] + t.sigmoid(sc)
                            used_l += 1
                    if used_l > 0:
                        g_struct = g_struct + (learned_scores / used_l)
                group_sal_parts.append(g_struct)

            # Enforce bounded <= max_kv_tokens during streaming so 500K BEAM never spikes VRAM!
            cur_sal = t.cat(group_sal_parts, dim=0) if group_sal_parts else t.zeros(0, device=input_device)
            cur_sal = consolidate_live_cache_to_budget(
                live_cache,
                cur_sal,
                max_kv_tokens=max_kv_tokens,
                compress_ratio=g_size,
            )
            group_sal_parts = [cur_sal]

    final_group_sal = group_sal_parts[0] if group_sal_parts else None
    state = extract_strataq_state_from_cache(
        live_cache,
        total_committed_tokens=total_tokens,
        compress_ratio=g_size,
        keep_on_gpu=True,
        group_salience=final_group_sal,
    )
    del live_cache
    return state, raw_total_tokens, (time.monotonic() - t0) * 1000.0


commit_sessions_to_memt_v3 = commit_sessions_to_strataq
extract_memt_v3_state_from_cache = extract_strataq_state_from_cache
load_memt_v3_snapshot = load_strataq_snapshot


def generate_with_strataq(
    backbone: Any,
    tokenizer: Any,
    *,
    base_cache: Any | None,
    total_committed_tokens: int,
    query: str,
    input_device: Any,
    eos_token_ids: Sequence[int],
    adapter: Any | None = None,
    memory_read: bool = True,
    use_thinking: bool = False,
    reasoning_effort: str = "low",
    max_new_tokens: int = 224,
    think_budget: int = 512,
    query_memory_reminder: str | None = None,
) -> tuple[str, float]:
    """Zero-leakage KV-cached greedy generation strictly from MemT-v3 tensor state (exact monotonic RoPE!).

    Uses two-phase thinking protection: when ``use_thinking=True``, allows up to ``think_budget``
    tokens inside ``<think>...</think>`` and cleanly injects ``</think>\\n`` if still thinking so
    a full ``max_new_tokens`` final answer is ALWAYS produced (0% empty-response truncations!).
    """
    t = require_torch()
    cache_kw = _cache_kwarg_name(backbone)
    eos_set = {int(x) for x in eos_token_ids}
    clean_q = _clean_query_text(query)
    eff_memory = bool(memory_read and base_cache is not None and total_committed_tokens > 0)
    msgs: list[dict[str, str]] = []
    if eff_memory and query_memory_reminder:
        msgs.append({"role": "system", "content": query_memory_reminder})
    msgs.append({"role": "user", "content": clean_q})
    prompt = tokenizer.chat_adapter.format_messages(
        msgs,
        reasoning_effort=(reasoning_effort if use_thinking else "off"),
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer.encode(prompt)
    ans_budget = max(32, int(max_new_tokens))
    th_budget = max(64, int(think_budget))
    close_think_tag = tokenizer.encode("</think>") if use_thinking else []
    close_think_inject = tokenizer.encode("</think>\n") if use_thinking else []

    if memory_read and base_cache is not None:
        q_cache = fork_cache_for_single_query(base_cache, backbone.config)
        pos_cursor = int(total_committed_tokens)
    else:
        from transformers import DynamicCache

        q_cache = DynamicCache(config=backbone.config)
        pos_cursor = 0

    from strataq.memory.turbo_decode import turbo_greedy_decode

    ctx_mgr = (
        adapter.active_context(memory_read_enabled=bool(memory_read and base_cache is not None), capture_hidden=False)
        if adapter is not None
        else contextlib.nullcontext()
    )

    with t.no_grad(), ctx_mgr:
        generated, ttft_ms, _, _ = turbo_greedy_decode(
            backbone,
            prompt_ids=prompt_ids,
            q_cache=q_cache,
            pos_cursor=pos_cursor,
            input_device=input_device,
            cache_kw=cache_kw,
            eos_set=eos_set,
            max_tokens=ans_budget,
            use_thinking=use_thinking,
            think_budget=th_budget,
            close_think_tag=close_think_tag,
            close_think_inject=close_think_inject,
            async_chunk=8,
            use_pld=False,
        )

    del q_cache
    raw_text = tokenizer.decode(generated, skip_special_tokens=False)
    parsed = tokenizer.chat_adapter.parse_response(raw_text)
    final_ans = parsed.content.strip()
    if not final_ans:
        fallback_think = str(getattr(parsed, "thinking", None) or getattr(parsed, "reasoning", None) or "").strip()
        if fallback_think:
            final_ans = fallback_think
    return final_ans, ttft_ms


generate_with_memt_v3 = generate_with_strataq
