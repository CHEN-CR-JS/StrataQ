"""Differentiable PyTorch Stable GDN-2 chunked WY kernel and windowed checkpointing.

Clean-room MIT implementation derived strictly from the published MemT-1.0 mathematical
specification (arXiv 2610.26825v3). Safely importable on CPU-only environments without PyTorch.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import math
from typing import TYPE_CHECKING, Any, Final

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _torch_checkpoint = None  # type: ignore[assignment]
    _HAS_TORCH = False

if TYPE_CHECKING:
    from torch import Tensor

    class _ModuleBase(nn.Module):
        pass
else:
    Tensor = Any
    if _HAS_TORCH:
        _ModuleBase = nn.Module
    else:

        class _ModuleBase:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                raise ImportError(
                    "PyTorch is required to instantiate StrataQ PyTorch modules. "
                    "Install optional dependencies with: pip install 'strataq[torch]'"
                )


__all__ = [
    "DEFAULT_CHUNK_TOKENS",
    "WY_TILE_TOKENS",
    "MemTRMSNormGated",
    "StrataQRMSNormGated",
    "compute_gates_torch",
    "has_fla_triton",
    "has_torch",
    "l2norm_torch",
    "memory_read_snapshot_torch",
    "require_torch",
    "softcap_silu_torch",
    "stable_gdn2_chunk_wy_torch",
    "stable_gdn2_sequence_torch",
    "stable_gdn2_step_torch",
    "stable_gdn2_windowed_commit",
]

WY_TILE_TOKENS: Final[int] = 64
DEFAULT_CHUNK_TOKENS: Final[int] = 2048
_FAST_GRAM_MAX_SPAN: Final[float] = 2.0
_SAFE_GRAM_TILE_BATCH: Final[int] = 64
_SAFE_GRAM_K_BLOCK: Final[int] = 32
_UNSET: Final[Any] = object()


def has_torch() -> bool:
    """Return True if PyTorch is installed and importable."""
    return _HAS_TORCH


def has_fla_triton() -> bool:
    """Return True if CUDA + Triton + flash-linear-attention (fla) are available."""
    if not _HAS_TORCH:
        return False
    try:
        if not torch.cuda.is_available():
            return False
        return (
            importlib.util.find_spec("triton") is not None
            and importlib.util.find_spec("fla") is not None
        )
    except Exception:
        return False


def require_torch() -> Any:
    """Return the torch module or raise a clear ImportError with installation guidance."""
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for strataq.memory.gdn2 kernels. "
            "Install optional dependencies with: pip install 'strataq[torch]'"
        )
    return torch


def _compute_dtype(dtype: Any) -> Any:
    t = require_torch()
    return t.float64 if dtype == t.float64 else t.float32


def _disable_autocast(device: Any) -> Any:
    t = require_torch()
    dev_type = getattr(device, "type", "cpu")
    if dev_type in ("cuda", "cpu") and hasattr(t, "amp") and hasattr(t.amp, "autocast"):
        return t.amp.autocast(device_type=dev_type, enabled=False)
    return contextlib.nullcontext()


def _validate_eps_torch(eps: float, fn_name: str) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}")
    try:
        feps = float(eps)
    except OverflowError as exc:
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}") from exc
    if not math.isfinite(feps) or feps < 0.0:
        raise ValueError(f"{fn_name} requires finite eps >= 0, got {eps!r}")
    return feps


def _validate_tau_torch(tau: float, fn_name: str) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float)):
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}")
    try:
        ftau = float(tau)
    except OverflowError as exc:
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}") from exc
    if not math.isfinite(ftau) or ftau <= 0.0:
        raise ValueError(f"{fn_name} requires finite tau > 0, got {tau!r}")
    return ftau


def _try_fla_l2norm_fwd(x: Tensor, eps: float) -> Tensor | None:
    t = require_torch()
    l2norm_fwd = None
    for mod_path in (
        "fla.modules.norm.l2norm",
        "fla.modules.l2norm",
        "fla.ops.l2norm",
    ):
        try:
            mod = importlib.import_module(mod_path)
            candidate = getattr(mod, "l2norm_fwd", None)
            if callable(candidate):
                l2norm_fwd = candidate
                break
        except Exception:
            continue
    if l2norm_fwd is None:
        return None
    try:
        res = l2norm_fwd(x.contiguous(), eps=eps)
        out = res[0] if isinstance(res, tuple) else res
        if isinstance(out, t.Tensor) and out.shape == x.shape and out.dtype == x.dtype:
            return out
    except Exception:
        return None
    return None


def l2norm_torch(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Row-wise L2 normalization along last dim in FP32/FP64 with optional FLA inference path."""
    t = require_torch()
    feps = _validate_eps_torch(eps, "l2norm_torch")
    if (
        feps > 0.0
        and not t.is_grad_enabled()
        and x.is_cuda
        and x.dtype != t.float64
        and has_fla_triton()
    ):
        fla_out = _try_fla_l2norm_fwd(x, feps)
        if fla_out is not None:
            return fla_out
    comp_dtype = _compute_dtype(x.dtype)
    x_c = x.to(comp_dtype)
    sq_sum = x_c.pow(2).sum(dim=-1, keepdim=True)
    if feps == 0.0:
        safe_sq = t.where(sq_sum > 0.0, sq_sum, t.ones_like(sq_sum))
        inv = t.where(sq_sum > 0.0, t.rsqrt(safe_sq), t.zeros_like(sq_sum))
        out = x_c * inv
    else:
        out = x_c * t.rsqrt(sq_sum + feps)
    return out.to(x.dtype)


def softcap_silu_torch(x: Tensor, tau: float = 2.0) -> Tensor:
    """MemT-1.0 bounded SiLU output gate: tau * tanh(silu(x) / tau)."""
    t = require_torch()
    ftau = _validate_tau_torch(tau, "softcap_silu_torch")
    comp_dtype = _compute_dtype(x.dtype)
    x_c = x.to(comp_dtype)
    return (ftau * t.tanh(F.silu(x_c) / ftau)).to(x.dtype)


def _rms_norm_gated_functional(
    r: Tensor,
    g: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    tau: float = 2.0,
) -> Tensor:
    t = require_torch()
    feps = _validate_eps_torch(eps, "rms_norm_gated")
    ftau = _validate_tau_torch(tau, "rms_norm_gated")
    if r.shape != g.shape:
        raise ValueError(f"rms_norm_gated shape mismatch: r={tuple(r.shape)}, g={tuple(g.shape)}")
    if weight.ndim != 1 or weight.shape[0] != r.shape[-1]:
        raise ValueError(
            f"rms_norm_gated weight shape {tuple(weight.shape)} != ({r.shape[-1]},)"
        )
    comp_dtype = _compute_dtype(r.dtype)
    r_c = r.to(comp_dtype)
    g_c = g.to(comp_dtype)
    w_c = weight.to(dtype=comp_dtype, device=r.device)
    ms = r_c.pow(2).mean(dim=-1, keepdim=True)
    if feps == 0.0:
        safe_ms = t.where(ms > 0.0, ms, t.ones_like(ms))
        inv_rms = t.where(ms > 0.0, t.rsqrt(safe_ms), t.zeros_like(ms))
    else:
        inv_rms = t.rsqrt(ms + feps)
    gate = ftau * t.tanh(F.silu(g_c) / ftau)
    return (r_c * inv_rms * w_c * gate).to(r.dtype)


class StrataQRMSNormGated(_ModuleBase):
    """StrataQ / MemT-1.0 gated RMSNorm with SoftCapSiLU(tau=2.0).

    Explicitly multiplies by `self.weight` (initialized to 1.0), NOT Qwen4's `(1 + weight)`.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        output_gate_softcap_limit: float = 2.0,
    ) -> None:
        t = require_torch()
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError(f"hidden_size must be an integer >= 1, got {hidden_size!r}")
        feps = _validate_eps_torch(eps, "StrataQRMSNormGated")
        ftau = _validate_tau_torch(output_gate_softcap_limit, "StrataQRMSNormGated")
        self.hidden_size: int = hidden_size
        self.eps: float = feps
        self.output_gate_softcap_limit: float = ftau
        self.weight = nn.Parameter(t.ones(hidden_size))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, r: Tensor, g: Tensor) -> Tensor:
        return _rms_norm_gated_functional(
            r,
            g,
            self.weight,
            eps=self.eps,
            tau=self.output_gate_softcap_limit,
        )


MemTRMSNormGated = StrataQRMSNormGated


def _broadcast_decay_params(
    decay_preact: Tensor,
    decay_scale_log: Tensor,
    decay_bias: Tensor,
    head_axis: int | None = None,
) -> tuple[Tensor, Tensor]:
    ndim = decay_preact.ndim
    k_dim = int(decay_preact.shape[-1])

    if head_axis is not None:
        if isinstance(head_axis, bool) or not isinstance(head_axis, int):
            raise ValueError(f"head_axis must be an int or None, got {head_axis!r}")
        axis = head_axis + ndim if head_axis < 0 else head_axis
        if axis < 0 or axis >= ndim - 1:
            raise ValueError(
                f"head_axis={head_axis} out of range for decay_preact shape "
                f"{tuple(decay_preact.shape)} (expected axis in [0, {ndim - 2}])"
            )
        h_dim = int(decay_preact.shape[axis])
        if decay_scale_log.numel() != h_dim:
            raise ValueError(
                f"decay_scale_log numel ({decay_scale_log.numel()}) != "
                f"decay_preact.shape[{axis}] ({h_dim})"
            )
        if decay_bias.numel() != h_dim * k_dim:
            raise ValueError(
                f"decay_bias numel ({decay_bias.numel()}) != "
                f"decay_preact.shape[{axis}] * K ({h_dim * k_dim})"
            )
        scale_shape = [1] * ndim
        scale_shape[axis] = h_dim
        bias_shape = [1] * ndim
        bias_shape[axis] = h_dim
        bias_shape[-1] = k_dim
        return decay_scale_log.reshape(tuple(scale_shape)), decay_bias.reshape(tuple(bias_shape))

    # Single-head 1D [K] or 2D [T, K] / [H, K]
    if ndim == 1:
        scale_b = decay_scale_log.reshape(()) if decay_scale_log.numel() == 1 else decay_scale_log
        bias_b = decay_bias.reshape(k_dim)
        return scale_b, bias_b

    if ndim == 2:
        if decay_scale_log.numel() == 1 and decay_bias.numel() == k_dim:
            return decay_scale_log.reshape(1, 1), decay_bias.reshape(1, k_dim)
        h_dim = int(decay_preact.shape[0])
        if decay_scale_log.numel() == h_dim and decay_bias.numel() == h_dim * k_dim:
            return decay_scale_log.reshape(h_dim, 1), decay_bias.reshape(h_dim, k_dim)
        return decay_scale_log, decay_bias

    # If already broadcastable with matching rank, respect caller layout directly.
    if decay_scale_log.ndim == ndim and decay_bias.ndim == ndim:
        return decay_scale_log, decay_bias

    # For rank >= 3, detect T == H ambiguity between [..., T, H, K] (dim -2) and
    # [..., H, T, K] (dim -3) rather than silently picking the wrong axis.
    h_neg2 = int(decay_preact.shape[-2])
    h_neg3 = int(decay_preact.shape[-3])
    match_neg2 = decay_scale_log.numel() == h_neg2 and decay_bias.numel() == h_neg2 * k_dim
    match_neg3 = decay_scale_log.numel() == h_neg3 and decay_bias.numel() == h_neg3 * k_dim

    if match_neg2 and match_neg3:
        raise ValueError(
            f"Ambiguous head axis for decay_preact shape {tuple(decay_preact.shape)} with "
            f"num_heads={h_neg2} (both dim -2 and dim -3 equal {h_neg2}); "
            f"pass head_axis=-2 (for [..., T, H, K]) or head_axis=-3 (for [..., H, T, K]) explicitly."
        )
    if match_neg2:
        prefix = (1,) * (ndim - 2)
        return (
            decay_scale_log.reshape(*prefix, h_neg2, 1),
            decay_bias.reshape(*prefix, h_neg2, k_dim),
        )
    if match_neg3:
        prefix = (1,) * (ndim - 3)
        return (
            decay_scale_log.reshape(*prefix, h_neg3, 1, 1),
            decay_bias.reshape(*prefix, h_neg3, 1, k_dim),
        )

    return decay_scale_log, decay_bias


def compute_gates_torch(
    erase_logits: Tensor,
    write_logits: Tensor,
    decay_preact: Tensor,
    decay_scale_log: Tensor,
    decay_bias: Tensor,
    *,
    head_axis: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute Stable GDN-2 gates (erase_sqrt, write, log_decay) in FP32/FP64.

    When `decay_preact` has rank >= 3 and `shape[-2] == shape[-3] == num_heads`, pass
    `head_axis=-2` (for `[..., T, H, K]`) or `head_axis=-3` (for `[..., H, T, K]`).
    """
    t = require_torch()
    comp_dtype = _compute_dtype(decay_preact.dtype)
    erase_sqrt = t.exp(0.5 * F.logsigmoid(erase_logits.to(comp_dtype)))
    write = t.sigmoid(write_logits.to(comp_dtype))
    preact_c = decay_preact.to(comp_dtype)
    scale_raw = decay_scale_log.to(dtype=comp_dtype, device=decay_preact.device)
    bias_raw = decay_bias.to(dtype=comp_dtype, device=decay_preact.device)
    scale_b, bias_b = _broadcast_decay_params(
        preact_c, scale_raw, bias_raw, head_axis=head_axis
    )
    log_decay = -t.exp(scale_b) * F.softplus(preact_c + bias_b)
    return erase_sqrt, write, log_decay


if _HAS_TORCH:

    class _DecayedStrictLowerGram(torch.autograd.Function):
        """Exact memory-efficient strictly lower-triangular decayed Gram matrix A.

        Computes A_{t, j} = sum_d u_{t, d} * exp(g_{t, d} - g_{j, d}) * u_{j, d} for j < t
        (masked to 0 whenever optional reset segment IDs differ: seg_id_{t, d} != seg_id_{j, d}),
        and 0 for j >= t, saving ONLY (u, g[, seg_id]) for backward.

        Uses a single batched GEMM when max_span <= 2.0 (FP32, no segment breaks, >99% of
        training tiles) and an exact non-positive-exponent block-tiled branch when max_span > 2.0,
        FP64, or hard-reset segment breaks are present, avoiding both 5D activation blow-up and
        FP32 backward dynamic-range cancellation.
        """

        @staticmethod
        def forward(ctx: Any, u: Tensor, g: Tensor, seg_id: Any = _UNSET) -> Tensor:
            has_seg_arg = seg_id is not _UNSET
            ctx.has_seg_arg = has_seg_arg
            seg_tensor: Tensor | None = (
                seg_id if (has_seg_arg and seg_id is not None) else None
            )
            if seg_tensor is not None and seg_tensor.shape != g.shape:
                raise ValueError(
                    f"_DecayedStrictLowerGram seg_id shape {tuple(seg_tensor.shape)} "
                    f"!= g shape {tuple(g.shape)}"
                )
            ctx.has_seg_tensor = seg_tensor is not None

            lead_shape = u.shape[:-2]
            tile_len, k_dim = int(u.shape[-2]), int(u.shape[-1])
            if seg_tensor is not None:
                ctx.save_for_backward(u, g, seg_tensor)
            else:
                ctx.save_for_backward(u, g)
            if u.device.type == "meta":
                ctx.use_fast_branch = True
                return torch.empty(
                    (*lead_shape, tile_len, tile_len), dtype=u.dtype, device=u.device
                )
            if u.numel() == 0 or tile_len <= 1 or k_dim == 0:
                ctx.use_fast_branch = True
                return torch.zeros((*lead_shape, tile_len, tile_len), dtype=u.dtype, device=u.device)

            with _disable_autocast(u.device):
                has_seg_breaks = seg_tensor is not None and bool(
                    (seg_tensor != seg_tensor[..., :1, :]).any().item()
                )
                g_min = g.amin(dim=-2, keepdim=True)
                g_max = g.amax(dim=-2, keepdim=True)
                max_span = float((g_max - g_min).max().item())
                use_fast = (
                    (not has_seg_breaks)
                    and (u.dtype != torch.float64)
                    and math.isfinite(max_span)
                    and (max_span <= _FAST_GRAM_MAX_SPAN)
                )
                ctx.use_fast_branch = use_fast

                if use_fast:
                    mid = g_min + 0.5 * (g_max - g_min)
                    u_pos = u * torch.exp(g - mid)
                    u_neg = u * torch.exp(mid - g)
                    gram = torch.matmul(u_pos, u_neg.transpose(-1, -2))
                    return torch.tril(gram, diagonal=-1)

                u_flat = u.reshape(-1, tile_len, k_dim)
                g_flat = g.reshape(-1, tile_len, k_dim)
                seg_flat = (
                    seg_tensor.reshape(-1, tile_len, k_dim) if seg_tensor is not None else None
                )
                n_tiles = u_flat.shape[0]
                out_flat = torch.zeros(
                    (n_tiles, tile_len, tile_len), dtype=u.dtype, device=u.device
                )
                tril_mask = torch.tril(
                    torch.ones((tile_len, tile_len), dtype=torch.bool, device=u.device),
                    diagonal=-1,
                ).view(1, tile_len, tile_len, 1)

                for n0 in range(0, n_tiles, _SAFE_GRAM_TILE_BATCH):
                    n1 = min(n0 + _SAFE_GRAM_TILE_BATCH, n_tiles)
                    for k0 in range(0, k_dim, _SAFE_GRAM_K_BLOCK):
                        k1 = min(k0 + _SAFE_GRAM_K_BLOCK, k_dim)
                        u_blk = u_flat[n0:n1, :, k0:k1]
                        g_blk = g_flat[n0:n1, :, k0:k1]
                        if seg_flat is not None:
                            seg_blk = seg_flat[n0:n1, :, k0:k1]
                            mask = tril_mask & (seg_blk[:, :, None, :] == seg_blk[:, None, :, :])
                        else:
                            mask = tril_mask
                        dg = g_blk[:, :, None, :] - g_blk[:, None, :, :]
                        safe_dg = torch.where(mask, dg, torch.zeros_like(dg))
                        exp_dg = torch.where(
                            mask, torch.exp(safe_dg), torch.zeros_like(safe_dg)
                        )
                        prod = exp_dg * u_blk[:, :, None, :] * u_blk[:, None, :, :]
                        out_flat[n0:n1] = out_flat[n0:n1] + prod.sum(dim=-1)

                return out_flat.reshape(*lead_shape, tile_len, tile_len)

        @staticmethod
        def backward(
            ctx: Any, grad_a: Tensor
        ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, None]:
            if ctx.has_seg_tensor:
                u, g, seg_tensor = ctx.saved_tensors
            else:
                u, g = ctx.saved_tensors
                seg_tensor = None
            tile_len, k_dim = int(u.shape[-2]), int(u.shape[-1])
            if u.device.type == "meta":
                if ctx.has_seg_arg:
                    return torch.empty_like(u), torch.empty_like(g), None
                return torch.empty_like(u), torch.empty_like(g)
            if u.numel() == 0 or tile_len <= 1 or k_dim == 0:
                if ctx.has_seg_arg:
                    return torch.zeros_like(u), torch.zeros_like(g), None
                return torch.zeros_like(u), torch.zeros_like(g)

            with _disable_autocast(u.device):
                da = torch.tril(grad_a.to(dtype=u.dtype), diagonal=-1)
                if ctx.use_fast_branch:
                    g_min = g.amin(dim=-2, keepdim=True)
                    g_max = g.amax(dim=-2, keepdim=True)
                    mid = g_min + 0.5 * (g_max - g_min)
                    e_pos = torch.exp(g - mid)
                    e_neg = torch.exp(mid - g)
                    u_pos = u * e_pos
                    u_neg = u * e_neg
                    g_up = torch.matmul(da, u_neg)
                    g_un = torch.matmul(da.transpose(-1, -2), u_pos)
                    grad_u = g_up * e_pos + g_un * e_neg
                    grad_g = g_up * u_pos - g_un * u_neg
                    if ctx.has_seg_arg:
                        return grad_u, grad_g, None
                    return grad_u, grad_g

                lead_shape = u.shape[:-2]
                u_flat = u.reshape(-1, tile_len, k_dim)
                g_flat = g.reshape(-1, tile_len, k_dim)
                seg_flat = (
                    seg_tensor.reshape(-1, tile_len, k_dim) if seg_tensor is not None else None
                )
                da_flat = da.reshape(-1, tile_len, tile_len)
                n_tiles = u_flat.shape[0]
                grad_u_flat = torch.empty_like(u_flat)
                grad_g_flat = torch.empty_like(g_flat)
                tril_mask = torch.tril(
                    torch.ones((tile_len, tile_len), dtype=torch.bool, device=u.device),
                    diagonal=-1,
                ).view(1, tile_len, tile_len, 1)

                for n0 in range(0, n_tiles, _SAFE_GRAM_TILE_BATCH):
                    n1 = min(n0 + _SAFE_GRAM_TILE_BATCH, n_tiles)
                    da_blk = da_flat[n0:n1, :, :, None]
                    for k0 in range(0, k_dim, _SAFE_GRAM_K_BLOCK):
                        k1 = min(k0 + _SAFE_GRAM_K_BLOCK, k_dim)
                        u_blk = u_flat[n0:n1, :, k0:k1]
                        g_blk = g_flat[n0:n1, :, k0:k1]
                        if seg_flat is not None:
                            seg_blk = seg_flat[n0:n1, :, k0:k1]
                            mask = tril_mask & (seg_blk[:, :, None, :] == seg_blk[:, None, :, :])
                        else:
                            mask = tril_mask
                        dg = g_blk[:, :, None, :] - g_blk[:, None, :, :]
                        safe_dg = torch.where(mask, dg, torch.zeros_like(dg))
                        exp_dg = torch.where(
                            mask, torch.exp(safe_dg), torch.zeros_like(safe_dg)
                        )
                        da_e = da_blk * exp_dg
                        term_row = (da_e * u_blk[:, None, :, :]).sum(dim=2)
                        term_col = (da_e * u_blk[:, :, None, :]).sum(dim=1)
                        grad_u_flat[n0:n1, :, k0:k1] = term_row + term_col
                        grad_g_flat[n0:n1, :, k0:k1] = u_blk * (term_row - term_col)

                grad_u = grad_u_flat.reshape(*lead_shape, tile_len, k_dim)
                grad_g = grad_g_flat.reshape(*lead_shape, tile_len, k_dim)
                if ctx.has_seg_arg:
                    return grad_u, grad_g, None
                return grad_u, grad_g


def stable_gdn2_step_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    erase_logits: Tensor,
    write_logits: Tensor,
    log_decay: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Single-step PyTorch Stable GDN-2 update returning FP32/FP64 state."""
    t = require_torch()
    feps = _validate_eps_torch(eps, "stable_gdn2_step_torch")
    comp_dtype = _compute_dtype(state.dtype)
    if k.dtype == t.float64 or v.dtype == t.float64:
        comp_dtype = t.float64

    with _disable_autocast(state.device):
        s_c = state.to(comp_dtype)
        k_c = k.to(comp_dtype)
        v_c = v.to(comp_dtype)
        e_c = erase_logits.to(comp_dtype)
        w_c = write_logits.to(comp_dtype)
        ld_c = log_decay.to(comp_dtype)

        k_norm = l2norm_torch(k_c, eps=feps)
        u = t.exp(0.5 * F.logsigmoid(e_c)) * k_norm
        v_tilde = t.sigmoid(w_c) * v_c
        decay = t.exp(ld_c)

        dm = s_c * decay.unsqueeze(-1)
        u_dm = t.matmul(u.unsqueeze(-2), dm).squeeze(-2)
        z = v_tilde - u_dm
        return dm + u.unsqueeze(-1) * z.unsqueeze(-2)


def _validate_gdn2_sequence_shapes(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    erase_logits: Tensor,
    write_logits: Tensor,
    log_decay: Tensor,
    fn_name: str,
) -> tuple[tuple[int, ...], int, int, int]:
    if (
        state.ndim < 2
        or k.ndim < 2
        or v.ndim < 2
        or erase_logits.ndim < 2
        or write_logits.ndim < 2
        or log_decay.ndim < 2
    ):
        raise ValueError(
            f"state, k, v, erase_logits, write_logits, and log_decay must be at least 2D tensors "
            f"in {fn_name}"
        )

    lead_shape = tuple(int(dim) for dim in state.shape[:-2])
    k_dim, v_dim = int(state.shape[-2]), int(state.shape[-1])
    seq_len = int(k.shape[-2])
    if (
        tuple(int(dim) for dim in k.shape[:-2]) != lead_shape
        or tuple(int(dim) for dim in v.shape[:-2]) != lead_shape
        or tuple(int(dim) for dim in erase_logits.shape[:-2]) != lead_shape
        or tuple(int(dim) for dim in write_logits.shape[:-2]) != lead_shape
        or tuple(int(dim) for dim in log_decay.shape[:-2]) != lead_shape
    ):
        raise ValueError(
            f"Leading dimension mismatch in {fn_name}: state={tuple(state.shape)}, "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if (
        int(k.shape[-1]) != k_dim
        or int(erase_logits.shape[-1]) != k_dim
        or int(log_decay.shape[-1]) != k_dim
        or int(v.shape[-1]) != v_dim
        or int(write_logits.shape[-1]) != v_dim
    ):
        raise ValueError(
            f"Channel mismatch in {fn_name}: state K={k_dim}, V={v_dim}; "
            f"k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if (
        int(v.shape[-2]) != seq_len
        or int(erase_logits.shape[-2]) != seq_len
        or int(write_logits.shape[-2]) != seq_len
        or int(log_decay.shape[-2]) != seq_len
    ):
        raise ValueError(f"Sequence length mismatch across inputs in {fn_name}")
    return lead_shape, k_dim, v_dim, seq_len


def stable_gdn2_sequence_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    erase_logits: Tensor,
    write_logits: Tensor,
    log_decay: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    """Token-by-token PyTorch Stable GDN-2 reference rollout over [..., T, K/V]."""
    t = require_torch()
    feps = _validate_eps_torch(eps, "stable_gdn2_sequence_torch")
    _, _, _, seq_len = _validate_gdn2_sequence_shapes(
        state, k, v, erase_logits, write_logits, log_decay, "stable_gdn2_sequence_torch"
    )
    comp_dtype = _compute_dtype(state.dtype)
    if k.dtype == t.float64 or v.dtype == t.float64:
        comp_dtype = t.float64
    cur = state.to(comp_dtype)
    if seq_len == 0:
        return cur.clone()
    for step in range(seq_len):
        cur = stable_gdn2_step_torch(
            cur,
            k[..., step, :],
            v[..., step, :],
            erase_logits[..., step, :],
            write_logits[..., step, :],
            log_decay[..., step, :],
            eps=feps,
        )
    return cur


def _apply_wy_tiles_torch(
    cur_state: Tensor,
    u_tiles: Tensor,
    v_tilde_tiles: Tensor,
    ld_tiles: Tensor,
) -> Tensor:
    t = require_torch()
    n_tiles = int(u_tiles.shape[-3])
    tile_len = int(u_tiles.shape[-2])
    k_dim = int(u_tiles.shape[-1])
    comp_dtype = u_tiles.dtype

    with _disable_autocast(u_tiles.device):
        if u_tiles.device.type == "meta":
            has_resets = False
            seg_id: Tensor | None = None
            g = t.cumsum(ld_tiles, dim=-2)
        else:
            reset_thresh = -745.0 if comp_dtype == t.float64 else -103.0
            with t.no_grad():
                is_reset = t.isneginf(ld_tiles) | (
                    (ld_tiles < reset_thresh) & (t.exp(ld_tiles) == 0.0)
                )
                has_resets = bool(is_reset.any().item())
                seg_id = t.cumsum(is_reset.to(t.int64), dim=-2) if has_resets else None

            if has_resets:
                ld_safe = t.where(is_reset, t.zeros_like(ld_tiles), ld_tiles)
                g_steps: list[Tensor] = []
                running = t.zeros_like(ld_safe[..., 0, :])
                for step in range(tile_len):
                    step_reset = is_reset[..., step, :]
                    step_ld = ld_safe[..., step, :]
                    running = t.where(step_reset, t.zeros_like(running), running + step_ld)
                    g_steps.append(running)
                g = t.stack(g_steps, dim=-2)
            else:
                g = t.cumsum(ld_tiles, dim=-2)

        if has_resets and seg_id is not None:
            gram_a = _DecayedStrictLowerGram.apply(u_tiles, g, seg_id)
        else:
            gram_a = _DecayedStrictLowerGram.apply(u_tiles, g)
        eye = t.eye(tile_len, dtype=comp_dtype, device=u_tiles.device)
        lower_mat = eye + gram_a

        if has_resets and seg_id is not None:
            no_reset_prefix = seg_id == 0
            g_prefix = t.where(no_reset_prefix, g, t.zeros_like(g))
            decay_prefix = t.where(no_reset_prefix, t.exp(g_prefix), t.zeros_like(g))
            w0 = u_tiles * decay_prefix
        else:
            w0 = u_tiles * t.exp(g)

        rhs = t.cat([w0, v_tilde_tiles], dim=-1)
        sol = t.linalg.solve_triangular(lower_mat, rhs, upper=False, unitriangular=True)
        w_wy = sol[..., :k_dim]
        u_wy = sol[..., k_dim:]

        g_end = g[..., -1:, :]
        if has_resets and seg_id is not None:
            seg_end = seg_id[..., -1:, :]
            same_to_end = seg_id == seg_end
            dg_end = t.where(same_to_end, g_end - g, t.zeros_like(g))
            decay_to_end = t.where(same_to_end, t.exp(dg_end), t.zeros_like(g))
            k_g = u_tiles * decay_to_end

            no_reset_tile = seg_end.squeeze(-2) == 0
            g_tile_end = g_end.squeeze(-2)
            g_tile_safe = t.where(no_reset_tile, g_tile_end, t.zeros_like(g_tile_end))
            decay_end = t.where(no_reset_tile, t.exp(g_tile_safe), t.zeros_like(g_tile_end))
        else:
            k_g = u_tiles * t.exp(g_end - g)
            decay_end = t.exp(g_end.squeeze(-2))

        state = cur_state
        for tile_idx in range(n_tiles):
            w_t = w_wy[..., tile_idx, :, :]
            u_t = u_wy[..., tile_idx, :, :]
            kg_t = k_g[..., tile_idx, :, :]
            d_t = decay_end[..., tile_idx, :]
            z_t = u_t - t.matmul(w_t, state)
            state = state * d_t.unsqueeze(-1) + t.matmul(kg_t.transpose(-1, -2), z_t)
        return state


def stable_gdn2_chunk_wy_torch(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    erase_logits: Tensor,
    write_logits: Tensor,
    log_decay: Tensor,
    wy_tile_tokens: int = WY_TILE_TOKENS,
    eps: float = 1e-6,
) -> Tensor:
    """Differentiable vector-decay chunked WY Stable GDN-2 update for PyTorch.

    Accepts polymorphic leading dimensions:
    - state: [..., K, V]
    - k, erase_logits, log_decay: [..., T, K]
    - v, write_logits: [..., T, V]
    Returns updated state in FP32 (or FP64 when inputs are FP64).
    """
    t = require_torch()
    feps = _validate_eps_torch(eps, "stable_gdn2_chunk_wy_torch")
    if isinstance(wy_tile_tokens, bool) or not isinstance(wy_tile_tokens, int) or wy_tile_tokens < 1:
        raise ValueError(f"wy_tile_tokens must be an integer >= 1, got {wy_tile_tokens!r}")
    lead_shape, k_dim, v_dim, seq_len = _validate_gdn2_sequence_shapes(
        state, k, v, erase_logits, write_logits, log_decay, "stable_gdn2_chunk_wy_torch"
    )

    comp_dtype = _compute_dtype(state.dtype)
    if k.dtype == t.float64 or v.dtype == t.float64:
        comp_dtype = t.float64

    cur = state.to(comp_dtype)
    if seq_len == 0:
        return cur.clone()

    k_c = k.to(comp_dtype)
    v_c = v.to(comp_dtype)
    e_c = erase_logits.to(comp_dtype)
    w_c = write_logits.to(comp_dtype)
    ld_c = log_decay.to(comp_dtype)

    k_norm = l2norm_torch(k_c, eps=feps)
    u_all = t.exp(0.5 * F.logsigmoid(e_c)) * k_norm
    v_tilde_all = t.sigmoid(w_c) * v_c

    n_full = seq_len // wy_tile_tokens
    rem = seq_len % wy_tile_tokens

    if n_full > 0:
        full_tokens = n_full * wy_tile_tokens
        u_full = u_all[..., :full_tokens, :].reshape(*lead_shape, n_full, wy_tile_tokens, k_dim)
        v_full = v_tilde_all[..., :full_tokens, :].reshape(
            *lead_shape, n_full, wy_tile_tokens, v_dim
        )
        ld_full = ld_c[..., :full_tokens, :].reshape(*lead_shape, n_full, wy_tile_tokens, k_dim)
        cur = _apply_wy_tiles_torch(cur, u_full, v_full, ld_full)

    if rem > 0:
        offset = n_full * wy_tile_tokens
        u_tail = u_all[..., offset:, :].unsqueeze(-3)
        v_tail = v_tilde_all[..., offset:, :].unsqueeze(-3)
        ld_tail = ld_c[..., offset:, :].unsqueeze(-3)
        cur = _apply_wy_tiles_torch(cur, u_tail, v_tail, ld_tail)

    return cur


def stable_gdn2_windowed_commit(
    state: Tensor,
    k: Tensor,
    v: Tensor,
    erase_logits: Tensor,
    write_logits: Tensor,
    log_decay: Tensor,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    wy_tile_tokens: int = WY_TILE_TOKENS,
    window_steps: int = 1,
    eps: float = 1e-6,
    use_checkpoint: bool = True,
) -> Tensor:
    """Windowed complete-step gradient-checkpointed Stable GDN-2 commit (use_reentrant=False)."""
    t = require_torch()
    feps = _validate_eps_torch(eps, "stable_gdn2_windowed_commit")
    if isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int) or chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be an integer >= 1, got {chunk_tokens!r}")
    if isinstance(wy_tile_tokens, bool) or not isinstance(wy_tile_tokens, int) or wy_tile_tokens < 1:
        raise ValueError(f"wy_tile_tokens must be an integer >= 1, got {wy_tile_tokens!r}")
    if isinstance(window_steps, bool) or not isinstance(window_steps, int) or window_steps < 1:
        raise ValueError(f"window_steps must be an integer >= 1, got {window_steps!r}")

    _, _, _, seq_len = _validate_gdn2_sequence_shapes(
        state, k, v, erase_logits, write_logits, log_decay, "stable_gdn2_windowed_commit"
    )

    comp_dtype = _compute_dtype(state.dtype)
    if k.dtype == t.float64 or v.dtype == t.float64:
        comp_dtype = t.float64

    cur = state.to(comp_dtype)
    if seq_len == 0:
        return cur.clone()

    window_tokens = chunk_tokens * window_steps

    def _run_window(
        st_in: Tensor,
        k_w: Tensor,
        v_w: Tensor,
        e_w: Tensor,
        w_w: Tensor,
        ld_w: Tensor,
    ) -> Tensor:
        w_len = int(k_w.shape[-2])
        s_local = st_in
        for c_start in range(0, w_len, chunk_tokens):
            c_end = min(c_start + chunk_tokens, w_len)
            s_local = stable_gdn2_chunk_wy_torch(
                s_local,
                k_w[..., c_start:c_end, :],
                v_w[..., c_start:c_end, :],
                e_w[..., c_start:c_end, :],
                w_w[..., c_start:c_end, :],
                ld_w[..., c_start:c_end, :],
                wy_tile_tokens=wy_tile_tokens,
                eps=feps,
            )
        return s_local

    for w_start in range(0, seq_len, window_tokens):
        w_end = min(w_start + window_tokens, seq_len)
        k_w = k[..., w_start:w_end, :]
        v_w = v[..., w_start:w_end, :]
        e_w = erase_logits[..., w_start:w_end, :]
        w_w = write_logits[..., w_start:w_end, :]
        ld_w = log_decay[..., w_start:w_end, :]

        should_ckpt = (
            use_checkpoint
            and t.is_grad_enabled()
            and any(
                x.requires_grad for x in (cur, k_w, v_w, e_w, w_w, ld_w)
            )
        )
        if should_ckpt:
            cur = _torch_checkpoint(
                _run_window,
                cur,
                k_w,
                v_w,
                e_w,
                w_w,
                ld_w,
                use_reentrant=False,
            )
        else:
            cur = _run_window(cur, k_w, v_w, e_w, w_w, ld_w)

    return cur


def memory_read_snapshot_torch(
    state: Tensor,
    q: Tensor,
    g: Tensor,
    o_norm: MemTRMSNormGated | Tensor,
    eps: float = 1e-6,
    tau: float = 2.0,
) -> Tensor:
    """Differentiable PyTorch snapshot readout matching MemT-1.0 exact scaling and gating."""
    t = require_torch()
    feps = _validate_eps_torch(eps, "memory_read_snapshot_torch")
    ftau = _validate_tau_torch(tau, "memory_read_snapshot_torch")
    if q.shape[:-1] != g.shape[:-1]:
        raise ValueError(f"q and g leading shapes differ: q={tuple(q.shape)}, g={tuple(g.shape)}")

    comp_dtype = _compute_dtype(q.dtype)
    if state.dtype == t.float64 or g.dtype == t.float64:
        comp_dtype = t.float64

    with _disable_autocast(q.device):
        q_c = q.to(comp_dtype)
        g_c = g.to(comp_dtype)
        state_c = state.to(dtype=comp_dtype, device=q.device)
        k_dim = int(q_c.shape[-1])
        inv_sqrt_k = 1.0 / math.sqrt(k_dim)
        q_norm = l2norm_torch(q_c, eps=feps)

        if q_c.ndim == 1:
            if state_c.ndim != 2:
                raise ValueError(f"1D q expects 2D [K, V] state, got {tuple(state_c.shape)}")
            readout = t.matmul(q_norm.unsqueeze(0), state_c).squeeze(0) * inv_sqrt_k
        elif q_c.ndim == 2:
            if state_c.ndim != 2:
                raise ValueError(f"2D q expects 2D [K, V] state, got {tuple(state_c.shape)}")
            readout = t.matmul(q_norm, state_c) * inv_sqrt_k
        else:
            # Multi-head [..., T, H, K] against [..., H, K, V] (broadcasting [1, H, K, V] over B)
            if q_c.ndim == 3 and state_c.ndim == 4 and state_c.shape[0] == 1:
                state_c = state_c.squeeze(0)
            elif q_c.ndim == 4 and state_c.ndim == 3:
                state_c = state_c.unsqueeze(0)
            q_htk = q_norm.transpose(-3, -2)
            readout = t.matmul(q_htk, state_c).transpose(-3, -2) * inv_sqrt_k

        if isinstance(o_norm, MemTRMSNormGated):
            out = o_norm(readout, g_c)
        else:
            out = _rms_norm_gated_functional(readout, g_c, o_norm, eps=feps, tau=ftau)
    return out.to(q.dtype)
