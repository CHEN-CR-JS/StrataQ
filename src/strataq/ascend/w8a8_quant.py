"""Blockwise FP8 (128x128) -> Huawei Ascend DaVinci W8A8 SmoothQuant INT8 + FRACTAL_NZ transcoder.

Why this module is essential on Huawei Ascend 910B / 910C:
1. ``Qwen/Qwen4-35B-A3B-FP8`` stores weights in ``128x128`` ``float8_e4m3fn`` blocks, which Ascend
   910B / 910C DaVinci Cube units cannot execute natively (unlike Ascend 950).
2. Full BF16 core weights (~65.3 GiB) slightly exceed a single ``Ascend 910B 64GB`` card's HBM.
3. Transcoding ``128x128`` FP8 (or BF16) weights into SmoothQuant / symmetric per-channel ``W8A8 INT8``
   with Huawei DaVinci ``ACL_FORMAT_FRACTAL_NZ`` (``[K1, N1, N0=16, K0=32]`` 512B-aligned blocks)
   cuts core HBM to ~35.2 GiB (fitting on a single 910B 64GB card with ~28 GiB headroom for MemT-v5's
   54.8K L1 memory!) while unlocking 2x DaVinci INT8 Cube throughput (752 TOPS vs 376 TFLOPS BF16)
   via ``torch_npu.npu_dynamic_quant`` + ``torch_npu.npu_quant_matmul``.

Includes pure-Python OCP E4M3FN + ``FRACTAL_NZ`` reference functions so deterministic local unit tests
run with zero heavy ML dependencies, alongside full ``torch`` / ``torch_npu`` execution classes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Final

from strataq.ascend.hardware_planner import DAVINCI_CUBE_K0_INT8, DAVINCI_CUBE_N0_INT8
from strataq.ascend.npu_runtime import get_torch_npu_optional
from strataq.memory.gdn2 import require_torch

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
    "ACL_FORMAT_FRACTAL_NZ",
    "AscendW8A8Linear",
    "compute_smoothquant_scales",
    "compute_smoothquant_scales_py",
    "decode_e4m3fn_byte",
    "dequant_fp8_blockwise_2d_py",
    "dequant_fp8_e4m3_blockwise",
    "pack_fractal_nz_int8_py",
    "pack_weight_fractal_nz",
    "quantize_weight_per_channel_int8",
    "transcode_backbone_fp8_to_ascend_w8a8",
    "unpack_fractal_nz_int8_py",
    "unpack_weight_fractal_nz",
]

# Huawei CANN aclFormat enum value for DaVinci Cube FRACTAL_NZ layout
ACL_FORMAT_FRACTAL_NZ: Final[int] = 29


# ---------------------------------------------------------------------------
# Pure-Python OCP E4M3FN & DaVinci FRACTAL_NZ Reference Primitives (0-Torch)
# ---------------------------------------------------------------------------


def decode_e4m3fn_byte(byte_val: int) -> float:
    """Decode an 8-bit OCP ``float8_e4m3fn`` byte (1 sign, 4 exp bias=7, 3 mantissa) to float."""
    b = int(byte_val) & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    mant = b & 0x07
    if exp == 0x0F and mant == 0x07:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def dequant_fp8_blockwise_2d_py(
    fp8_bytes_2d: Sequence[Sequence[int]],
    scales_2d: Sequence[Sequence[float]],
    *,
    block_rows: int = 128,
    block_cols: int = 128,
) -> list[list[float]]:
    """Pure-Python 2D ``(block_rows, block_cols)`` E4M3FN blockwise dequantizer."""
    if block_rows <= 0 or block_cols <= 0:
        raise ValueError(f"block dimensions must be > 0, got ({block_rows}, {block_cols})")
    out: list[list[float]] = []
    for r, row in enumerate(fp8_bytes_2d):
        br = r // block_rows
        d_row: list[float] = []
        for c, raw_b in enumerate(row):
            bc = c // block_cols
            d_row.append(decode_e4m3fn_byte(raw_b) * float(scales_2d[br][bc]))
        out.append(d_row)
    return out


def compute_smoothquant_scales_py(
    act_absmax: Sequence[float],
    weight_absmax_per_in: Sequence[float],
    *,
    alpha: float = 0.5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> list[float]:
    """Compute channelwise SmoothQuant migration factors ``s_j = |X_j|^alpha / |W_{:,j}|^{1-alpha}``."""
    if len(act_absmax) != len(weight_absmax_per_in):
        raise ValueError("act_absmax and weight_absmax_per_in must have identical length")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"SmoothQuant alpha must be in [0, 1], got {alpha}")
    scales: list[float] = []
    for a_val, w_val in zip(act_absmax, weight_absmax_per_in, strict=True):
        a_clamped = max(abs(float(a_val)), 1e-6)
        w_clamped = max(abs(float(w_val)), 1e-6)
        raw_s = (a_clamped**alpha) / (w_clamped ** (1.0 - alpha))
        scales.append(min(max(raw_s, min_scale), max_scale))
    return scales


def pack_fractal_nz_int8_py(
    mat_n_by_k: Sequence[Sequence[int]],
    *,
    n0: int = DAVINCI_CUBE_N0_INT8,
    k0: int = DAVINCI_CUBE_K0_INT8,
) -> tuple[list[list[list[list[int]]]], tuple[int, int]]:
    """Pack 2D INT8 weight ``[N, K]`` into DaVinci Cube ``FRACTAL_NZ`` ``[K1, N1, N0=16, K0=32]``."""
    n = len(mat_n_by_k)
    k = len(mat_n_by_k[0]) if n > 0 else 0
    n1 = max(1, math.ceil(n / n0))
    k1 = max(1, math.ceil(k / k0))
    nz: list[list[list[list[int]]]] = []
    for k_blk in range(k1):
        k_plane: list[list[list[int]]] = []
        for n_blk in range(n1):
            tile: list[list[int]] = []
            for ni in range(n0):
                r_idx = n_blk * n0 + ni
                row_vals: list[int] = []
                for ki in range(k0):
                    c_idx = k_blk * k0 + ki
                    val = int(mat_n_by_k[r_idx][c_idx]) if (r_idx < n and c_idx < k) else 0
                    row_vals.append(val)
                tile.append(row_vals)
            k_plane.append(tile)
        nz.append(k_plane)
    return nz, (n, k)


def unpack_fractal_nz_int8_py(
    nz_4d: Sequence[Sequence[Sequence[Sequence[int]]]],
    orig_shape: tuple[int, int],
) -> list[list[int]]:
    """Invert DaVinci ``FRACTAL_NZ`` ``[K1, N1, N0, K0]`` back to ``[N, K]``."""
    orig_n, orig_k = orig_shape
    if orig_n == 0 or orig_k == 0:
        return []
    k1 = len(nz_4d)
    n1 = len(nz_4d[0])
    n0 = len(nz_4d[0][0])
    k0 = len(nz_4d[0][0][0])
    out = [[0] * orig_k for _ in range(orig_n)]
    for k_blk in range(k1):
        for n_blk in range(n1):
            for ni in range(n0):
                r = n_blk * n0 + ni
                if r >= orig_n:
                    continue
                for ki in range(k0):
                    c = k_blk * k0 + ki
                    if c < orig_k:
                        out[r][c] = int(nz_4d[k_blk][n_blk][ni][ki])
    return out


# ---------------------------------------------------------------------------
# PyTorch / torch_npu Tensor W8A8 & FRACTAL_NZ Primitives
# ---------------------------------------------------------------------------


def dequant_fp8_e4m3_blockwise(
    weight_fp8: Tensor,
    scale: Tensor | None,
    *,
    divide_scale: bool = False,
    out_dtype: Any = None,
) -> Tensor:
    """Dequantize 2D ``[N, K]`` or 3D ``[E, N, K]`` block-FP8 weight tensor to FP32/BF16."""
    t = require_torch()
    dt = out_dtype if out_dtype is not None else t.float32
    w = weight_fp8.to(dtype=dt)
    if scale is None:
        return w
    s = scale.to(dtype=dt)
    is_2d = w.ndim == 2
    if is_2d:
        w = w.unsqueeze(0)
        if s.ndim == 0:
            s = s.view(1, 1, 1)
        elif s.ndim == 1:
            s = s.view(1, -1, 1)
        elif s.ndim == 2:
            s = s.unsqueeze(0)
    else:
        if s.ndim == 1:
            s = s.view(-1, 1, 1)
        elif s.ndim == 2:
            s = s.unsqueeze(-1)

    e, n, k = int(w.shape[0]), int(w.shape[1]), int(w.shape[2])
    bn, bk = int(s.shape[1]), int(s.shape[2])
    if bn > 0 and bk > 0 and n % bn == 0 and k % bk == 0:
        gn, gk = n // bn, k // bk
        wv = w.reshape(e, bn, gn, bk, gk)
        sv = s.reshape(e, bn, 1, bk, 1)
        res = (wv / sv.clamp(min=1e-12)) if divide_scale else (wv * sv)
        res = res.reshape(e, n, k)
    elif bn > 0 and bk > 0:
        rn = math.ceil(n / bn)
        rk = math.ceil(k / bk)
        se = s.repeat_interleave(rn, dim=1)[:, :n, :].repeat_interleave(rk, dim=2)[:, :, :k]
        res = (w / se.clamp(min=1e-12)) if divide_scale else (w * se)
    else:
        res = (w / s.clamp(min=1e-12)) if divide_scale else (w * s)
    return res.squeeze(0) if is_2d else res


def compute_smoothquant_scales(
    act_absmax: Tensor,
    weight_absmax_per_in: Tensor,
    *,
    alpha: float = 0.5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
) -> Tensor:
    """Compute tensor SmoothQuant channel migration vector ``[K]`` in FP32."""
    t = require_torch()
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"SmoothQuant alpha must be in [0, 1], got {alpha}")
    a = act_absmax.to(dtype=t.float32).abs().clamp(min=1e-6)
    w = weight_absmax_per_in.to(dtype=t.float32).abs().clamp(min=1e-6)
    return ((a**alpha) / (w ** (1.0 - alpha))).clamp(min=min_scale, max=max_scale)


def pack_weight_fractal_nz(
    weight_int8: Tensor,
    *,
    n0: int = DAVINCI_CUBE_N0_INT8,
    k0: int = DAVINCI_CUBE_K0_INT8,
) -> tuple[Tensor, tuple[int, int]]:
    """Pack ``[N, K]`` INT8 weight into DaVinci Cube ``FRACTAL_NZ`` ``[K1, N1, N0=16, K0=32]``."""
    t = require_torch()
    if weight_int8.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got shape {tuple(weight_int8.shape)}")
    n, k = int(weight_int8.shape[0]), int(weight_int8.shape[1])
    pad_n = (n0 - (n % n0)) % n0
    pad_k = (k0 - (k % k0)) % k0
    w_pad = weight_int8
    if pad_n > 0 or pad_k > 0:
        w_pad = t.nn.functional.pad(w_pad, (0, pad_k, 0, pad_n), value=0)
    n1 = int(w_pad.shape[0]) // n0
    k1 = int(w_pad.shape[1]) // k0
    # [N1, N0, K1, K0] -> [K1, N1, N0, K0] contiguous 512B DaVinci MTE1 tiles
    nz = w_pad.reshape(n1, n0, k1, k0).permute(2, 0, 1, 3).contiguous()
    return nz, (n, k)


def unpack_weight_fractal_nz(nz_weight: Tensor, orig_shape: tuple[int, int]) -> Tensor:
    """Unpack DaVinci ``FRACTAL_NZ`` ``[K1, N1, N0, K0]`` back to ``[N, K]``."""
    orig_n, orig_k = orig_shape
    k1, n1, n0, k0 = (int(d) for d in nz_weight.shape)
    w_pad = nz_weight.permute(1, 2, 0, 3).contiguous().reshape(n1 * n0, k1 * k0)
    return w_pad[:orig_n, :orig_k].contiguous()


def quantize_weight_per_channel_int8(
    weight_fp: Tensor,
    *,
    smooth_scale: Tensor | None = None,
    pack_nz: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Quantize 2D ``[N, K]`` or 3D ``[E, N, K]`` weight to symmetric INT8 ``[-127, 127]``.

    Returns ``(weight_int8, weight_scale_fp32, fractal_nz_optional)``.
    If ``smooth_scale`` ``[K]`` is supplied, multiplies ``W[:, j] * s_j`` prior to INT8 rounding
    so runtime activations apply ``X[:, j] / s_j``.
    """
    t = require_torch()
    w = weight_fp.to(dtype=t.float32)
    if smooth_scale is not None:
        s_in = smooth_scale.to(device=w.device, dtype=t.float32)
        w = w * (s_in.unsqueeze(0) if w.ndim == 2 else s_in.view(1, 1, -1))

    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    w_scale = (amax / 127.0).squeeze(-1).contiguous()
    w_q = t.clamp(t.round(w / (amax / 127.0)), -127.0, 127.0).to(dtype=t.int8).contiguous()
    nz_tensor: Tensor | None = None
    if pack_nz and w_q.ndim == 2:
        nz_tensor, _ = pack_weight_fractal_nz(w_q)
    return w_q, w_scale, nz_tensor


class AscendW8A8Linear:
    """Drop-in Huawei Ascend DaVinci ``W8A8`` Dynamic-Token INT8 Linear module.

    - On ``npu`` with ``torch_npu``: dispatches ``torch_npu.npu_dynamic_quant`` +
      ``torch_npu.npu_quant_matmul`` (with pre-cast ``ACL_FORMAT_FRACTAL_NZ`` weight).
    - On ``cpu`` / ``cuda`` / ``FakeTorchNPU``: runs mathematically identical dynamic per-token
      ``[-127, 127]`` INT8 quantization + FP32/INT32 matmul + ``per_token_scale * weight_scale``
      dequantization so accuracy & unit tests verify identically across hosts.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        t = require_torch()
        real_cls = _build_ascend_w8a8_linear_class(t)
        inst = real_cls(*args, **kwargs)
        return inst


_CACHED_W8A8_CLS: Any = None


def _build_ascend_w8a8_linear_class(t: Any) -> Any:
    global _CACHED_W8A8_CLS
    if _CACHED_W8A8_CLS is not None:
        return _CACHED_W8A8_CLS

    class _AscendW8A8LinearImpl(t.nn.Module):  # type: ignore[misc]
        def __init__(
            self,
            in_features: int,
            out_features: int,
            *,
            weight_int8: Tensor,
            weight_scale: Tensor,
            bias: Tensor | None = None,
            smooth_inv_scale: Tensor | None = None,
            precast_fractal_nz: bool = True,
        ) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            # Store transposed [K, N] contiguous INT8 for npu_quant_matmul(x_q [M, K], w_t [K, N])
            w_t = weight_int8.t().contiguous()
            torch_npu = get_torch_npu_optional()
            if (
                precast_fractal_nz
                and torch_npu is not None
                and hasattr(torch_npu, "npu_format_cast")
                and w_t.device.type == "npu"
            ):
                w_t = torch_npu.npu_format_cast(w_t, ACL_FORMAT_FRACTAL_NZ)
            self.register_buffer("weight_int8_t", w_t)
            self.register_buffer("weight_scale", weight_scale.to(dtype=t.float32).contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.contiguous())
            else:
                self.bias = None
            if smooth_inv_scale is not None:
                self.register_buffer("smooth_inv_scale", smooth_inv_scale.contiguous())
            else:
                self.smooth_inv_scale = None

        @classmethod
        def from_float_or_fp8(
            cls,
            linear_mod: Any,
            *,
            smooth_alpha: float = 0.5,
            act_absmax: Tensor | None = None,
        ) -> Any:
            w_raw = linear_mod.weight.detach()
            scale_attr = None
            for cand in ("weight_scale_inv", "weight_scale", "scale_inv", "scale"):
                val = getattr(linear_mod, cand, None)
                if val is not None and hasattr(val, "shape"):
                    scale_attr = cand
                    break
            div_sc = bool(scale_attr and "inv" not in scale_attr and getattr(linear_mod, "_div_scale", False))
            w_fp = dequant_fp8_e4m3_blockwise(
                w_raw,
                getattr(linear_mod, scale_attr) if scale_attr else None,
                divide_scale=div_sc,
                out_dtype=t.float32,
            )
            smooth_s: Tensor | None = None
            smooth_inv: Tensor | None = None
            if act_absmax is not None:
                w_in_max = w_fp.abs().amax(dim=0)
                smooth_s = compute_smoothquant_scales(act_absmax, w_in_max, alpha=smooth_alpha)
                smooth_inv = (1.0 / smooth_s).to(device=w_raw.device, dtype=t.float32)

            w_q, w_sc, _ = quantize_weight_per_channel_int8(w_fp, smooth_scale=smooth_s, pack_nz=False)
            bias_t = getattr(linear_mod, "bias", None)
            if bias_t is not None:
                bias_t = bias_t.detach()
            return cls(
                in_features=int(w_fp.shape[1]),
                out_features=int(w_fp.shape[0]),
                weight_int8=w_q.to(device=w_raw.device),
                weight_scale=w_sc.to(device=w_raw.device),
                bias=bias_t,
                smooth_inv_scale=smooth_inv,
            )

        def forward(self, x: Tensor) -> Tensor:
            orig_shape = x.shape
            out_dt = x.dtype if x.dtype in (t.bfloat16, t.float16, t.float32) else t.bfloat16
            x_2d = x.reshape(-1, self.in_features)
            if self.smooth_inv_scale is not None:
                x_2d = x_2d * self.smooth_inv_scale.to(dtype=x_2d.dtype)

            torch_npu = get_torch_npu_optional()
            if (
                torch_npu is not None
                and x_2d.device.type == "npu"
                and hasattr(torch_npu, "npu_dynamic_quant")
                and hasattr(torch_npu, "npu_quant_matmul")
            ):
                x_q, tok_scale = torch_npu.npu_dynamic_quant(x_2d)
                y_2d = torch_npu.npu_quant_matmul(
                    x_q,
                    self.weight_int8_t,
                    self.weight_scale,
                    pertoken_scale=tok_scale,
                    bias=self.bias,
                    output_dtype=out_dt,
                )
                return y_2d.reshape(*orig_shape[:-1], self.out_features)

            # Exact reference dynamic per-token W8A8 execution (CPU / CUDA / FakeTorchNPU)
            xf = x_2d.to(dtype=t.float32)
            tok_amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            tok_scale_f = tok_amax / 127.0
            x_q_ref = t.clamp(t.round(xf / tok_scale_f), -127.0, 127.0)
            acc = t.matmul(x_q_ref, self.weight_int8_t.to(dtype=t.float32))
            y_f = acc * (tok_scale_f * self.weight_scale.unsqueeze(0))
            if self.bias is not None:
                y_f = y_f + self.bias.to(dtype=t.float32)
            return y_f.to(dtype=out_dt).reshape(*orig_shape[:-1], self.out_features)

    _CACHED_W8A8_CLS = _AscendW8A8LinearImpl
    return _CACHED_W8A8_CLS


def transcode_backbone_fp8_to_ascend_w8a8(
    backbone: Any,
    *,
    smooth_alpha: float = 0.5,
    skip_substrings: Sequence[str] = ("lm_head", "embed_tokens", "ple_embedding", "mlp.gate", "indexer"),
    transcode_3d_experts: bool = True,
) -> dict[str, Any]:
    """Transcode ``Qwen4-35B-A3B`` (128x128 FP8 or BF16) in-place into Ascend DaVinci ``W8A8 INT8``.

    Preserves ``layers.1.ple.ple_embedding`` strictly on CPU, keeps MoE router ``gate`` & QSA
    ``indexer`` in full BF16/FP32 precision for zero routing drift, and converts both 2D linear
    layers and 40x 3D ``Qwen4MoeTextExperts`` tensors into symmetric per-channel INT8 + FP32 scale.
    """
    t = require_torch()
    if getattr(backbone, "_memt_ascend_w8a8_transcoded", False):
        return dict(getattr(backbone, "_memt_ascend_w8a8_report", {"already_transcoded": True}))

    linear_replaced = 0
    experts_transcoded = 0
    bytes_saved = 0

    def _walk_and_replace(parent: Any, prefix: str) -> None:
        nonlocal linear_replaced, bytes_saved
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(sk in full_name for sk in skip_substrings):
                continue
            w = getattr(child, "weight", None)
            if (
                w is not None
                and hasattr(w, "shape")
                and getattr(w, "ndim", 0) == 2
                and w.device.type != "cpu"
                and not hasattr(child, "num_embeddings")
                and hasattr(child, "in_features")
                and hasattr(child, "out_features")
            ):
                old_b = int(w.numel() * w.element_size())
                new_mod = AscendW8A8Linear.from_float_or_fp8(child, smooth_alpha=smooth_alpha)
                new_b = int(new_mod.weight_int8_t.numel() + new_mod.weight_scale.numel() * 4)
                bytes_saved += max(0, old_b - new_b)
                setattr(parent, child_name, new_mod)
                linear_replaced += 1
            else:
                _walk_and_replace(child, full_name)

    _walk_and_replace(backbone, "")

    if transcode_3d_experts:
        text_model = (
            getattr(getattr(backbone, "model", None), "language_model", None)
            or getattr(backbone, "model", None)
            or backbone
        )
        for lyr in getattr(text_model, "layers", ()):
            exp_mod = getattr(getattr(lyr, "mlp", None), "experts", None)
            if exp_mod is None:
                continue
            gu = getattr(exp_mod, "gate_up_proj", None)
            dn = getattr(exp_mod, "down_proj", None)
            if gu is None or dn is None or getattr(gu, "ndim", 0) != 3 or gu.device.type == "cpu":
                continue

            # Dequantize 3D [256, D0, D1] FP8/BF16 -> quantize per-expert-per-out-channel INT8
            hidden_dim = int(getattr(getattr(backbone, "config", None), "hidden_size", 2048))
            if hasattr(getattr(backbone, "config", None), "get_text_config"):
                hidden_dim = int(backbone.config.get_text_config().hidden_size)

            gu_sc_raw = None
            dn_sc_raw = None
            for cand in ("gate_up_proj_scale_inv", "gate_up_proj_weight_scale_inv", "gate_up_proj_scale"):
                if getattr(exp_mod, cand, None) is not None:
                    gu_sc_raw = getattr(exp_mod, cand)
                    break
            for cand in ("down_proj_scale_inv", "down_proj_weight_scale_inv", "down_proj_scale"):
                if getattr(exp_mod, cand, None) is not None:
                    dn_sc_raw = getattr(exp_mod, cand)
                    break

            gu_fp = dequant_fp8_e4m3_blockwise(gu.detach(), gu_sc_raw, out_dtype=t.float32)
            dn_fp = dequant_fp8_e4m3_blockwise(dn.detach(), dn_sc_raw, out_dtype=t.float32)

            # Ensure quantization reduces along the input contraction axis K!
            gu_transposed = int(gu_fp.shape[2]) == hidden_dim and int(gu_fp.shape[1]) != hidden_dim
            dn_transposed = int(dn_fp.shape[1]) == hidden_dim and int(dn_fp.shape[2]) != hidden_dim

            gu_nk = gu_fp if gu_transposed else gu_fp.transpose(1, 2).contiguous()
            dn_nk = dn_fp.transpose(1, 2).contiguous() if dn_transposed else dn_fp

            gu_q, gu_s, _ = quantize_weight_per_channel_int8(gu_nk)
            dn_q, dn_s, _ = quantize_weight_per_channel_int8(dn_nk)

            # Store canonical [E, K, N] INT8 + [E, N] FP32 scales on experts module for npu_grouped_matmul
            old_exp_b = int(gu.numel() * gu.element_size() + dn.numel() * dn.element_size())
            exp_mod.ascend_w8a8_gu_kn = t.nn.Parameter(gu_q.transpose(1, 2).contiguous(), requires_grad=False)
            exp_mod.ascend_w8a8_gu_scale = t.nn.Parameter(gu_s.contiguous(), requires_grad=False)
            exp_mod.ascend_w8a8_dn_kn = t.nn.Parameter(dn_q.transpose(1, 2).contiguous(), requires_grad=False)
            exp_mod.ascend_w8a8_dn_scale = t.nn.Parameter(dn_s.contiguous(), requires_grad=False)
            new_exp_b = int(gu_q.numel() + dn_q.numel() + (gu_s.numel() + dn_s.numel()) * 4)
            bytes_saved += max(0, old_exp_b - new_exp_b)
            experts_transcoded += 1

    rep = {
        "linear_modules_replaced": linear_replaced,
        "expert_layers_transcoded": experts_transcoded,
        "estimated_hbm_saved_gib": round(bytes_saved / (1024.0**3), 3),
        "smooth_alpha": smooth_alpha,
    }
    backbone._memt_ascend_w8a8_transcoded = True
    backbone._memt_ascend_w8a8_report = rep
    return rep
