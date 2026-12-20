"""Unified Huawei Ascend DaVinci NPU End-to-End Inference & Memory Engine for Qwen4-35B-A3B + MemT.

Orchestrates CANN 8.0+ environment tuning, redundant NPU ``AlignDevicesHook`` stripping (with strict
CPU Layer-1 PLE preservation), secondary-stream Async PLE Host-DDR -> HBM prefetching, optional
``128x128`` FP8 -> ``W8A8 SmoothQuant INT8`` transcoding, 40-layer CANN ``npu_grouped_matmul`` Fused
MoE, 10-layer zero-AICPU QSA ``npu_fused_infer_attention_score`` (FIA), 30-layer ``TileLang-Ascend``
UB-resident 64 KiB GDN, 174-site ``npu_rms_norm``, and ``AscendACLGraphDecodeRunner``.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any

from strataq.ascend.fused_moe_npu import install_ascend_fused_moe
from strataq.ascend.hardware_planner import plan_ascend_deployment
from strataq.ascend.npu_runtime import (
    AcceleratorBackendInfo,
    apply_cann_env_tuning,
    detect_accelerator_backend,
    install_async_ple_h2d_prefetch,
    resolve_execution_dtype,
)
from strataq.ascend.tilelang_kernels import (
    install_ascend_gdn_kernels,
    install_ascend_qsa_fia_attention,
    install_ascend_rmsnorm_and_rope,
)
from strataq.ascend.w8a8_quant import transcode_backbone_fp8_to_ascend_w8a8
from strataq.config import MemTQwen4Config
from strataq.memory.gdn2 import require_torch

__all__ = [
    "infer_ascend_sku_from_backend",
    "optimize_qwen4_memt_for_ascend",
    "optimize_qwen4_strataq_for_ascend",
    "strip_redundant_accelerator_hooks",
]


def _flatten_hf_hooks(hook: Any) -> list[Any]:
    if hook is None:
        return []
    nested = getattr(hook, "hooks", None)
    if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
        out: list[Any] = []
        for item in nested:
            out.extend(_flatten_hf_hooks(item))
        return out
    return [hook]


def infer_ascend_sku_from_backend(info: AcceleratorBackendInfo) -> str:
    """Map runtime ``AcceleratorBackendInfo`` to a canonical ``ASCEND_NPU_SPECS`` SKU."""
    tag = f"{info.device_name} {info.soc_or_arch}".upper()
    if "950" in tag:
        return "Ascend_950_144GB"
    if "310" in tag:
        return "Ascend_310P_Duo_48GB"
    if "910C" in tag or "910_93" in tag or info.total_memory_gb >= 96.0:
        return "Ascend_910C_128GB"
    if "910B4" in tag or (0.0 < info.total_memory_gb <= 36.0):
        return "Ascend_910B4_32GB"
    return "Ascend_910B_64GB"


def strip_redundant_accelerator_hooks(
    backbone: Any,
    *,
    accel_type: str = "npu",
) -> dict[str, Any]:
    """Remove redundant pure-NPU/CUDA ``AlignDevicesHook``s while keeping CPU Layer-1 PLE hooks."""
    t = require_torch()
    named_modules_fn = getattr(backbone, "named_modules", None)
    if not callable(named_modules_fn):
        return {"hooks_stripped": 0, "hooks_kept": 0, "ple_still_on_cpu": True}

    try:
        hooks_mod = importlib.import_module("accelerate.hooks")
    except Exception:
        hooks_mod = None

    stripped = 0
    kept = 0
    if hooks_mod is not None:
        for mod_name, sub_mod in list(named_modules_fn()):
            raw_hook = getattr(sub_mod, "_hf_hook", None)
            if raw_hook is None:
                continue
            if (
                not mod_name
                or "ple_embedding" in mod_name
                or mod_name == "visual"
                or "visual." in mod_name
                or mod_name.endswith(".visual")
            ):
                kept += 1
                continue
            flat_hooks = _flatten_hf_hooks(raw_hook)
            if any(
                bool(getattr(h, "offload", False)) or getattr(h, "weights_map", None) is not None
                for h in flat_hooks
            ):
                kept += 1
                continue
            if not all(
                getattr(h, "execution_device", None) is not None
                and t.device(h.execution_device).type == accel_type
                for h in flat_hooks
            ):
                kept += 1
                continue
            all_on_accel = all(
                getattr(getattr(p, "device", None), "type", "") == accel_type
                for _, p in sub_mod.named_parameters(recurse=True)
            ) and all(
                getattr(getattr(b, "device", None), "type", "") == accel_type
                for _, b in sub_mod.named_buffers(recurse=True)
            )
            if not all_on_accel:
                kept += 1
                continue
            hooks_mod.remove_hook_from_module(sub_mod, recurse=False)
            stripped += 1

    # Hard invariant: Qwen4's 20.48B Layer-1 PLE embedding MUST stay on CPU!
    for name, param in backbone.named_parameters():
        if "ple.ple_embedding" in name and param.device.type != "cpu":
            raise RuntimeError(f"CRITICAL: {name} moved off CPU ({param.device}) on Ascend backend!")

    return {
        "accel_type": accel_type,
        "hooks_stripped": stripped,
        "hooks_kept": kept,
        "ple_still_on_cpu": True,
    }


def optimize_qwen4_strataq_for_ascend(
    backbone: Any,
    cfg: MemTQwen4Config | None = None,
    *,
    npu_sku: str = "auto",
    num_cards: int = 1,
    enable_w8a8: bool | None = None,
    smooth_alpha: float = 0.5,
    precache_bf16_moe: bool = False,
) -> dict[str, Any]:
    """One-call theoretical-optimal Huawei Ascend NPU optimization pipeline for Qwen4-35B-A3B + StrataQ."""
    info = detect_accelerator_backend()
    eff_sku = infer_ascend_sku_from_backend(info) if npu_sku == "auto" else npu_sku
    eff_cfg = cfg if cfg is not None else MemTQwen4Config()
    plan = plan_ascend_deployment(eff_cfg, npu_sku=eff_sku, num_cards=max(1, num_cards), mode="infer")
    env_applied = apply_cann_env_tuning(eff_sku, total_dies=plan.total_dies, overwrite=False)

    # Determine primary execution device from non-PLE parameters
    target_dev = info.device_str
    for name, p in backbone.named_parameters():
        if "ple_embedding" not in name:
            target_dev = str(p.device)
            break
    exec_dtype = resolve_execution_dtype(info)
    accel_type = "npu" if str(target_dev).startswith("npu") else info.backend

    hook_rep = strip_redundant_accelerator_hooks(backbone, accel_type=accel_type)
    ple_rep = install_async_ple_h2d_prefetch(
        backbone, target_device=target_dev, target_dtype=exec_dtype
    )

    should_w8a8 = plan.requires_fp8_to_w8a8_transcode if enable_w8a8 is None else bool(enable_w8a8)
    w8a8_rep: dict[str, Any] = {"enabled": should_w8a8}
    if should_w8a8:
        w8a8_rep.update(
            transcode_backbone_fp8_to_ascend_w8a8(backbone, smooth_alpha=smooth_alpha)
        )

    moe_rep = install_ascend_fused_moe(backbone, precache_bf16_kn=precache_bf16_moe)
    qsa_rep = install_ascend_qsa_fia_attention(backbone)
    gdn_rep = install_ascend_gdn_kernels(backbone)
    rms_rep = install_ascend_rmsnorm_and_rope(backbone)

    return {
        "backend_info": info.to_dict(),
        "deployment_plan": plan.to_dict(),
        "cann_env_applied": env_applied,
        "hook_optimization": hook_rep,
        "async_ple_prefetch": ple_rep,
        "w8a8_transcode": w8a8_rep,
        "fused_moe": moe_rep,
        "qsa_fia_attention": qsa_rep,
        "gdn_ub_kernel": gdn_rep,
        "rmsnorm_fusion": rms_rep,
    }


optimize_qwen4_memt_for_ascend = optimize_qwen4_strataq_for_ascend
