"""Huawei Ascend DaVinci NPU co-design backend for Qwen4-35B-A3B + MemT (Clean-Room MIT).

Import-time lightweight: pure-Python hardware planning & EPLB/W8A8 reference primitives require
zero PyTorch/CANN dependencies; ``torch`` / ``torch_npu`` / ``tilelang`` / ``torchair`` are loaded
lazily only when live tensor execution is requested.
"""

from __future__ import annotations

from strataq.ascend.engine import (
    infer_ascend_sku_from_backend,
    optimize_qwen4_memt_for_ascend,
    optimize_qwen4_strataq_for_ascend,
    strip_redundant_accelerator_hooks,
)
from strataq.ascend.fused_moe_npu import (
    AscendDeepEPDispatcher,
    AscendEPLBPlan,
    execute_ascend_fused_moe_layer,
    install_ascend_fused_moe,
    plan_eplb_expert_placement,
)
from strataq.ascend.hardware_planner import (
    ASCEND_NPU_SPECS,
    AscendCubeAlignmentReport,
    AscendDeploymentPlan,
    AscendNPUSpec,
    build_recommended_cann_env,
    plan_ascend_deployment,
    verify_davinci_cube_alignment,
)
from strataq.ascend.npu_runtime import (
    AcceleratorBackendInfo,
    AscendAsyncPLEPrefetcher,
    apply_cann_env_tuning,
    detect_accelerator_backend,
    device_memory_stats_gb,
    empty_accelerator_cache,
    get_torch_npu_optional,
    install_async_ple_h2d_prefetch,
    resolve_execution_dtype,
    synchronize_accelerator,
)
from strataq.ascend.tilelang_kernels import (
    AscendACLGraphDecodeRunner,
    ascend_gdn_recurrent_step,
    ascend_softcap_silu_gate,
    build_tilelang_ascend_gdn_recurrent_source,
    build_tilelang_ascend_memt_wy_chunk_source,
    build_tilelang_ascend_strataq_wy_chunk_source,
    gather_qsa_sparse_kv_no_searchsorted,
    install_ascend_gdn_kernels,
    install_ascend_qsa_fia_attention,
    install_ascend_rmsnorm_and_rope,
    try_compile_tilelang_ascend_gdn,
)
from strataq.ascend.w8a8_quant import (
    ACL_FORMAT_FRACTAL_NZ,
    AscendW8A8Linear,
    compute_smoothquant_scales,
    compute_smoothquant_scales_py,
    decode_e4m3fn_byte,
    dequant_fp8_blockwise_2d_py,
    dequant_fp8_e4m3_blockwise,
    pack_fractal_nz_int8_py,
    pack_weight_fractal_nz,
    quantize_weight_per_channel_int8,
    transcode_backbone_fp8_to_ascend_w8a8,
    unpack_fractal_nz_int8_py,
    unpack_weight_fractal_nz,
)

__all__ = [
    "ACL_FORMAT_FRACTAL_NZ",
    "ASCEND_NPU_SPECS",
    "AcceleratorBackendInfo",
    "AscendACLGraphDecodeRunner",
    "AscendAsyncPLEPrefetcher",
    "AscendCubeAlignmentReport",
    "AscendDeepEPDispatcher",
    "AscendDeploymentPlan",
    "AscendEPLBPlan",
    "AscendNPUSpec",
    "AscendW8A8Linear",
    "apply_cann_env_tuning",
    "ascend_gdn_recurrent_step",
    "ascend_softcap_silu_gate",
    "build_recommended_cann_env",
    "build_tilelang_ascend_gdn_recurrent_source",
    "build_tilelang_ascend_memt_wy_chunk_source",
    "build_tilelang_ascend_strataq_wy_chunk_source",
    "compute_smoothquant_scales",
    "compute_smoothquant_scales_py",
    "decode_e4m3fn_byte",
    "dequant_fp8_blockwise_2d_py",
    "dequant_fp8_e4m3_blockwise",
    "detect_accelerator_backend",
    "device_memory_stats_gb",
    "empty_accelerator_cache",
    "execute_ascend_fused_moe_layer",
    "gather_qsa_sparse_kv_no_searchsorted",
    "get_torch_npu_optional",
    "infer_ascend_sku_from_backend",
    "install_ascend_fused_moe",
    "install_ascend_gdn_kernels",
    "install_ascend_qsa_fia_attention",
    "install_ascend_rmsnorm_and_rope",
    "install_async_ple_h2d_prefetch",
    "optimize_qwen4_memt_for_ascend",
    "optimize_qwen4_strataq_for_ascend",
    "pack_fractal_nz_int8_py",
    "pack_weight_fractal_nz",
    "plan_ascend_deployment",
    "plan_eplb_expert_placement",
    "quantize_weight_per_channel_int8",
    "resolve_execution_dtype",
    "strip_redundant_accelerator_hooks",
    "synchronize_accelerator",
    "transcode_backbone_fp8_to_ascend_w8a8",
    "try_compile_tilelang_ascend_gdn",
    "unpack_fractal_nz_int8_py",
    "unpack_weight_fractal_nz",
    "verify_davinci_cube_alignment",
]
