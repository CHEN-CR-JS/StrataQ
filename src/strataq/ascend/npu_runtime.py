"""Unified Huawei Ascend NPU (`torch_npu` / CANN) runtime manager and Async PLE H2D Prefetcher.

Provides zero-bloat lazy backend detection (`"npu"` vs `"cuda"` vs `"cpu"`), CANN environment
autotuning, cross-backend stream/event synchronization, and a double-buffered Async Host-to-NPU
PLE + N-gram prefetcher that hides Qwen4's 20.48B CPU-resident Layer-1 PLE DMA behind Layer-0.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any

from strataq.ascend.hardware_planner import ASCEND_NPU_SPECS, build_recommended_cann_env
from strataq.memory.gdn2 import require_torch

__all__ = [
    "AcceleratorBackendInfo",
    "AscendAsyncPLEPrefetcher",
    "apply_cann_env_tuning",
    "detect_accelerator_backend",
    "device_memory_stats_gb",
    "empty_accelerator_cache",
    "get_torch_npu_optional",
    "install_async_ple_h2d_prefetch",
    "resolve_execution_dtype",
    "synchronize_accelerator",
]


@dataclass(frozen=True)
class AcceleratorBackendInfo:
    """Detected runtime accelerator descriptor (`npu`, `cuda`, or `cpu`)."""

    backend: str
    device_str: str
    device_name: str
    device_count: int
    total_memory_gb: float
    soc_or_arch: str
    supports_bf16: bool
    supports_native_fp8: bool
    has_torch_npu: bool
    has_tilelang: bool
    has_torchair: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device_str": self.device_str,
            "device_name": self.device_name,
            "device_count": self.device_count,
            "total_memory_gb": round(self.total_memory_gb, 3),
            "soc_or_arch": self.soc_or_arch,
            "supports_bf16": self.supports_bf16,
            "supports_native_fp8": self.supports_native_fp8,
            "has_torch_npu": self.has_torch_npu,
            "has_tilelang": self.has_tilelang,
            "has_torchair": self.has_torchair,
        }


def get_torch_npu_optional() -> Any | None:
    """Attempt to import `torch_npu` (or return injected mock module during CPU tests)."""
    try:
        return importlib.import_module("torch_npu")
    except ImportError:
        return None


def _has_optional_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def apply_cann_env_tuning(
    npu_sku: str = "Ascend_910B_64GB",
    *,
    total_dies: int = 1,
    overwrite: bool = False,
) -> dict[str, str]:
    """Configure optimal Huawei CANN / HCCL / torch_npu environment variables before NPU init."""
    spec = ASCEND_NPU_SPECS.get(npu_sku, ASCEND_NPU_SPECS["Ascend_910B_64GB"])
    rec = build_recommended_cann_env(spec, total_dies=total_dies)
    applied: dict[str, str] = {}
    for k, v in rec.items():
        if overwrite or k not in os.environ:
            os.environ[k] = v
            applied[k] = v
    return applied


def detect_accelerator_backend(preferred_index: int = 0) -> AcceleratorBackendInfo:
    """Auto-detect Huawei Ascend NPU (`torch.npu`), NVIDIA CUDA (`torch.cuda`), or CPU."""
    t = require_torch()
    torch_npu = get_torch_npu_optional()
    has_tl = _has_optional_module("tilelang")
    has_ta = _has_optional_module("torchair")

    npu_ns = getattr(t, "npu", None)
    if npu_ns is not None and callable(getattr(npu_ns, "is_available", None)) and bool(npu_ns.is_available()):
        cnt = int(npu_ns.device_count()) if callable(getattr(npu_ns, "device_count", None)) else 1
        idx = min(max(0, int(preferred_index)), max(0, cnt - 1))
        dname = str(npu_ns.get_device_name(idx)) if callable(getattr(npu_ns, "get_device_name", None)) else "Ascend910B"
        soc_fn = getattr(getattr(torch_npu, "npu", None), "get_soc_version", None) or getattr(
            npu_ns, "get_soc_name", None
        )
        soc = str(soc_fn()) if callable(soc_fn) else dname
        tot_gb = 64.0
        if callable(getattr(npu_ns, "get_device_properties", None)):
            try:
                props = npu_ns.get_device_properties(idx)
                tot_gb = float(getattr(props, "total_memory", 64 * (1024**3))) / (1024.0**3)
            except Exception:
                pass
        bf16_fn = getattr(npu_ns, "is_bf16_supported", None)
        bf16_ok = bool(bf16_fn()) if callable(bf16_fn) else ("310" not in dname and "310" not in soc)
        fp8_ok = any(tag in dname.upper() or tag in soc.upper() for tag in ("950", "910D"))
        return AcceleratorBackendInfo(
            backend="npu",
            device_str=f"npu:{idx}",
            device_name=dname,
            device_count=cnt,
            total_memory_gb=tot_gb,
            soc_or_arch=soc,
            supports_bf16=bf16_ok,
            supports_native_fp8=fp8_ok,
            has_torch_npu=torch_npu is not None,
            has_tilelang=has_tl,
            has_torchair=has_ta,
        )

    if t.cuda.is_available():
        cnt = int(t.cuda.device_count())
        idx = min(max(0, int(preferred_index)), max(0, cnt - 1))
        dname = str(t.cuda.get_device_name(idx))
        cap = tuple(int(x) for x in t.cuda.get_device_capability(idx))
        tot_gb = float(t.cuda.get_device_properties(idx).total_memory) / (1024.0**3)
        return AcceleratorBackendInfo(
            backend="cuda",
            device_str=f"cuda:{idx}",
            device_name=dname,
            device_count=cnt,
            total_memory_gb=tot_gb,
            soc_or_arch=f"sm_{cap[0]}{cap[1]}",
            supports_bf16=cap[0] >= 8,
            supports_native_fp8=(cap[0] >= 9 or (cap[0] == 8 and cap[1] >= 9)),
            has_torch_npu=False,
            has_tilelang=has_tl,
            has_torchair=False,
        )

    return AcceleratorBackendInfo(
        backend="cpu",
        device_str="cpu",
        device_name="CPU",
        device_count=1,
        total_memory_gb=0.0,
        soc_or_arch="cpu",
        supports_bf16=True,
        supports_native_fp8=False,
        has_torch_npu=torch_npu is not None,
        has_tilelang=has_tl,
        has_torchair=has_ta,
    )


def synchronize_accelerator(device: Any = None) -> None:
    """Synchronize Huawei Ascend NPU (`torch.npu.synchronize`) or CUDA cleanly."""
    t = require_torch()
    dev_type = getattr(device, "type", str(device or ""))
    npu_ns = getattr(t, "npu", None)
    if (dev_type.startswith("npu") or (not dev_type and npu_ns is not None and npu_ns.is_available())) and npu_ns is not None:
        npu_ns.synchronize()
    elif t.cuda.is_available() and (dev_type.startswith("cuda") or not dev_type):
        t.cuda.synchronize()


def empty_accelerator_cache() -> None:
    """Release cached allocator blocks on Ascend NPU or CUDA."""
    t = require_torch()
    npu_ns = getattr(t, "npu", None)
    if npu_ns is not None and callable(getattr(npu_ns, "is_available", None)) and bool(npu_ns.is_available()):
        npu_ns.empty_cache()
    elif t.cuda.is_available():
        t.cuda.empty_cache()


def device_memory_stats_gb(device_index: int = 0) -> dict[str, float]:
    """Return `(allocated_gb, reserved_gb)` on Ascend HBM or CUDA VRAM."""
    t = require_torch()
    npu_ns = getattr(t, "npu", None)
    if npu_ns is not None and callable(getattr(npu_ns, "is_available", None)) and bool(npu_ns.is_available()):
        alloc = float(npu_ns.memory_allocated(device_index)) / (1024.0**3)
        resv = float(npu_ns.memory_reserved(device_index)) / (1024.0**3)
        return {"allocated_gb": round(alloc, 3), "reserved_gb": round(resv, 3)}
    if t.cuda.is_available():
        alloc = float(t.cuda.memory_allocated(device_index)) / (1024.0**3)
        resv = float(t.cuda.memory_reserved(device_index)) / (1024.0**3)
        return {"allocated_gb": round(alloc, 3), "reserved_gb": round(resv, 3)}
    return {"allocated_gb": 0.0, "reserved_gb": 0.0}


def resolve_execution_dtype(info: AcceleratorBackendInfo | None = None) -> Any:
    """Return `torch.bfloat16` on 910B/910C/950 and auto-fallback to `torch.float16` on 310P."""
    t = require_torch()
    eff = info if info is not None else detect_accelerator_backend()
    return t.bfloat16 if eff.supports_bf16 else t.float16


class AscendAsyncPLEPrefetcher:
    """Double-buffered async Host-DDR -> NPU HBM DMA streamer for Qwen4's 20.48B Layer-1 PLE.

    Why this matters on Huawei Ascend 910B / 910C:
      Qwen4-35B-A3B's Layer 1 (`ple_embedding` + `ngram_embedding`, 20.48B params) stays in Host DDR
      so 64 GB HBM holds all 40 compute layers. Without stream pipelining, Layer 1 blocks the NPU
      pipeline waiting for CPU lookup + synchronous H2D copy.
      This prefetcher triggers CPU lookup + pinned-memory `non_blocking=True` H2D copy on a dedicated
      secondary NPU stream right at `embed_tokens` (before Layer 0 starts!), so the `< 32 KB/tok` DMA
      completes completely in parallel with Layer 0's GDN + 256-expert MoE execution!
    """

    def __init__(self, ple_module: Any, target_device: Any, *, target_dtype: Any = None) -> None:
        t = require_torch()
        self.ple_module = ple_module
        self.target_device = t.device(target_device)
        self.target_dtype = target_dtype if target_dtype is not None else t.bfloat16
        self._dev_type = self.target_device.type
        self._stream: Any = None
        self._prefetched_out: Any = None
        self._prefetched_sig: tuple[int, tuple[int, ...], int] | None = None

        if self._dev_type == "npu" and hasattr(t, "npu") and hasattr(t.npu, "Stream"):
            self._stream = t.npu.Stream(device=self.target_device)
        elif self._dev_type == "cuda" and t.cuda.is_available():
            self._stream = t.cuda.Stream(device=self.target_device)

    def _sig(self, input_ids: Any) -> tuple[int, tuple[int, ...], int]:
        first_id = int(input_ids.reshape(-1)[0].item()) if input_ids.numel() == 1 else int(input_ids.numel())
        return (int(input_ids.data_ptr()), tuple(int(d) for d in input_ids.shape), first_id)

    def prefetch_async(self, input_ids: Any, **ple_kwargs: Any) -> None:
        """Launch CPU lookup + pinned H2D DMA on secondary stream immediately before Layer 0."""
        t = require_torch()
        cpu_ids = input_ids.to(device="cpu", non_blocking=False)
        cpu_out = self.ple_module._orig_ascend_ple_forward(cpu_ids, **ple_kwargs)
        if not hasattr(cpu_out, "to"):
            self._prefetched_out = cpu_out
            self._prefetched_sig = self._sig(input_ids)
            return

        if self._dev_type in ("npu", "cuda") and hasattr(cpu_out, "pin_memory"):
            try:
                cpu_out = cpu_out.pin_memory()
            except Exception:
                pass

        if self._stream is not None:
            ctx = (
                t.npu.stream(self._stream)
                if (self._dev_type == "npu" and hasattr(t, "npu"))
                else t.cuda.stream(self._stream)
            )
            with ctx:
                dev_out = cpu_out.to(device=self.target_device, dtype=self.target_dtype, non_blocking=True)
        else:
            dev_out = cpu_out.to(device=self.target_device, dtype=self.target_dtype)

        self._prefetched_out = dev_out
        self._prefetched_sig = self._sig(input_ids)

    def consume(self, input_ids: Any, **ple_kwargs: Any) -> Any:
        """Wait on secondary DMA stream at Layer 1 entry and return HBM-resident PLE tensor."""
        t = require_torch()
        if self._prefetched_out is not None and self._prefetched_sig == self._sig(input_ids):
            if self._stream is not None:
                if self._dev_type == "npu" and hasattr(t, "npu"):
                    t.npu.current_stream(self.target_device).wait_stream(self._stream)
                elif self._dev_type == "cuda":
                    t.cuda.current_stream(self.target_device).wait_stream(self._stream)
            out = self._prefetched_out
            if hasattr(out, "record_stream") and self._stream is not None:
                cur = (
                    t.npu.current_stream(self.target_device)
                    if (self._dev_type == "npu" and hasattr(t, "npu"))
                    else t.cuda.current_stream(self.target_device)
                )
                out.record_stream(cur)
            self._prefetched_out = None
            self._prefetched_sig = None
            return out

        # Fallback synchronous path (e.g., when custom kwargs/cache conv_states require live Layer-1 call)
        cpu_ids = input_ids.to(device="cpu")
        cpu_out = self.ple_module._orig_ascend_ple_forward(cpu_ids, **ple_kwargs)
        if hasattr(cpu_out, "to"):
            return cpu_out.to(device=self.target_device, dtype=self.target_dtype)
        return cpu_out


def install_async_ple_h2d_prefetch(
    backbone: Any,
    *,
    target_device: Any,
    target_dtype: Any = None,
) -> dict[str, Any]:
    """Attach `AscendAsyncPLEPrefetcher` to Qwen4's CPU-resident `ple_embedding` if pure-id lookup."""
    t = require_torch()
    text_model = (
        getattr(getattr(backbone, "model", None), "language_model", None)
        or getattr(backbone, "model", None)
        or backbone
    )
    layers = list(getattr(text_model, "layers", []))
    embed_tokens = getattr(text_model, "embed_tokens", None)
    if len(layers) < 2 or embed_tokens is None:
        return {"installed": False, "reason": "missing_text_layers_or_embed"}

    ple_parent = getattr(layers[1], "ple", None)
    ple_emb = getattr(ple_parent, "ple_embedding", None) if ple_parent is not None else None
    if ple_emb is None:
        return {"installed": False, "reason": "no_layer1_ple_embedding"}
    if getattr(backbone, "_memt_ascend_ple_prefetch_installed", False):
        return {"installed": True, "already_installed": True}

    # Only prefetch `ple_embedding(input_ids)` when it is a stateless token->vector embedding lookup;
    # Layer 1's `ple` n-gram conv_state tracker still runs cleanly around `ple_embedding`!
    import inspect

    try:
        sig_params = list(inspect.signature(ple_emb.forward).parameters.keys())
    except Exception:
        sig_params = []
    if len(sig_params) > 2:
        return {"installed": False, "reason": f"stateful_ple_signature:{sig_params}"}

    eff_dtype = target_dtype if target_dtype is not None else t.bfloat16
    ple_emb._orig_ascend_ple_forward = ple_emb.forward
    prefetcher = AscendAsyncPLEPrefetcher(ple_emb, target_device=target_device, target_dtype=eff_dtype)

    def _embed_pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
        if args and hasattr(args[0], "shape") and not t.is_grad_enabled() and int(args[0].shape[-1]) <= 64:
            try:
                prefetcher.prefetch_async(args[0])
            except Exception:
                pass

    def _patched_ple_emb_fwd(input_ids: Any, *a: Any, **kw: Any) -> Any:
        if not a and not kw and not t.is_grad_enabled() and int(input_ids.shape[-1]) <= 64:
            return prefetcher.consume(input_ids)
        return ple_emb._orig_ascend_ple_forward(input_ids, *a, **kw)

    embed_tokens.register_forward_pre_hook(_embed_pre_hook)
    ple_emb.forward = _patched_ple_emb_fwd
    backbone._memt_ascend_ple_prefetch_installed = True
    return {
        "installed": True,
        "target_device": str(target_device),
        "has_secondary_stream": prefetcher._stream is not None,
    }
