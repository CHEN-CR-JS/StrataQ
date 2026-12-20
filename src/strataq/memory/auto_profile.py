"""Decoupled Hardware-Aware StrataQ L2 (Host RAM) & L1 (GPU VRAM / Context Window) Auto-Profiler.

Strictly separates StrataQ's two physical memory tiers onto two orthogonal hardware axes:
  1. **Axis 1 — Host RAM L2 Tier (`profile`: `compact | balanced | pro | ultra | max_1m`)**:
     - Governed **exclusively** by physical Host RAM (`total_ram_gib`) AND currently available free
       Host RAM (`avail_ram_gib`) via Windows ``GlobalMemoryStatusEx``, Linux ``/proc/meminfo``, or
       POSIX ``sysconf``.
     - Controls **only** Host-RAM L2 parameters (`l2_recent_full_tokens` and `max_l2_kv_mib`).
     - **Never mutates GPU VRAM L1 budget!** Changing computer RAM or free RAM leaves the GPU's
       `<= 320 MiB` (`313.59 MiB`, `54,784` tok) active L1 tensor footprint 100% untouched.
  2. **Axis 2 — GPU/NPU VRAM & Qwen4 Context-Window L1 Policy (`l1_policy`: `canonical_320mib | window_scaled`)**:
     - Governed **exclusively** by Qwen4's selected `context_window_tokens` (`32,768 .. 1,048,576`)
       and accelerator `free_vram_gib` (lazy `torch.cuda` / `torch.npu` probe; zero eager `torch`).
     - Default `canonical_320mib` (`auto`) keeps GPU L1 constant at **`54,784` tokens (`313.59 MiB <= 320 MiB`,
       `~1.19 GiB` decode VRAM)** across all `64K .. 1M` Qwen4 context windows, clamping down only if
       Qwen4's selected context window is `< 64K` (e.g. `32K -> 28,672` tok / `171.82 MiB`) or if free
       GPU VRAM is `< 2.5 GiB`.

Clean-room MIT architecture evolving from MemT-1.0 (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Mapping
from typing import Any, Final

__all__ = [
    "CANONICAL_L1_TOKEN_BUDGET",
    "CANONICAL_QSA_INDEXER_BUDGET",
    "L1_CONTEXT_WINDOW_TABLE",
    "PRESET_ORDER",
    "STRATAQ_MEMORY_PRESETS",
    "detect_accelerator_vram_gib",
    "detect_host_ram_gib",
    "estimate_l1_compressed_mib",
    "estimate_l1_peak_decode_vram_gib",
    "estimate_l2_recent_full_ram_gib",
    "format_auto_profile_report",
    "resolve_gpu_l1_budget",
    "resolve_strataq_memory_profile",
]

_GIB: Final[float] = float(1024**3)
_MIB: Final[float] = float(1024**2)

# Exact Qwen4-35B-A3B 10-layer QSA memory cost coefficients (kv_heads=2, head_dim=256):
# - 4-bit Asym-INT4(G=128) compressed L1 KV + 4:1 INT8 indexer: 5,696 B/tok + 16 MiB GDN30 recurrent state
# - Materialized BF16 DynamicCache during decode: 20,480 B/tok + ~2,560 B/tok indexer/workspace = 23,040 B/tok
# - L2 Host-RAM recent full-fidelity page storage (4-bit KV + whitened emb/bigram/ctx sketches): ~5,836 B/tok
_L1_4BIT_BYTES_PER_TOKEN: Final[int] = 5696
_L1_GDN30_FIXED_BYTES: Final[int] = 16 * 1024 * 1024
_L1_PEAK_DECODE_BYTES_PER_TOKEN: Final[int] = 23_040
_L2_FULL_BYTES_PER_TOKEN: Final[int] = 5836

CANONICAL_L1_TOKEN_BUDGET: Final[int] = 54_784  # 313.59 MiB <= 320 MiB active GPU state
CANONICAL_QSA_INDEXER_BUDGET: Final[int] = 65_536

PRESET_ORDER: Final[tuple[str, ...]] = ("compact", "balanced", "pro", "ultra", "max_1m")

# Axis 1: Host-RAM L2 Presets ONLY (GPU L1 stays constant at CANONICAL_L1_TOKEN_BUDGET = 54,784 tok / 313.59 MiB!)
STRATAQ_MEMORY_PRESETS: Final[dict[str, dict[str, Any]]] = {
    "compact": {
        "l2_recent_full_tokens": 131_072,
        "max_l2_kv_mib": 1536.0,
        "l1_token_budget": CANONICAL_L1_TOKEN_BUDGET,
        "qsa_indexer_budget": CANONICAL_QSA_INDEXER_BUDGET,
        "recommended_min_ram_gib": 16.0,
        "recommended_min_avail_ram_gib": 1.8,
        "recommended_free_vram_gib": 2.5,
        "description": "16+ GiB RAM (>=1.8 GiB free RAM) — 131K L2 recent window (~0.71 GiB RAM), 1.5 GiB L2 cap; GPU L1 fixed <=320 MiB",
    },
    "balanced": {
        "l2_recent_full_tokens": 250_000,
        "max_l2_kv_mib": 4096.0,
        "l1_token_budget": CANONICAL_L1_TOKEN_BUDGET,
        "qsa_indexer_budget": CANONICAL_QSA_INDEXER_BUDGET,
        "recommended_min_ram_gib": 32.0,
        "recommended_min_avail_ram_gib": 4.5,
        "recommended_free_vram_gib": 2.5,
        "description": "32+ GiB RAM (>=4.5 GiB free RAM) — 250K L2 recent window (~1.36 GiB RAM), 4.0 GiB L2 cap; GPU L1 fixed <=320 MiB",
    },
    "pro": {
        "l2_recent_full_tokens": 524_288,
        "max_l2_kv_mib": 8192.0,
        "l1_token_budget": CANONICAL_L1_TOKEN_BUDGET,
        "qsa_indexer_budget": CANONICAL_QSA_INDEXER_BUDGET,
        "recommended_min_ram_gib": 64.0,
        "recommended_min_avail_ram_gib": 10.0,
        "recommended_free_vram_gib": 2.5,
        "description": "64+ GiB RAM (>=10 GiB free RAM) — 524K L2 recent window (~2.85 GiB RAM), 8.0 GiB L2 cap; GPU L1 fixed <=320 MiB",
    },
    "ultra": {
        "l2_recent_full_tokens": 1_048_576,
        "max_l2_kv_mib": 16384.0,
        "l1_token_budget": CANONICAL_L1_TOKEN_BUDGET,
        "qsa_indexer_budget": CANONICAL_QSA_INDEXER_BUDGET,
        "recommended_min_ram_gib": 128.0,
        "recommended_min_avail_ram_gib": 20.0,
        "recommended_free_vram_gib": 2.5,
        "description": "128+ GiB RAM (>=20 GiB free RAM) — 1M L2 recent window (~5.69 GiB RAM), 16.0 GiB L2 cap; GPU L1 fixed <=320 MiB",
    },
    "max_1m": {
        "l2_recent_full_tokens": 2_097_152,
        "max_l2_kv_mib": 32768.0,
        "l1_token_budget": CANONICAL_L1_TOKEN_BUDGET,
        "qsa_indexer_budget": CANONICAL_QSA_INDEXER_BUDGET,
        "recommended_min_ram_gib": 192.0,
        "recommended_min_avail_ram_gib": 36.0,
        "recommended_free_vram_gib": 2.5,
        "description": "192+ GiB RAM (>=36 GiB free RAM) — 2M L2 recent window (~11.39 GiB RAM), 32.0 GiB L2 cap; GPU L1 fixed <=320 MiB",
    },
}

# Axis 2: GPU-side Qwen4 Context Window -> L1 VRAM reference schedule (100% independent of Host RAM!)
L1_CONTEXT_WINDOW_TABLE: Final[tuple[dict[str, Any], ...]] = (
    {
        "context_window_tokens": 32_768,
        "canonical_l1_tokens": 28_672,
        "window_scaled_l1_tokens": 28_672,
        "qsa_indexer_budget": 32_768,
        "min_free_vram_gib": 1.8,
    },
    {
        "context_window_tokens": 65_536,
        "canonical_l1_tokens": 54_784,
        "window_scaled_l1_tokens": 54_784,
        "qsa_indexer_budget": 65_536,
        "min_free_vram_gib": 2.5,
    },
    {
        "context_window_tokens": 131_072,
        "canonical_l1_tokens": 54_784,
        "window_scaled_l1_tokens": 54_784,
        "qsa_indexer_budget": 65_536,
        "min_free_vram_gib": 2.5,
    },
    {
        "context_window_tokens": 262_144,
        "canonical_l1_tokens": 54_784,
        "window_scaled_l1_tokens": 131_072,
        "qsa_indexer_budget": 65_536,
        "min_free_vram_gib": 10.0,
    },
    {
        "context_window_tokens": 524_288,
        "canonical_l1_tokens": 54_784,
        "window_scaled_l1_tokens": 262_144,
        "qsa_indexer_budget": 131_072,
        "min_free_vram_gib": 20.0,
    },
    {
        "context_window_tokens": 1_048_576,
        "canonical_l1_tokens": 54_784,
        "window_scaled_l1_tokens": 524_288,
        "qsa_indexer_budget": 131_072,
        "min_free_vram_gib": 36.0,
    },
)

_BACKBONE_VRAM_ESTIMATE_GIB: Final[dict[str, float]] = {
    "bf16": 66.0,
    "fp16": 66.0,
    "fp8": 36.0,
    "w8a8": 36.0,
    "w8a8_smooth_int8": 36.0,
    "int4": 24.0,
    "nf4": 24.0,
    "awq": 24.0,
    "gptq": 24.0,
}


def estimate_l1_compressed_mib(l1_token_budget: int) -> float:
    """Exact compressed 4-bit L1 active state footprint in MiB (including 16 MiB GDN30 state)."""
    n_tok = max(0, int(l1_token_budget))
    return round((n_tok * _L1_4BIT_BYTES_PER_TOKEN + _L1_GDN30_FIXED_BYTES) / _MIB, 2)


def estimate_l1_peak_decode_vram_gib(l1_token_budget: int) -> float:
    """Estimated peak materialized BF16 DynamicCache + indexer VRAM per decode slot in GiB."""
    n_tok = max(0, int(l1_token_budget))
    return round((n_tok * _L1_PEAK_DECODE_BYTES_PER_TOKEN + _L1_GDN30_FIXED_BYTES) / _GIB, 2)


def estimate_l2_recent_full_ram_gib(l2_recent_full_tokens: int) -> float:
    """Estimated Host RAM consumed by the L2 recent full-fidelity horizon in GiB."""
    n_tok = max(0, int(l2_recent_full_tokens))
    return round((n_tok * _L2_FULL_BYTES_PER_TOKEN) / _GIB, 2)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def detect_host_ram_gib() -> tuple[float, float]:
    """Detect ``(total_ram_gib, avail_ram_gib)`` using pure Python stdlib across Windows/Linux/macOS."""
    if os.name == "nt":
        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_gib = max(0.0, float(stat.ullTotalPhys) / _GIB)
                avail_gib = max(0.0, min(total_gib, float(stat.ullAvailPhys) / _GIB))
                if total_gib > 0.0:
                    return round(total_gib, 2), round(avail_gib, 2)
        except Exception:
            pass

    try:
        if os.path.isfile("/proc/meminfo"):
            mem_total_kb: float | None = None
            mem_avail_kb: float | None = None
            mem_free_kb: float | None = None
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("MemTotal:"):
                        mem_total_kb = float(ln.split()[1])
                    elif ln.startswith("MemAvailable:"):
                        mem_avail_kb = float(ln.split()[1])
                    elif ln.startswith("MemFree:"):
                        mem_free_kb = float(ln.split()[1])
            if mem_total_kb is not None and mem_total_kb > 0.0:
                total_gib = mem_total_kb / (1024.0 * 1024.0)
                avail_kb = mem_avail_kb if mem_avail_kb is not None else (mem_free_kb or mem_total_kb * 0.75)
                avail_gib = max(0.0, min(total_gib, avail_kb / (1024.0 * 1024.0)))
                return round(total_gib, 2), round(avail_gib, 2)
    except Exception:
        pass

    if hasattr(os, "sysconf"):
        try:
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_sz > 0 and phys_pages > 0:
                total_gib = float(page_sz * phys_pages) / _GIB
                avail_gib = total_gib * 0.75
                try:
                    av_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                    if av_pages > 0:
                        avail_gib = min(total_gib, float(page_sz * av_pages) / _GIB)
                except Exception:
                    pass
                return round(total_gib, 2), round(avail_gib, 2)
        except Exception:
            pass

    return 64.0, 48.0


def detect_accelerator_vram_gib() -> tuple[float, float, str]:
    """Lazily probe GPU/NPU VRAM returning ``(total_vram_gib, free_vram_gib, device_name)``."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return 0.0, 0.0, "cpu_or_unprobed"

    try:
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            name = str(torch.cuda.get_device_name(0))
            return round(float(total_b) / _GIB, 2), round(float(free_b) / _GIB, 2), name
    except Exception:
        pass

    try:
        npu_mod = getattr(torch, "npu", None)
        if npu_mod is not None and npu_mod.is_available():
            name = str(npu_mod.get_device_name(0))
            if hasattr(npu_mod, "mem_get_info"):
                free_b, total_b = npu_mod.mem_get_info(0)
                return round(float(total_b) / _GIB, 2), round(float(free_b) / _GIB, 2), name
            props = npu_mod.get_device_properties(0)
            total_b = float(getattr(props, "total_memory", 0))
            alloc_b = float(npu_mod.memory_allocated(0)) if hasattr(npu_mod, "memory_allocated") else 0.0
            free_b = max(0.0, total_b - alloc_b)
            if total_b > 0.0:
                return round(total_b / _GIB, 2), round(free_b / _GIB, 2), name
    except Exception:
        pass

    return 0.0, 0.0, "cpu_or_unprobed"


def resolve_gpu_l1_budget(
    *,
    context_window_tokens: int = 1_048_576,
    free_vram_gib: float | None = None,
    vram_known: bool = False,
    l1_policy: str = "canonical_320mib",
    l1_token_budget_override: int | None = None,
) -> dict[str, Any]:
    """Axis 2 (GPU-ONLY): Resolve active GPU L1 token budget & QSA indexer cap strictly from
    Qwen4 ``context_window_tokens`` and GPU ``free_vram_gib`` (ZERO dependency on Host RAM!).
    """
    ctx_win = int(context_window_tokens)
    if ctx_win < 8_192:
        raise ValueError(f"context_window_tokens must be >= 8192, got {ctx_win}")

    pol = str(l1_policy or "canonical_320mib").strip().lower()
    if pol in ("auto", "default", "fixed", "fixed_320mib"):
        pol = "canonical_320mib"
    if pol not in ("canonical_320mib", "window_scaled", "explicit"):
        raise ValueError(
            f"Unknown l1_policy={l1_policy!r}; expected 'canonical_320mib' ('auto'), 'window_scaled', or 'explicit'"
        )

    # Reserve turn headroom for query prompt + <think> + answer generation inside Qwen4's context window
    turn_headroom = min(16_384, max(4_096, ctx_win // 8))
    if ctx_win >= 65_536:
        # Ensure canonical 54,784-tok L1 fits cleanly inside a 64K (65,536) Qwen4 context window (10,752 tok headroom)
        turn_headroom = min(turn_headroom, max(4_096, ctx_win - CANONICAL_L1_TOKEN_BUDGET))
    max_l1_for_ctx = max(4_096, ctx_win - turn_headroom)

    eff_free = max(0.0, float(free_vram_gib or 0.0))

    if l1_token_budget_override is not None and int(l1_token_budget_override) > 0:
        target_l1 = int(l1_token_budget_override)
        pol = "explicit"
    elif pol == "window_scaled":
        # Opt-in GPU-only context-window scaling (still gated strictly by free GPU VRAM, never Host RAM!)
        target_l1 = CANONICAL_L1_TOKEN_BUDGET
        for entry in L1_CONTEXT_WINDOW_TABLE:
            if ctx_win >= int(entry["context_window_tokens"]):
                cand_l1 = int(entry["window_scaled_l1_tokens"])
                req_vram = float(entry["min_free_vram_gib"])
                if (not vram_known) or (eff_free >= req_vram):
                    target_l1 = cand_l1
    else:
        # Default canonical_320mib: keep GPU L1 invariant at 54,784 tok (313.59 MiB <= 320 MiB)
        target_l1 = CANONICAL_L1_TOKEN_BUDGET

    # GPU free-VRAM safety clamp (only reduces L1 if GPU literally lacks free VRAM)
    if vram_known:
        if eff_free < 1.2:
            target_l1 = min(target_l1, 16_384)
        elif eff_free < 2.5:
            target_l1 = min(target_l1, 32_768)
        elif eff_free < 10.0:
            target_l1 = min(target_l1, CANONICAL_L1_TOKEN_BUDGET)
        elif eff_free < 20.0:
            target_l1 = min(target_l1, 131_072)
        elif eff_free < 36.0:
            target_l1 = min(target_l1, 262_144)

    l1_budget = ((min(target_l1, max_l1_for_ctx)) // 4) * 4
    if l1_budget <= 32_768:
        idx_budget = 32_768
    elif l1_budget <= 131_072:
        idx_budget = CANONICAL_QSA_INDEXER_BUDGET
    else:
        idx_budget = 131_072
    idx_budget = min(idx_budget, max(16_384, ctx_win))

    return {
        "l1_policy": pol,
        "turn_headroom_tokens": turn_headroom,
        "l1_token_budget": l1_budget,
        "qsa_indexer_budget": idx_budget,
        "l1_compressed_mib": estimate_l1_compressed_mib(l1_budget),
        "l1_peak_decode_vram_gib": estimate_l1_peak_decode_vram_gib(l1_budget),
    }


def _build_preset_table(selected_profile: str, l1_info: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    l1_tok = int(l1_info["l1_token_budget"])
    l1_comp = float(l1_info["l1_compressed_mib"])
    l1_peak = float(l1_info["l1_peak_decode_vram_gib"])
    idx_b = int(l1_info["qsa_indexer_budget"])
    for name in PRESET_ORDER:
        spec = STRATAQ_MEMORY_PRESETS[name]
        l2_tok = int(spec["l2_recent_full_tokens"])
        rows.append(
            {
                "profile": name,
                "l2_recent_full_tokens": l2_tok,
                "l2_recent_full_ram_gib": estimate_l2_recent_full_ram_gib(l2_tok),
                "max_l2_kv_mib": float(spec["max_l2_kv_mib"]),
                "l1_token_budget": l1_tok,
                "l1_compressed_mib": l1_comp,
                "l1_peak_decode_vram_gib": l1_peak,
                "qsa_indexer_budget": idx_b,
                "recommended_min_ram_gib": float(spec["recommended_min_ram_gib"]),
                "recommended_min_avail_ram_gib": float(spec["recommended_min_avail_ram_gib"]),
                "recommended_free_vram_gib": float(spec["recommended_free_vram_gib"]),
                "selected": name == selected_profile,
                "description": str(spec["description"]),
            }
        )
    return rows


def resolve_strataq_memory_profile(
    profile: str = "auto",
    *,
    context_window_tokens: int = 1_048_576,
    host_ram_gib: float | None = None,
    avail_ram_gib: float | None = None,
    free_vram_gib: float | None = None,
    backbone_precision: str = "fp8",
    total_vram_gib: float | None = None,
    l1_policy: str = "canonical_320mib",
    l1_token_budget_override: int | None = None,
) -> dict[str, Any]:
    """Resolve StrataQ memory budgets along TWO strictly decoupled hardware axes:

    - **Host RAM (Total + Free)** -> selects ``selected_profile`` (``l2_recent_full_tokens``,
      ``max_l2_kv_mib``) in computer RAM ONLY. Never mutates GPU VRAM L1!
    - **Qwen4 Context Window + GPU Free VRAM** -> resolves ``l1_token_budget`` (default invariant
      ``54,784`` tok = ``313.59 MiB <= 320 MiB``) and ``max_safe_eval_batch_size`` on GPU ONLY.
    """
    req_profile = str(profile or "auto").strip().lower()
    if req_profile != "auto" and req_profile not in STRATAQ_MEMORY_PRESETS:
        valid = ", ".join(("auto", *PRESET_ORDER))
        raise ValueError(f"Unknown StrataQ memory profile {profile!r}; expected one of: {valid}")

    prec_norm = str(backbone_precision or "fp8").strip().lower()
    backbone_vram_est = _BACKBONE_VRAM_ESTIMATE_GIB.get(prec_norm, 36.0)

    # 1. Host RAM detection or explicit override (both total AND available/free RAM!)
    if host_ram_gib is None and avail_ram_gib is None:
        det_total_ram, det_avail_ram = detect_host_ram_gib()
    elif host_ram_gib is not None:
        det_total_ram = round(max(0.0, float(host_ram_gib)), 2)
        det_avail_ram = (
            round(max(0.0, min(det_total_ram, float(avail_ram_gib))), 2)
            if avail_ram_gib is not None
            else round(det_total_ram * 0.75, 2)
        )
    else:
        live_tot, _ = detect_host_ram_gib()
        det_avail_ram = round(max(0.0, float(avail_ram_gib or 0.0)), 2)
        det_total_ram = round(max(live_tot, det_avail_ram), 2)

    # 2. Accelerator VRAM detection or explicit override (strictly for GPU Axis 2 only!)
    vram_known = False
    device_name = "user_specified"
    if free_vram_gib is not None:
        eff_free_vram = max(0.0, float(free_vram_gib))
        det_total_vram = (
            max(eff_free_vram, float(total_vram_gib))
            if (total_vram_gib is not None and float(total_vram_gib) > 0.0)
            else eff_free_vram
        )
        vram_known = True
    elif total_vram_gib is not None and float(total_vram_gib) > 0.0:
        det_total_vram = float(total_vram_gib)
        eff_free_vram = max(0.0, det_total_vram - backbone_vram_est)
        vram_known = True
    else:
        det_total_vram, det_free_vram, device_name = detect_accelerator_vram_gib()
        if det_free_vram > 0.0:
            eff_free_vram = det_free_vram
            vram_known = True
        elif det_total_vram > 0.0:
            eff_free_vram = max(0.0, det_total_vram - backbone_vram_est)
            vram_known = True
        else:
            eff_free_vram = 0.0
            vram_known = False

    # 3. Axis 1 (Host RAM ONLY): select L2 RAM tier strictly from total Host RAM AND free Host RAM!
    _RAM_HEADROOM_FACTOR = 0.94
    if req_profile != "auto":
        selected_profile = req_profile
    else:
        selected_profile = "compact"
        for cand in reversed(PRESET_ORDER):
            spec = STRATAQ_MEMORY_PRESETS[cand]
            if (
                det_total_ram >= float(spec["recommended_min_ram_gib"]) * _RAM_HEADROOM_FACTOR
                and det_avail_ram >= float(spec["recommended_min_avail_ram_gib"])
            ):
                selected_profile = cand
                break

    tier_spec = STRATAQ_MEMORY_PRESETS[selected_profile]
    tier_l2 = int(tier_spec["l2_recent_full_tokens"])
    tier_max_l2_mib = float(tier_spec["max_l2_kv_mib"])

    # 4. Axis 2 (GPU VRAM + Context Window ONLY): resolve GPU L1 budget with ZERO Host-RAM coupling!
    l1_info = resolve_gpu_l1_budget(
        context_window_tokens=int(context_window_tokens),
        free_vram_gib=eff_free_vram,
        vram_known=vram_known,
        l1_policy=l1_policy,
        l1_token_budget_override=l1_token_budget_override,
    )
    l1_token_budget = int(l1_info["l1_token_budget"])
    qsa_indexer_budget = int(l1_info["qsa_indexer_budget"])
    l1_compressed_mib = float(l1_info["l1_compressed_mib"])
    l1_peak_decode_vram_gib = float(l1_info["l1_peak_decode_vram_gib"])
    l2_recent_full_ram_gib = estimate_l2_recent_full_ram_gib(tier_l2)

    if eff_free_vram > 0.0 and l1_peak_decode_vram_gib > 0.0:
        # Empirically calibrated on NVIDIA RTX PRO 6000 Blackwell 96GB (BEAM-10M):
        # multi-slot batched QSA decode holds both per-slot materialized caches and the
        # stacked padded batch KV (~2.2x single-slot KV: 2.61 GiB/slot @ 54.8K, 5.80 @ 131K, 11.30 @ 262K).
        batched_slot_vram_gib = l1_peak_decode_vram_gib * 2.2
        usable_vram = eff_free_vram * 0.80
        max_safe_eval_batch_size = max(1, min(16, int(usable_vram // batched_slot_vram_gib)))
    else:
        max_safe_eval_batch_size = 1

    return {
        "requested_profile": req_profile,
        "selected_profile": selected_profile,
        "l1_policy": str(l1_info["l1_policy"]),
        "decoupled_axes": True,
        "context_window_tokens": int(context_window_tokens),
        "turn_headroom_tokens": int(l1_info["turn_headroom_tokens"]),
        "l1_token_budget": l1_token_budget,
        "l2_recent_full_tokens": tier_l2,
        "max_l2_kv_mib": tier_max_l2_mib,
        "qsa_indexer_budget": qsa_indexer_budget,
        "l1_compressed_mib": l1_compressed_mib,
        "l1_peak_decode_vram_gib": l1_peak_decode_vram_gib,
        "l2_recent_full_ram_gib": l2_recent_full_ram_gib,
        "max_safe_eval_batch_size": max_safe_eval_batch_size,
        "detected_host_ram_gib": round(det_total_ram, 2),
        "detected_avail_ram_gib": round(det_avail_ram, 2),
        "detected_total_vram_gib": round(det_total_vram, 2),
        "detected_free_vram_gib": round(eff_free_vram, 2),
        "detected_device": device_name,
        "backbone_precision": prec_norm,
        "preset_table": _build_preset_table(selected_profile, l1_info),
        "l1_context_window_schedule": list(L1_CONTEXT_WINDOW_TABLE),
    }


def format_auto_profile_report(result: Mapping[str, Any]) -> str:
    """Format a clear two-axis (Host RAM L2 vs GPU VRAM L1) hardware summary table."""
    lines = [
        "StrataQ Decoupled Hardware Memory Profile (Qwen4-35B-A3B)",
        "-" * 92,
        "  [Axis 1 — Host RAM -> L2 Page Bank & Recent Full-Fidelity Window ONLY]",
        f"    Host Physical RAM : {result['detected_host_ram_gib']:.2f} GiB total / "
        f"{result['detected_avail_ram_gib']:.2f} GiB free",
        f"    Selected RAM Tier : {result['selected_profile']} (requested={result['requested_profile']})",
        f"    L2 Recent Window  : {result['l2_recent_full_tokens']:,} tok "
        f"(~{result['l2_recent_full_ram_gib']:.2f} GiB Host RAM, soft L2 cap={result.get('max_l2_kv_mib', 4096.0):.0f} MiB)",
        "",
        "  [Axis 2 — GPU/NPU VRAM & Qwen4 Context Window -> L1 Active State ONLY (Zero RAM Coupling!)]",
        f"    Accelerator VRAM  : {result['detected_total_vram_gib']:.2f} GiB total / "
        f"{result['detected_free_vram_gib']:.2f} GiB free "
        f"[{result['detected_device']}, backbone={result['backbone_precision']}]",
        f"    Context Window    : {result['context_window_tokens']:,} tok "
        f"(turn headroom: {result['turn_headroom_tokens']:,} tok, policy={result.get('l1_policy', 'canonical_320mib')})",
        f"    Active GPU L1     : {result['l1_token_budget']:,} tok "
        f"({result['l1_compressed_mib']:.2f} MiB compressed <= 320 MiB / "
        f"~{result['l1_peak_decode_vram_gib']:.2f} GiB peak decode VRAM)",
        f"    QSA Indexer Cap   : {result['qsa_indexer_budget']:,} tok | "
        f"Max Safe Eval Batch Size: {result['max_safe_eval_batch_size']}",
        "",
        "Host-RAM L2 Presets (5 Tiers — GPU L1 remains strictly independent!):",
        f"  {'RAM Tier':<10} {'L2 Recent':>10} {'Recent RAM':>11} {'L2 Soft Cap':>12} "
        f"{'Min Total':>10} {'Min Free':>10} {'GPU L1 (Fixed)':>16}",
        "  " + "-" * 86,
    ]
    for row in result.get("preset_table", ()):
        mark = "*" if row.get("selected") else " "
        lines.append(
            f"{mark} {row['profile']:<10} {row['l2_recent_full_tokens']:>10,} "
            f"{row['l2_recent_full_ram_gib']:>9.2f}G "
            f"{row.get('max_l2_kv_mib', 4096.0) / 1024.0:>10.1f}G "
            f"{row['recommended_min_ram_gib']:>8.0f}G "
            f"{row.get('recommended_min_avail_ram_gib', 2.0):>8.1f}G "
            f"{row['l1_token_budget']:>8,} ({row['l1_compressed_mib']:.1f}M)"
        )
    return "\n".join(lines)
