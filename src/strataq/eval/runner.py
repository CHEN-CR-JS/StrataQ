"""Unified evaluation & efficiency profiling runner for StrataQ on Qwen4-35B-A3B.

Clean-room MIT architecture evolving from MemT-1.0 (arXiv:2610.26825v3, MemTensor/MemT-1.0).
Executes CPU-safe dry-run evaluation, reference session smoke & ablation checks,
snapshot persistence verification, and efficiency profiling (TTFT, commit latency,
peak VRAM estimate, exact 40 MiB FP32 state budget) without requiring `torch`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strataq.config import StrataQConfig, plan_colab_resources
from strataq.eval.benchmarks import (
    build_smoke_benchmark_suite,
    run_ablation_study,
    run_memory_benchmarks,
)
from strataq.session import StrataQSession


@dataclass(frozen=True)
class EfficiencyProfile:
    """Measured or projected runtime & memory efficiency profile."""

    state_bytes_fp32: int
    state_mib: float
    trainable_params: int
    adapter_size_mb_bf16: float
    ttft_ms: float
    commit_latency_ms: float
    peak_vram_gb: float
    gpu_sku: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "state_bytes_fp32": self.state_bytes_fp32,
            "state_mib": self.state_mib,
            "trainable_params": self.trainable_params,
            "adapter_size_mb_bf16": self.adapter_size_mb_bf16,
            "ttft_ms": self.ttft_ms,
            "commit_latency_ms": self.commit_latency_ms,
            "peak_vram_gb": self.peak_vram_gb,
            "gpu_sku": self.gpu_sku,
            "mode": self.mode,
        }


def profile_efficiency(
    config: StrataQConfig,
    *,
    dry_run: bool = True,
    gpu_sku: str = "G4_96GB",
    seq_len: int = 2048,
) -> EfficiencyProfile:
    """Profile exact 40 MiB state budget, commit latency, TTFT, and estimated peak VRAM."""
    config.validate()
    state_bytes = config.state_bytes_fp32()
    state_mib = state_bytes / (1024.0 * 1024.0)
    params = config.memory_param_count()
    adapter_mb = round((params * 2) / (1024.0 * 1024.0), 2)
    res_plan = plan_colab_resources(config, gpu_sku=gpu_sku, mode="infer", seq_len=seq_len)

    # Measure real reference-session commit & query latency cleanly on CPU.
    session = StrataQSession(config)
    t0 = time.perf_counter()
    session.ingest("User: I adopted a kitten named memmy for smoke profiling.")
    commit_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)

    t1 = time.perf_counter()
    _ = session.chat("What is the kitten's name?", commit=False)
    ttft_ms = max(0.001, (time.perf_counter() - t1) * 1000.0)

    return EfficiencyProfile(
        state_bytes_fp32=state_bytes,
        state_mib=state_mib,
        trainable_params=params,
        adapter_size_mb_bf16=adapter_mb,
        ttft_ms=round(ttft_ms, 4),
        commit_latency_ms=round(commit_ms, 4),
        peak_vram_gb=res_plan.estimated_vram_gb,
        gpu_sku=gpu_sku,
        mode="dry_run" if dry_run else "live",
    )


def run_evaluation(
    config: StrataQConfig,
    *,
    dry_run: bool = True,
    adapter_path: str | Path | None = None,
    output_path: str | Path | None = None,
    gpu_sku: str = "G4_96GB",
    extra_synthetic_samples: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute end-to-end MemT-1.0 evaluation & profiling, writing JSON if `output_path` is set."""
    warnings = config.validate()
    if adapter_path is not None and not Path(adapter_path).exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_path}")

    profile = profile_efficiency(config, dry_run=dry_run, gpu_sku=gpu_sku)
    suite = build_smoke_benchmark_suite(
        extra_synthetic_samples=extra_synthetic_samples, seed=seed
    )

    if dry_run:
        # CPU-safe oracle/reference dry-run validating scoring, ablation, and session mechanics.
        results, summary = run_memory_benchmarks(suite, lambda case: case.expected_answer)
        ablation = run_ablation_study(
            suite,
            predict_with_memory=lambda case: case.expected_answer,
            predict_without_memory=lambda case: "",
        )
    else:
        session = StrataQSession(config)

        def _predict(case: Any, *, read_enabled: bool) -> str:
            session.reset()
            session.set_memory_read(read_enabled)
            for chunk in case.history_chunks:
                session.ingest(chunk)
            turn = session.chat(case.query, commit=False)
            return str(turn.content)

        results, summary = run_memory_benchmarks(
            suite, lambda case: _predict(case, read_enabled=True)
        )
        ablation = run_ablation_study(
            suite,
            predict_with_memory=lambda case: _predict(case, read_enabled=True),
            predict_without_memory=lambda case: _predict(case, read_enabled=False),
        )

    report: dict[str, Any] = {
        "status": "ok",
        "dry_run": dry_run,
        "mode": "dry_run" if dry_run else "live",
        "model_type": config.model_type,
        "adapter_path": None if adapter_path is None else str(adapter_path),
        "state_bytes_fp32": profile.state_bytes_fp32,
        "state_mib": profile.state_mib,
        "trainable_params": profile.trainable_params,
        "ttft_ms": profile.ttft_ms,
        "commit_latency_ms": profile.commit_latency_ms,
        "efficiency": profile.to_dict(),
        "summary": summary.to_dict(),
        "ablation": ablation.to_dict(),
        "benchmarks": [r.to_dict() for r in results],
        "warnings": list(warnings),
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


class EvalRunner:
    """Object-oriented evaluation runner wrapper over `profile_efficiency` and `run_evaluation`."""

    def __init__(self, config: StrataQConfig, *, gpu_sku: str = "G4_96GB") -> None:
        self.config = config
        self.gpu_sku = gpu_sku

    def profile(self, *, dry_run: bool = True) -> EfficiencyProfile:
        return profile_efficiency(self.config, dry_run=dry_run, gpu_sku=self.gpu_sku)

    def dry_run(
        self,
        *,
        output_path: str | Path | None = None,
        extra_synthetic_samples: int = 5,
        seed: int = 42,
    ) -> dict[str, Any]:
        return run_evaluation(
            self.config,
            dry_run=True,
            output_path=output_path,
            gpu_sku=self.gpu_sku,
            extra_synthetic_samples=extra_synthetic_samples,
            seed=seed,
        )

    def run(
        self,
        *,
        dry_run: bool = False,
        adapter_path: str | Path | None = None,
        output_path: str | Path | None = None,
        extra_synthetic_samples: int = 5,
        seed: int = 42,
    ) -> dict[str, Any]:
        return run_evaluation(
            self.config,
            dry_run=dry_run,
            adapter_path=adapter_path,
            output_path=output_path,
            gpu_sku=self.gpu_sku,
            extra_synthetic_samples=extra_synthetic_samples,
            seed=seed,
        )
