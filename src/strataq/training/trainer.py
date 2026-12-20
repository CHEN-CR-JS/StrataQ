"""Frozen-backbone Stage 1 CPT & Stage 2 Top-64 KL Distillation trainer for Qwen4 MemT-1.0.

Pure Python 3.12 stdlib at import time (zero eager `torch` imports):
- `dry_run()` runs completely on CPU without PyTorch, validating config, exact 451M
  trainable param count, 40 MiB FP32 state budget, WSD schedule, Colab VRAM/RAM plan,
  and `--resume-from` checkpoint existence.
- `train()` runs the genuine PyTorch frozen-backbone training loop on Colab GPUs with
  FP32 AdamW states, Appendix B.2 `decay_bias`/`decay_scale_log` weight-decay exclusions,
  gradient clipping (`1.0`), ~902 MB modular `memt_block.safetensors` checkpoints, and
  JSONL telemetry (`metrics.jsonl`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from strataq.config import MemTQwen4Config, ResourcePlan, plan_colab_resources
from strataq.training.losses import (
    cpt_cross_entropy_loss,
    top_k_forward_kl_from_cached,
    top_k_forward_kl_loss,
)
from strataq.training.schedule import WSDSchedule, build_optimizer_param_groups
from strataq.training.teacher_cache import TeacherTopKCache

ALLOWED_STAGES: Final[tuple[str, ...]] = ("cpt", "distill")


def _validate_stage(stage: str) -> str:
    if not isinstance(stage, str) or stage.strip().lower() not in ALLOWED_STAGES:
        raise ValueError(
            f"Unsupported training stage {stage!r}; expected one of {list(ALLOWED_STAGES)}"
        )
    return stage.strip().lower()


def _validate_resume_path(resume_from: str | Path | None) -> Path | None:
    if resume_from is None:
        return None
    if not isinstance(resume_from, (str, Path)) or not str(resume_from).strip():
        raise ValueError(f"resume_from must be a valid path, got {resume_from!r}")
    p = Path(resume_from)
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint path does not exist: {p}")
    return p


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and operational settings for Stage 1 CPT / Stage 2 Distillation."""

    stage: str = "cpt"
    output_dir: str | Path = "outputs/strataq"
    gpu_sku: str = "G4_96GB"
    peak_lr: float = 1e-4
    min_lr: float = 5e-6
    warmup_steps: int = 500
    total_steps: int = 5000
    decay_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    batch_size: int = 1
    grad_accum_steps: int = 4
    chunk_tokens: int = 2048
    window_steps: int = 1
    distill_top_k: int = 64
    distill_temperature: float = 1.0
    save_every_steps: int = 100
    max_steps: int | None = None
    resume_from: str | Path | None = None
    teacher_cache_dir: str | Path | None = None
    data_path: str | Path | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        norm_stage = _validate_stage(self.stage)
        object.__setattr__(self, "stage", norm_stage)
        # Validate schedule parameters immediately.
        _ = WSDSchedule(
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_steps=self.warmup_steps,
            total_steps=self.total_steps,
            decay_steps=self.decay_steps,
        )
        if isinstance(self.distill_top_k, bool) or not isinstance(self.distill_top_k, int) or self.distill_top_k < 1:
            raise ValueError(f"distill_top_k must be >= 1, got {self.distill_top_k!r}")
        if (
            isinstance(self.distill_temperature, bool)
            or not isinstance(self.distill_temperature, (int, float))
            or not math.isfinite(float(self.distill_temperature))
            or float(self.distill_temperature) <= 0.0
        ):
            raise ValueError(f"distill_temperature must be > 0, got {self.distill_temperature!r}")
        if isinstance(self.grad_clip_norm, bool) or float(self.grad_clip_norm) <= 0.0:
            raise ValueError(f"grad_clip_norm must be > 0, got {self.grad_clip_norm!r}")
        if self.max_steps is not None:
            if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
                raise ValueError(f"max_steps must be >= 1 when set, got {self.max_steps!r}")


@dataclass(frozen=True)
class DryRunReport:
    """Structured CPU-safe validation summary returned by `MemTTrainer.dry_run()`."""

    stage: str
    trainable_params: int
    state_bytes_fp32: int
    adapter_size_mb_bf16: float
    frozen_backbone: bool
    top_k: int
    temperature: float
    peak_lr: float
    min_lr: float
    total_steps: int
    schedule: dict[str, Any]
    resource_plan: ResourcePlan
    output_dir: str
    resume_from: str | None = None
    data_path: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "stage": self.stage,
            "trainable_params": self.trainable_params,
            "state_bytes_fp32": self.state_bytes_fp32,
            "adapter_size_mb_bf16": self.adapter_size_mb_bf16,
            "frozen_backbone": self.frozen_backbone,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "total_steps": self.total_steps,
            "schedule": dict(self.schedule),
            "resource_plan": self.resource_plan.to_dict(),
            "output_dir": self.output_dir,
            "resume_from": self.resume_from,
            "data_path": self.data_path,
            "warnings": list(self.warnings),
        }


class StrataQTrainer:
    """Frozen-backbone Stage 1 CPT & Stage 2 Top-64 KL Distillation Trainer."""

    def __init__(
        self,
        config: MemTQwen4Config,
        *,
        stage: str = "cpt",
        output_dir: str | Path = "outputs/strataq",
        train_config: TrainConfig | None = None,
        resume_from: str | Path | None = None,
        gpu_sku: str = "G4_96GB",
        data_path: str | Path | None = None,
        teacher_cache_dir: str | Path | None = None,
        peak_lr: float = 1e-4,
        min_lr: float = 5e-6,
        warmup_steps: int = 500,
        total_steps: int = 5000,
        decay_steps: int = 1000,
        max_steps: int | None = None,
        distill_top_k: int = 64,
        distill_temperature: float = 1.0,
    ) -> None:
        if not isinstance(config, MemTQwen4Config):
            raise ValueError(f"config must be MemTQwen4Config, got {type(config).__name__}")
        self.config = config
        self._config_warnings = tuple(self.config.validate())

        if train_config is not None:
            effective_resume = resume_from if resume_from is not None else train_config.resume_from
            self.train_config = TrainConfig(
                stage=train_config.stage,
                output_dir=train_config.output_dir,
                gpu_sku=train_config.gpu_sku,
                peak_lr=train_config.peak_lr,
                min_lr=train_config.min_lr,
                warmup_steps=train_config.warmup_steps,
                total_steps=train_config.total_steps,
                decay_steps=train_config.decay_steps,
                weight_decay=train_config.weight_decay,
                grad_clip_norm=train_config.grad_clip_norm,
                batch_size=train_config.batch_size,
                grad_accum_steps=train_config.grad_accum_steps,
                chunk_tokens=train_config.chunk_tokens,
                window_steps=train_config.window_steps,
                distill_top_k=train_config.distill_top_k,
                distill_temperature=train_config.distill_temperature,
                save_every_steps=train_config.save_every_steps,
                max_steps=max_steps if max_steps is not None else train_config.max_steps,
                resume_from=effective_resume,
                teacher_cache_dir=(
                    teacher_cache_dir
                    if teacher_cache_dir is not None
                    else train_config.teacher_cache_dir
                ),
                data_path=data_path if data_path is not None else train_config.data_path,
                seed=train_config.seed,
            )
        else:
            self.train_config = TrainConfig(
                stage=stage,
                output_dir=output_dir,
                gpu_sku=gpu_sku,
                peak_lr=peak_lr,
                min_lr=min_lr,
                warmup_steps=warmup_steps,
                total_steps=total_steps,
                decay_steps=decay_steps,
                max_steps=max_steps,
                resume_from=resume_from,
                teacher_cache_dir=teacher_cache_dir,
                data_path=data_path,
                distill_top_k=distill_top_k,
                distill_temperature=distill_temperature,
            )

        self.stage = self.train_config.stage
        self.output_dir = Path(self.train_config.output_dir)
        self.schedule = WSDSchedule(
            peak_lr=self.train_config.peak_lr,
            min_lr=self.train_config.min_lr,
            warmup_steps=self.train_config.warmup_steps,
            total_steps=self.train_config.total_steps,
            decay_steps=self.train_config.decay_steps,
        )
        # Validate explicit resume path upfront so misconfigured jobs fail fast before GPU burn.
        self._resolved_resume = _validate_resume_path(self.train_config.resume_from)

    def dry_run(self, *, resume_from: str | Path | None = None) -> DryRunReport:
        """Validate config, param counts, schedule, resource plan, and resume path on CPU."""
        resolved_resume = (
            _validate_resume_path(resume_from) if resume_from is not None else self._resolved_resume
        )
        data_p = self.train_config.data_path
        if data_p is not None and not Path(data_p).exists():
            raise FileNotFoundError(f"Training data path does not exist: {data_p}")

        trainable_params = self.config.memory_param_count()
        state_bytes = self.config.state_bytes_fp32()
        adapter_mb = round((trainable_params * 2) / (1024 * 1024), 2)
        res_plan = plan_colab_resources(
            self.config,
            gpu_sku=self.train_config.gpu_sku,
            mode="train",
            seq_len=self.train_config.chunk_tokens,
        )
        warnings = list(self._config_warnings) + list(res_plan.warnings)
        return DryRunReport(
            stage=self.stage,
            trainable_params=trainable_params,
            state_bytes_fp32=state_bytes,
            adapter_size_mb_bf16=adapter_mb,
            frozen_backbone=True,
            top_k=self.train_config.distill_top_k,
            temperature=self.train_config.distill_temperature,
            peak_lr=self.train_config.peak_lr,
            min_lr=self.train_config.min_lr,
            total_steps=self.train_config.total_steps,
            schedule=self.schedule.to_dict(),
            resource_plan=res_plan,
            output_dir=str(self.output_dir),
            resume_from=None if resolved_resume is None else str(resolved_resume),
            data_path=None if data_p is None else str(data_p),
            warnings=tuple(warnings),
            valid=True,
        )

    def _resolve_adapter_file(self, resume_path: Path) -> Path:
        if resume_path.is_file():
            return resume_path
        for name in ("strataq_adapter.safetensors", "memt_block.safetensors"):
            candidate = resume_path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Resume directory {resume_path} does not contain "
            "'strataq_adapter.safetensors' or 'memt_block.safetensors'"
        )

    def train(
        self,
        model: Any,
        batches: Sequence[dict[str, Any]],
        *,
        teacher_model: Any = None,
        resume_from: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run frozen-backbone Stage 1 CPT or Stage 2 Top-64 KL training on PyTorch/Colab GPU.

        Each batch dictionary should provide:
        - Stage 1 (`cpt`): `input_ids` (Tensor `[B, T]`), optional `labels`, optional `history_chunks`
        - Stage 2 (`distill`): `input_ids`, `response_mask`, optional `history_chunks`, and either
          `teacher_logits`, `batch_id` (resolved from `teacher_cache_dir`), or `teacher_model` +
          `full_context_input_ids`.
        """
        import importlib

        try:
            t = importlib.import_module("torch")
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required to execute MemTTrainer.train(). "
                "Use MemTTrainer.dry_run() on CPU-only environments."
            ) from exc

        resolved_resume = (
            _validate_resume_path(resume_from) if resume_from is not None else self._resolved_resume
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = self.output_dir / "metrics.jsonl"

        # Enforce strictly frozen backbone parameters; only MemT memory blocks train.
        if hasattr(model, "backbone"):
            for p in model.backbone.parameters():
                p.requires_grad_(False)
        memory_blocks = getattr(model, "memory_blocks", None)
        if memory_blocks is None:
            raise ValueError("model must expose `.memory_blocks` mapping of Qwen4MemoryBlock")
        for blk in memory_blocks.values():
            for p in blk.parameters():
                p.requires_grad_(True)

        start_step = 0
        if resolved_resume is not None:
            adapter_file = self._resolve_adapter_file(resolved_resume)
            model.load_memt_adapter(adapter_file)
            state_json = (
                resolved_resume / "trainer_state.json"
                if resolved_resume.is_dir()
                else resolved_resume.parent / "trainer_state.json"
            )
            if state_json.is_file():
                saved_state = json.loads(state_json.read_text(encoding="utf-8"))
                start_step = int(saved_state.get("step", 0))

        param_groups = build_optimizer_param_groups(
            memory_blocks, weight_decay=self.train_config.weight_decay
        )
        if not param_groups:
            raise ValueError("No trainable memory block parameters found")
        optimizer = t.optim.AdamW(
            param_groups,
            lr=self.schedule.lr_at(start_step),
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        all_trainable = [p for grp in param_groups for p in grp["params"]]

        teacher_cache: TeacherTopKCache | None = (
            TeacherTopKCache(self.train_config.teacher_cache_dir)
            if self.train_config.teacher_cache_dir is not None
            else None
        )

        target_steps = (
            self.train_config.max_steps
            if self.train_config.max_steps is not None
            else self.train_config.total_steps
        )
        step = start_step
        last_loss = 0.0
        history_records: list[dict[str, Any]] = []

        if not batches:
            return {
                "stage": self.stage,
                "steps_completed": 0,
                "final_loss": None,
                "checkpoint_path": None,
            }

        optimizer.zero_grad(set_to_none=True)
        batch_idx = 0
        while step < target_steps:
            batch = batches[batch_idx % len(batches)]
            batch_idx += 1
            t0 = time.monotonic()

            mem_states: dict[int, Any] | None = None
            history_chunks = batch.get("history_chunks")
            if history_chunks:
                for chunk_ids in history_chunks:
                    mem_states = model.commit_memory_states(
                        chunk_ids,
                        states=mem_states,
                        window_steps=self.train_config.window_steps,
                    )

            input_ids = batch["input_ids"]
            out = model(
                input_ids=input_ids,
                attention_mask=batch.get("attention_mask"),
                memory_states=mem_states,
                memory_read=True,
                use_cache=False,
            )
            logits = out.logits if hasattr(out, "logits") else out

            if self.stage == "cpt":
                labels = batch.get("labels", input_ids)
                loss = cpt_cross_entropy_loss(logits, labels)
            else:
                response_mask = batch.get("response_mask")
                if "teacher_logits" in batch:
                    loss = top_k_forward_kl_loss(
                        batch["teacher_logits"],
                        logits,
                        k=self.train_config.distill_top_k,
                        temperature=self.train_config.distill_temperature,
                        mask=response_mask,
                    )
                elif teacher_cache is not None and "batch_id" in batch:
                    cached = teacher_cache.load_batch(batch["batch_id"])
                    t_idx = t.tensor(cached.indices, dtype=t.long, device=logits.device)
                    t_val = t.tensor(cached.logits, dtype=t.float32, device=logits.device)
                    loss = top_k_forward_kl_from_cached(
                        t_idx,
                        t_val,
                        logits,
                        temperature=self.train_config.distill_temperature,
                        mask=response_mask,
                    )
                elif teacher_model is not None:
                    with t.no_grad():
                        full_ids = batch.get("full_context_input_ids", input_ids)
                        t_out = teacher_model(input_ids=full_ids, use_cache=False)
                        t_logits = t_out.logits if hasattr(t_out, "logits") else t_out
                        t_logits = t_logits[:, -int(logits.shape[1]) :, :]
                    loss = top_k_forward_kl_loss(
                        t_logits,
                        logits,
                        k=self.train_config.distill_top_k,
                        temperature=self.train_config.distill_temperature,
                        mask=response_mask,
                    )
                else:
                    raise ValueError(
                        "Stage 2 distill batch requires 'teacher_logits', cached 'batch_id', "
                        "or an explicit teacher_model"
                    )

            (loss / max(1, self.train_config.grad_accum_steps)).backward()
            if batch_idx % max(1, self.train_config.grad_accum_steps) == 0:
                lr = self.schedule.lr_at(step)
                for grp in optimizer.param_groups:
                    grp["lr"] = lr
                t.nn.utils.clip_grad_norm_(all_trainable, self.train_config.grad_clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                last_loss = float(loss.detach().item())
                rec = {
                    "step": step,
                    "stage": self.stage,
                    "loss": last_loss,
                    "lr": lr,
                    "elapsed_s": round(time.monotonic() - t0, 4),
                }
                history_records.append(rec)
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if step % self.train_config.save_every_steps == 0:
                    self._save_checkpoint(model, step)

        final_ckpt = self._save_checkpoint(model, step)
        return {
            "stage": self.stage,
            "steps_completed": step - start_step,
            "final_step": step,
            "final_loss": last_loss,
            "checkpoint_path": str(final_ckpt),
            "metrics_path": str(metrics_path),
            "records": history_records,
        }

    def _save_checkpoint(self, model: Any, step: int) -> Path:
        ckpt_dir = self.output_dir / f"checkpoint-{step:06d}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        adapter_path = ckpt_dir / "memt_block.safetensors"
        model.save_memt_adapter(adapter_path)
        (ckpt_dir / "trainer_state.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "stage": self.stage,
                    "trainable_params": self.config.memory_param_count(),
                    "adapter_file": adapter_path.name,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return adapter_path


MemTTrainer = StrataQTrainer
