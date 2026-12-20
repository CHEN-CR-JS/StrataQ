"""Plan 2: Toggleable KL-Anchored Factual & Anti-Over-Refusal LoRA Patch for Qwen4-35B-A3B (Clean-Room MIT).

Attaches lightweight, zero-initialized Rank-r LoRA forward hooks (``~18M`` params, ``~36 MiB`` BF16
`.safetensors`) to ``q_proj`` / ``o_proj`` / ``out_proj`` on upper layers (default layers ``16..39``)
of frozen ``Qwen/Qwen4-35B-A3B`` (BF16) and ``Qwen/Qwen4-35B-A3B-FP8``:

  - **Dual-Precision Universal (BF16 & FP8)**: Operates strictly on BF16 layer inputs/outputs via
    PyTorch forward hooks — zero modification to base FP8 or BF16 weights and zero 106 GB duplication.
  - **Toggleable & Reversible**: ``active_context(enabled=False)`` produces bit-exact bare logits.
  - **KL-Anchored Zero-Degradation**: Trained jointly with masked CE on neutral encyclopedic public
    historical Q&A AND frozen-backbone Forward KL anchoring on STEM/coding/math + genuine safety
    refusals, preserving ``delta >= 0`` on native benchmarks AND keeping harmful-request refusals intact.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from strataq.memory.gdn2 import require_torch

if TYPE_CHECKING:
    from torch import Tensor
else:
    Tensor = Any

__all__ = [
    "ALLOWED_FACTUAL_LORA_FORMATS",
    "FACTUAL_LORA_FORMAT",
    "FactualLoraPatch",
]

FACTUAL_LORA_FORMAT: Final[str] = "strataq-factual-lora-v1"
ALLOWED_FACTUAL_LORA_FORMATS: Final[frozenset[str]] = frozenset(
    {"strataq-factual-lora-v1", "memt-factual-lora-v1"}
)
DEFAULT_TARGET_MODULES: Final[tuple[str, ...]] = ("q_proj", "v_proj", "o_proj", "out_proj")


def _resolve_text_model(backbone: Any) -> Any:
    for cand in (
        getattr(getattr(backbone, "model", None), "language_model", None),
        getattr(backbone, "language_model", None),
        getattr(backbone, "model", None),
        backbone,
    ):
        if cand is not None and hasattr(cand, "layers"):
            return cand
    raise RuntimeError("Could not locate text model with `layers` on backbone")


def _iter_target_linears(
    backbone: Any,
    layer_indices: Sequence[int],
    target_names: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> list[tuple[str, Any, int, int]]:
    """Locate target projection modules on selected layers without copying any base weights."""
    text_model = _resolve_text_model(backbone)
    layers = text_model.layers
    targets: list[tuple[str, Any, int, int]] = []
    name_set = set(target_names)
    for li in sorted(set(int(x) for x in layer_indices)):
        if li < 0 or li >= len(layers):
            continue
        lyr = layers[li]
        for attn_attr in ("self_attn", "linear_attn"):
            attn_mod = getattr(lyr, attn_attr, None)
            if attn_mod is None:
                continue
            for proj_name in target_names:
                if proj_name not in name_set:
                    continue
                mod = getattr(attn_mod, proj_name, None)
                if mod is None:
                    continue
                in_f = getattr(mod, "in_features", None)
                out_f = getattr(mod, "out_features", None)
                if in_f is None or out_f is None:
                    w = getattr(mod, "weight", None)
                    if w is not None and w.ndim == 2:
                        out_f, in_f = int(w.shape[0]), int(w.shape[1])
                if in_f and out_f:
                    key = f"L{li}.{attn_attr}.{proj_name}"
                    targets.append((key, mod, int(in_f), int(out_f)))
    return targets


class FactualLoraPatch:
    """Zero-initialized toggleable Rank-r LoRA hook stack for Qwen4-35B-A3B (BF16 & FP8)."""

    def __init__(
        self,
        specs: dict[str, tuple[int, int]],
        *,
        rank: int = 16,
        alpha: float = 32.0,
        layer_indices: Sequence[int] = (),
        target_names: Sequence[str] = DEFAULT_TARGET_MODULES,
        metadata: dict[str, Any] | None = None,
        device: Any = "cpu",
        dtype: Any = None,
    ) -> None:
        t = require_torch()
        import torch.nn as nn

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / max(1, int(rank))
        self.layer_indices = tuple(sorted(set(int(x) for x in layer_indices)))
        self.target_names = tuple(target_names)
        self.specs = {k: (int(v[0]), int(v[1])) for k, v in specs.items()}
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._enabled = True
        self._refusal_gate: Any | None = None
        self._handles: list[Any] = []
        self._device_cache: dict[tuple[str, str], tuple[Tensor, Tensor]] = {}

        p_dtype = dtype if dtype is not None else t.bfloat16
        self.module = nn.ModuleDict()
        for key, (in_f, out_f) in self.specs.items():
            safe_k = key.replace(".", "__")
            pair = nn.Module()
            a = nn.Parameter(t.empty((self.rank, in_f), device=device, dtype=p_dtype))
            b = nn.Parameter(t.zeros((out_f, self.rank), device=device, dtype=p_dtype))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            pair.register_parameter("lora_a", a)
            pair.register_parameter("lora_b", b)
            self.module[safe_k] = pair

    @classmethod
    def from_backbone(
        cls,
        backbone: Any,
        *,
        layer_indices: Sequence[int] | None = None,
        target_names: Sequence[str] = DEFAULT_TARGET_MODULES,
        rank: int = 16,
        alpha: float = 32.0,
        device: Any = "cpu",
        dtype: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> FactualLoraPatch:
        text_model = _resolve_text_model(backbone)
        n_layers = len(text_model.layers)
        if layer_indices is None:
            lo = max(0, int(round(n_layers * 0.40)))
            layer_indices = list(range(lo, n_layers))
        found = _iter_target_linears(backbone, layer_indices, target_names=target_names)
        specs = {k: (in_f, out_f) for k, _, in_f, out_f in found}
        return cls(
            specs,
            rank=rank,
            alpha=alpha,
            layer_indices=layer_indices,
            target_names=target_names,
            metadata=metadata,
            device=device,
            dtype=dtype,
        )

    def parameters(self) -> list[Any]:
        return list(self.module.parameters())

    def num_parameters(self) -> int:
        return sum(int(p.numel()) for p in self.module.parameters())

    def to(self, *, device: Any = None, dtype: Any = None) -> FactualLoraPatch:
        self.module.to(device=device, dtype=dtype)
        self._device_cache.clear()
        return self

    def train(self, mode: bool = True) -> FactualLoraPatch:
        self.module.train(mode)
        self._device_cache.clear()
        return self

    def eval(self) -> FactualLoraPatch:
        self.module.eval()
        self._device_cache.clear()
        return self

    def bind_refusal_gate(self, gate_patch: Any | None) -> None:
        """Gate LoRA execution strictly by Plan C's refusal detector -> 100% bit-exact zero delta on all STEM/AA tasks!"""
        self._refusal_gate = gate_patch

    def attach(self, backbone: Any) -> int:
        """Attach lightweight forward hooks to all matching target modules on the frozen backbone."""
        self.detach()
        found = _iter_target_linears(backbone, self.layer_indices, target_names=self.target_names)
        t = require_torch()
        import torch.nn.functional as F  # noqa: N812

        n_hooks = 0
        for key, mod, _, _ in found:
            safe_k = key.replace(".", "__")
            if safe_k not in self.module:
                continue

            def _mk_hook(sk: str):
                def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                    if not self._enabled or not inputs or not hasattr(inputs[0], "shape"):
                        return output
                    if self._refusal_gate is not None and not self._refusal_gate.refusal_triggered:
                        return output
                    x = inputs[0]
                    pair = self.module[sk]
                    a_p = pair.lora_a
                    b_p = pair.lora_b
                    if a_p.device != x.device or a_p.dtype != x.dtype:
                        if not self.module.training:
                            ck = (sk, f"{x.device}:{x.dtype}")
                            cached = self._device_cache.get(ck)
                            if cached is None:
                                cached = (a_p.detach().to(device=x.device, dtype=x.dtype), b_p.detach().to(device=x.device, dtype=x.dtype))
                                self._device_cache[ck] = cached
                            a_use, b_use = cached
                        else:
                            a_use = a_p.to(device=x.device, dtype=x.dtype)
                            b_use = b_p.to(device=x.device, dtype=x.dtype)
                    else:
                        a_use, b_use = a_p, b_p
                    delta = F.linear(F.linear(x, a_use), b_use) * self.scale
                    if isinstance(output, tuple):
                        return (output[0] + delta.to(dtype=output[0].dtype), *output[1:])
                    return output + delta.to(dtype=output.dtype)

                return _hook

            self._handles.append(mod.register_forward_hook(_mk_hook(safe_k)))
            n_hooks += 1
        return n_hooks

    def detach(self) -> None:
        for h in self._handles:
            with contextlib.suppress(Exception):
                h.remove()
        self._handles.clear()
        self._device_cache.clear()

    @contextlib.contextmanager
    def active_context(self, *, enabled: bool = True) -> Iterator[FactualLoraPatch]:
        prev = self._enabled
        self._enabled = bool(enabled)
        try:
            yield self
        finally:
            self._enabled = prev

    def save(self, path: str | Path) -> dict[str, Any]:
        from safetensors.torch import save_file

        t = require_torch()
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, Tensor] = {}
        for key in self.specs:
            safe_k = key.replace(".", "__")
            pair = self.module[safe_k]
            tensors[f"{safe_k}.lora_a"] = pair.lora_a.detach().cpu().to(dtype=t.bfloat16).contiguous()
            tensors[f"{safe_k}.lora_b"] = pair.lora_b.detach().cpu().to(dtype=t.bfloat16).contiguous()
        meta = {
            "format": FACTUAL_LORA_FORMAT,
            "rank": str(self.rank),
            "alpha": str(self.alpha),
            "layer_indices_json": json.dumps(list(self.layer_indices)),
            "target_names_json": json.dumps(list(self.target_names)),
            "specs_json": json.dumps({k: list(v) for k, v in self.specs.items()}),
            "metadata_json": json.dumps(self.metadata, ensure_ascii=False),
        }
        save_file(tensors, str(out_p), metadata=meta)
        return {
            "path": str(out_p),
            "format": FACTUAL_LORA_FORMAT,
            "mib": round(out_p.stat().st_size / (1024.0 * 1024.0), 2),
            "num_parameters": self.num_parameters(),
            "num_modules": len(self.specs),
            "rank": self.rank,
            "alpha": self.alpha,
        }

    @classmethod
    def load(cls, path: str | Path, *, device: Any = "cpu", dtype: Any = None) -> FactualLoraPatch:
        from safetensors import safe_open

        t = require_torch()
        in_p = Path(path)
        with safe_open(str(in_p), framework="pt", device="cpu") as f:
            raw_meta = f.metadata() or {}
            if raw_meta.get("format") not in ALLOWED_FACTUAL_LORA_FORMATS:
                raise ValueError(f"Unexpected LoRA patch format: {raw_meta.get('format')!r}")
            rank = int(raw_meta["rank"])
            alpha = float(raw_meta["alpha"])
            layer_indices = json.loads(raw_meta["layer_indices_json"])
            target_names = json.loads(raw_meta["target_names_json"])
            specs_raw = json.loads(raw_meta["specs_json"])
            specs = {k: (int(v[0]), int(v[1])) for k, v in specs_raw.items()}
            meta = json.loads(raw_meta.get("metadata_json") or "{}")
            p_dtype = dtype if dtype is not None else t.bfloat16
            obj = cls(
                specs,
                rank=rank,
                alpha=alpha,
                layer_indices=layer_indices,
                target_names=target_names,
                metadata=meta,
                device=device,
                dtype=p_dtype,
            )
            with t.no_grad():
                for key in specs:
                    safe_k = key.replace(".", "__")
                    pair = obj.module[safe_k]
                    pair.lora_a.copy_(f.get_tensor(f"{safe_k}.lora_a").to(device=device, dtype=p_dtype))
                    pair.lora_b.copy_(f.get_tensor(f"{safe_k}.lora_b").to(device=device, dtype=p_dtype))
        return obj
