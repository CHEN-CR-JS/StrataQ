"""Backward-compatibility package shim forwarding ``memt_qwen4.sglang_adapter`` to ``strataq.sglang_adapter``.

Preserves zero-ML-dependency lazy loading (PEP 562) and exact object identity (``is``)
with the canonical ``strataq`` package.
"""

from __future__ import annotations

import importlib as _importlib
import types as _types
from typing import Any as _Any

_TARGET_NAME = "strataq.sglang_adapter"
_target = _importlib.import_module(_TARGET_NAME)

__doc__ = _target.__doc__
__all__ = list(getattr(_target, "__all__", ()))

_SKIP_DUNDERS = frozenset(
    {
        "__name__",
        "__package__",
        "__path__",
        "__file__",
        "__spec__",
        "__loader__",
        "__cached__",
        "__builtins__",
        "__doc__",
        "__all__",
        "__getattr__",
        "__dir__",
    }
)
_target_prefix = _TARGET_NAME + "."
for _k, _v in _target.__dict__.items():
    if _k in _SKIP_DUNDERS:
        continue
    if isinstance(_v, _types.ModuleType) and getattr(_v, "__name__", "").startswith(
        _target_prefix
    ):
        continue
    globals()[_k] = _v


def __getattr__(name: str) -> _Any:
    return getattr(_target, name)


def __dir__() -> list[str]:
    return sorted(set(dir(_target)) | set(globals()))
