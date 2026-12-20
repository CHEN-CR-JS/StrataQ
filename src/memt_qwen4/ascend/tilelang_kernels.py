"""Backward-compatibility shim forwarding ``memt_qwen4.ascend.tilelang_kernels`` to ``strataq.ascend.tilelang_kernels``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.ascend.tilelang_kernels")
_sys.modules[__name__] = _target
