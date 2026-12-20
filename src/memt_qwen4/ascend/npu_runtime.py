"""Backward-compatibility shim forwarding ``memt_qwen4.ascend.npu_runtime`` to ``strataq.ascend.npu_runtime``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.ascend.npu_runtime")
_sys.modules[__name__] = _target
