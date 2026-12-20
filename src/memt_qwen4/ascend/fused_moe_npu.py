"""Backward-compatibility shim forwarding ``memt_qwen4.ascend.fused_moe_npu`` to ``strataq.ascend.fused_moe_npu``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.ascend.fused_moe_npu")
_sys.modules[__name__] = _target
