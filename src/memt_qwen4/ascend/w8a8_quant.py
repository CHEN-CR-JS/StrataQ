"""Backward-compatibility shim forwarding ``memt_qwen4.ascend.w8a8_quant`` to ``strataq.ascend.w8a8_quant``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.ascend.w8a8_quant")
_sys.modules[__name__] = _target
