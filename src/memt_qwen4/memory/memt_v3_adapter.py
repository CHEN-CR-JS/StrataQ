"""Backward-compatibility shim forwarding ``memt_qwen4.memory.memt_v3_adapter`` to ``strataq.memory.strataq_adapter``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.strataq_adapter")
_sys.modules[__name__] = _target
