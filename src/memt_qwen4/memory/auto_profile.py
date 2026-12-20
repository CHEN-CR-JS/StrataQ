"""Backward-compatibility shim forwarding ``memt_qwen4.memory.auto_profile`` to ``strataq.memory.auto_profile``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.auto_profile")
_sys.modules[__name__] = _target
