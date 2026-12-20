"""Backward-compatibility shim forwarding ``memt_qwen4.memory.reference_math`` to ``strataq.memory.reference_math``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.reference_math")
_sys.modules[__name__] = _target
