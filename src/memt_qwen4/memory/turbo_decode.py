"""Backward-compatibility shim forwarding ``memt_qwen4.memory.turbo_decode`` to ``strataq.memory.turbo_decode``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.turbo_decode")
_sys.modules[__name__] = _target
