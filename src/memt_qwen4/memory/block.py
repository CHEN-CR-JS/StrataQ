"""Backward-compatibility shim forwarding ``memt_qwen4.memory.block`` to ``strataq.memory.block``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.block")
_sys.modules[__name__] = _target
