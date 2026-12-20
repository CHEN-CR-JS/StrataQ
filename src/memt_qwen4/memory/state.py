"""Backward-compatibility shim forwarding ``memt_qwen4.memory.state`` to ``strataq.memory.state``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.state")
_sys.modules[__name__] = _target
