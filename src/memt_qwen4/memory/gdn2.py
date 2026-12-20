"""Backward-compatibility shim forwarding ``memt_qwen4.memory.gdn2`` to ``strataq.memory.gdn2``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.gdn2")
_sys.modules[__name__] = _target
