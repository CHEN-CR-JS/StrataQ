"""Backward-compatibility shim forwarding ``memt_qwen4.memory.hopfield_bank`` to ``strataq.memory.hopfield_bank``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.hopfield_bank")
_sys.modules[__name__] = _target
