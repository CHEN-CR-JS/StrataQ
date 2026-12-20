"""Backward-compatibility shim forwarding ``memt_qwen4.memory.qsa_parametric_cache`` to ``strataq.memory.qsa_parametric_cache``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.qsa_parametric_cache")
_sys.modules[__name__] = _target
