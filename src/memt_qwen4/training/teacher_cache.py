"""Backward-compatibility shim forwarding ``memt_qwen4.training.teacher_cache`` to ``strataq.training.teacher_cache``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.training.teacher_cache")
_sys.modules[__name__] = _target
