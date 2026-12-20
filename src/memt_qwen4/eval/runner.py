"""Backward-compatibility shim forwarding ``memt_qwen4.eval.runner`` to ``strataq.eval.runner``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.eval.runner")
_sys.modules[__name__] = _target
