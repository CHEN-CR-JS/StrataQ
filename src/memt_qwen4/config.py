"""Backward-compatibility shim forwarding ``memt_qwen4.config`` to ``strataq.config``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.config")
_sys.modules[__name__] = _target
