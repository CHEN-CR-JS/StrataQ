"""Backward-compatibility shim forwarding ``memt_qwen4.eval.metrics`` to ``strataq.eval.metrics``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.eval.metrics")
_sys.modules[__name__] = _target
