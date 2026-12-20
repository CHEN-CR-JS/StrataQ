"""Backward-compatibility shim forwarding ``memt_qwen4.training.trainer`` to ``strataq.training.trainer``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.training.trainer")
_sys.modules[__name__] = _target
