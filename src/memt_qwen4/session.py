"""Backward-compatibility shim forwarding ``memt_qwen4.session`` to ``strataq.session``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.session")
_sys.modules[__name__] = _target
