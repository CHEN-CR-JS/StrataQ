"""Backward-compatibility shim forwarding ``memt_qwen4.data.chunking`` to ``strataq.data.chunking``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.data.chunking")
_sys.modules[__name__] = _target
