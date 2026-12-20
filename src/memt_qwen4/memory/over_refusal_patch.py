"""Backward-compatibility shim forwarding ``memt_qwen4.memory.over_refusal_patch`` to ``strataq.memory.over_refusal_patch``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.over_refusal_patch")
_sys.modules[__name__] = _target
