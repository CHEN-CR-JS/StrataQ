"""Backward-compatibility shim forwarding ``memt_qwen4.backbone.cache_policy`` to ``strataq.backbone.cache_policy``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.backbone.cache_policy")
_sys.modules[__name__] = _target
