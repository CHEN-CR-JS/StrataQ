"""Backward-compatibility shim forwarding ``memt_qwen4.backbone.adapter`` to ``strataq.backbone.adapter``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.backbone.adapter")
_sys.modules[__name__] = _target
