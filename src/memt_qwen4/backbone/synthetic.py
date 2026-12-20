"""Backward-compatibility shim forwarding ``memt_qwen4.backbone.synthetic`` to ``strataq.backbone.synthetic``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.backbone.synthetic")
_sys.modules[__name__] = _target
