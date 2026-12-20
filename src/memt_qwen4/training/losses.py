"""Backward-compatibility shim forwarding ``memt_qwen4.training.losses`` to ``strataq.training.losses``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.training.losses")
_sys.modules[__name__] = _target
