"""Backward-compatibility shim forwarding ``memt_qwen4.ascend.hardware_planner`` to ``strataq.ascend.hardware_planner``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.ascend.hardware_planner")
_sys.modules[__name__] = _target
