"""Backward-compatibility shim forwarding ``memt_qwen4.sglang_adapter.qwen4_exp`` to ``strataq.sglang_adapter.qwen4_exp``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.sglang_adapter.qwen4_exp")
_sys.modules[__name__] = _target
