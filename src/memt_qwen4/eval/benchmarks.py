"""Backward-compatibility shim forwarding ``memt_qwen4.eval.benchmarks`` to ``strataq.eval.benchmarks``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.eval.benchmarks")
_sys.modules[__name__] = _target
