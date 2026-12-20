"""Backward-compatibility shim forwarding ``memt_qwen4.eval.external_benchmarks`` to ``strataq.eval.external_benchmarks``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.eval.external_benchmarks")
_sys.modules[__name__] = _target
