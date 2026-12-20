"""Backward-compatibility shim forwarding ``memt_qwen4.colab.benchmark`` to ``strataq.colab.benchmark``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.colab.benchmark")
_sys.modules[__name__] = _target
