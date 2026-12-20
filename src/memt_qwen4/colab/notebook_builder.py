"""Backward-compatibility shim forwarding ``memt_qwen4.colab.notebook_builder`` to ``strataq.colab.notebook_builder``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.colab.notebook_builder")
_sys.modules[__name__] = _target
