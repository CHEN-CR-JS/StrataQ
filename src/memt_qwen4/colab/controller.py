"""Backward-compatibility shim forwarding ``memt_qwen4.colab.controller`` to ``strataq.colab.controller``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.colab.controller")
_sys.modules[__name__] = _target
