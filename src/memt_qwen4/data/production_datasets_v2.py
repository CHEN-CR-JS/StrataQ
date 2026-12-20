"""Backward-compatibility shim forwarding ``memt_qwen4.data.production_datasets_v2`` to ``strataq.data.production_datasets_v2``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.data.production_datasets_v2")
_sys.modules[__name__] = _target
