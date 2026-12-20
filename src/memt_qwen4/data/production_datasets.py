"""Backward-compatibility shim forwarding ``memt_qwen4.data.production_datasets`` to ``strataq.data.production_datasets``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.data.production_datasets")
_sys.modules[__name__] = _target
