"""Backward-compatibility shim forwarding ``memt_qwen4.colab.drive_sync`` to ``strataq.colab.drive_sync``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.colab.drive_sync")
_sys.modules[__name__] = _target
