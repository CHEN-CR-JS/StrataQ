"""Backward-compatibility shim forwarding ``memt_qwen4.data.private_pseudonymizer`` to ``strataq.data.private_pseudonymizer``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.data.private_pseudonymizer")
_sys.modules[__name__] = _target
