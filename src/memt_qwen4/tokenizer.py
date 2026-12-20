"""Backward-compatibility shim forwarding ``memt_qwen4.tokenizer`` to ``strataq.tokenizer``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.tokenizer")
_sys.modules[__name__] = _target
