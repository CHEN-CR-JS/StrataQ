"""Backward-compatibility shim forwarding ``memt_qwen4.memory.qsa_l2_page_bank`` to ``strataq.memory.qsa_l2_page_bank``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.qsa_l2_page_bank")
_sys.modules[__name__] = _target
