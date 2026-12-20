"""Backward-compatibility shim forwarding ``memt_qwen4.memory.factual_lora_patch`` to ``strataq.memory.factual_lora_patch``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.memory.factual_lora_patch")
_sys.modules[__name__] = _target
