"""Backward-compatibility shim forwarding ``memt_qwen4.backbone.ple_offload`` to ``strataq.backbone.ple_offload``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.backbone.ple_offload")
_sys.modules[__name__] = _target
