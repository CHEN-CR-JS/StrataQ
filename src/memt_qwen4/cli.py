"""Backward-compatibility shim forwarding ``memt_qwen4.cli`` to ``strataq.cli``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.cli")
if __name__ == "__main__":
    raise SystemExit(_target.main())
_sys.modules[__name__] = _target
