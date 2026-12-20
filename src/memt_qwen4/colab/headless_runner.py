"""Backward-compatibility shim forwarding ``memt_qwen4.colab.headless_runner`` to ``strataq.colab.headless_runner``."""

from __future__ import annotations

import importlib as _importlib
import sys as _sys

_target = _importlib.import_module("strataq.colab.headless_runner")
if __name__ == "__main__":
    raise SystemExit(_target._main_worker(_sys.argv[1:]))
_sys.modules[__name__] = _target
