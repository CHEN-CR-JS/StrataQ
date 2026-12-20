#!/usr/bin/env python3
"""Backward-compatibility wrapper forwarding `serve_memt_v3_openai` to `serve_strataq_openai`."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from serve_strataq_openai import *  # noqa: E402, F403

if __name__ == "__main__":
    raise SystemExit(main())  # noqa: F405
