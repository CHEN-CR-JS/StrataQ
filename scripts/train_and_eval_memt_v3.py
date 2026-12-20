#!/usr/bin/env python3
"""Backward-compatibility wrapper forwarding `train_and_eval_memt_v3` to `train_and_eval_strataq`."""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from train_and_eval_strataq import *  # noqa: E402, F403

if __name__ == "__main__":
    raise SystemExit(main())  # noqa: F405
