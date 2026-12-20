"""Legacy ``python -m memt_qwen4`` CLI entrypoint forwarding to ``strataq.cli``."""

from __future__ import annotations

from strataq.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
