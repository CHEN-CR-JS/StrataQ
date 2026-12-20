"""Module entrypoint enabling `python -m strataq`."""

from __future__ import annotations

from strataq.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
