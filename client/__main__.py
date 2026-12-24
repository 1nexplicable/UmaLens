"""Package execution entry point for ``python -m client``."""

from __future__ import annotations

from client.main import main

if __name__ == "__main__":
    raise SystemExit(main())
