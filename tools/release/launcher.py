"""Frozen executable entry point for UmaTools CN Assistant."""

from __future__ import annotations

import multiprocessing
import sys


def _run() -> int:
    multiprocessing.freeze_support()
    from client.main import main

    return int(main())


if __name__ == "__main__":
    raise SystemExit(_run())
