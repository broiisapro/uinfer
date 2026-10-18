"""Thin wrapper: run the benchmark report renderer from the repository root.

Usage::

    uv run --project python bench/report.py [--readme] [--check]

The implementation lives in ``python/uinfer_validate/report.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from uinfer_validate.report import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
