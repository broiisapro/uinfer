"""Console entry points for the uinfer validation tooling.

``uinfer-parity``, ``uinfer-bench`` and ``uinfer-report`` are wired to their
implementations in ``uinfer_validate``.
"""

from __future__ import annotations

import sys


def parity() -> int:
    """Entry point for ``uinfer-parity`` (logit/greedy/ppl/int8 checks)."""
    from uinfer_validate import parity

    return parity.main(sys.argv[1:])


def bench() -> int:
    """Entry point for ``uinfer-bench`` (end-to-end benchmark suite)."""
    from uinfer_validate import bench_runner

    return bench_runner.main(sys.argv[1:])


def report() -> int:
    """Entry point for ``uinfer-report`` (render results tables and charts)."""
    from uinfer_validate import report

    return report.main(sys.argv[1:])
