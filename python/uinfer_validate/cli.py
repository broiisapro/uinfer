"""Console entry points for the uinfer validation tooling.

``uinfer-parity`` is wired to its implementation; ``uinfer-bench`` and
``uinfer-report`` exit with status 2 until their implementations land in a
later issue, so scripts and CI can already depend on the names and exit codes.
"""

from __future__ import annotations

import sys


def _not_implemented(name: str) -> int:
    print(f"{name}: not implemented", file=sys.stderr)
    return 2


def parity() -> int:
    """Entry point for ``uinfer-parity`` (logit/greedy/ppl/int8 checks)."""
    from uinfer_validate import parity

    return parity.main(sys.argv[1:])


def bench() -> int:
    """Entry point for ``uinfer-bench`` (end-to-end benchmark suite)."""
    return _not_implemented("uinfer-bench")


def report() -> int:
    """Entry point for ``uinfer-report`` (render results tables and charts)."""
    return _not_implemented("uinfer-report")
