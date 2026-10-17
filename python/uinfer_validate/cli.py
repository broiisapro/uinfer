"""Console entry points for the uinfer validation tooling.

Each entry point exits with status 2 until its implementation lands in a later
issue; the harness contract (name, exit code) is fixed now so scripts and CI can
depend on it.
"""

from __future__ import annotations

import sys


def _not_implemented(name: str) -> int:
    print(f"{name}: not implemented", file=sys.stderr)
    return 2


def parity() -> int:
    """Entry point for ``uinfer-parity`` (logit/greedy/ppl/int8 checks)."""
    return _not_implemented("uinfer-parity")


def bench() -> int:
    """Entry point for ``uinfer-bench`` (end-to-end benchmark suite)."""
    return _not_implemented("uinfer-bench")


def report() -> int:
    """Entry point for ``uinfer-report`` (render results tables and charts)."""
    return _not_implemented("uinfer-report")
