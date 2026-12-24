"""``uinfer-gptq``: int4 weights chosen with GPTQ (not implemented yet)."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Report that the quantizer is missing; exit code 2, like a usage error."""
    del argv
    print("uinfer-gptq: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
