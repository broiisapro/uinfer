#!/usr/bin/env python3
"""Mirror the Python threshold constants into the C++ header.

Reads ``python/uinfer_validate/thresholds.py`` (the single source of truth for
every numeric gate) and writes ``tests/thresholds.h`` with one
``inline constexpr double`` per constant in namespace ``uinfer::thresholds``.

Values are emitted with ``repr()`` precision, so each one round-trips exactly
through the C++ double literal. Run with ``--check`` to verify the committed
header matches the source (exit 0 when up to date, 1 with a diff when stale).
"""

from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = REPO_ROOT / "python" / "uinfer_validate" / "thresholds.py"
DEFAULT_HEADER = REPO_ROOT / "tests" / "thresholds.h"

HEADER_BANNER = (
    "// Produced by scripts/gen_thresholds.py from "
    "python/uinfer_validate/thresholds.py. Do not edit."
)

_NAME_RE = r"[A-Z][A-Z0-9_]*"
_VALUE_RE = r"[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
_CONSTANT_RE = re.compile(rf"^({_NAME_RE})\s*=\s*({_VALUE_RE})$")


class Threshold:
    """One numeric gate: its C++ name, value and the comment lines above it."""

    def __init__(self, name: str, value: float, comments: list[str]) -> None:
        self.name = name
        self.value = value
        self.comments = comments

    def cpp_line(self) -> str:
        return f"inline constexpr double {self.name} = {self.value!r};"


def extract(source_text: str) -> list[Threshold]:
    """Parse every ``NAME = <float literal>`` line, in file order."""
    entries: list[Threshold] = []
    comments: list[str] = []
    seen: set[str] = set()
    for raw_line in source_text.splitlines():
        line = raw_line.strip()
        if line.startswith("#"):
            comments.append(line.lstrip("#").strip())
            continue
        if not line:
            comments = []
            continue
        match = _CONSTANT_RE.match(line)
        if match is None:
            comments = []
            continue
        name, literal = match.group(1), match.group(2)
        if name in seen:
            raise ValueError(f"duplicate threshold name: {name}")
        seen.add(name)
        value = float(literal)
        if float(repr(value)) != value:
            raise ValueError(f"{name}: literal {literal!r} does not round-trip")
        entries.append(Threshold(name, value, comments))
        comments = []
    if not entries:
        raise ValueError("no threshold constants found in the source file")
    return entries


def render(entries: list[Threshold]) -> str:
    """Render the complete C++ header text."""
    lines = [
        HEADER_BANNER,
        "",
        "#pragma once",
        "",
        "namespace uinfer::thresholds {",
    ]
    for entry in entries:
        lines.append("")
        for comment in entry.comments:
            lines.append(f"// {comment}" if comment else "//")
        lines.append(entry.cpp_line())
    lines += ["", "}  // namespace uinfer::thresholds", ""]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the header is up to date instead of writing it",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="path to thresholds.py (default: %(default)s)",
    )
    parser.add_argument(
        "--header",
        type=Path,
        default=DEFAULT_HEADER,
        help="path to the generated header (default: %(default)s)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rendered = render(extract(args.source.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        print(f"gen_thresholds: {exc}", file=sys.stderr)
        return 1

    if not args.check:
        args.header.parent.mkdir(parents=True, exist_ok=True)
        args.header.write_text(rendered, encoding="utf-8")
        print(f"gen_thresholds: wrote {args.header}")
        return 0

    try:
        current = args.header.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"gen_thresholds: {exc}", file=sys.stderr)
        return 1

    if current == rendered:
        print("thresholds.h up to date")
        return 0

    print(f"gen_thresholds: {args.header} is stale; regenerate with:")
    print("  uv run --project python python scripts/gen_thresholds.py")
    sys.stdout.writelines(
        difflib.unified_diff(
            current.splitlines(keepends=True),
            rendered.splitlines(keepends=True),
            fromfile=str(args.header),
            tofile="regenerated thresholds.h",
        )
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
