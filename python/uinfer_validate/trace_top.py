"""Self-time summary for profiler captures of uinfer.

Two input formats are supported:

``--format xctrace``
    The XML exported by ``xcrun xctrace export --xpath
    '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]'``.
    Each row is one sample; the deepest frame of its backtrace carries the
    self time of the sample.

``--format sample``
    The text written by ``sample <pid> <seconds> -file <path>``; the "Sort by
    top of stack" section lists self samples per symbol.

The output is a plain text file with the ``--top`` symbols (default 15) that
have the most self time, one per line, as ``<percent>%  <self>  <symbol>``.
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Sequence


def _text(element: ET.Element | None) -> str:
    if element is None or element.text is None:
        return ""
    return element.text.strip()


def _symbol(frame: ET.Element) -> str:
    """Human-readable symbol of one xctrace frame."""
    name = frame.get("name")
    if name:
        return name
    symbol = frame.find("symbol")
    if symbol is not None and _text(symbol):
        return _text(symbol)
    address = frame.get("addr")
    if address:
        return address
    return "<unknown>"


def _resolve_frame(frame: ET.Element, definitions: dict[str, ET.Element]) -> ET.Element:
    """Follows a ``<frame ref="..."/>`` to the element that defines it."""
    if frame.get("name") is not None or frame.get("addr") is not None:
        return frame
    reference = frame.get("ref")
    if reference is not None and reference in definitions:
        return definitions[reference]
    return frame


def parse_xctrace(text: str) -> tuple[Counter[str], float]:
    """Returns (self samples per symbol, total weight).

    Rows from the exported ``time-profile`` table hold a ``tagged-backtrace``
    whose *first* frame is the innermost one (where the sample landed); the
    self time of a sample is the weight of the row, which may be written out
    on one row and referenced by later rows. Frames may also be referenced by
    id, so frame definitions are collected first.
    """
    root = ET.fromstring(text)
    text_by_id: dict[str, str] = {}
    frames_by_id: dict[str, ET.Element] = {}
    for element in root.iter():
        identifier = element.get("id")
        if identifier is None:
            continue
        if element.tag == "frame":
            frames_by_id[identifier] = element
        if element.text is not None and element.text.strip():
            text_by_id[identifier] = element.text.strip()

    weights: Counter[str] = Counter()
    total = 0.0
    for row in root.iter("row"):
        backtrace = row.find("tagged-backtrace")
        if backtrace is None:
            backtrace = row.find("backtrace")
        if backtrace is None:
            continue
        frames = backtrace.findall("frame")
        if not frames:
            continue
        weight_element = row.find("weight")
        weight = 1.0
        if weight_element is not None:
            text_value = _text(weight_element)
            if text_value:
                weight = float(text_value)
            elif weight_element.get("ref") in text_by_id:
                weight = float(text_by_id[weight_element.get("ref")])
        weights[_symbol(_resolve_frame(frames[0], frames_by_id))] += weight
        total += weight
    return weights, total


# "Sort by top of stack, same collapsed (when >= 5)" followed by lines like
#       bm_gemv  (in uinfer_micro_bench)   1000
# (the sample count is the trailing number).
_SAMPLE_LINE = re.compile(r"^\s*(?P<symbol>.+?)\s+(?P<count>\d+)\s*$")


def parse_sample(text: str) -> tuple[Counter[str], float]:
    """Returns (self samples per symbol, total samples) from `sample` output."""
    markers = ("Sort by top of stack",)
    start = -1
    for marker in markers:
        start = text.find(marker)
        if start != -1:
            break
    if start == -1:
        raise ValueError("no 'Sort by top of stack' section in sample output")
    weights: Counter[str] = Counter()
    total = 0.0
    for line in text[start:].splitlines()[1:]:
        if not line.strip():
            continue
        if not line.startswith((" ", "\t")):
            # A new top-level section ends the listing.
            break
        match = _SAMPLE_LINE.match(line)
        if match is None:
            continue
        count = float(match.group("count"))
        symbol = match.group("symbol")
        weights[symbol] += count
        total += count
    return weights, total


def render_top(weights: Counter[str], total: float, top: int) -> str:
    if total <= 0.0:
        raise ValueError("no samples to summarize")
    lines = []
    for symbol, count in weights.most_common(top):
        lines.append(f"{100.0 * count / total:6.2f}%  {count:>8.0f}  {symbol}")
    return "\n".join(lines) + "\n"


def summarize(text: str, fmt: str, top: int) -> str:
    if fmt == "xctrace":
        weights, total = parse_xctrace(text)
    elif fmt == "sample":
        weights, total = parse_sample(text)
    else:
        raise ValueError(f"unknown format: {fmt}")
    return render_top(weights, total, top)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=("xctrace", "sample"), default="xctrace")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args(argv)

    summary = summarize(args.input.read_text(encoding="utf-8", errors="replace"), args.format,
                        args.top)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(summary, encoding="utf-8")
    print(summary, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
