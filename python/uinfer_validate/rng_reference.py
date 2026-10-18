"""Reference stream for :class:`uinfer::Rng` (SplitMix64 + xoshiro256**).

This module reimplements, in Python, the exact two algorithms that
``src/runtime/rng.cpp`` uses, so the JSON fixture it produces is an
independent cross-check of the C++ bit stream on every platform.

``next_double`` is ``(next_u64() >> 11) * 2**-53``: a fresh generator's
double stream is therefore fully determined by its u64 stream.

Run ``python python/uinfer_validate/rng_reference.py`` to rewrite
``tests/fixtures/runtime/rng_reference.json``; ``--check`` verifies the
committed fixture instead of writing it. The C++ test ``Rng.MatchesReferenceSequence``
reads the fixture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

MASK64 = (1 << 64) - 1
SPLITMIX_GOLDEN = 0x9E3779B97F4A7C15
XOSHIRO_STATE_WORDS = 4
FIXTURE_COUNT = 1000
FIXTURE_SEEDS = (0, 1, 42, (1 << 63) + 5)
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "runtime" / "rng_reference.json"
)


def _rotl(value: int, count: int) -> int:
    return ((value << count) | (value >> (64 - count))) & MASK64


def _split_mix64(state: int) -> tuple[int, int]:
    state = (state + SPLITMIX_GOLDEN) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, z ^ (z >> 31)


class Rng:
    """Exact port of the xoshiro256** generator seeded through SplitMix64."""

    def __init__(self, seed: int) -> None:
        state = seed & MASK64
        words = []
        for _ in range(XOSHIRO_STATE_WORDS):
            state, word = _split_mix64(state)
            words.append(word)
        self.state = words

    def next_u64(self) -> int:
        state = self.state
        result = (_rotl((state[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (state[1] << 17) & MASK64
        state[2] ^= state[0]
        state[3] ^= state[1]
        state[1] ^= state[2]
        state[0] ^= state[3]
        state[2] ^= t
        state[3] = _rotl(state[3], 45)
        return result

    def next_double(self) -> float:
        return (self.next_u64() >> 11) * (2.0**-53)


def collect_stream(seed: int, count: int) -> dict[str, object]:
    """First ``count`` u64 outputs and the first ``count`` doubles for ``seed``."""
    words = Rng(seed)
    doubles = Rng(seed)
    return {
        "seed": str(seed),
        "u64": [words.next_u64() for _ in range(count)],
        "doubles": [doubles.next_double() for _ in range(count)],
    }


def build_fixture(seeds: Iterable[int] = FIXTURE_SEEDS, count: int = FIXTURE_COUNT) -> dict:
    """The whole fixture document; deterministic for given seeds and count."""
    return {
        "note": (
            "Reference streams for uinfer::Rng (SplitMix64 + xoshiro256**), produced by "
            "python/uinfer_validate/rng_reference.py. Seeds are decimal strings because "
            "2^63 + 5 does not round-trip through a JSON number."
        ),
        "count": count,
        "sequences": [collect_stream(seed, count) for seed in seeds],
    }


def render(fixture: dict) -> str:
    return json.dumps(fixture, indent=2) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the output file is up to date instead of writing it",
    )
    args = parser.parse_args(argv)

    text = render(build_fixture())
    if args.check:
        try:
            current = args.output.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"missing: {args.output}")
            return 1
        if current != text:
            print(f"differs: {args.output}")
            return 1
        print(f"{args.output} up to date")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
