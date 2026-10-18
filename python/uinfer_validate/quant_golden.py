"""Generate the committed int8 quantization fixtures.

``tests/fixtures/quant/`` holds, for each case, ``w_<case>.npy`` (float32 input
matrix), ``q_<case>.npy`` (int8 expected codes) and ``scale_<case>.npy``
(float32 expected per-output-row scales). The expected values are computed in
NumPy float32 with the exact operation order ``quantize_rows_q8`` uses:
per-row ``max(abs(w))``, ``scale = max / 127``, the division form
``q = round_half_away(w / scale)`` clamped to [-127, 127], all-zero row keeps
scale 0 and q 0.

Cases:

- ``mixed``: rows whose magnitudes differ by 10^4, an all-zero row, negative
  extremes, and a row whose ratios are exact halves (scale is a power of two).
- ``random``: deterministic PCG64(1234) normal matrix with odd dimensions.

Run with ``--check`` to regenerate into a temporary directory and compare
byte-for-byte with the committed fixtures.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from uinfer_validate.io_fixtures import compare_directories

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "quant"

RANDOM_SEED = 1234
RANDOM_SHAPE = (200, 37)


def reference_q8(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The NumPy reference for symmetric per-output-row int8 quantization.

    Mirrors ``quantize_rows_q8`` exactly: same f32 max, same f32 division by
    127, the division form for the ratio, half-away-from-zero rounding and the
    [-127, 127] clamp. All-zero rows get scale 0 and q 0.
    """
    w = np.asarray(weights, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError("weights must be a 2-d array")
    max_abs = np.max(np.abs(w), axis=1).astype(np.float32)
    scale = (max_abs / np.float32(127.0)).astype(np.float32)
    safe_scale = np.where(scale == 0, np.float32(1.0), scale).astype(np.float32)
    ratio = (w / safe_scale[:, None]).astype(np.float32)
    magnitude = np.floor(np.abs(ratio) + np.float32(0.5)).astype(np.float32)
    q = np.copysign(magnitude, ratio).astype(np.int16)
    q = np.clip(q, -127, 127).astype(np.int8)
    q[scale == 0, :] = 0
    return q, scale


def mixed_matrix() -> np.ndarray:
    """A 7x8 matrix covering every documented corner case."""
    step = np.float32(1.0 / 256.0)  # 2^-8
    return np.array(
        [
            # Large magnitudes (10^4 apart from row 1).
            [10000.0, -10000.0, 5000.0, 2500.0, 1.0, -1.0, 0.5, 0.25],
            # Small magnitudes.
            [1.0, -1.0, 0.5, 0.25, 0.125, -0.5, 2.0, 0.001],
            # All-zero row.
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # Negative extremes.
            [-10000.0, -5000.0, -2500.0, -1.0, -0.5, -0.25, -125.0, -127.0],
            # Ratios are exact halves: max 127 * 2^-8 makes scale 2^-8.
            [
                127.0 * step,
                0.5 * step,
                1.5 * step,
                2.5 * step,
                -0.5 * step,
                -1.5 * step,
                -2.5 * step,
                1.25 * step,
            ],
            # Tiny values that quantize to zero in a row with a bigger max.
            [1e-8, -1e-8, 1e-6, -1e-6, 1e-4, -1e-4, 1.0, -1.0],
            # Mixed signs and decreasing magnitudes.
            [8.0, -4.0, 2.0, -1.0, 0.5, -0.25, 0.125, -0.0625],
        ],
        dtype=np.float32,
    )


def random_matrix() -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    return rng.normal(0.0, 1.0, RANDOM_SHAPE).astype(np.float32)


def cases() -> dict[str, np.ndarray]:
    return {"mixed": mixed_matrix(), "random": random_matrix()}


def generate(out_dir: Path) -> None:
    """Write every fixture into ``out_dir`` (created if needed)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, weights in cases().items():
        q, scale = reference_q8(weights)
        np.save(out_dir / f"w_{name}.npy", weights.astype("<f4"))
        np.save(out_dir / f"q_{name}.npy", q)
        np.save(out_dir / f"scale_{name}.npy", scale.astype("<f4"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help="fixture directory (default: %(default)s)"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare byte-for-byte",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.check:
        generate(args.out)
        print(f"quant_golden: wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "quant"
        generate(regenerated)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"quant fixtures at {args.out} are stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("quant fixtures up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
