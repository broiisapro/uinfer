"""Generate the committed int4 fixtures in ``tests/fixtures/int4/``.

Three kinds of files, all computed without any C++:

- ``nibbles_*``: a hand-written code pattern (every code from -8 to 7, in an
  order that is not symmetric between even and odd columns), packed two codes per
  byte with the **even column in the low half**, one float16 scale per row, and
  the float32 values it stands for. The C++ side only has to unpack it.
- ``<case>_*`` for each quantization case: the float32 input ``w``, and the
  packed codes and scales that round-to-nearest int4 must produce bit for bit.
- ``tiny-qwen2-int4-rtn.uinfer``: the tiny model of ``tests/fixtures/tiny-qwen2``
  as ``uinfer_validate.gptq`` writes it, rounded to nearest in groups of 32. The
  C++ side reads it and must get the matrices its own rounding gives.

Per row and group of columns: ``scale = float16(max(abs(w)) / 7)``, divided in
float32 and rounded to nearest with ties to even; ``s`` is that value back in
float32; ``code = round_half_away(w / s)`` clamped to [-8, 7] and stored as
``code + 8``. When ``s`` is 0 every code is 0.

Packed codes (``.q4.bin``, uint8) and scales (``.f16.bin``, little-endian
uint16) are raw bytes; shapes come from the ``.npy`` file beside them and group
sizes are in the file names.

Run with ``--check`` to regenerate into a temporary directory and compare
byte-for-byte with the committed fixtures.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from uinfer_validate.io_fixtures import compare_directories

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "int4"
TINY_MODEL = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"
TINY_UINFER = "tiny-qwen2-int4-rtn.uinfer"

RANDOM_SEED = 4321


def round_half_away(values: np.ndarray) -> np.ndarray:
    """Round to nearest, halves away from zero, without adding 0.5.

    ``floor(abs(x) + 0.5)`` is wrong in float32 just below a half: the sum itself
    rounds up.
    """
    magnitude = np.abs(values)
    whole = np.trunc(magnitude)
    return np.copysign(whole + (magnitude - whole >= 0.5), values)


def pack(codes: np.ndarray) -> np.ndarray:
    """Pack codes ``[rows, cols]`` in [-8, 7] into bytes ``[rows, cols / 2]``."""
    halves = (np.asarray(codes, dtype=np.int16) + 8).astype(np.uint8)
    if halves.max(initial=0) > 15 or halves.shape[1] % 2 != 0:
        raise ValueError("codes must be in [-8, 7] with an even number of columns")
    return (halves[:, 0::2] | (halves[:, 1::2] << 4)).astype(np.uint8)


def reference_q4(weights: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """Codes ``[rows, cols]`` and float16 scales ``[rows, cols / group]``."""
    w = np.asarray(weights, dtype=np.float32)
    rows, cols = w.shape
    grouped = w.reshape(rows, cols // group, group)
    wide = (np.abs(grouped).max(axis=2) / np.float32(7.0)).astype(np.float32)
    if (wide >= 65520.0).any():
        raise ValueError("a scale does not fit float16")
    scale = wide.astype(np.float16)
    s = scale.astype(np.float32)[:, :, None]
    ratio = np.divide(grouped, s, out=np.zeros_like(grouped), where=s != 0)
    codes = np.clip(round_half_away(ratio), -8, 7).astype(np.int8)
    return codes.reshape(rows, cols), scale


def nibble_pattern() -> tuple[np.ndarray, np.ndarray]:
    """Codes ``[3, 32]`` (one group per row) and their float16 scales ``[3, 1]``."""
    up = np.arange(32) % 16 - 8
    codes = np.stack([up, up[::-1], (np.arange(32) * 5 + 3) % 16 - 8]).astype(np.int8)
    return codes, np.array([[1.0], [0.5], [3.0]], dtype=np.float16)


def cases() -> dict[str, tuple[np.ndarray, int]]:
    """Input matrix and group size per quantization case."""
    rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    # Neighbouring groups and rows differ 10,000 times in size.
    mixed = rng.normal(0.0, 1.0, (5, 96)).astype(np.float32)
    for row in range(5):
        for group in range(3):
            if (row + group) % 2 == 0:
                mixed[row, group * 32 : (group + 1) * 32] *= np.float32(10000.0)
    # One all-zero group, one whose float16 scale rounds to zero, one with a
    # subnormal scale, and one with exact halves (scale 1).
    mixed[0, 32:64] = 0.0
    mixed[1, 0:32] = np.float32(1e-8)
    mixed[2, 32:64] = np.linspace(-1e-5, 1e-5, 32, dtype=np.float32)
    mixed[3, 64:96] = np.resize(
        np.array([7.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -7.0], dtype=np.float32), 32
    )
    return {
        "mixed_g32": (mixed, 32),
        "random_g64": (rng.normal(0.0, 0.05, (7, 128)).astype(np.float32), 64),
        "random_g128": (rng.normal(0.0, 0.05, (3, 384)).astype(np.float32), 128),
    }


def _save(out_dir: Path, name: str, codes: np.ndarray, scale: np.ndarray) -> None:
    (out_dir / f"{name}.q4.bin").write_bytes(pack(codes).tobytes())
    (out_dir / f"{name}.f16.bin").write_bytes(scale.astype("<f2").tobytes())


def write_tiny_uinfer(out: Path) -> None:
    """Write the tiny model with every matrix rounded to nearest int4."""
    from safetensors.torch import load_file

    from uinfer_validate import gptq

    # Sorted, so that the file does not depend on the order of the checkpoint.
    tensors = {
        name: tensor.float()
        for name, tensor in sorted(load_file(TINY_MODEL / "model.safetensors").items())
    }
    gptq.write_uinfer(
        out,
        json.loads((TINY_MODEL / "config.json").read_text(encoding="utf-8")),
        "int4-rtn",
        {
            name: gptq.quantize_rtn(tensor, 32) if tensor.ndim == 2 else tensor
            for name, tensor in tensors.items()
        },
    )


def generate(out_dir: Path) -> None:
    """Write every fixture into ``out_dir`` (created if needed)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codes, scale = nibble_pattern()
    _save(out_dir, "nibbles_g32", codes, scale)
    values = codes.astype(np.float32) * scale.astype(np.float32)
    np.save(out_dir / "nibbles_g32.values.npy", values.astype("<f4"))
    for name, (weights, group) in cases().items():
        codes, scale = reference_q4(weights, group)
        _save(out_dir, name, codes, scale)
        np.save(out_dir / f"{name}.w.npy", weights.astype("<f4"))
    write_tiny_uinfer(out_dir / TINY_UINFER)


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
        print(f"int4_fixtures: wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "int4"
        generate(regenerated)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"int4 fixtures at {args.out} are stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("int4 fixtures up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
