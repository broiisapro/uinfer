"""Generate the committed I/O fixtures for the safetensors loader and BF16 conversion.

Outputs (``tests/fixtures/io/`` by default):

- ``good.safetensors``: written with the Python ``safetensors`` library; F32,
  F16, BF16 and I8 tensors, including 0-d and 1-element tensors, plus an
  ``__metadata__`` object.
- One corruption file per rejected input, hand-serialized from fixed bytes so
  each file is invalid for exactly one documented reason: ``holes``,
  ``hole_before_first``, ``overlap``, ``bad_size``, ``offset_past_eof``,
  ``huge_header``, ``header_past_eof``, ``malformed_json``, ``unknown_dtype``.
- ``bf16_all.npy``: uint32 ``[65536]`` produced by NumPy; entry ``i`` is the
  f32 bit pattern that BF16 bit pattern ``i`` must convert to (``i << 16``).
- ``numpy_f32.npy`` / ``numpy_f32_v2.npy`` / ``numpy_fortran.npy`` /
  ``numpy_f64.npy`` / ``numpy_be_f32.npy``: NumPy-written ``.npy`` variants
  for the reader tests.

``cpp_written_f32.npy`` is produced by the engine's ``write_npy_f32`` (see
``tests/io/npy_test.cpp``, which pins the committed bytes); this generator
does not write it and ``--check`` ignores it.

Run with ``--check`` to regenerate into a temporary directory and compare
byte-for-byte with the committed fixtures.
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "io"

# One entry only: the Rust serializer emits __metadata__ keys in hash order,
# which is not reproducible across runs.
GOOD_METADATA = {"producer": "io_fixtures.py"}

# (name, dtype, shape, values); shapes include one 0-d and one 1-element tensor.
TENSOR_SPECS = (
    ("matrix.bf16", torch.bfloat16, (2, 3), [1.5, -2.25, 0.0, 3.0, 1024.0, -0.5]),
    ("matrix.f32", torch.float32, (2, 2), [1.0, -2.0, 3.5, 4.25]),
    ("matrix.i8", torch.int8, (2, 2), [-128, -1, 0, 127]),
    ("one.f16", torch.float16, (1,), [0.25]),
    ("scalar.f32", torch.float32, (), 1.5),
    ("scalar.i8", torch.int8, (), -1),
    ("vector.f16", torch.float16, (4,), [0.5, -0.25, 2.0, -4.0]),
)


# Produced by the C++ writer and pinned byte-for-byte by tests/io/npy_test.cpp;
# the Python generator does not write it and --check ignores it.
CPP_WRITTEN_FILES = ("cpp_written_f32.npy",)


def good_tensors() -> dict[str, torch.Tensor]:
    """The tensors of ``good.safetensors``, sorted by name for determinism."""
    tensors = {
        name: torch.tensor(values, dtype=dtype).reshape(shape)
        for name, dtype, shape, values in TENSOR_SPECS
    }
    return dict(sorted(tensors.items()))


def _entry(dtype: str, shape: list[int], offsets: list[int]) -> dict:
    return {"dtype": dtype, "shape": shape, "data_offsets": offsets}


def _write_raw(path: Path, header: dict, data: bytes) -> None:
    """Write a file with a compact JSON header (padded like safetensors)."""
    payload = json.dumps(header, separators=(",", ":")).encode("utf-8")
    padding = (-(8 + len(payload))) % 8
    path.write_bytes(struct.pack("<Q", len(payload)) + payload + b" " * padding + data)


def corruptions() -> dict[str, tuple[dict, bytes]]:
    """(header, data section) for every corruption file, keyed by file name."""
    two_valid = {
        "a.f32": _entry("F32", [2], [0, 8]),
        "b.f32": _entry("F32", [2], [8, 16]),
    }
    return {
        # 8-byte hole between the two tensors.
        "holes.safetensors": (
            {"a.f32": _entry("F32", [2], [0, 8]), "b.f32": _entry("F32", [2], [16, 24])},
            bytes(range(24)),
        ),
        # First tensor starts at 8, leaving a hole before it.
        "hole_before_first.safetensors": (
            {"a.f32": _entry("F32", [2], [8, 16]), "b.f32": _entry("F32", [1], [16, 20])},
            bytes(range(20)),
        ),
        # Ranges [0, 8) and [4, 12) overlap.
        "overlap.safetensors": (
            {"a.f32": _entry("F32", [2], [0, 8]), "b.f32": _entry("F32", [2], [4, 12])},
            bytes(range(12)),
        ),
        # b.f32 is shape [2] (8 bytes) but its offsets span 9 bytes.
        "bad_size.safetensors": (
            {"a.f32": _entry("F32", [2], [0, 8]), "b.f32": _entry("F32", [2], [8, 17])},
            bytes(range(17)),
        ),
        # b.f32 ends at 16 while the data section is only 12 bytes.
        "offset_past_eof.safetensors": (two_valid, bytes(range(12))),
        # Only F64 is unknown; F32 is the only accepted f64-free spelling.
        "unknown_dtype.safetensors": ({"a.f64": _entry("F64", [1], [0, 8])}, bytes(range(8))),
    }


def _write_huge_header(path: Path) -> None:
    payload = json.dumps({"a.f32": _entry("F32", [1], [0, 4])}, separators=(",", ":")).encode(
        "utf-8"
    )
    padding = (-(8 + len(payload))) % 8
    path.write_bytes(
        struct.pack("<Q", 100 * 1024 * 1024 + 1) + payload + b" " * padding + bytes(4)
    )


def _write_header_past_eof(path: Path) -> None:
    payload = json.dumps({"a.f32": _entry("F32", [1], [0, 4])}, separators=(",", ":")).encode(
        "utf-8"
    )
    path.write_bytes(struct.pack("<Q", 4096) + payload + bytes(4))


def _write_malformed_json(path: Path) -> None:
    payload = b'{"a.f32": '
    path.write_bytes(struct.pack("<Q", len(payload)) + payload)


def numpy_f32_array() -> np.ndarray:
    """Exactly representable f32 values readable by both engines."""
    return np.array([[1.5, -2.0, 3.25], [0.0, 0.5, -8.0]], dtype="<f4")


def generate(out_dir: Path) -> None:
    """Write every fixture into ``out_dir`` (created if needed)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_file(good_tensors(), str(out_dir / "good.safetensors"), metadata=GOOD_METADATA)

    for name, (header, data) in corruptions().items():
        _write_raw(out_dir / name, header, data)
    _write_huge_header(out_dir / "huge_header.safetensors")
    _write_header_past_eof(out_dir / "header_past_eof.safetensors")
    _write_malformed_json(out_dir / "malformed_json.safetensors")

    table = np.arange(65536, dtype=np.uint32) << 16
    np.save(out_dir / "bf16_all.npy", table.astype("<u4"))

    numpy_f32 = numpy_f32_array()
    np.save(out_dir / "numpy_f32.npy", numpy_f32)
    with open(out_dir / "numpy_f32_v2.npy", "wb") as stream:
        np.lib.format.write_array(stream, numpy_f32, version=(2, 0))
    np.save(out_dir / "numpy_fortran.npy", np.asfortranarray(numpy_f32))
    np.save(out_dir / "numpy_f64.npy", numpy_f32.astype("<f8"))
    np.save(out_dir / "numpy_be_f32.npy", numpy_f32.astype(">f4"))


def compare_directories(
    expected: Path, actual: Path, ignore: tuple[str, ...] = CPP_WRITTEN_FILES
) -> list[str]:
    """Return one line per missing, extra or differing file (relative paths)."""
    expected = Path(expected)
    actual = Path(actual)
    ignored = set(ignore)
    expected_files = {
        path.relative_to(expected).as_posix()
        for path in expected.rglob("*")
        if path.is_file()
    } - ignored
    actual_files = {
        path.relative_to(actual).as_posix() for path in actual.rglob("*") if path.is_file()
    } - ignored
    differences = [f"missing: {name}" for name in sorted(expected_files - actual_files)]
    differences += [f"extra: {name}" for name in sorted(actual_files - expected_files)]
    for name in sorted(expected_files & actual_files):
        if (expected / name).read_bytes() != (actual / name).read_bytes():
            differences.append(f"differs: {name}")
    return differences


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
        print(f"io_fixtures: wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "io"
        generate(regenerated)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"io fixtures at {args.out} are stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("io fixtures up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
