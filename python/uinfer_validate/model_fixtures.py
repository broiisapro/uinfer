"""Produce the loader error fixtures from the committed tiny Qwen2 checkpoint.

The C++ loader tests need corrupted copies of a real safetensors file. Two
directories are written under ``tests/fixtures/model/``:

- ``missing-tensor/``: the tiny model without
  ``model.layers.1.mlp.up_proj.weight``.
- ``unexpected-tensor/``: the tiny model plus an extra
  ``model.layers.0.extra.weight`` tensor.

Each directory also contains a copy of the tiny fixture's ``config.json``.
The outputs are deterministic; ``--check`` regenerates them into a temporary
directory and compares the result byte-for-byte with the committed fixtures.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "model"

REMOVED_TENSOR = "model.layers.1.mlp.up_proj.weight"
EXTRA_TENSOR = "model.layers.0.extra.weight"
EXTRA_SHAPE = (64, 64)


def _source_tensors() -> dict[str, torch.Tensor]:
    tensors = load_file(str(SOURCE / "model.safetensors"))
    if REMOVED_TENSOR not in tensors:
        raise RuntimeError(f"source fixture does not contain {REMOVED_TENSOR}")
    if EXTRA_TENSOR in tensors:
        raise RuntimeError(f"source fixture already contains {EXTRA_TENSOR}")
    return tensors


def _write_fixture(directory: Path, tensors: dict[str, torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: tensors[name].contiguous() for name in sorted(tensors)},
        str(directory / "model.safetensors"),
        metadata={"format": "pt"},
    )
    (directory / "config.json").write_bytes((SOURCE / "config.json").read_bytes())


def generate(out_dir: Path) -> None:
    """Write both corrupted fixtures below ``out_dir``."""
    out_dir = Path(out_dir)
    tensors = _source_tensors()

    missing = dict(tensors)
    del missing[REMOVED_TENSOR]
    _write_fixture(out_dir / "missing-tensor", missing)

    unexpected = dict(tensors)
    values = torch.arange(EXTRA_SHAPE[0] * EXTRA_SHAPE[1], dtype=torch.float32)
    unexpected[EXTRA_TENSOR] = values.reshape(EXTRA_SHAPE).to(torch.bfloat16)
    _write_fixture(out_dir / "unexpected-tensor", unexpected)


def compare_directories(expected: Path, actual: Path) -> list[str]:
    """Return one line per missing, extra or differing file (relative paths)."""
    expected = Path(expected)
    actual = Path(actual)
    expected_files = {
        path.relative_to(expected).as_posix()
        for path in expected.rglob("*")
        if path.is_file()
    }
    actual_files = {
        path.relative_to(actual).as_posix()
        for path in actual.rglob("*")
        if path.is_file()
    }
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
        print(f"model_fixtures: wrote {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "model"
        generate(regenerated)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"model fixtures at {args.out} are stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("model fixtures up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
