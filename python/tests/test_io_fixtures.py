"""Reproducibility and schema tests for the committed I/O fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from uinfer_validate import io_fixtures

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "io"

CORRUPTION_FILES = (
    "holes.safetensors",
    "hole_before_first.safetensors",
    "overlap.safetensors",
    "bad_size.safetensors",
    "offset_past_eof.safetensors",
    "huge_header.safetensors",
    "header_past_eof.safetensors",
    "malformed_json.safetensors",
    "unknown_dtype.safetensors",
)

# Matches tests/io/npy_test.cpp: i * 0.25 - 1.5, reshaped [3, 4].
CANONICAL_F32 = (
    np.arange(12, dtype=np.float32) * np.float32(0.25) - np.float32(1.5)
).reshape(3, 4)


def test_fixtures_regenerate_byte_identically(tmp_path):
    regenerated = tmp_path / "io"
    io_fixtures.generate(regenerated)
    assert io_fixtures.compare_directories(FIXTURES, regenerated) == []


def test_good_file_contains_every_supported_dtype():
    tensors = load_file(str(FIXTURES / "good.safetensors"))
    assert set(tensors) == {name for name, *_ in io_fixtures.TENSOR_SPECS}
    assert tensors["matrix.f32"].dtype == torch.float32
    assert tensors["matrix.i8"].dtype == torch.int8
    assert tensors["matrix.bf16"].dtype == torch.bfloat16
    assert tensors["one.f16"].dtype == torch.float16
    assert tuple(tensors["scalar.f32"].shape) == ()
    assert tuple(tensors["scalar.i8"].shape) == ()
    assert tuple(tensors["one.f16"].shape) == (1,)
    assert tuple(tensors["matrix.bf16"].shape) == (2, 3)


def test_good_file_metadata_is_reproducible():
    with open(FIXTURES / "good.safetensors", "rb") as stream:
        payload = stream.read()
    assert io_fixtures.GOOD_METADATA["producer"].encode() in payload
    assert b'"__metadata__"' in payload


def test_corruption_files_exist_and_differ_from_good():
    good = (FIXTURES / "good.safetensors").read_bytes()
    for name in CORRUPTION_FILES:
        data = (FIXTURES / name).read_bytes()
        assert data, name
        assert data != good, name


def test_bf16_table_is_the_exact_bit_shift():
    table = np.load(FIXTURES / "bf16_all.npy")
    assert table.dtype == np.uint32
    assert table.shape == (65536,)
    assert np.array_equal(table, np.arange(65536, dtype=np.uint32) << 16)


def test_cpp_written_npy_loads_with_numpy():
    array = np.load(FIXTURES / "cpp_written_f32.npy")
    assert array.dtype == np.float32
    assert array.shape == (3, 4)
    assert np.array_equal(array, CANONICAL_F32)


def test_numpy_written_npy_variants_are_loadable():
    expected = io_fixtures.numpy_f32_array()
    assert np.array_equal(np.load(FIXTURES / "numpy_f32.npy"), expected)
    assert np.array_equal(np.load(FIXTURES / "numpy_f32_v2.npy"), expected)
    fortran = np.load(FIXTURES / "numpy_fortran.npy")
    assert fortran.flags.f_contiguous
    assert np.array_equal(fortran, expected)
    assert np.load(FIXTURES / "numpy_f64.npy").dtype == np.float64
