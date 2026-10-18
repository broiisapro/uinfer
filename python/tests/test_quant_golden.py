"""Reproducibility and reference tests for the committed int8 fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from uinfer_validate import quant_golden

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "quant"
CASES = ("mixed", "random")


def test_fixtures_regenerate_byte_identically(tmp_path):
    regenerated = tmp_path / "quant"
    quant_golden.generate(regenerated)
    assert quant_golden.compare_directories(FIXTURES, regenerated) == []


def test_expected_files_match_the_reference():
    for name in CASES:
        w = np.load(FIXTURES / f"w_{name}.npy")
        q = np.load(FIXTURES / f"q_{name}.npy")
        scale = np.load(FIXTURES / f"scale_{name}.npy")
        expected_q, expected_scale = quant_golden.reference_q8(w)
        assert w.dtype == np.float32
        assert q.dtype == np.int8
        assert scale.dtype == np.float32
        assert np.array_equal(q, expected_q)
        assert np.array_equal(scale, expected_scale)


def test_scale_is_max_abs_over_127_in_float32():
    for name in CASES:
        w = np.load(FIXTURES / f"w_{name}.npy").astype(np.float32)
        scale = np.load(FIXTURES / f"scale_{name}.npy")
        max_abs = np.max(np.abs(w), axis=1).astype(np.float32)
        assert np.array_equal(scale, (max_abs / np.float32(127.0)).astype(np.float32))


def test_mixed_case_covers_the_documented_corners():
    w = np.load(FIXTURES / "w_mixed.npy")
    q = np.load(FIXTURES / "q_mixed.npy")
    scale = np.load(FIXTURES / "scale_mixed.npy")

    # Rows differing by 10^4 in magnitude and negative extremes.
    row_max = np.max(np.abs(w), axis=1)
    assert row_max.max() / row_max[row_max > 0].min() >= 1e4
    assert (w <= -10000.0).any()
    assert q.min() == -127 and q.max() == 127

    # An all-zero row: scale 0, codes 0.
    zero_rows = np.all(w == 0, axis=1)
    assert zero_rows.any()
    assert np.all(scale[zero_rows] == 0)
    assert np.all(q[zero_rows] == 0)

    # The tie row: exact .5 ratios rounded half away from zero (row 4).
    ratio = w[4] / scale[4]
    assert np.array_equal(
        ratio, np.array([127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1.25], dtype=np.float32)
    )
    assert np.array_equal(q[4], np.array([127, 1, 2, 3, -1, -2, -3, 1], dtype=np.int8))
