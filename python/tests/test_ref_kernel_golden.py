"""Tests for the NumPy reference-kernel goldens and their generator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from uinfer_validate import ref_kernel_golden as golden

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_PATH = REPO_ROOT / "python" / "uinfer_validate" / "ref_kernel_golden.py"
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "kernels"


def load(name: str) -> np.ndarray:
    array = np.load(FIXTURE / f"{name}.npy")
    assert array.dtype == np.float32, name
    return array


def test_check_passes_on_the_committed_goldens():
    result = subprocess.run(
        [sys.executable, str(GENERATOR_PATH), "--check"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "up to date" in result.stdout


def test_regeneration_is_byte_identical(tmp_path: Path):
    golden.generate(tmp_path)
    differences = golden.compare_directories(FIXTURE, tmp_path)
    assert differences == []


def test_check_detects_a_stale_fixture(tmp_path: Path):
    stale = tmp_path / "kernels"
    golden.generate(stale)
    (stale / "gemv_m5_k37_y.npy").write_bytes(b"not the golden")
    result = subprocess.run(
        [sys.executable, str(GENERATOR_PATH), "--check", "--out", str(stale)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "differs: gemv_m5_k37_y.npy" in result.stdout


def test_required_shapes_are_present():
    assert load("gemv_m5_k37_w").shape == (5, 37)
    assert load("gemv_m33_k100_w").shape == (33, 100)
    assert load("gemv_m1_k1_x").shape == (1,)
    assert load("gemm_n4_m33_k100_y").shape == (4, 33)
    assert load("gemm_n5_m1_k1_y").shape == (5, 1)
    assert load("q8gemv_m17_k64_q").shape == (17, 64)
    assert load("q8gemm_n2_m5_k37_y").shape == (2, 5)


def test_all_goldens_are_float32_and_finite():
    files = sorted(FIXTURE.glob("*.npy"))
    assert len(files) >= 100
    for path in files:
        array = np.load(path)
        assert array.dtype == np.float32, path.name
        assert np.isfinite(array).all(), path.name


def test_gemv_and_gemm_match_an_independent_float64_reference():
    for m, k in golden.GEMV_SHAPES:
        prefix = f"gemv_m{m}_k{k}"
        w = load(f"{prefix}_w").astype(np.float64)
        x = load(f"{prefix}_x").astype(np.float64)
        bias = load(f"{prefix}_bias").astype(np.float64)
        expected = w @ x + bias
        np.testing.assert_allclose(load(f"{prefix}_y"), expected, rtol=0, atol=1e-6)
    for n, m, k in golden.GEMM_SHAPES:
        prefix = f"gemm_n{n}_m{m}_k{k}"
        x = load(f"{prefix}_x").astype(np.float64)
        w = load(f"{prefix}_w").astype(np.float64)
        bias = load(f"{prefix}_bias").astype(np.float64)
        expected = x @ w.T + bias
        np.testing.assert_allclose(load(f"{prefix}_y"), expected, rtol=0, atol=1e-6)


def test_q8_goldens_use_per_row_scales():
    for m, k in golden.GEMV_SHAPES:
        prefix = f"q8gemv_m{m}_k{k}"
        q = load(f"{prefix}_q")
        scale = load(f"{prefix}_scale")
        x = load(f"{prefix}_x").astype(np.float64)
        bias = load(f"{prefix}_bias").astype(np.float64)
        assert q.shape == (m, k) and scale.shape == (m,)
        assert np.all(q == np.round(q))
        assert q.min() >= -127 and q.max() <= 127
        assert np.all(np.abs(q).max(axis=1) == 127)
        dequant = q.astype(np.float64) * scale.astype(np.float64)[:, None]
        np.testing.assert_allclose(load(f"{prefix}_y"), dequant @ x + bias, rtol=0, atol=1e-6)


def test_rmsnorm_goldens_cover_large_and_zero_inputs():
    large = load("rmsnorm_large_n64_x")
    assert np.abs(large).max() >= 9.9e3
    expected_large = golden.rmsnorm_reference(
        large, load("rmsnorm_large_n64_w"), float(load("rmsnorm_large_n64_eps")[0])
    )
    np.testing.assert_array_equal(load("rmsnorm_large_n64_y"), expected_large)
    assert np.isfinite(load("rmsnorm_large_n64_y")).all()

    zero_out = load("rmsnorm_zero_n37_y")
    assert np.all(zero_out == 0.0)


def test_softmax_goldens_are_distributions_including_the_large_case():
    for label, n in (("normal", 37), ("large", 64), ("uniform", 16)):
        x = load(f"softmax_{label}_n{n}_x")
        y = load(f"softmax_{label}_n{n}_y")
        assert np.isfinite(y).all()
        assert abs(float(y.sum()) - 1.0) < 1e-6
        np.testing.assert_array_equal(y, golden.softmax_reference(x))
    assert np.abs(load("softmax_large_n64_x")).max() >= 9.9e3


def test_rope_goldens_are_non_interleaved_and_position_zero_is_identity():
    for pos in golden.ROPE_POSITIONS:
        prefix = f"rope_pos{pos}"
        v = load(f"{prefix}_in").astype(np.float64)
        cos = load(f"{prefix}_cos").astype(np.float64)
        sin = load(f"{prefix}_sin").astype(np.float64)
        out = load(f"{prefix}_out").astype(np.float64)
        half = golden.ROPE_HEAD_DIM // 2
        expected = np.empty_like(v)
        expected[:, :half] = v[:, :half] * cos - v[:, half:] * sin
        expected[:, half:] = v[:, half:] * cos + v[:, :half] * sin
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-6)
        if pos == 0:
            np.testing.assert_array_equal(out, v)


def test_rope_table_rows_match_the_angle_formula():
    positions = load("rope_table_pos")
    cos = load("rope_table_cos")
    sin = load("rope_table_sin")
    assert positions.tolist() == list(golden.TABLE_POSITIONS)
    assert cos.shape == sin.shape == (len(golden.TABLE_POSITIONS), golden.ROPE_HEAD_DIM // 2)
    inv_freq = golden.rope_frequencies(golden.ROPE_HEAD_DIM, golden.ROPE_THETA)
    for row, pos in enumerate(golden.TABLE_POSITIONS):
        np.testing.assert_allclose(cos[row], np.cos(pos * inv_freq), rtol=0, atol=1e-7)
        np.testing.assert_allclose(sin[row], np.sin(pos * inv_freq), rtol=0, atol=1e-7)
