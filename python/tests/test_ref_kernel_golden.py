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


def load_int(name: str) -> np.ndarray:
    array = load(name)
    integers = array.astype(np.int64)
    np.testing.assert_array_equal(integers, array)
    return integers


def expand_groups(scale: np.ndarray, group: int) -> np.ndarray:
    return np.repeat(scale.astype(np.float64), group, axis=1)


def unpack_q4(packed: np.ndarray) -> np.ndarray:
    codes = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.int64)
    codes[:, 0::2] = packed % 16 - 8
    codes[:, 1::2] = packed // 16 - 8
    return codes


def f16_value(bits: int) -> float:
    exponent, fraction = (bits >> 10) & 31, bits & 1023
    assert bits < 0x7C00, "int4 scales are finite and not negative"
    return fraction * 2.0**-24 if exponent == 0 else (1024 + fraction) * 2.0 ** (exponent - 25)


def bf16_value(bits: int) -> float:
    exponent, fraction = (bits >> 7) & 255, bits & 127
    if exponent > 0:
        fraction, exponent = fraction + 128, exponent - 1
    magnitude = fraction * 2.0 ** (exponent - 133)
    return -magnitude if bits >> 15 else magnitude


def assert_sums_match(prefix: str, weights: np.ndarray) -> None:
    """Checks y against float64, within the size of the f32 rounding errors."""
    x = np.atleast_2d(load(f"{prefix}_x")).astype(np.float64)
    y = np.atleast_2d(load(f"{prefix}_y"))
    size = np.abs(x) @ np.abs(weights).T
    limit = weights.shape[1] * 2.0**-24 * (size + 1.0)
    assert y.shape == size.shape
    assert np.all(np.abs(y - (x @ weights.T + load(f"{prefix}_bias"))) <= limit)


def test_act_quantization_rounds_ties_away_from_zero():
    x, q = load("quantact_ties_n54_x"), load_int("quantact_ties_n54_q")
    assert load("quantact_ties_n54_scale")[0] == 1.0
    codes = dict(zip(x.tolist(), q.tolist(), strict=True))
    assert [codes[v] for v in (0.5, 1.5, 2.5, 126.5)] == [1, 2, 3, 127]
    assert [codes[-v] for v in (0.5, 1.5, 2.5, 126.5)] == [-1, -2, -3, -127]
    below_half = float(np.nextafter(np.float32(0.5), np.float32(0.0)))
    assert codes[below_half] == codes[-below_half] == 0
    # Half-to-even rounding gives other codes on the same input.
    assert np.any(np.rint(x) != q)


def test_act_quantization_goldens_need_a_division():
    x, q = load("quantact_division_n25_x"), load_int("quantact_division_n25_q")
    scale = load("quantact_division_n25_scale")[0]
    assert scale == np.abs(x).max() / np.float32(127.0)
    np.testing.assert_array_equal(golden.quantize_act_reference(x)[0], q)
    assert np.count_nonzero(golden.quantize_act_with_reciprocal(x) != q) == 24


def test_act_quantization_edge_cases():
    assert not load("quantact_zero_n18_x").any() and not load("quantact_zero_n18_q").any()
    assert load("quantact_zero_n18_scale")[0] == 0.0
    assert load("quantact_underflow_n5_x").any()
    assert not load("quantact_underflow_n5_q").any()
    assert load("quantact_underflow_n5_scale")[0] == 0.0
    clamp_x, clamp_scale = load("quantact_clamp_n7_x"), load("quantact_clamp_n7_scale")[0]
    assert (clamp_x / clamp_scale)[:2].tolist() == [190.0, -190.0]
    assert load_int("quantact_clamp_n7_q").tolist() == [127, -127, 127, -127, 127, -1, 0]


def test_q8_dot_goldens_match_exact_integer_sums():
    names = [f"q8dot_m{m}_k{k}" for m, k in golden.Q8DOT_GEMV_SHAPES]
    names += [f"q8dotgemm_n{n}_m{m}_k{k}" for n, m, k in golden.Q8DOT_GEMM_SHAPES]
    for prefix in names:
        q, xq = load_int(f"{prefix}_q"), np.atleast_2d(load_int(f"{prefix}_xq"))
        assert np.abs(q).max() <= 127 and np.abs(xq).max() <= 127
        factors = np.outer(load(f"{prefix}_xscale"), load(f"{prefix}_scale").astype(np.float64))
        expected = factors * (xq @ q.T) + load(f"{prefix}_bias")
        y = np.atleast_2d(load(f"{prefix}_y"))
        np.testing.assert_allclose(y, expected, rtol=1e-6, atol=1e-6)


def test_q8_dot_large_sums_do_not_fit_in_a_float():
    m, k = golden.Q8DOT_LARGE_SUM_SHAPE
    prefix = f"q8dot_large_m{m}_k{k}"
    sums = load_int(f"{prefix}_q") @ load_int(f"{prefix}_xq")
    assert np.all(np.abs(sums) > 2**24) and np.all(sums % 2 == 1)
    np.testing.assert_array_equal(load(f"{prefix}_y"), sums.astype(np.float32))


def test_grouped_goldens_match_float64():
    shapes = [(f"g{g}_m{m}_k{k}", "", g) for m, k, g in golden.GROUP_GEMV_SHAPES]
    shapes += [(f"g{g}_n{n}_m{m}_k{k}", "gemm", g) for n, m, k, g in golden.GROUP_GEMM_SHAPES]
    assert {group for _, _, group in shapes} == {32, 64, 128}
    f16_value_of = np.vectorize(f16_value)
    for shape, kind, group in shapes:
        q8 = f"q8g{kind}_{shape}"
        scale = load(f"{q8}_scale")
        assert scale.max() / scale.min() > 8.0
        assert_sums_match(q8, load_int(f"{q8}_q") * expand_groups(scale, group))

        q4 = f"q4{kind}_{shape}"
        codes = unpack_q4(load_int(f"{q4}_q"))
        assert codes.shape[0] % 2 == 1, "the row count has to be odd"
        assert codes.min() == -8 and codes.max() == 7
        scale_bits = load_int(f"{q4}_scale")
        assert np.any((scale_bits > 0) & (scale_bits < 0x0400)), "no subnormal scale"
        assert_sums_match(q4, codes * expand_groups(f16_value_of(scale_bits), group))


def test_bf16_goldens_match_float64():
    names = [f"bf16_m{m}_k{k}" for m, k in golden.BF16_GEMV_SHAPES]
    names += [f"bf16gemm_n{n}_m{m}_k{k}" for n, m, k in golden.BF16_GEMM_SHAPES]
    for prefix in names:
        assert_sums_match(prefix, np.vectorize(bf16_value)(load_int(f"{prefix}_w")))


def test_order_goldens_depend_on_the_order_of_accumulation():
    group = golden.ORDER_GROUP
    for kind in ("", "gemm"):
        q8, q4, bf16 = (f"{name}{kind}_order" for name in ("q8g", "q4", "bf16"))
        q4_scale = np.vectorize(f16_value)(load_int(f"{q4}_scale"))
        cases = {
            q8: load_int(f"{q8}_q") * expand_groups(load(f"{q8}_scale"), group),
            q4: unpack_q4(load_int(f"{q4}_q")) * expand_groups(q4_scale, group),
            bf16: np.vectorize(bf16_value)(load_int(f"{bf16}_w")),
        }
        for prefix, weights in cases.items():
            assert_sums_match(prefix, weights)
            x = np.atleast_2d(load(f"{prefix}_x")).astype(np.float64)
            y, bias = np.atleast_2d(load(f"{prefix}_y")), load(f"{prefix}_bias")
            terms = weights[None, :, :] * x[:, None, :]
            np.testing.assert_array_equal(terms.astype(np.float32), terms)
            ordered = np.cumsum(terms.astype(np.float32), axis=2, dtype=np.float32)[..., -1]
            np.testing.assert_array_equal(ordered + bias, y)
            backwards = np.cumsum(terms[..., ::-1].astype(np.float32), axis=2, dtype=np.float32)
            assert np.any(backwards[..., -1] + bias != y), prefix
            wide = (terms.sum(axis=2) + bias).astype(np.float32)
            assert np.any(wide != y), prefix
            starts = np.broadcast_to(bias[None, :, None], (*y.shape, 1))
            bias_first = np.concatenate([starts, terms], axis=2).astype(np.float32)
            bias_first = np.cumsum(bias_first, axis=2, dtype=np.float32)[..., -1]
            assert np.any(bias_first != y), prefix


def test_rmsnorm_quant_goldens_chain_the_two_steps():
    for label in ("normal_n37", "smallx_n16", "large_n50", "zero_n17", "ties_n54"):
        prefix = f"rmsquant_{label}"
        x, w = load(f"{prefix}_x").astype(np.float64), load(f"{prefix}_w").astype(np.float64)
        eps = float(load(f"{prefix}_eps")[0])
        normed = x / np.sqrt(np.mean(x * x) + eps) * w
        scale = np.abs(normed).max() / 127.0
        np.testing.assert_allclose(load(f"{prefix}_scale")[0], scale, rtol=1e-6)
        q = load_int(f"{prefix}_q")
        assert np.abs(q).max() <= 127
        if scale > 0.0:
            assert np.all(np.abs(normed / scale - q) <= 0.5 + 1e-4)
        else:
            assert not q.any()
    # eps is most of the denominator here, and the ties are as exact as above.
    assert np.mean(load("rmsquant_smallx_n16_x") ** 2) < 1e-6
    ties = load("rmsquant_ties_n54_x") * load("rmsquant_ties_n54_w") / 2.0
    np.testing.assert_array_equal(
        load_int("rmsquant_ties_n54_q"), golden.quantize_act_reference(ties)[0]
    )
