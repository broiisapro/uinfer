"""Tests for the int4 quantizers, using small random data and no downloads."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from uinfer_validate import gptq


def random_weight(rows: int, cols: int, seed: int) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(rng.normal(0.0, 0.1, (rows, cols)).astype(np.float32))


def numpy_rtn(weight: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    """Element-by-element round-to-nearest, written like the C++ loops."""
    rows, cols = weight.shape
    codes = np.zeros((rows, cols), dtype=np.int8)
    scales = np.zeros(rows * (cols // group), dtype=np.float16)
    for r in range(rows):
        for g in range(cols // group):
            block = weight[r, g * group : (g + 1) * group]
            scale = np.float16(np.max(np.abs(block)) / np.float32(7.0))
            scales[r * (cols // group) + g] = scale
            if scale == 0:
                continue
            for k, value in enumerate(block):
                ratio = np.float32(value) / np.float32(scale)
                whole = np.trunc(ratio)
                if abs(ratio - whole) >= 0.5:
                    whole += np.sign(ratio)
                codes[r, g * group + k] = min(max(int(whole), -8), 7)
    return codes, scales


# Rounding and round-to-nearest quantization.


def test_rounding_is_half_away_from_zero():
    values = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.4, -0.6, 0.0])
    expected = torch.tensor([1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 0.0, -1.0, 0.0])
    assert torch.equal(gptq.round_half_away(values), expected)


def test_rounding_just_below_a_half_matches_std_round():
    # Adding 0.5 in float32 would carry this value up to 1.0; std::round gives 0.
    below = torch.tensor(np.nextafter(np.float32(0.5), np.float32(0.0)))
    assert gptq.round_half_away(below).item() == 0.0
    assert gptq.round_half_away(-below).item() == 0.0


@pytest.mark.parametrize("group", [32, 64, 128])
def test_rtn_matches_the_scalar_reference(group):
    weight = random_weight(5, 256, seed=group)
    result = gptq.quantize_rtn(weight, group)
    codes, scales = numpy_rtn(weight.numpy(), group)
    assert result.codes.dtype == torch.int8
    assert result.scales.dtype == torch.float16
    assert np.array_equal(result.codes.numpy(), codes)
    assert np.array_equal(result.scales.numpy().reshape(-1), scales)


def test_rtn_uses_the_rounded_scale():
    # 1/7 is not a float16 value. The second weight is 2.5001 steps of the
    # stored scale (0.14282227) and rounds to 3; it is 2.4995 steps of the exact
    # float32 scale and would round to 2.
    weight = torch.zeros(1, 32)
    weight[0, 0] = 1.0
    weight[0, 1] = 0.35707
    result = gptq.quantize_rtn(weight, 32)
    assert result.scales[0, 0].item() == pytest.approx(0.14282227, abs=1e-8)
    assert result.codes[0, :2].tolist() == [7, 3]


def test_codes_stay_in_range_when_the_scale_underflows():
    # The scale is close to the smallest float16 subnormal, so rounding it moves
    # the ratio far from 7 and the codes have to be limited.
    weight = torch.zeros(1, 32)
    weight[0, 0], weight[0, 1] = 5.8e-7, -5.8e-7
    result = gptq.quantize_rtn(weight, 32)
    assert result.scales[0, 0].item() > 0
    assert result.codes[0, :2].tolist() == [7, -8]


def test_scales_are_ordered_by_row_then_group():
    # Every group has its own power of two, so a swapped order cannot pass.
    rows, groups, group = 2, 3, 32
    weight = torch.zeros(rows, groups * group)
    for r in range(rows):
        for g in range(groups):
            weight[r, g * group + 1] = 7.0 * 8.0 ** (r * groups + g)
    result = gptq.quantize_rtn(weight, group)
    assert result.scales.shape == (rows, groups)
    assert result.scales.reshape(-1).tolist() == [1.0, 8.0, 64.0, 512.0, 4096.0, 32768.0]
    assert torch.equal(result.dequantize(), weight)


def test_zero_group_has_zero_scale_and_codes():
    weight = random_weight(3, 64, seed=1)
    weight[1, 32:] = 0.0
    result = gptq.quantize_rtn(weight, 32)
    assert result.scales[1, 1].item() == 0.0
    assert not result.codes[1, 32:].any()
    assert result.codes[1, :32].any()
    assert torch.isfinite(result.dequantize()).all()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_rtn_rejects_non_finite_weights(bad):
    weight = random_weight(2, 32, seed=2)
    weight[1, 3] = bad
    with pytest.raises(ValueError, match="weight.*non-finite"):
        gptq.quantize_rtn(weight, 32)


def test_rtn_rejects_a_scale_that_overflows_float16():
    with pytest.raises(ValueError, match="float16"):
        gptq.quantize_rtn(torch.full((1, 32), 1e6), 32)


@pytest.mark.parametrize("shape,group", [((2, 48), 32), ((2, 64), 16), ((64,), 32)])
def test_rtn_rejects_unsupported_layouts(shape, group):
    with pytest.raises(ValueError):
        gptq.quantize_rtn(torch.zeros(shape), group)


# Packing.


def test_packing_puts_the_even_column_in_the_low_half():
    # Half-bytes are code + 8: -8 -> 0, 7 -> F, 0 -> 8, 1 -> 9, -1 -> 7, 2 -> A.
    codes = torch.tensor([[-8, 7, 0, 1], [-1, 2, 7, -8]], dtype=torch.int8)
    packed = gptq.pack_int4(codes)
    assert packed.dtype == torch.uint8
    assert packed.tolist() == [[0xF0, 0x98], [0xA7, 0x0F]]


def test_packing_round_trips_every_pair():
    values = torch.arange(-8, 8, dtype=torch.int8)
    codes = torch.cartesian_prod(values, values).reshape(8, 64)
    assert torch.equal(gptq.unpack_int4(gptq.pack_int4(codes)), codes)


def test_packing_rejects_bad_codes():
    with pytest.raises(ValueError, match="even"):
        gptq.pack_int4(torch.zeros(2, 3, dtype=torch.int8))
    with pytest.raises(ValueError, match="-8"):
        gptq.pack_int4(torch.tensor([[8, 0]], dtype=torch.int8))
