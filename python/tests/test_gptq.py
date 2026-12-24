"""Tests for the int4 quantizers, using small random data and no downloads."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import struct
import weakref
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import Qwen2Config, Qwen2ForCausalLM

from uinfer_validate import gptq
from uinfer_validate.quant_golden import reference_q8

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCERPT = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"
TINY_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tiny-qwen2"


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


# Hessian accumulation and GPTQ.


def correlated_inputs(samples: int, width: int, seed: int) -> torch.Tensor:
    """Inputs driven by a few shared directions of uneven strength, plus noise."""
    rng = np.random.Generator(np.random.PCG64(1000 + seed))
    factors = width // 4
    strength = np.geomspace(3.0, 0.1, factors)
    mixing = rng.normal(size=(factors, width)) * strength[:, None]
    x = rng.normal(size=(samples, factors)) @ mixing + 0.1 * rng.normal(size=(samples, width))
    return torch.from_numpy(x.astype(np.float32))


def hessian_of(x: torch.Tensor) -> torch.Tensor:
    x = x.double()
    return 2.0 * x.T @ x / x.shape[0]


def output_error(weight: torch.Tensor, result: gptq.Q4Matrix, x: torch.Tensor) -> float:
    """||(W - Q) X|| in float64."""
    delta = weight.double() - result.dequantize().double()
    return torch.linalg.norm(delta @ x.double().T).item()


def slow_scale(values: np.ndarray, importance: np.ndarray) -> np.float16:
    """The best of 31 scales from max/7 down to 0.4 times that, one at a time."""
    best, least = None, None
    for step in range(31):
        factor = np.float32(1.0 - 0.02 * step)
        scale = np.float16(np.float32(np.abs(values).max()) / np.float32(7.0) * factor)
        ratio = values / np.float32(scale)
        codes = np.clip(np.sign(ratio) * np.floor(np.abs(ratio) + 0.5), -8, 7)
        error = float((importance * (values - codes * np.float32(scale)).astype(np.float64) ** 2).sum())
        if least is None or error < least * (1 - 1e-6):
            best, least = scale, error
    return best


def slow_gptq(weight: torch.Tensor, hessian: torch.Tensor, group: int) -> tuple:
    """GPTQ from its definition: the most important column first; after each one,
    the best correction of the rest uses a fresh inverse of their Hessian."""
    w = weight.double().clone()
    rows, cols = w.shape
    importance = hessian.diagonal()
    scales = torch.zeros(rows, cols // group, dtype=torch.float16)
    for row in range(rows):
        for g in range(cols // group):
            part = slice(g * group, (g + 1) * group)
            scales[row, g] = float(slow_scale(weight[row, part].numpy(), importance[part].numpy()))
    h = hessian + 0.01 * importance.mean() * torch.eye(cols, dtype=torch.float64)
    codes = torch.zeros(w.shape, dtype=torch.int8)
    left = sorted(range(cols), key=lambda j: -importance[j].item())
    while left:
        j = left[0]
        step = scales[:, j // group].float()
        code = gptq.round_half_away(w[:, j].float() / step).clamp(-8, 7)
        codes[:, j] = code.to(torch.int8)
        inverse = torch.linalg.inv(h[left][:, left])
        error = w[:, j] - code.double() * step.double()
        w[:, left] -= torch.outer(error / inverse[0, 0], inverse[0])
        left = left[1:]
    return codes, scales


def test_gptq_matches_the_slow_definition():
    weight = random_weight(6, 96, seed=3)
    hessian = hessian_of(correlated_inputs(300, 96, seed=3))
    result = gptq.quantize_gptq(weight, hessian, 32)
    codes, scales = slow_gptq(weight, hessian, 32)
    assert torch.equal(result.codes, codes)
    assert torch.equal(result.scales, scales)
    # The search must have had something to find, and the order must matter here.
    assert (result.scales < gptq.quantize_rtn(weight, 32).scales).any()
    assert not torch.equal(hessian.diagonal().argsort(descending=True), torch.arange(96))


def test_scale_search_trades_one_large_weight_for_the_others():
    weight = torch.full((1, 32), 0.1)
    weight[0, 3] = 1.0
    even = torch.ones(32)
    scale = gptq.search_scales(weight, 32, even)
    assert scale.item() < 1.0 / 7.0
    # When the large weight is the one that counts, it keeps its exact scale.
    even[3] = 1e6
    kept = gptq.search_scales(weight, 32, even)
    assert abs(7 * kept.item() - 1.0) < abs(7 * scale.item() - 1.0)


def test_scale_search_never_does_worse_than_the_largest_weight():
    weight = random_weight(64, 256, seed=21)
    importance = torch.rand(256, generator=torch.Generator().manual_seed(21))

    def loss(scales: torch.Tensor) -> torch.Tensor:
        blocks = weight.reshape(64, 2, 128)
        step = scales.float().unsqueeze(-1)
        codes = gptq.round_half_away(blocks / step).clamp(-8, 7)
        return ((blocks - codes * step) ** 2 * importance.reshape(2, 128)).sum(dim=-1)

    searched = loss(gptq.search_scales(weight, 128, importance))
    largest = loss(gptq.quantize_rtn(weight, 128).scales)
    assert (searched <= largest).all()
    assert searched.sum() < 0.95 * largest.sum()


@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("seed", range(5))
def test_gptq_beats_rtn_on_correlated_inputs(group, seed):
    weight = random_weight(48, 256, seed=seed)
    x = correlated_inputs(1024, 256, seed=seed)
    calibrated = gptq.quantize_gptq(weight, hessian_of(x), group)
    rounded = gptq.quantize_rtn(weight, group)
    ratio = output_error(weight, calibrated, x) / output_error(weight, rounded, x)
    print(f"group={group} seed={seed} gptq/rtn={ratio:.4f}")
    assert ratio < 0.5


@pytest.mark.parametrize("group", [32, 128])
def test_identity_hessian_reduces_to_rounding(group):
    weight = random_weight(16, 256, seed=4)
    result = gptq.quantize_gptq(weight, torch.eye(256), group)
    scales = gptq.search_scales(weight, group, torch.ones(256))
    assert torch.equal(result.scales, scales)
    step = scales.float().repeat_interleave(group, dim=1)
    codes = gptq.round_half_away(weight / step).clamp(-8, 7)
    assert torch.equal(result.codes, codes.to(torch.int8))


def test_gptq_leaves_its_arguments_alone():
    weight = random_weight(4, 64, seed=5)
    hessian = hessian_of(correlated_inputs(128, 64, seed=5))
    hessian[7, :] = hessian[:, 7] = 0.0
    before = weight.clone(), hessian.clone()
    gptq.quantize_gptq(weight, hessian, 32)
    assert torch.equal(weight, before[0])
    assert torch.equal(hessian, before[1])


def test_damping_adds_one_percent_of_the_mean_diagonal():
    hessian = torch.diag(torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float64))
    hessian[0, 1] = hessian[1, 0] = 0.5
    factor = gptq.inverse_factor(hessian, percdamp=0.01)
    expected = torch.linalg.inv(hessian + 0.04 * torch.eye(4, dtype=torch.float64))
    assert torch.equal(factor, factor.triu())
    torch.testing.assert_close(factor.T @ factor, expected, rtol=1e-12, atol=1e-15)


def test_damping_makes_a_rank_deficient_hessian_usable():
    # Fewer samples than columns: the Hessian has no inverse without damping.
    weight = random_weight(8, 128, seed=6)
    x = correlated_inputs(20, 128, seed=6)
    result = gptq.quantize_gptq(weight, hessian_of(x), 32)
    rounded = gptq.quantize_rtn(weight, 32)
    assert output_error(weight, result, x) < output_error(weight, rounded, x)
    # Exactly singular in floating point too, so the factorization must refuse.
    with pytest.raises(ValueError, match="positive definite"):
        gptq.quantize_gptq(weight, torch.ones(128, 128), 32, percdamp=0.0)


def test_dead_columns_are_zeroed_and_do_not_disturb_the_rest():
    dead = [0, 5, 40, 63]
    alive = [j for j in range(64) if j not in dead]
    x = correlated_inputs(256, 64, seed=7)
    x[:, dead] = 0.0
    weight = random_weight(8, 64, seed=7)
    # A dead weight larger than all others must not stretch its group's scale.
    weight[:, 5] = 100.0
    result = gptq.quantize_gptq(weight, hessian_of(x), 32)
    assert not result.codes[:, dead].any()
    assert result.codes[:, alive].any(dim=0).all()

    zeroed = weight.clone()
    zeroed[:, dead] = 0.0
    same = gptq.quantize_gptq(zeroed, hessian_of(x), 32)
    assert torch.equal(result.codes, same.codes)
    assert torch.equal(result.scales, same.scales)


def test_all_dead_columns_are_an_error():
    with pytest.raises(ValueError, match="no active input"):
        gptq.quantize_gptq(random_weight(2, 32, seed=8), torch.zeros(32, 32), 32)


def test_gptq_keeps_zero_groups_at_zero():
    weight = random_weight(4, 96, seed=9)
    weight[2] = 0.0
    result = gptq.quantize_gptq(weight, hessian_of(correlated_inputs(200, 96, seed=9)), 32)
    assert not result.codes[2].any()
    assert not result.scales[2].any()
    assert result.codes[1].any()
    assert torch.isfinite(result.dequantize()).all()


def damped(hessian: torch.Tensor) -> torch.Tensor:
    damp = 0.01 * hessian.diagonal().mean()
    return hessian + damp * torch.eye(len(hessian), dtype=torch.float64)


def row_errors(weight: torch.Tensor, matrix: gptq.Q4Matrix, h: torch.Tensor) -> torch.Tensor:
    delta = weight.double() - matrix.dequantize().double()
    return ((delta @ h) * delta).sum(dim=1)


@pytest.mark.parametrize("group", [32, 128])
@pytest.mark.parametrize("seed", range(3))
def test_refining_lowers_the_error_of_gptq(group, seed):
    weight = random_weight(48, 256, seed=seed)
    hessian = hessian_of(correlated_inputs(1024, 256, seed=seed))
    start = gptq.quantize_gptq(weight, hessian, group)
    result = gptq.refine(weight, hessian, start)
    before, after = (row_errors(weight, m, damped(hessian)) for m in (start, result))
    print(f"group={group} seed={seed} refined/gptq={(after.sum() / before.sum()).item():.4f}")
    assert (after <= before * (1 + 1e-9)).all()
    assert after.sum() < 0.95 * before.sum()
    assert result.codes.min() >= -8 and result.codes.max() <= 7
    assert result.scales.dtype == torch.float16 and (result.scales >= 0).all()


def test_refined_codes_cannot_be_improved_one_at_a_time():
    weight = random_weight(4, 64, seed=22)
    hessian = hessian_of(correlated_inputs(200, 64, seed=22))
    start = gptq.quantize_gptq(weight, hessian, 32)
    result = gptq.refine(weight, hessian, start, rounds=50)
    h = damped(hessian)
    least = row_errors(weight, result, h)
    for column in range(64):
        for change in (-1, 1):
            codes = result.codes.clone()
            codes[:, column] = (codes[:, column] + change).clamp(-8, 7)
            other = row_errors(weight, gptq.Q4Matrix(codes, result.scales, 32), h)
            assert (other >= least * (1 - 1e-9)).all()


def test_refining_finds_the_scales_that_fit_exactly():
    rng = np.random.Generator(np.random.PCG64(23))
    codes = torch.from_numpy(rng.integers(-7, 8, size=(5, 96)).astype(np.int8))
    scales = torch.from_numpy(rng.uniform(0.01, 0.1, size=(5, 3)).astype(np.float16))
    exact = gptq.Q4Matrix(codes, scales, 32)
    hessian = hessian_of(correlated_inputs(300, 96, seed=23))
    start = gptq.Q4Matrix(codes, (scales.float() * 1.03).half(), 32)
    result = gptq.refine(exact.dequantize(), hessian, start)
    assert torch.equal(result.codes, codes)
    assert torch.equal(result.scales, scales)


def test_refining_keeps_dead_columns_and_zero_groups_at_zero():
    dead = [0, 40]
    x = correlated_inputs(256, 96, seed=24)
    x[:, dead] = 0.0
    weight = random_weight(6, 96, seed=24)
    weight[2, 32:64] = 0.0
    before = weight.clone()
    result = gptq.refine(weight, hessian_of(x), gptq.quantize_gptq(weight, hessian_of(x), 32))
    assert not result.codes[:, dead].any()
    assert not result.dequantize()[2, 32:64].any()
    assert torch.isfinite(result.dequantize()).all()
    assert torch.equal(weight, before)


def test_gptq_rejects_bad_input():
    weight = random_weight(2, 32, seed=10)
    hessian = torch.eye(32)
    broken = weight.clone()
    broken[0, 0] = float("nan")
    with pytest.raises(ValueError, match="weight.*non-finite"):
        gptq.quantize_gptq(broken, hessian, 32)
    broken = hessian.clone()
    broken[3, 3] = float("inf")
    with pytest.raises(ValueError, match="Hessian.*non-finite"):
        gptq.quantize_gptq(weight, broken, 32)
    with pytest.raises(ValueError, match="Hessian.*shape"):
        gptq.quantize_gptq(weight, torch.eye(64), 32)


def test_accumulator_equals_the_one_shot_hessian():
    x = correlated_inputs(230, 64, seed=11)
    accumulator = gptq.HessianAccumulator(64)
    accumulator.add(x[:1])
    accumulator.add(x[1:30])
    accumulator.add(x[30:].reshape(4, 50, 64))  # [batch, tokens, features]
    assert accumulator.count == 230
    torch.testing.assert_close(accumulator.hessian(), hessian_of(x), rtol=1e-12, atol=1e-12)


def test_accumulator_rejects_unusable_data():
    accumulator = gptq.HessianAccumulator(8)
    with pytest.raises(ValueError, match="no activations"):
        accumulator.hessian()
    with pytest.raises(ValueError, match="8 features"):
        accumulator.add(torch.zeros(3, 9))
    accumulator.add(torch.full((1, 8), float("nan")))
    with pytest.raises(ValueError, match="non-finite"):
        accumulator.hessian()


# Calibration text and sampling.


def letters(text: str) -> list[int]:
    return [ord(c) for c in text]


def train_like_text(length: int = 4000) -> str:
    rng = np.random.Generator(np.random.PCG64(12))
    return "".join(chr(c) for c in rng.integers(97, 123, length))


def test_sampling_is_seeded_and_cuts_contiguous_windows():
    text = train_like_text()
    first = gptq.sample_sequences(text, letters, nsamples=16, seqlen=50, seed=0)
    assert first.dtype == torch.long
    assert first.shape == (16, 50)
    for row in first.tolist():
        assert "".join(chr(c) for c in row) in text
    assert len({tuple(row) for row in first.tolist()}) == 16
    assert torch.equal(first, gptq.sample_sequences(text, letters, 16, 50, seed=0))
    assert not torch.equal(first, gptq.sample_sequences(text, letters, 16, 50, seed=1))


def test_sampling_can_reach_the_last_token_and_no_further():
    windows = gptq.sample_sequences("abcde", letters, nsamples=3, seqlen=3, seed=0)
    assert sorted("".join(chr(c) for c in row) for row in windows.tolist()) == ["abc", "bcd", "cde"]
    with pytest.raises(ValueError, match="5 tokens"):
        gptq.sample_sequences("abcde", letters, nsamples=4, seqlen=3, seed=0)


def test_calibration_file_can_be_text_or_parquet(tmp_path):
    plain = tmp_path / "wiki.train.raw"
    plain.write_bytes("one\r\n\ntwo é".encode())
    assert gptq.read_calibration_text(plain) == "one\r\n\ntwo é"
    table = tmp_path / "train-00000-of-00001.parquet"
    pq.write_table(pa.table({"text": ["one", "", "two"]}), table)
    assert gptq.read_calibration_text(table) == "one\n\n\n\ntwo"


@pytest.mark.parametrize(
    "name", ["test-00000-of-00001.parquet", "wiki.test.raw", "wikitext2_test_excerpt.txt"]
)
def test_test_split_names_are_refused(tmp_path, name):
    path = tmp_path / name
    path.write_text(train_like_text())
    with pytest.raises(ValueError, match="test split"):
        gptq.read_calibration_text(path)


def test_test_split_is_refused_through_a_link(tmp_path):
    link = tmp_path / "train.txt"
    link.symlink_to(EXCERPT)
    with pytest.raises(ValueError, match="test split"):
        gptq.read_calibration_text(link)


def test_test_split_checksum_is_refused(tmp_path, monkeypatch):
    # The real parquet is not available offline, so a stand-in is pinned instead.
    renamed = tmp_path / "train.txt"
    renamed.write_text(train_like_text())
    lock = tmp_path / "models.lock"
    record = "Salesforce/wikitext|rev|wikitext-2-raw-v1/{}-00000-of-00001.parquet|{}|4000\n"
    digest = hashlib.sha256(renamed.read_bytes()).hexdigest()
    monkeypatch.setattr(gptq, "LOCK_PATH", lock)
    lock.write_text(record.format("train", digest))
    assert gptq.read_calibration_text(renamed) == train_like_text()
    lock.write_text(record.format("test", digest))
    with pytest.raises(ValueError, match="test split"):
        gptq.read_calibration_text(renamed)


@pytest.fixture
def train_split(tmp_path, monkeypatch) -> Path:
    """A stand-in train split, downloaded and pinned like the real one."""
    root = tmp_path / "models"
    path = root / "wikitext" / "wikitext-2-raw-v1" / "train-00000-of-00001.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"text": [train_like_text(), "end"]}), path)
    lock = tmp_path / "models.lock"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    lock.write_text(
        "Salesforce/wikitext|rev|wikitext-2-raw-v1/test-00000-of-00001.parquet|00|1\n"
        f"Salesforce/wikitext|rev|wikitext-2-raw-v1/train-00000-of-00001.parquet|{digest}|{size}\n"
    )
    monkeypatch.setattr(gptq, "LOCK_PATH", lock)
    monkeypatch.setenv("UINFER_MODEL_DIR", str(root))
    return path


def test_train_split_is_found_and_checked(train_split):
    assert gptq.pinned_train_file() == train_split
    train_split.write_bytes(train_split.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        gptq.pinned_train_file()
    train_split.unlink()
    with pytest.raises(ValueError, match="fetch_model.sh --with wikitext-train"):
        gptq.pinned_train_file()


def test_train_split_without_a_lock_record_is_an_error(train_split):
    lines = gptq.LOCK_PATH.read_text().splitlines()
    gptq.LOCK_PATH.write_text(lines[0] + "\n")
    with pytest.raises(ValueError, match="models.lock has no record"):
        gptq.pinned_train_file()


def test_train_split_defaults_to_the_models_folder(train_split, monkeypatch):
    monkeypatch.chdir(train_split.parents[3])
    monkeypatch.setenv("UINFER_MODEL_DIR", "")  # empty counts as unset, as in fetch_model.sh
    assert gptq.pinned_train_file().resolve() == train_split.resolve()
    monkeypatch.delenv("UINFER_MODEL_DIR")
    assert gptq.pinned_train_file().resolve() == train_split.resolve()


def test_the_real_lock_pins_the_test_split():
    assert "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91" in (
        gptq.pinned_test_checksums()
    )


def test_copied_test_text_is_refused_by_content():
    excerpt = EXCERPT.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="test split"):
        gptq.sample_sequences(train_like_text() + excerpt[5000:20000], letters, 2, 10, seed=0)


# The layer-by-layer driver.

LINEARS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def tiny_model(tied: bool = True, layers: int = 3) -> Qwen2ForCausalLM:
    """A random model whose embedding has a few strong directions, like real ones."""
    config = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(config).float().eval()
    rng = np.random.Generator(np.random.PCG64(13))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" not in name:
                values = rng.normal(0.0, 0.1, tuple(parameter.shape))
                parameter.copy_(torch.from_numpy(values))
        embedding = model.model.embed_tokens.weight
        embedding.copy_(correlated_inputs(256, 64, seed=13) * 0.05)
    return model


def token_ids(count: int, length: int, seed: int) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(seed))
    return torch.from_numpy(rng.integers(0, 256, (count, length)))


def logits_of(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(ids, use_cache=False).logits


def refined(weight: torch.Tensor, hessian: torch.Tensor) -> gptq.Q4Matrix:
    """What the driver makes of one matrix."""
    return gptq.refine(weight, hessian, gptq.quantize_gptq(weight, hessian, 32))


def test_driver_quantizes_every_linear_and_the_embedding():
    model = tiny_model()
    biases = {k: v.clone() for k, v in model.state_dict().items() if "bias" in k or "norm" in k}
    embedding = model.model.embed_tokens.weight.detach().clone()
    result = gptq.quantize_model(model, token_ids(6, 32, seed=14), group=32, batch_size=4)

    expected = {f"model.layers.{i}.{name}.weight" for i in range(3) for name in LINEARS}
    assert set(result.errors) == expected
    assert set(result.matrices) == expected | {"model.embed_tokens.weight"}
    # The embedding, also the output head, stays in int8 and has no calibration.
    head = result.matrices["model.embed_tokens.weight"]
    assert isinstance(head, gptq.Q8Matrix)
    assert torch.equal(head.codes, gptq.quantize_q8(embedding).codes)
    # The model now computes with the quantized weights; the rest is untouched.
    state = model.state_dict()
    for name, matrix in result.matrices.items():
        assert torch.equal(state[name], matrix.dequantize())
    for name, before in biases.items():
        assert torch.equal(state[name], before)


def test_each_layer_is_calibrated_behind_quantized_layers():
    original = tiny_model()
    ids = token_ids(6, 32, seed=15)
    result = gptq.quantize_model(copy.deepcopy(original), ids, group=32, batch_size=4)

    # Rebuild every Hessian with ordinary forward passes of a model in which the
    # embedding and the layers before this one are quantized.
    reference = copy.deepcopy(original)
    modules = dict(reference.named_modules())

    def install(name: str) -> None:
        weight = result.matrices[f"{name}.weight"].dequantize()
        modules[name].weight.data.copy_(weight)

    install("model.embed_tokens")
    for index in range(3):
        names = [f"model.layers.{index}.{name}" for name in LINEARS]
        for name in names:
            linear = modules[name]
            seen = gptq.HessianAccumulator(linear.in_features)
            handle = linear.register_forward_pre_hook(lambda _, args, seen=seen: seen.add(args[0]))
            for batch in ids.split(4):
                logits_of(reference, batch)
            handle.remove()
            expected = refined(linear.weight.detach(), seen.hessian())
            assert torch.equal(result.matrices[f"{name}.weight"].codes, expected.codes), name
        for name in names:
            install(name)


def test_driver_beats_rtn_layer_by_layer_and_on_the_logits():
    original = tiny_model()
    calibrated = copy.deepcopy(original)
    result = gptq.quantize_model(calibrated, token_ids(32, 32, seed=16), group=32)
    ratios = {name: gptq_rms / rtn_rms for name, (gptq_rms, rtn_rms) in result.errors.items()}
    print(f"layer gptq/rtn: min={min(ratios.values()):.4f} max={max(ratios.values()):.4f}")
    assert max(ratios.values()) < 0.9

    rounded = copy.deepcopy(original)
    with torch.no_grad():
        for name, parameter in rounded.named_parameters():
            if name in result.matrices:
                # The same int8 embedding on both sides: only the layers differ.
                rounded_matrix = (
                    gptq.quantize_q8(parameter)
                    if name == "model.embed_tokens.weight"
                    else gptq.quantize_rtn(parameter, 32)
                )
                parameter.copy_(rounded_matrix.dequantize())
    unseen = token_ids(16, 32, seed=17)
    exact = logits_of(original, unseen)
    gptq_error = torch.linalg.norm(logits_of(calibrated, unseen) - exact).item()
    rtn_error = torch.linalg.norm(logits_of(rounded, unseen) - exact).item()
    print(f"logits gptq/rtn={gptq_error / rtn_error:.4f}")
    assert gptq_error < 0.9 * rtn_error


def test_driver_holds_the_hessians_of_one_layer_only(monkeypatch):
    alive = weakref.WeakSet()
    most = 0

    class Counted(gptq.HessianAccumulator):
        def __init__(self, *args, **kwargs):
            nonlocal most
            super().__init__(*args, **kwargs)
            alive.add(self)
            most = max(most, len(alive))

    monkeypatch.setattr(gptq, "HessianAccumulator", Counted)
    gptq.quantize_model(tiny_model(), token_ids(2, 16, seed=18), group=32)
    assert most == len(LINEARS)
    assert len(alive) == 0


def test_driver_stores_an_untied_head_in_place_of_the_embedding():
    model = tiny_model(tied=False, layers=1)
    head = model.lm_head.weight.detach().clone()
    result = gptq.quantize_model(model, token_ids(2, 16, seed=19), group=32)
    assert "model.embed_tokens.weight" not in result.matrices
    expected = gptq.quantize_q8(head)
    assert torch.equal(result.matrices["lm_head.weight"].codes, expected.codes)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_driver_runs_on_mps():
    model = tiny_model(layers=1).to("mps")
    result = gptq.quantize_model(model, token_ids(8, 32, seed=20), group=32)
    assert all(matrix.codes.device.type == "cpu" for matrix in result.matrices.values())
    assert all(gptq_rms < rtn_rms for gptq_rms, rtn_rms in result.errors.values())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_an_mps_weight_gives_the_same_codes_as_a_cpu_weight():
    weight = random_weight(16, 64, seed=21)
    hessian = hessian_of(correlated_inputs(256, 64, seed=21))
    on_cpu = gptq.quantize_gptq(weight, hessian, 32)
    on_mps = gptq.quantize_gptq(weight.to("mps"), hessian, 32)
    assert torch.equal(on_cpu.codes, on_mps.codes)
    assert torch.equal(on_cpu.scales, on_mps.scales)


# The .uinfer file, read back by a parser written from the format description.

CONFIG_KEYS = {
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "vocab_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "tie_word_embeddings",
}
ENTRY_KEYS = {
    "name",
    "kind",
    "shape",
    "group",
    "data_offset",
    "data_bytes",
    "scale_offset",
    "scale_bytes",
}


def parse_uinfer(raw: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Check every layout rule and return the header and the float32 tensors."""
    assert raw[:4] == b"UINF"
    version, header_bytes = struct.unpack_from("<II", raw, 4)
    assert version == 1
    header = json.loads(raw[12 : 12 + header_bytes].decode("utf-8"))
    base = 12 + header_bytes
    while base % 64 != 0:
        assert raw[base] == 0, "header padding"
        base += 1

    end = base  # end of the previous block
    tensors = {}

    def block(offset: int, size: int) -> bytes:
        nonlocal end
        assert offset % 64 == 0
        start = base + offset
        assert 0 <= start - end < 64, "blocks follow each other"
        assert raw[end:start] == bytes(start - end), "gap"
        end = start + size
        assert end <= len(raw)
        return raw[start:end]

    for entry in header["tensors"]:
        assert set(entry) == ENTRY_KEYS
        assert entry["name"] not in tensors
        data = block(entry["data_offset"], entry["data_bytes"])
        shape = entry["shape"]
        if entry["kind"] == "f32":
            assert (entry["group"], entry["scale_offset"], entry["scale_bytes"]) == (0, 0, 0)
            assert len(data) == 4 * int(np.prod(shape))
            values = np.frombuffer(data, "<f4").reshape(shape)
        elif entry["kind"] == "q8_row":
            assert (entry["group"], entry["scale_bytes"]) == (0, 4 * shape[0])
            codes = np.frombuffer(data, np.int8).reshape(shape)
            scale = np.frombuffer(block(entry["scale_offset"], entry["scale_bytes"]), "<f4")
            values = codes * scale[:, None]
        else:
            assert entry["kind"] == "q4_group"
            (rows, cols), group = shape, entry["group"]
            assert group in (32, 64, 128) and cols % group == 0
            assert len(data) == rows * (cols // 2)
            assert entry["scale_bytes"] == 2 * rows * (cols // group)
            scale = np.frombuffer(block(entry["scale_offset"], entry["scale_bytes"]), "<f2")
            r, j = np.indices((rows, cols))
            byte = np.frombuffer(data, np.uint8)[r * (cols // 2) + j // 2]
            half = np.where(j % 2 == 0, byte % 16, byte // 16).astype(np.float32)
            values = (half - 8) * scale[r * (cols // group) + j // group].astype(np.float32)
        tensors[entry["name"]] = values
    assert end == len(raw), "the file ends with the last block"
    return header, tensors


def tiny_config() -> dict:
    return json.loads((TINY_FIXTURE / "config.json").read_text(encoding="utf-8"))


def test_uinfer_file_bytes_by_hand(tmp_path):
    # Three rows of 64 columns: scales 1, 2 / 4, 8 / 0, 16, in that order.
    codes = torch.zeros(3, 64, dtype=torch.int8)
    codes[0, 0], codes[0, 1], codes[2, 63] = -8, 7, 1
    scales = torch.tensor([[1.0, 2.0], [4.0, 8.0], [0.0, 16.0]], dtype=torch.float16)
    tensors = {
        "a": torch.arange(5, dtype=torch.float32),
        "b": gptq.Q4Matrix(codes, scales, 32),
        "c": torch.ones(1),
    }
    out = tmp_path / "m.uinfer"
    gptq.write_uinfer(out, tiny_config(), "int4", tensors)
    raw = out.read_bytes()
    header, values = parse_uinfer(raw)

    base = len(raw) - 260
    assert base % 64 == 0
    a, b, c = header["tensors"]
    assert (a["data_offset"], a["data_bytes"]) == (0, 20)
    assert (b["data_offset"], b["data_bytes"]) == (64, 96)
    assert (b["scale_offset"], b["scale_bytes"]) == (192, 12)
    assert (c["data_offset"], c["data_bytes"]) == (256, 4)
    assert raw[base + 64 : base + 66] == b"\xf0\x88"
    assert raw[base + 159] == 0x98
    assert struct.unpack_from("<6e", raw, base + 192) == (1.0, 2.0, 4.0, 8.0, 0.0, 16.0)
    assert np.array_equal(values["b"], tensors["b"].dequantize().numpy())
    assert header["quant"] == "int4"
    assert header["config"] == {key: tiny_config()[key] for key in CONFIG_KEYS}


def test_int8_embedding_bytes_by_hand(tmp_path):
    codes = torch.zeros(2, 64, dtype=torch.int8)
    codes[0, 0], codes[1, 63] = -127, 5
    matrix = gptq.Q8Matrix(codes, torch.tensor([0.5, 2.0]))
    out = tmp_path / "m.uinfer"
    gptq.write_uinfer(out, tiny_config(), "int4", {"model.embed_tokens.weight": matrix})
    raw = out.read_bytes()
    header, values = parse_uinfer(raw)
    (entry,) = header["tensors"]
    assert (entry["kind"], entry["shape"], entry["group"]) == ("q8_row", [2, 64], 0)
    assert (entry["data_bytes"], entry["scale_offset"], entry["scale_bytes"]) == (128, 128, 8)
    base = len(raw) - 136
    assert (raw[base], raw[base + 127]) == (0x81, 5)
    assert struct.unpack_from("<2f", raw, base + 128) == (0.5, 2.0)
    assert np.array_equal(values["model.embed_tokens.weight"], matrix.dequantize().numpy())


def test_int8_rows_match_the_engine_reference():
    weight = random_weight(40, 64, seed=25)
    weight[3] = 0.0
    weight[4, :3] = torch.tensor([127.0, 0.5, -1.5])  # scale 1, exact halves
    result = gptq.quantize_q8(weight)
    codes, scales = reference_q8(weight.numpy())
    assert np.array_equal(result.codes.numpy(), codes)
    assert np.array_equal(result.scales.numpy(), scales)
    assert result.codes[4, :3].tolist() == [127, 1, -2]
    with pytest.raises(ValueError, match="non-finite"):
        gptq.quantize_q8(torch.full((1, 32), float("nan")))


def test_uinfer_writer_rejects_what_the_format_cannot_hold(tmp_path):
    out = tmp_path / "m.uinfer"
    q32 = gptq.quantize_rtn(random_weight(2, 64, seed=22), 32)
    q64 = gptq.quantize_rtn(random_weight(2, 64, seed=22), 64)
    with pytest.raises(ValueError, match="same group"):
        gptq.write_uinfer(out, tiny_config(), "int4", {"a": q32, "b": q64})
    with pytest.raises(ValueError, match="quant"):
        gptq.write_uinfer(out, tiny_config(), "int8", {"a": q32})
    with pytest.raises(ValueError, match="float32"):
        gptq.write_uinfer(out, tiny_config(), "int4", {"a": q32, "b": torch.ones(2).double()})
    config = tiny_config()
    del config["rope_theta"]
    with pytest.raises(ValueError, match="rope_theta"):
        gptq.write_uinfer(out, config, "int4", {"a": q32})
    assert list(tmp_path.iterdir()) == []


def test_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    out = tmp_path / "m.uinfer"
    out.write_bytes(b"old")

    def fail(_codes):
        raise OSError("disk full")

    monkeypatch.setattr(gptq, "pack_int4", fail)
    matrix = gptq.quantize_rtn(random_weight(2, 64, seed=23), 32)
    with pytest.raises(OSError, match="disk full"):
        gptq.write_uinfer(out, tiny_config(), "int4", {"n": torch.ones(3), "a": matrix})
    assert out.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [out]


# The command line.


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """The committed tiny model with a one-letter-per-token tokenizer."""
    directory = tmp_path / "tiny"
    directory.mkdir()
    for name in ("config.json", "model.safetensors"):
        shutil.copy(TINY_FIXTURE / name, directory / name)
    vocab = {chr(97 + i): i for i in range(26)}
    tokenizer = Tokenizer(models.WordLevel({**vocab, "?": 26}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    tokenizer.save(str(directory / "tokenizer.json"))
    # The tiny model is not pinned in models.lock.
    monkeypatch.setattr(gptq, "verify_model", lambda _dir: {"repo": "tiny", "revision": "test"})
    yield directory
    torch.use_deterministic_algorithms(False)


def arguments(model_dir: Path, out: Path, overrides: dict) -> list[str]:
    options = {
        "model": model_dir,
        "calib": "wikitext2-train",
        "nsamples": 8,
        "seqlen": 32,
        "group": 64,
        "out": out,
        **overrides,
    }
    return [part for key, value in options.items() for part in (f"--{key}", str(value))]


def test_main_writes_the_whole_model(model_dir, train_split, tmp_path, capsys):
    out = tmp_path / "model-int4.uinfer"
    out.write_bytes(gptq.UINFER_MAGIC + b"an older file")
    threads = torch.get_num_threads()
    assert gptq.main(arguments(model_dir, out, {})) == 0
    torch.set_num_threads(threads)
    printed = capsys.readouterr().out
    assert str(out) in printed and str(train_split) in printed

    header, tensors = parse_uinfer(out.read_bytes())
    assert header["quant"] == "int4"
    assert set(header["config"]) == CONFIG_KEYS
    originals = {path.stem: np.load(path) for path in (TINY_FIXTURE / "npy").glob("*.npy")}
    assert set(tensors) == set(originals)
    for entry in header["tensors"]:
        name, original = entry["name"], originals[entry["name"]]
        if original.ndim == 1:
            assert entry["kind"] == "f32"
            assert np.array_equal(tensors[name], original)
        else:
            kind = ("q8_row", 0) if "embed" in name or "lm_head" in name else ("q4_group", 64)
            assert (entry["kind"], entry["group"]) == kind
            assert tensors[name].shape == original.shape
            assert np.linalg.norm(tensors[name] - original) < 0.5 * np.linalg.norm(original)


def test_main_exits_2_before_loading_the_model(
    model_dir, train_split, tmp_path, monkeypatch, capsys
):
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("the model was touched before the arguments were checked")

    monkeypatch.setattr(gptq, "verify_model", must_not_run)
    refused = tmp_path / "wiki.test.raw"
    refused.write_text(train_like_text())
    out = tmp_path / "m.uinfer"
    no_tokenizer = tmp_path / "no-tokenizer"
    shutil.copytree(model_dir, no_tokenizer)
    (no_tokenizer / "tokenizer.json").unlink()
    cases = [
        ({"model": tmp_path / "absent"}, "config.json"),
        ({"model": no_tokenizer}, "tokenizer.json"),
        ({"calib-file": tmp_path / "absent.txt"}, "absent.txt"),
        ({"calib-file": refused}, "test split"),
        ({"calib": "wikitext2-test"}, "invalid choice"),
        ({"out": tmp_path / "absent" / "m.uinfer"}, "folder"),
        ({"group": 48}, "invalid choice"),
        ({"group": 128}, "128"),  # the tiny model has 64 columns
        ({"nsamples": 0}, "positive"),
        ({"seqlen": 513}, "512"),
        ({"nsamples": 100000}, "tokens"),
    ]
    for overrides, message in cases:
        with pytest.raises(SystemExit) as stopped:
            gptq.main(arguments(model_dir, out, overrides))
        assert stopped.value.code == 2, overrides
        assert message in capsys.readouterr().err, overrides

    # Without --calib-file, everything about the pinned split is checked too.
    pinned = gptq.LOCK_PATH.read_text()
    gptq.LOCK_PATH.write_text(pinned.splitlines()[0] + "\n")
    with pytest.raises(SystemExit) as stopped:
        gptq.main(arguments(model_dir, out, {}))
    assert stopped.value.code == 2
    assert "models.lock has no record" in capsys.readouterr().err
    assert not out.exists()


def test_only_a_uinfer_file_is_replaced(model_dir, train_split, tmp_path, monkeypatch, capsys):
    class Reached(Exception):
        pass

    def stop(*_args):
        raise Reached

    monkeypatch.setattr(gptq, "verify_model", stop)  # the first step after the checks
    weights = model_dir / "model.safetensors"
    link = tmp_path / "link.uinfer"
    link.symlink_to(weights)
    second_name = tmp_path / "second-name.uinfer"
    second_name.hardlink_to(weights)
    broken_link = tmp_path / "broken.uinfer"
    broken_link.symlink_to(tmp_path / "absent")
    notes = tmp_path / "notes.txt"
    notes.write_text("UIN", encoding="utf-8")
    kept = [weights, model_dir / "config.json", model_dir / "tokenizer.json", notes]
    before = [path.read_bytes() for path in kept]
    for out in (*kept, link, second_name, broken_link, Path(os.devnull)):
        with pytest.raises(SystemExit) as stopped:
            gptq.main(arguments(model_dir, out, {}))
        assert stopped.value.code == 2, out
        assert f"--out is not a .uinfer file, so it is not replaced: {out}" in capsys.readouterr().err
    assert [path.read_bytes() for path in kept] == before
    assert link.is_symlink() and broken_link.is_symlink()

    older = tmp_path / "older.uinfer"
    older.write_bytes(gptq.UINFER_MAGIC + b"older")
    for out in (older, tmp_path / "new.uinfer"):
        with pytest.raises(Reached):
            gptq.main(arguments(model_dir, out, {}))


def test_calib_file_replaces_the_pinned_split(model_dir, train_split, tmp_path, monkeypatch):
    train_split.unlink()
    other = tmp_path / "wiki.train.raw"
    other.write_text(train_like_text())
    seen = []
    monkeypatch.setattr(gptq, "read_calibration_text", lambda path: seen.append(path) or "short")
    with pytest.raises(SystemExit):
        gptq.main(arguments(model_dir, tmp_path / "m.uinfer", {"calib-file": other}))
    assert seen == [other]


@pytest.mark.parametrize(
    "options,message",
    [
        (["--seed", "-1"], "seed must not be negative"),
        (["--nsamples", "0"], "nsamples must be positive"),
        (["--out", "."], "is a folder"),
    ],
)
def test_arguments_that_cannot_work_are_refused_first(tmp_path, monkeypatch, options, message):
    monkeypatch.chdir(tmp_path)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    parser = gptq.build_parser()
    base = ["--model", str(tmp_path), "--out", str(tmp_path / "x.uinfer")]
    with pytest.raises(ValueError, match="config.json lacks"):
        gptq.check_arguments(parser.parse_args(base))
    with pytest.raises(ValueError, match=message):
        gptq.check_arguments(parser.parse_args([*base, *options]))
