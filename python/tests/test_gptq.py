"""Tests for the int4 quantizers, using small random data and no downloads."""

from __future__ import annotations

import copy
import hashlib
import weakref
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from uinfer_validate import gptq

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCERPT = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"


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


def slow_gptq(weight: torch.Tensor, hessian: torch.Tensor, group: int) -> tuple:
    """GPTQ from its definition: after each column, the best correction of the
    remaining columns uses a fresh inverse of the remaining Hessian."""
    w = weight.double().clone()
    cols = w.shape[1]
    h = hessian + 0.01 * hessian.diagonal().mean() * torch.eye(cols, dtype=torch.float64)
    codes = torch.zeros(w.shape, dtype=torch.int8)
    scales = torch.zeros(w.shape[0], cols // group, dtype=torch.float16)
    for j in range(cols):
        if j % group == 0:
            largest = w[:, j : j + group].float().abs().amax(dim=1)
            scales[:, j // group] = (largest / 7.0).half()
        step = scales[:, j // group].float()
        code = gptq.round_half_away(w[:, j].float() / step).clamp(-8, 7)
        codes[:, j] = code.to(torch.int8)
        inverse = torch.linalg.inv(h[j:, j:])
        error = w[:, j] - code.double() * step.double()
        w[:, j:] -= torch.outer(error / inverse[0, 0], inverse[0])
    return codes, scales


def test_gptq_matches_the_slow_definition():
    weight = random_weight(6, 96, seed=3)
    hessian = hessian_of(correlated_inputs(300, 96, seed=3))
    result = gptq.quantize_gptq(weight, hessian, 32)
    codes, scales = slow_gptq(weight, hessian, 32)
    assert torch.equal(result.codes, codes)
    assert torch.equal(result.scales, scales)
    # The later groups take their scale from corrected weights, not the originals.
    original = gptq.quantize_rtn(weight, 32).scales
    assert torch.equal(result.scales[:, 0], original[:, 0])
    assert not torch.equal(result.scales[:, 1:], original[:, 1:])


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
def test_identity_hessian_reduces_to_rtn(group):
    weight = random_weight(16, 256, seed=4)
    result = gptq.quantize_gptq(weight, torch.eye(256), group)
    rounded = gptq.quantize_rtn(weight, group)
    assert torch.equal(result.codes, rounded.codes)
    assert torch.equal(result.scales, rounded.scales)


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


def test_driver_quantizes_every_linear_and_the_embedding():
    model = tiny_model()
    biases = {k: v.clone() for k, v in model.state_dict().items() if "bias" in k or "norm" in k}
    embedding = model.model.embed_tokens.weight.detach().clone()
    result = gptq.quantize_model(model, token_ids(6, 32, seed=14), group=32, batch_size=4)

    expected = {f"model.layers.{i}.{name}.weight" for i in range(3) for name in LINEARS}
    assert set(result.errors) == expected
    assert set(result.matrices) == expected | {"model.embed_tokens.weight"}
    # The embedding has no calibration step.
    rounded = gptq.quantize_rtn(embedding, 32)
    assert torch.equal(result.matrices["model.embed_tokens.weight"].codes, rounded.codes)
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
            expected = gptq.quantize_gptq(linear.weight.detach(), seen.hessian(), 32)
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
                parameter.copy_(gptq.quantize_rtn(parameter, 32).dequantize())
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
    expected = gptq.quantize_rtn(head, 32)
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
