"""Int4 quantization of Qwen2 weights with GPTQ, written from scratch.

This is the producer side of FR-3.1. The numbers match the engine's int4 matrix:

- Codes are symmetric int4, limited to [-8, 7]. Each row is cut into groups of
  32, 64 or 128 columns, and each group has ``scale = max|w| / 7``, stored as
  float16. Weights are divided by the float16 value that is stored, not by the
  exact one. Scales are ordered by row, then by group.
- Rounding is half away from zero, like ``std::round`` in ``src/quant/int8.cpp``.
- Two codes share a byte. The low half holds the even column, and a half-byte
  ``n`` means ``n - 8``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from uinfer_validate.golden_logits import LOCK_PATH, REPO_ROOT, sha256_file
from uinfer_validate.make_wikitext_excerpt import DATASET_REPO, joined_text, read_lock

EXCERPT_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"

GROUP_SIZES = (32, 64, 128)
CODE_MIN = -8
CODE_MAX = 7
PERCDAMP = 0.01

# "test" as a word of a file name: wiki.test.raw, test-00000-of-00001.parquet.
_TEST_NAME_RE = re.compile(r"(?<![a-z])test(?![a-z])", re.IGNORECASE)
# Paragraphs of the excerpt at least this long identify it inside another text.
_FINGERPRINT_CHARS = 200


@dataclass(frozen=True)
class Q4Matrix:
    """An int4 matrix: ``W[r, j] ~ codes[r, j] * scales[r, j // group]``."""

    codes: torch.Tensor  # int8 [rows, cols], one code per element, not packed
    scales: torch.Tensor  # float16 [rows, cols / group]
    group: int

    def dequantize(self) -> torch.Tensor:
        """The float32 weights the engine computes with."""
        rows, cols = self.codes.shape
        blocks = self.codes.reshape(rows, -1, self.group).float()
        return (blocks * self.scales.float().unsqueeze(-1)).reshape(rows, cols)


def round_half_away(values: torch.Tensor) -> torch.Tensor:
    """Round half away from zero, bit-for-bit like ``std::round``.

    ``floor(|x| + 0.5)`` is not the same: in float32 the sum rounds up for the
    largest value below 0.5.
    """
    magnitude = values.abs()
    whole = magnitude.floor()
    return torch.copysign(whole + (magnitude - whole >= 0.5), values)


def _cpu_double_copy(values: torch.Tensor) -> torch.Tensor:
    """A new float64 CPU tensor.

    Moving and widening are separate steps on purpose: doing both in one ``to()``
    reads wrong values from an MPS tensor, because MPS has no float64.
    """
    return values.detach().cpu().to(torch.float64, copy=True)


def _group_scale(block: torch.Tensor) -> torch.Tensor:
    """The float16 scale of each group in float32 ``block [..., group]``."""
    scale = (block.abs().amax(dim=-1) / 7.0).to(torch.float16)
    if not torch.isfinite(scale).all():
        raise ValueError("a group's scale max|w| / 7 does not fit in float16")
    return scale


def _encode(block: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Codes (as float32) of float32 ``block [..., n]`` for float16 ``scale [...]``."""
    step = scale.float().unsqueeze(-1)
    is_zero = step == 0
    ratio = block / step.masked_fill(is_zero, 1.0)
    return round_half_away(ratio).clamp_(CODE_MIN, CODE_MAX).masked_fill_(is_zero, 0.0)


def _check_weight(weight: torch.Tensor, group: int) -> None:
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-d [out, in], got shape {tuple(weight.shape)}")
    if group not in GROUP_SIZES:
        raise ValueError(f"group must be one of {GROUP_SIZES}, got {group}")
    if weight.shape[1] % group != 0:
        raise ValueError(f"{weight.shape[1]} columns do not divide into groups of {group}")
    if not torch.isfinite(weight).all():
        raise ValueError("weight has non-finite values")


def quantize_rtn(weight: torch.Tensor, group: int) -> Q4Matrix:
    """Round every weight of ``[out, in]`` to the nearest code, with no calibration."""
    _check_weight(weight, group)
    rows, cols = weight.shape
    blocks = weight.detach().cpu().float().reshape(rows, cols // group, group)
    scales = _group_scale(blocks)
    codes = _encode(blocks, scales).to(torch.int8).reshape(rows, cols)
    return Q4Matrix(codes, scales, group)


class HessianAccumulator:
    """Collects ``H = 2 X X^T / n`` over batches of one layer's inputs.

    ``n`` counts token positions, so the result does not depend on how the
    activations were cut into batches. The sum is float64 on the CPU and float32
    on MPS, which has no float64.
    """

    def __init__(self, features: int, device: torch.device | str = "cpu") -> None:
        dtype = torch.float32 if torch.device(device).type == "mps" else torch.float64
        self._sum = torch.zeros(features, features, dtype=dtype, device=device)
        self.count = 0

    def add(self, activations: torch.Tensor) -> None:
        """Add inputs of shape ``[..., features]``."""
        features = self._sum.shape[0]
        if activations.shape[-1] != features:
            raise ValueError(
                f"expected activations with {features} features, got shape "
                f"{tuple(activations.shape)}"
            )
        x = activations.detach().reshape(-1, features).to(self._sum)
        self._sum.addmm_(x.T, x)
        self.count += x.shape[0]

    def hessian(self) -> torch.Tensor:
        """The averaged Hessian, float64 on the CPU."""
        if self.count == 0:
            raise ValueError("no activations were added")
        if not torch.isfinite(self._sum).all():
            raise ValueError("the activations gave a non-finite Hessian")
        return _cpu_double_copy(self._sum) * (2.0 / self.count)


def inverse_factor(hessian: torch.Tensor, percdamp: float = PERCDAMP) -> torch.Tensor:
    """Upper-triangular ``U`` with ``U^T U = (H + damp I)^-1``, in float64.

    ``damp`` is ``percdamp`` times the mean of the diagonal of ``H`` as given.
    Row ``j`` of ``U`` holds what GPTQ needs after columns ``0..j-1`` are fixed:
    ``U[j, j:] / U[j, j]`` is the correction of the later columns for one unit of
    error in column ``j``. Dead columns are cut off from all others.
    """
    h = _cpu_double_copy(hessian)
    diagonal = h.diagonal()
    dead = diagonal == 0
    damp = percdamp * diagonal.mean().item()
    h[dead, :] = 0.0
    h[:, dead] = 0.0
    diagonal[dead] = 1.0
    diagonal += damp
    try:
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
        return torch.linalg.cholesky(inverse, upper=True)
    except torch.linalg.LinAlgError as error:
        raise ValueError(
            f"the Hessian is not positive definite with percdamp={percdamp}"
        ) from error


def quantize_gptq(
    weight: torch.Tensor, hessian: torch.Tensor, group: int, percdamp: float = PERCDAMP
) -> Q4Matrix:
    """Quantize ``weight [out, in]`` so that its outputs, not its entries, stay close.

    ``hessian [in, in]`` is ``2 X X^T`` of the layer's inputs, up to a constant
    factor, which cancels out. Columns are rounded from left to right, and each
    column's rounding error is moved into the columns that are not fixed yet. A
    group's scale is set when its first column is reached, from the weights as
    corrected so far.

    A column whose input was always zero (zero Hessian diagonal) has no effect on
    the calibration outputs; its weights become 0, as in the original algorithm,
    so they do not stretch their group's scale. The arguments are not modified.
    """
    _check_weight(weight, group)
    rows, cols = weight.shape
    if hessian.shape != (cols, cols):
        raise ValueError(f"Hessian must have shape {(cols, cols)}, got {tuple(hessian.shape)}")
    if not torch.isfinite(hessian).all():
        raise ValueError("Hessian has non-finite values")
    dead = (hessian.diagonal() == 0).cpu()
    if dead.all():
        raise ValueError("the Hessian has no active input: its diagonal is all zeros")

    factor = inverse_factor(hessian, percdamp)
    w = _cpu_double_copy(weight)
    w[:, dead] = 0.0
    codes = torch.zeros(rows, cols, dtype=torch.int8)
    scales = torch.zeros(rows, cols // group, dtype=torch.float16)

    for g in range(cols // group):
        start, end = g * group, (g + 1) * group
        scale = _group_scale(w[:, start:end].float())
        scales[:, g] = scale
        step = scale.double()
        errors = torch.empty(rows, group, dtype=torch.float64)
        for j in range(start, end):
            code = _encode(w[:, j : j + 1].float(), scale).squeeze(1)
            codes[:, j] = code.to(torch.int8)
            error = (w[:, j] - code.double() * step) / factor[j, j]
            w[:, j:end] -= torch.outer(error, factor[j, j:end])
            errors[:, j - start] = error
        # The columns after the group need all of its corrections, but not before
        # their own group starts, so they are applied together.
        w[:, end:] -= errors @ factor[start:end, end:]
    return Q4Matrix(codes, scales, group)


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """Pack int8 codes ``[rows, cols]`` into uint8 ``[rows, cols / 2]``.

    The even column goes in the low half of the byte; each half holds code + 8.
    """
    if codes.ndim != 2 or codes.shape[1] % 2 != 0:
        raise ValueError(f"codes must be 2-d with even columns, got shape {tuple(codes.shape)}")
    if ((codes < CODE_MIN) | (codes > CODE_MAX)).any():
        raise ValueError(f"codes must be in [{CODE_MIN}, {CODE_MAX}]")
    halves = (codes - CODE_MIN).to(torch.uint8)
    return halves[:, 0::2] | (halves[:, 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`pack_int4`: int8 codes ``[rows, cols]``."""
    halves = torch.stack((packed & 0x0F, packed >> 4), dim=-1)
    return halves.reshape(packed.shape[0], -1).to(torch.int8) + CODE_MIN


def pinned_test_checksums() -> set[str]:
    """The sha256 of every WikiText test file recorded in ``scripts/models.lock``."""
    return {
        record.sha256
        for record in read_lock(LOCK_PATH)
        if record.repo == DATASET_REPO and _TEST_NAME_RE.search(Path(record.file).name)
    }


def refuse_test_text(text: str) -> None:
    """Raise if ``text`` holds a long paragraph of the committed test excerpt.

    This catches copies whose name and checksum say nothing. It only knows the
    articles in the excerpt, not the rest of the test split.
    """
    for line in EXCERPT_PATH.read_text(encoding="utf-8").splitlines():
        if len(line) >= _FINGERPRINT_CHARS and line.strip() in text:
            raise ValueError("the calibration text contains the WikiText-2 test split")


def read_calibration_text(path: Path) -> str:
    """Read the train text from UTF-8 text or from the dataset's parquet file.

    Perplexity is measured on the test split, so a file that belongs to it, by
    name or by checksum, is refused.
    """
    for name in (path.name, path.resolve().name):
        if _TEST_NAME_RE.search(name):
            raise ValueError(f"{path} is named like the WikiText-2 test split; use the train split")
    if sha256_file(path) in pinned_test_checksums():
        raise ValueError(f"{path} has the checksum of the WikiText-2 test split")
    if path.suffix == ".parquet":
        return joined_text(path)
    return path.read_bytes().decode("utf-8")


def sample_sequences(
    text: str, encode: Callable[[str], list[int]], nsamples: int, seqlen: int, seed: int
) -> torch.Tensor:
    """Cut ``nsamples`` windows of ``seqlen`` tokens at distinct random places.

    Returns int64 ids ``[nsamples, seqlen]``. The same text, tokenizer and seed
    give the same windows on every platform. Windows may overlap.
    """
    refuse_test_text(text)
    ids = np.asarray(encode(text), dtype=np.int64)
    n_starts = len(ids) - seqlen + 1
    if n_starts < nsamples:
        raise ValueError(
            f"the calibration text has {len(ids)} tokens, too few for "
            f"{nsamples} different windows of {seqlen}"
        )
    rng = np.random.Generator(np.random.PCG64(seed))
    starts = rng.choice(n_starts, size=nsamples, replace=False)
    return torch.from_numpy(np.stack([ids[start : start + seqlen] for start in starts]))


@dataclass(frozen=True)
class QuantizedModel:
    """What :func:`quantize_model` produced, under Hugging Face tensor names."""

    matrices: dict[str, Q4Matrix]
    # Per linear layer, output_rms() of the GPTQ matrix and of plain rounding.
    errors: dict[str, tuple[float, float]]


class _InputsCaught(Exception):
    """Stops a forward pass once the first decoder layer's inputs are known."""


def output_rms(weight: torch.Tensor, matrix: Q4Matrix, hessian: torch.Tensor) -> float:
    """``||(W - Q) X|| / sqrt(n)`` from the averaged Hessian of ``n`` inputs ``X``."""
    delta = _cpu_double_copy(weight) - matrix.dequantize().double()
    return (((delta @ hessian) * delta).sum() / 2.0).sqrt().item()


def _first_layer_inputs(model, batches: list[torch.Tensor]) -> tuple[list, list[dict]]:
    """Each batch's hidden states and keyword arguments for decoder layer 0."""
    hidden_states, keywords = [], []

    def catch(_module, args, kwargs):
        hidden_states.append(args[0])
        keywords.append(kwargs)
        raise _InputsCaught

    handle = model.model.layers[0].register_forward_pre_hook(catch, with_kwargs=True)
    try:
        for batch in batches:
            try:
                model.model(batch, use_cache=False)
            except _InputsCaught:
                pass
    finally:
        handle.remove()
    return hidden_states, keywords


def _collect_hessians(
    layer: torch.nn.Module, linears: dict[str, torch.nn.Linear], hidden_states: list, keywords: list
) -> dict[str, torch.Tensor]:
    """Run one decoder layer on every batch and return each linear's Hessian."""
    accumulators = {}
    handles = []
    for name, linear in linears.items():
        accumulator = HessianAccumulator(linear.in_features, linear.weight.device)
        accumulators[name] = accumulator
        handles.append(
            linear.register_forward_pre_hook(
                lambda _module, args, accumulator=accumulator: accumulator.add(args[0])
            )
        )
    try:
        for hidden, kwargs in zip(hidden_states, keywords, strict=True):
            layer(hidden, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    return {name: accumulator.hessian() for name, accumulator in accumulators.items()}


@torch.no_grad()
def quantize_model(
    model,
    calibration_ids: torch.Tensor,
    group: int,
    percdamp: float = PERCDAMP,
    batch_size: int = 8,
    log: Callable[[str], None] | None = None,
) -> QuantizedModel:
    """Quantize a float32 ``Qwen2ForCausalLM`` in place, one decoder layer at a time.

    For each layer: run the calibration batches through it and accumulate the
    Hessians of its seven linears, quantize them, then run the layer again with
    the quantized weights to get the next layer's inputs. Later layers are thus
    calibrated on the inputs they will see in the quantized model. Only one
    layer's Hessians exist at any time. The forward passes run on the model's
    device, the quantization itself in float64 on the CPU.

    The embedding, which is also the LM head when the two are tied, has no
    calibration step: it is rounded to nearest. This happens first, because the
    engine looks tokens up in the quantized matrix. A model with a separate head
    gets ``lm_head.weight`` rounded instead, the one matrix the engine keeps.
    """
    config = model.config
    if len(set(config.layer_types)) != 1:
        raise ValueError("models that mix attention types are not supported")

    tied = config.tie_word_embeddings
    embedding_name = "model.embed_tokens.weight" if tied else "lm_head.weight"
    embedding = model.model.embed_tokens.weight if tied else model.lm_head.weight
    matrices = {embedding_name: quantize_rtn(embedding, group)}
    embedding.copy_(matrices[embedding_name].dequantize())
    errors = {}

    batches = list(calibration_ids.to(embedding.device).split(batch_size))
    hidden_states, keywords = _first_layer_inputs(model, batches)
    for index, layer in enumerate(model.model.layers):
        linears = {
            name: module
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        hessians = _collect_hessians(layer, linears, hidden_states, keywords)
        for name, linear in linears.items():
            hessian = hessians.pop(name)
            matrix = quantize_gptq(linear.weight, hessian, group, percdamp)
            rounded = quantize_rtn(linear.weight, group)
            pair = (
                output_rms(linear.weight, matrix, hessian),
                output_rms(linear.weight, rounded, hessian),
            )
            full_name = f"model.layers.{index}.{name}.weight"
            matrices[full_name], errors[full_name] = matrix, pair
            linear.weight.copy_(matrix.dequantize())
            if log is not None:
                log(f"{full_name}: output rms {pair[0]:.6g} (round-to-nearest {pair[1]:.6g})")
        for i, kwargs in enumerate(keywords):
            hidden_states[i] = layer(hidden_states[i], **kwargs)
    return QuantizedModel(matrices, errors)
