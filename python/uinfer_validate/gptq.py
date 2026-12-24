"""Int4 quantization of Qwen2 weights with GPTQ, written from scratch.

This is the producer side of FR-3.1. The numbers match the engine's int4 matrix:

- Codes are symmetric int4, limited to [-8, 7]. Each row is cut into groups of
  32, 64 or 128 columns with one scale each, stored as float16. Weights are
  divided by the float16 value that is stored, not by the exact one. Scales are
  ordered by row, then by group. Plain rounding uses ``max|w| / 7``; GPTQ
  searches for the scale with the least error (``search_scales``).
- Rounding is half away from zero, like ``std::round`` in ``src/quant/int8.cpp``.
- Two codes share a byte. The low half holds the even column, and a half-byte
  ``n`` means ``n - 8``.

The seven linears of every decoder layer are calibrated on random windows of the
WikiText-2 train split, which ``scripts/fetch_model.sh --with wikitext-train``
downloads. The test split, on which perplexity is measured, is refused. The
embedding, which is also the LM head of the tied Qwen2.5 models, is kept in int8
with one scale per row, rounded like the engine's int8 matrices. In int4, even
calibrated, it was enough to miss the limit. Norms and biases stay float32.

The result is a ``.uinfer`` file (``include/uinfer/format.h``) that the engine
loads without conversion. Usage errors and missing files exit with status 2
before the model is loaded. Run only one real-model process at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from uinfer_validate.golden_logits import (
    DEFAULT_THREADS,
    LOCK_PATH,
    REPO_ROOT,
    assert_environment,
    peak_rss_bytes,
    sha256_file,
    verify_model,
)
from uinfer_validate.make_wikitext_excerpt import DATASET_REPO, joined_text, read_lock

TRAIN_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
EXCERPT_PATH = REPO_ROOT / "tests" / "fixtures" / "wikitext2_test_excerpt.txt"

GROUP_SIZES = (32, 64, 128)
CODE_MIN = -8
CODE_MAX = 7
PERCDAMP = 0.01
# Passes over scales and codes after GPTQ. It stops earlier if nothing changes.
REFINE_ROUNDS = 4
# Scales tried per group, as fractions of max|w| / 7. The largest comes first
# and wins a tie.
SCALE_FRACTIONS = tuple(1.0 - 0.02 * step for step in range(31))

UINFER_MAGIC = b"UINF"
UINFER_VERSION = 1
UINFER_ALIGNMENT = 64
INT4_QUANT_NAMES = ("int4", "int4-rtn")
# The keys ModelConfig::from_json requires.
CONFIG_KEYS = (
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
)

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


@dataclass(frozen=True)
class Q8Matrix:
    """An int8 matrix with one scale per row: ``W[r, j] ~ codes[r, j] * scales[r]``."""

    codes: torch.Tensor  # int8 [rows, cols]
    scales: torch.Tensor  # float32 [rows]

    def dequantize(self) -> torch.Tensor:
        """The float32 weights the engine computes with."""
        return self.codes.float() * self.scales.unsqueeze(-1)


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


def quantize_q8(weight: torch.Tensor) -> Q8Matrix:
    """Round every row of ``[out, in]`` to int8 as ``src/quant/int8.cpp`` does."""
    w = weight.detach().cpu().float()
    if not torch.isfinite(w).all():
        raise ValueError("weight has non-finite values")
    scales = w.abs().amax(dim=1) / 127.0
    ratio = w / scales.masked_fill(scales == 0, 1.0).unsqueeze(-1)
    return Q8Matrix(round_half_away(ratio).clamp_(-127, 127).to(torch.int8), scales)


def search_scales(weight: torch.Tensor, group: int, importance: torch.Tensor) -> torch.Tensor:
    """The float16 scale of each group of ``weight [out, in]`` with the least error.

    The error of a scale is the squared rounding error of its group, each column
    weighted by ``importance [in]``. A scale below ``max|w| / 7`` cuts off the
    largest weights and rounds all the others more finely.
    """
    rows, cols = weight.shape
    scales = torch.empty(rows, cols // group, dtype=torch.float16)
    for g in range(cols // group):
        columns = slice(g * group, (g + 1) * group)
        block, factor = weight[:, columns].float(), importance[columns].float()
        # Raises when the largest scale does not fit; the others are smaller.
        best = _group_scale(block)
        exact = block.abs().amax(dim=-1) / 7.0
        least = None
        for fraction in SCALE_FRACTIONS:
            scale = (exact * fraction).to(torch.float16)
            delta = block - _encode(block, scale) * scale.float().unsqueeze(-1)
            error = (delta.square_() * factor).sum(dim=-1)
            if least is None:
                least = error
                continue
            better = error < least
            best = torch.where(better, scale, best)
            least = torch.where(better, error, least)
        scales[:, g] = best
    return scales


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
    factor, which cancels out. Its diagonal says how much each column matters.
    Columns are rounded one at a time, the most important first, and each
    column's rounding error is moved into the columns that are not fixed yet, so
    it ends up where it does the least harm. A group's columns are spread over
    that order, so all scales are set before the first column, from the original
    weights.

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
    importance = hessian.diagonal().cpu()
    dead = importance == 0
    if dead.all():
        raise ValueError("the Hessian has no active input: its diagonal is all zeros")

    order = torch.argsort(importance, descending=True, stable=True)
    factor = inverse_factor(hessian.cpu()[order][:, order], percdamp)
    w = _cpu_double_copy(weight)
    w[:, dead] = 0.0
    scales = search_scales(w, group, importance)
    w = w[:, order]
    codes = torch.zeros(rows, cols, dtype=torch.int8)

    # Column j of w is column order[j] of the weight.
    for start in range(0, cols, group):
        end = start + group
        errors = torch.empty(rows, group, dtype=torch.float64)
        for j in range(start, end):
            column = int(order[j])
            scale = scales[:, column // group]
            code = _encode(w[:, j : j + 1].float(), scale).squeeze(1)
            codes[:, column] = code.to(torch.int8)
            error = (w[:, j] - code.double() * scale.double()) / factor[j, j]
            w[:, j:end] -= torch.outer(error, factor[j, j:end])
            errors[:, j - start] = error
        # The columns after this block need all of its corrections, but not
        # before their own turn, so they are applied together.
        w[:, end:] -= errors @ factor[start:end, end:]
    return Q4Matrix(codes, scales, group)


def refine(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    matrix: Q4Matrix,
    percdamp: float = PERCDAMP,
    rounds: int = REFINE_ROUNDS,
) -> Q4Matrix:
    """Improve a GPTQ result by fitting its scales and codes to each other.

    GPTQ sets every scale before it knows the codes, and rounds a column without
    knowing the errors of the columns after it. Each round here first solves for
    the scales that are best for the codes as they are, then goes through the
    columns once more, the most important first, and moves every code to its best
    value given all the others. Both steps lower the same error GPTQ lowers,
    ``(w - q) (H + damp I) (w - q)^T`` of each row; a fitted scale that is worse
    after rounding to float16 is not taken. The arguments are not modified.
    """
    group = matrix.group
    _check_weight(weight, group)
    rows, cols = weight.shape
    importance = hessian.diagonal().cpu()
    order = torch.argsort(importance, descending=True, stable=True)
    # Everything below is in this order; group_of says where a column's scale is.
    group_of = order // group
    h = _cpu_double_copy(hessian)[order][:, order]
    h.diagonal().add_(percdamp * importance.double().mean().item())
    w = _cpu_double_copy(weight)
    w[:, importance == 0] = 0.0
    w = w[:, order]
    codes = matrix.codes[:, order].double()
    scales = matrix.scales.clone()

    for _ in range(rounds):
        scales = _fit_scales(w, h, codes, scales, group_of)
        steps = scales.double()[:, group_of]
        q = codes * steps
        gradient = (w - q) @ h
        changed = False
        for start in range(0, cols, group):
            end = min(start + group, cols)
            moves = torch.zeros(rows, end - start, dtype=torch.float64)
            for j in range(start, end):
                step = steps[:, j]
                zero = step == 0
                target = (q[:, j] + gradient[:, j] / h[j, j]) / step.masked_fill(zero, 1.0)
                code = round_half_away(target).clamp_(CODE_MIN, CODE_MAX).masked_fill_(zero, 0.0)
                move = (code - codes[:, j]) * step
                codes[:, j] = code
                q[:, j] += move
                gradient[:, start:end] -= torch.outer(move, h[j, start:end])
                moves[:, j - start] = move
            changed = changed or bool(moves.any())
            # The other columns need these moves only when their turn comes.
            gradient[:, :start] -= moves @ h[start:end, :start]
            gradient[:, end:] -= moves @ h[start:end, end:]
        if not changed:
            break

    result = torch.empty(rows, cols, dtype=torch.int8)
    result[:, order] = codes.to(torch.int8)
    return Q4Matrix(result, scales, group)


def _fit_scales(
    w: torch.Tensor,
    h: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_of: torch.Tensor,
) -> torch.Tensor:
    """The least-squares scales of every row for fixed codes, where they help."""
    rows, groups = scales.shape
    # q = sum over groups g of s_g c_g, so the best s solves A s = b with
    # A[g, k] = c_g H c_k^T and b[g] = c_g H w^T.
    a = torch.empty(rows, groups, groups, dtype=torch.float64)
    b = torch.empty(rows, groups, dtype=torch.float64)
    for g in range(groups):
        columns = group_of == g
        product = codes[:, columns] @ h[columns]
        b[:, g] = (product * w).sum(dim=1)
        a[:, g] = torch.zeros(rows, groups, dtype=torch.float64).index_add_(
            1, group_of, product * codes
        )
    # A group without any code has no say; its scale stays.
    empty = a.diagonal(dim1=1, dim2=2) == 0
    a.diagonal(dim1=1, dim2=2).masked_fill_(empty, 1.0)
    fitted = torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1).to(torch.float16)
    usable = torch.isfinite(fitted) & (fitted > 0) & ~empty
    fitted = torch.where(usable, fitted, scales)

    def error(candidate: torch.Tensor) -> torch.Tensor:
        delta = w - codes * candidate.double()[:, group_of]
        return ((delta @ h) * delta).sum(dim=1)

    better = error(fitted) < error(scales)
    return torch.where(better.unsqueeze(-1), fitted, scales)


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


def pinned_train_file() -> Path:
    """The WikiText-2 train split that ``scripts/fetch_model.sh`` downloaded.

    It is looked up under ``$UINFER_MODEL_DIR`` (default ``./models``) and must
    match its record in ``scripts/models.lock``.
    """
    records = [
        record
        for record in read_lock(LOCK_PATH)
        if record.repo == DATASET_REPO and record.file == TRAIN_FILE
    ]
    if not records:
        raise ValueError(f"scripts/models.lock has no record of {DATASET_REPO} {TRAIN_FILE}")
    root = Path(os.environ.get("UINFER_MODEL_DIR") or "models")
    path = root / DATASET_REPO.split("/")[-1] / TRAIN_FILE
    if not path.is_file():
        raise ValueError(f"{path} is missing; run scripts/fetch_model.sh --with wikitext-train")
    digest = sha256_file(path)
    if digest != records[0].sha256:
        raise ValueError(f"{path} has sha256 {digest}, pinned is {records[0].sha256}")
    return path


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

    matrices: dict[str, Q4Matrix | Q8Matrix]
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

    The embedding, which is also the LM head when the two are tied, is rounded to
    int8. This happens first, because the engine looks tokens up in the quantized
    matrix, and so every layer is calibrated behind it. A model with a separate
    head gets ``lm_head.weight`` rounded instead, the one matrix the engine keeps.
    """
    config = model.config
    if len(set(config.layer_types)) != 1:
        raise ValueError("models that mix attention types are not supported")

    tied = config.tie_word_embeddings
    embedding_name = "model.embed_tokens.weight" if tied else "lm_head.weight"
    embedding = model.model.embed_tokens.weight if tied else model.lm_head.weight
    batches = list(calibration_ids.to(embedding.device).split(batch_size))
    matrices, errors = {embedding_name: quantize_q8(embedding)}, {}
    embedding.copy_(matrices[embedding_name].dequantize())

    def quantize(name: str, weight: torch.Tensor, hessian: torch.Tensor) -> None:
        matrix = quantize_gptq(weight, hessian, group, percdamp)
        matrix = refine(weight, hessian, matrix, percdamp)
        pair = (
            output_rms(weight, matrix, hessian),
            output_rms(weight, quantize_rtn(weight, group), hessian),
        )
        matrices[name], errors[name] = matrix, pair
        weight.copy_(matrix.dequantize())
        if log is not None:
            log(f"{name}: output rms {pair[0]:.6g} (round-to-nearest {pair[1]:.6g})")

    hidden_states, keywords = _first_layer_inputs(model, batches)
    for index, layer in enumerate(model.model.layers):
        linears = {
            name: module
            for name, module in layer.named_modules()
            if isinstance(module, torch.nn.Linear)
        }
        hessians = _collect_hessians(layer, linears, hidden_states, keywords)
        for name, linear in linears.items():
            quantize(f"model.layers.{index}.{name}.weight", linear.weight, hessians.pop(name))
        for i, kwargs in enumerate(keywords):
            hidden_states[i] = layer(hidden_states[i], **kwargs)
    return QuantizedModel(matrices, errors)


def file_tensors(
    model, matrices: Mapping[str, Q4Matrix | Q8Matrix]
) -> dict[str, Q4Matrix | Q8Matrix | torch.Tensor]:
    """Every tensor the engine needs: the matrices, float32 norms and biases.

    The engine keeps one matrix for the token vectors and the LM head, so either
    the embedding or a separate head is left out; ``matrices`` has the other one.
    """
    embeddings = {"model.embed_tokens.weight", "lm_head.weight"}
    return {
        name: matrices.get(name, tensor)
        for name, tensor in model.state_dict().items()
        if name in matrices or name not in embeddings
    }


def _align(offset: int) -> int:
    return -(-offset // UINFER_ALIGNMENT) * UINFER_ALIGNMENT


def _tensor_entries(tensors: Mapping[str, Q4Matrix | Q8Matrix | torch.Tensor]) -> list[dict]:
    """The header's tensor table, with every block placed after the one before."""
    entries = []
    end = 0
    for name, tensor in tensors.items():
        if isinstance(tensor, Q4Matrix):
            rows, cols = tensor.codes.shape
            kind, shape, group = "q4_group", [rows, cols], tensor.group
            data_bytes, scale_bytes = rows * (cols // 2), 2 * rows * (cols // group)
        elif isinstance(tensor, Q8Matrix):
            rows, cols = tensor.codes.shape
            kind, shape, group = "q8_row", [rows, cols], 0
            data_bytes, scale_bytes = rows * cols, 4 * rows
        elif tensor.dtype == torch.float32:
            kind, shape, group = "f32", list(tensor.shape), 0
            data_bytes, scale_bytes = 4 * tensor.numel(), 0
        else:
            raise ValueError(f"{name} must be float32, int8 or int4, got {tensor.dtype}")
        data_offset = _align(end)
        end = data_offset + data_bytes
        scale_offset = 0
        if scale_bytes:
            scale_offset = _align(end)
            end = scale_offset + scale_bytes
        entries.append(
            {
                "name": name,
                "kind": kind,
                "shape": shape,
                "group": group,
                "data_offset": data_offset,
                "data_bytes": data_bytes,
                "scale_offset": scale_offset,
                "scale_bytes": scale_bytes,
            }
        )
    return entries


def write_uinfer(
    out: Path, config: Mapping, quant: str, tensors: Mapping[str, Q4Matrix | Q8Matrix | torch.Tensor]
) -> None:
    """Write int4 and int8 matrices and float32 tensors as a version 1 ``.uinfer`` file.

    ``config`` is the model's ``config.json``; only the keys the engine requires
    are kept. Tensors are packed and written one at a time, so at most one is
    copied in memory. The file gets a temporary name in the same folder and is
    then renamed: after an error, ``out`` is what it was before.
    """
    if quant not in INT4_QUANT_NAMES:
        raise ValueError(f"quant must be one of {INT4_QUANT_NAMES}, got {quant!r}")
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"the model config lacks {', '.join(missing)}")
    if len({tensor.group for tensor in tensors.values() if isinstance(tensor, Q4Matrix)}) > 1:
        raise ValueError("all int4 matrices in one file must have the same group")

    header = {
        "config": {key: config[key] for key in CONFIG_KEYS},
        "quant": quant,
        "tensors": _tensor_entries(tensors),
    }
    encoded = json.dumps(header).encode("utf-8")
    prefix = UINFER_MAGIC + struct.pack("<II", UINFER_VERSION, len(encoded)) + encoded

    temporary = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("xb") as handle:

            def write_block(block: np.ndarray) -> None:
                # The data section starts at a multiple of the alignment, so
                # aligning the file position aligns the offset within it too.
                position = handle.tell()
                handle.write(bytes(_align(position) - position))
                handle.write(np.ascontiguousarray(block))

            handle.write(prefix)
            for tensor in tensors.values():
                if isinstance(tensor, Q4Matrix):
                    write_block(pack_int4(tensor.codes).numpy())
                    write_block(tensor.scales.numpy().astype("<f2", copy=False))
                elif isinstance(tensor, Q8Matrix):
                    write_block(tensor.codes.numpy())
                    write_block(tensor.scales.numpy().astype("<f4", copy=False))
                else:
                    write_block(tensor.detach().cpu().numpy().astype("<f4", copy=False))
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)


def is_uinfer_file(path: Path) -> bool:
    if not path.is_file():  # a device or a broken link
        return False
    with path.open("rb") as handle:
        return handle.read(len(UINFER_MAGIC)) == UINFER_MAGIC


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="model directory (pinned revision)")
    parser.add_argument("--calib", choices=("wikitext2-train",), default="wikitext2-train", help="calibration text, pinned in scripts/models.lock (default: %(default)s)")
    parser.add_argument("--calib-file", type=Path, default=None, help="use this .parquet or UTF-8 text file instead of the pinned train split")
    parser.add_argument("--nsamples", type=int, default=128, help="calibration windows (default: %(default)s)")
    parser.add_argument("--seqlen", type=int, default=512, help="tokens per window (default: %(default)s)")
    parser.add_argument("--group", type=int, choices=GROUP_SIZES, default=128, help="columns per scale (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the window positions (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu", help="device of the forward passes (default: %(default)s)")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="torch intra-op threads (default: %(default)s)")
    parser.add_argument("--out", type=Path, required=True, help="output .uinfer file; replaces an older one, but no other file")
    return parser


def check_arguments(args: argparse.Namespace) -> dict:
    """Raise ValueError for anything that would fail later; return the config."""
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        if not (args.model / name).is_file():
            raise ValueError(f"{args.model / name} is missing")
    if args.calib_file is not None and not args.calib_file.is_file():
        raise ValueError(f"calibration file not found: {args.calib_file}")
    if not args.out.absolute().parent.is_dir():
        raise ValueError(f"output folder not found: {args.out.absolute().parent}")
    if args.out.is_dir():
        raise ValueError(f"--out is a folder: {args.out}")
    if os.path.lexists(args.out) and not is_uinfer_file(args.out):
        raise ValueError(f"--out is not a .uinfer file, so it is not replaced: {args.out}")
    for name in ("nsamples", "seqlen", "threads"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name} must be positive")
    if args.seed < 0:
        raise ValueError("--seed must not be negative")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps: MPS is not available on this machine")

    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    missing = [key for key in CONFIG_KEYS if key not in config]
    if missing:
        raise ValueError(f"config.json lacks {', '.join(missing)}")
    for key in ("hidden_size", "intermediate_size"):
        if config[key] % args.group != 0:
            raise ValueError(f"{key} {config[key]} does not divide into groups of {args.group}")
    if args.seqlen > config["max_position_embeddings"]:
        raise ValueError(
            f"--seqlen {args.seqlen} exceeds the model's {config['max_position_embeddings']} positions"
        )
    return config


def main(argv: list[str] | None = None) -> int:
    from tokenizers import Tokenizer

    parser = build_parser()
    args = parser.parse_args(argv)
    start = time.time()
    try:
        config = check_arguments(args)
        calib_file = args.calib_file or pinned_train_file()
        text = read_calibration_text(calib_file)
        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        ids = sample_sequences(
            text,
            lambda value: tokenizer.encode(value, add_special_tokens=False).ids,
            args.nsamples,
            args.seqlen,
            args.seed,
        )
    except ValueError as error:
        parser.error(str(error))

    assert_environment()
    identity = verify_model(args.model)
    print(
        f"gptq: {identity['repo']}@{identity['revision']}, {args.nsamples} windows of "
        f"{args.seqlen} tokens from {calib_file} (sha256 {sha256_file(calib_file)})"
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(args.threads)

    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

    model = Qwen2ForCausalLM.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    )
    model.eval().to(args.device)

    result = quantize_model(
        model, ids, args.group, log=lambda line: print(f"gptq: {line}", flush=True)
    )
    write_uinfer(args.out, config, "int4", file_tensors(model, result.matrices))

    ratios = [calibrated / rounded for calibrated, rounded in result.errors.values() if rounded > 0]
    print(
        f"gptq: wrote {args.out} ({args.out.stat().st_size} bytes); output error against "
        f"round-to-nearest: median {np.median(ratios):.4f}, worst {max(ratios):.4f}"
    )
    print(
        f"gptq: torch {torch.__version__} device={args.device} threads={torch.get_num_threads()} "
        f"wall={time.time() - start:.1f}s peak_rss={peak_rss_bytes() / (1 << 20):.0f}MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
