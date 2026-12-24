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

from dataclasses import dataclass

import torch

GROUP_SIZES = (32, 64, 128)
CODE_MIN = -8
CODE_MAX = 7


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
    blocks = weight.detach().to("cpu", torch.float32).reshape(rows, cols // group, group)
    scales = _group_scale(blocks)
    codes = _encode(blocks, scales).to(torch.int8).reshape(rows, cols)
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
