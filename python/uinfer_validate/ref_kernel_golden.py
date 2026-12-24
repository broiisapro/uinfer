"""Generate committed NumPy goldens for the scalar reference kernels.

The reference kernels are the oracle every hardware backend is checked
against, so their goldens must come from independent code. Every value here is
computed with NumPy in float64 from float32 inputs and only stored as float32
at the end; nothing is derived from the C++ implementation. The entries for
int8 activations, grouped int8, bf16 and int4 are the exception: their
documented formulas name the f32 operations and their order, so those goldens
follow them one float32 operation at a time.

Outputs (``tests/fixtures/kernels/`` by default):

- ``gemv_m{M}_k{K}_{w,x,bias,y}.npy``: ``y = W[M,K] x[K] + bias[M]``.
- ``gemm_n{N}_m{M}_k{K}_{x,w,bias,y}.npy``: ``Y[N,M] = X[N,K] W[M,K]^T +
  bias``.
- ``q8gemv_m{M}_k{K}_{q,scale,x,bias,y}.npy`` and
  ``q8gemm_n{N}_m{M}_k{K}_{...}``: the int8 weights are stored as float32
  integer values (plus float32 per-row scales) so the C++ test can load them
  with the same reader; ``y`` is the exact dequantized f64 reference.
- ``rmsnorm_n{N}_{x,w,eps,y}.npy``: includes magnitude-1e4 and all-zero
  inputs.
- ``softmax_n{N}_{x,y}.npy``: includes a large-magnitude case.
- ``silu_n{N}_{gate,up,out}.npy``, ``dot_n{N}_{a,b,y}.npy`` and
  ``axpy_n{N}_{a,x,y0,y}.npy``.
- ``rope_pos{P}_{in,cos,sin,out}.npy`` for positions 0, 1, 17 and 4095 with
  head_dim 64 and theta 1e6 (non-interleaved rotate_half).
- ``rope_table_{pos,cos,sin}.npy``: table rows at positions {0, 1, 17, 4095,
  32767}, used by the RoPE table test.
- ``quantact_{label}_n{N}_{x,q,scale}.npy``: activation quantization, with
  exact .5 ties, quotients that a multiplication by ``1 / scale`` rounds the
  other way, an all-zero vector and subnormal inputs.
- ``q8dot_m{M}_k{K}_{q,scale,xq,xscale,bias,y}.npy`` and
  ``q8dotgemm_n{N}_m{M}_k{K}_{...}``: int8 on both sides.
- ``q8g_g{G}_m{M}_k{K}_{q,scale,x,bias,y}.npy`` and
  ``q8ggemm_g{G}_n{N}_m{M}_k{K}_{...}``: one f32 scale per group of G columns.
- ``bf16_m{M}_k{K}_{w,x,bias,y}.npy`` and ``bf16gemm_n{N}_m{M}_k{K}_{...}``.
- ``q4_g{G}_m{M}_k{K}_{q,scale,x,bias,y}.npy`` and
  ``q4gemm_g{G}_n{N}_m{M}_k{K}_{...}``: ``q`` holds the packed bytes.
- ``{q8g,bf16,q4}_order_{...}.npy`` and ``{...}gemm_order_{...}``: every
  product is exact in f32 but the sums round, so the result depends on the
  order of accumulation and has to match bit for bit.
- ``rmsquant_{label}_n{N}_{x,w,eps,q,scale}.npy``: RMSNorm, then quantization.

Integers (int8 codes, packed int4 bytes, f16 and bf16 bit patterns) are stored
as float32 values, which hold every one of them exactly.

Shapes deliberately include M and K values that are not multiples of 16 and
K = 1. Run with ``--check`` to regenerate into a temporary directory and
compare byte-for-byte with the committed fixture.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures" / "kernels"

SEED = 20251017
RMS_EPS = 1e-6
ROPE_THETA = 1e6
ROPE_HEAD_DIM = 64
ROPE_HEADS = 2
ROPE_POSITIONS = (0, 1, 17, 4095)
TABLE_POSITIONS = (0, 1, 17, 4095, 32767)

GEMV_SHAPES = ((1, 1), (5, 37), (17, 64), (33, 100))
GEMM_SHAPES = ((2, 5, 37), (3, 17, 64), (4, 33, 100), (5, 1, 1))


# (M, K, group) and (N, M, K, group) of the grouped int8 and int4 goldens. The
# odd M values leave int4 rows without a partner row.
GROUP_GEMV_SHAPES = ((3, 96, 32), (5, 128, 64), (1, 256, 128))
GROUP_GEMM_SHAPES = ((3, 5, 64, 32), (2, 3, 256, 128))
Q8DOT_GEMV_SHAPES = ((1, 1), (5, 37), (3, 64))
Q8DOT_GEMM_SHAPES = ((3, 5, 37), (2, 3, 64))
Q8DOT_LARGE_SUM_SHAPE = (2, 1100)
BF16_GEMV_SHAPES = ((1, 1), (5, 37), (3, 64))
BF16_GEMM_SHAPES = ((3, 5, 37), (2, 1, 17))
ORDER_GROUP = 32
ORDER_SHAPE = (2, 3, 64)  # (N, M, K); the matrix-vector golden uses token 0.


def f32(array: np.ndarray) -> np.ndarray:
    """The float32 value a kernel sees, kept in a float64 array for math."""
    return np.asarray(array, dtype=np.float32).astype(np.float64)


def save(out_dir: Path, name: str, array: np.ndarray) -> None:
    np.save(out_dir / f"{name}.npy", np.asarray(array, dtype=np.float32), allow_pickle=False)


def random_f32(rng: np.random.Generator, shape, low: float = -1.0, high: float = 1.0):
    return rng.uniform(low, high, size=shape).astype(np.float32)


def quantize_q8_rht(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization with round-half-away-from-zero."""
    weights64 = weights.astype(np.float64)
    scales = np.max(np.abs(weights64), axis=1) / 127.0
    safe_scales = np.where(scales == 0.0, 1.0, scales)
    scaled = weights64 / safe_scales[:, None]
    q = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    q = np.clip(q, -127.0, 127.0)
    return q.astype(np.float32), scales.astype(np.float32)


def write_gemv(out_dir: Path, rng: np.random.Generator, m: int, k: int) -> None:
    w = random_f32(rng, (m, k))
    x = random_f32(rng, (k,))
    bias = random_f32(rng, (m,))
    y = (f32(w) @ f32(x) + f32(bias)).astype(np.float32)
    prefix = f"gemv_m{m}_k{k}"
    save(out_dir, f"{prefix}_w", w)
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y)


def write_gemm(out_dir: Path, rng: np.random.Generator, n: int, m: int, k: int) -> None:
    x = random_f32(rng, (n, k))
    w = random_f32(rng, (m, k))
    bias = random_f32(rng, (m,))
    y = (f32(x) @ f32(w).T + f32(bias)).astype(np.float32)
    prefix = f"gemm_n{n}_m{m}_k{k}"
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_w", w)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y)


def write_q8_gemv(out_dir: Path, rng: np.random.Generator, m: int, k: int) -> None:
    w = random_f32(rng, (m, k), -2.0, 2.0)
    q, scale = quantize_q8_rht(w)
    x = random_f32(rng, (k,))
    bias = random_f32(rng, (m,))
    dequant = q.astype(np.float64) * scale.astype(np.float64)[:, None]
    y = (dequant @ f32(x) + f32(bias)).astype(np.float32)
    prefix = f"q8gemv_m{m}_k{k}"
    save(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", scale)
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y)


def write_q8_gemm(out_dir: Path, rng: np.random.Generator, n: int, m: int, k: int) -> None:
    w = random_f32(rng, (m, k), -2.0, 2.0)
    q, scale = quantize_q8_rht(w)
    x = random_f32(rng, (n, k))
    bias = random_f32(rng, (m,))
    dequant = q.astype(np.float64) * scale.astype(np.float64)[:, None]
    y = (f32(x) @ dequant.T + f32(bias)).astype(np.float32)
    prefix = f"q8gemm_n{n}_m{m}_k{k}"
    save(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", scale)
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y)


def rmsnorm_reference(x: np.ndarray, weights: np.ndarray, eps: float) -> np.ndarray:
    x64 = f32(x)
    w64 = f32(weights)
    mean_square = np.sum(x64 * x64) / x64.shape[0]
    scale = 1.0 / np.sqrt(mean_square + eps)
    return (x64 * scale * w64).astype(np.float32)


def write_rmsnorm(out_dir: Path, rng: np.random.Generator, label: str, x: np.ndarray) -> None:
    n = x.shape[0]
    w = (1.0 + 0.02 * rng.standard_normal(n)).astype(np.float32)
    eps = np.float32(RMS_EPS)
    y = rmsnorm_reference(x, w, float(eps))
    prefix = f"rmsnorm_{label}_n{n}"
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_w", w)
    save(out_dir, f"{prefix}_eps", np.array([eps], dtype=np.float32))
    save(out_dir, f"{prefix}_y", y)


def softmax_reference(x: np.ndarray) -> np.ndarray:
    x64 = f32(x)
    shifted = x64 - np.max(x64)
    exp = np.exp(shifted)
    return (exp / np.sum(exp)).astype(np.float32)


def write_softmax(out_dir: Path, label: str, x: np.ndarray) -> None:
    n = x.shape[0]
    y = softmax_reference(x)
    prefix = f"softmax_{label}_n{n}"
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_y", y)


def silu_mul_reference(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = f32(gate)
    return (g / (1.0 + np.exp(-g)) * f32(up)).astype(np.float32)


def write_silu_mul(out_dir: Path, rng: np.random.Generator, label: str, n: int,
                   low: float, high: float) -> None:
    gate = random_f32(rng, (n,), low, high)
    up = random_f32(rng, (n,), low, high)
    out = silu_mul_reference(gate, up)
    prefix = f"silu_{label}_n{n}"
    save(out_dir, f"{prefix}_gate", gate)
    save(out_dir, f"{prefix}_up", up)
    save(out_dir, f"{prefix}_out", out)


def write_dot(out_dir: Path, rng: np.random.Generator, n: int) -> None:
    a = random_f32(rng, (n,))
    b = random_f32(rng, (n,))
    y = np.array([np.dot(f32(a), f32(b))], dtype=np.float32)
    prefix = f"dot_n{n}"
    save(out_dir, f"{prefix}_a", a)
    save(out_dir, f"{prefix}_b", b)
    save(out_dir, f"{prefix}_y", y)


def write_axpy(out_dir: Path, rng: np.random.Generator, n: int, alpha: float) -> None:
    x = random_f32(rng, (n,))
    y0 = random_f32(rng, (n,))
    y = (f32(y0) + alpha * f32(x)).astype(np.float32)
    prefix = f"axpy_n{n}"
    save(out_dir, f"{prefix}_a", np.array([alpha], dtype=np.float32))
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_y0", y0)
    save(out_dir, f"{prefix}_y", y)


def rope_frequencies(head_dim: int, theta: float) -> np.ndarray:
    half = head_dim // 2
    indices = np.arange(half, dtype=np.float64)
    return theta ** (-2.0 * indices / head_dim)


def write_rope(out_dir: Path, rng: np.random.Generator) -> None:
    inv_freq = rope_frequencies(ROPE_HEAD_DIM, ROPE_THETA)
    v = random_f32(rng, (ROPE_HEADS, ROPE_HEAD_DIM), -2.0, 2.0)
    half = ROPE_HEAD_DIM // 2
    for pos in ROPE_POSITIONS:
        angles = float(pos) * inv_freq
        cos = np.cos(angles).astype(np.float32)
        sin = np.sin(angles).astype(np.float32)
        out = np.empty_like(v, dtype=np.float32)
        for head in range(ROPE_HEADS):
            row = f32(v[head])
            out[head, :half] = (row[:half] * f32(cos) - row[half:] * f32(sin)).astype(np.float32)
            out[head, half:] = (row[half:] * f32(cos) + row[:half] * f32(sin)).astype(np.float32)
        prefix = f"rope_pos{pos}"
        save(out_dir, f"{prefix}_in", v)
        save(out_dir, f"{prefix}_cos", cos)
        save(out_dir, f"{prefix}_sin", sin)
        save(out_dir, f"{prefix}_out", out)


def write_rope_table(out_dir: Path) -> None:
    inv_freq = rope_frequencies(ROPE_HEAD_DIM, ROPE_THETA)
    half = ROPE_HEAD_DIM // 2
    cos_rows = np.empty((len(TABLE_POSITIONS), half), dtype=np.float32)
    sin_rows = np.empty((len(TABLE_POSITIONS), half), dtype=np.float32)
    for row, pos in enumerate(TABLE_POSITIONS):
        angles = float(pos) * inv_freq
        cos_rows[row] = np.cos(angles).astype(np.float32)
        sin_rows[row] = np.sin(angles).astype(np.float32)
    save(out_dir, "rope_table_pos", np.array(TABLE_POSITIONS, dtype=np.float32))
    save(out_dir, "rope_table_cos", cos_rows)
    save(out_dir, "rope_table_sin", sin_rows)


def save_integers(out_dir: Path, name: str, array: np.ndarray) -> None:
    """Store integers of at most 24 bits as float32, checking that none changes."""
    integers = np.asarray(array).astype(np.int64)
    stored = integers.astype(np.float32)
    if not np.array_equal(stored.astype(np.int64), integers):
        raise ValueError(f"{name}: a value does not fit in float32")
    save(out_dir, name, stored)


def round_half_away(values: np.ndarray) -> np.ndarray:
    """Round float32 values to integers; exact .5 ties go away from zero.

    The addition of 0.5 is done in float64, where it is exact. In float32 it
    would turn 0.49999997 into 1.
    """
    values64 = f32(values)
    return (np.sign(values64) * np.floor(np.abs(values64) + 0.5)).astype(np.int64)


def quantize_act_reference(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """``scale = max |x| / 127``; ``q = round(x / scale)``, clamped to +-127."""
    x = np.asarray(x, dtype=np.float32)
    scale = np.float32(np.max(np.abs(x), initial=np.float32(0.0)) / np.float32(127.0))
    if scale == 0.0:
        return np.zeros(x.shape, dtype=np.int64), scale
    return np.clip(round_half_away(x / scale), -127, 127), scale


def quantize_act_with_reciprocal(x: np.ndarray) -> np.ndarray:
    """The variant the kernels must not use: multiply by a rounded 1 / scale."""
    x = np.asarray(x, dtype=np.float32)
    _, scale = quantize_act_reference(x)
    inverse = np.float32(np.float32(1.0) / scale)
    return np.clip(round_half_away(x * inverse), -127, 127)


def tie_values() -> np.ndarray:
    """127 (so the scale is exactly 1), .5 ties of both signs and their neighbours."""
    ties = np.array([0.5, 1.5, 2.5, 3.5, 41.5, 42.5, 125.5, 126.5], dtype=np.float32)
    below = np.nextafter(ties, np.float32(0.0))
    above = np.nextafter(ties, np.float32(200.0))
    values = np.concatenate([[127.0], ties, below, above, [0.0, 1.0]])
    return np.concatenate([values, -values]).astype(np.float32)


def reciprocal_sensitive_values(rng: np.random.Generator, count: int) -> np.ndarray:
    """Inputs next to a tie where ``x / scale`` and ``x * (1 / scale)`` disagree."""
    while True:
        largest = np.float32(rng.uniform(1.0, 8.0))
        scale = np.float32(largest / np.float32(127.0))
        candidates = []
        for step in range(126):
            middle = np.float32((step + 0.5) * float(scale))
            for value in (
                np.nextafter(middle, np.float32(0.0)),
                middle,
                np.nextafter(middle, np.float32(np.inf)),
            ):
                candidates.append(value if step % 2 else -value)
        x = np.array([largest, *candidates], dtype=np.float32)
        divided, _ = quantize_act_reference(x)
        sensitive = np.flatnonzero(divided != quantize_act_with_reciprocal(x))
        if sensitive.size >= count:
            return np.append(x[sensitive[:count]], largest).astype(np.float32)


def write_quantize_act(out_dir: Path, label: str, x: np.ndarray) -> None:
    q, scale = quantize_act_reference(x)
    prefix = f"quantact_{label}_n{x.shape[0]}"
    save(out_dir, f"{prefix}_x", x)
    save_integers(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", np.array([scale], dtype=np.float32))


def random_codes(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.integers(-127, 127, size=shape, endpoint=True, dtype=np.int64)


def q8_dot_reference(q: np.ndarray, scale: np.ndarray, xq: np.ndarray, x_scales: np.ndarray,
                     bias: np.ndarray) -> np.ndarray:
    """``(scale[r] * x_scale[i]) * float(sum) + bias[r]`` with exact integer sums."""
    sums = xq.astype(np.int64) @ q.astype(np.int64).T
    if np.abs(sums).max(initial=0) > np.iinfo(np.int32).max:
        raise ValueError("a sum does not fit in int32")
    out = np.empty(sums.shape, dtype=np.float32)
    for i in range(sums.shape[0]):
        for r in range(sums.shape[1]):
            factor = np.float32(np.float32(scale[r]) * np.float32(x_scales[i]))
            product = np.float32(factor * np.float32(sums[i, r]))
            out[i, r] = np.float32(product + np.float32(bias[r]))
    return out


def write_q8_dot(out_dir: Path, prefix: str, q: np.ndarray, scale: np.ndarray, xq: np.ndarray,
                 x_scales: np.ndarray, bias: np.ndarray, vector: bool) -> None:
    y = q8_dot_reference(q, scale, xq, x_scales, bias)
    save_integers(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", scale)
    save_integers(out_dir, f"{prefix}_xq", xq[0] if vector else xq)
    save(out_dir, f"{prefix}_xscale", x_scales)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y[0] if vector else y)


def large_sum_codes() -> tuple[np.ndarray, np.ndarray]:
    """Codes whose sums are odd and above 2^24, so ``float(sum)`` has to round."""
    m, k = Q8DOT_LARGE_SUM_SHAPE
    q = np.full((m, k), 127, dtype=np.int64)
    q[1] = -127
    xq = np.full((1, k), 127, dtype=np.int64)
    xq[0, 1:4] = 125
    xq[0, 4] = 126
    return q, xq


def write_q8_dot_cases(out_dir: Path, rng: np.random.Generator) -> None:
    def row_scales(count: int) -> np.ndarray:
        return random_f32(rng, (count,), 0.005, 0.05)

    for m, k in Q8DOT_GEMV_SHAPES:
        q, xq = random_codes(rng, (m, k)), random_codes(rng, (1, k))
        q[-1, 0], xq[0, 0] = -127, 127
        write_q8_dot(out_dir, f"q8dot_m{m}_k{k}", q, row_scales(m), xq, row_scales(1),
                     random_f32(rng, (m,)), vector=True)

    # With scales of 1 and no bias, y is float(sum) itself.
    m, k = Q8DOT_LARGE_SUM_SHAPE
    q, xq = large_sum_codes()
    write_q8_dot(out_dir, f"q8dot_large_m{m}_k{k}", q, np.ones(m, dtype=np.float32), xq,
                 np.ones(1, dtype=np.float32), np.zeros(m, dtype=np.float32), vector=True)

    for n, m, k in Q8DOT_GEMM_SHAPES:
        x_scales = (0.01 * 7.0 ** np.arange(n)).astype(np.float32)
        write_q8_dot(out_dir, f"q8dotgemm_n{n}_m{m}_k{k}", random_codes(rng, (m, k)),
                     row_scales(m), random_codes(rng, (n, k)), x_scales,
                     random_f32(rng, (m,)), vector=False)


def accumulate_f32(weights: np.ndarray, x: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """``Y[i, r] = sum_j weights[r, j] * x[i, j] + bias[r]``, one f32 step at a time."""
    n, m, k = x.shape[0], weights.shape[0], weights.shape[1]
    out = np.empty((n, m), dtype=np.float32)
    for i in range(n):
        for r in range(m):
            acc = np.float32(0.0)
            for j in range(k):
                product = np.float32(np.float32(weights[r, j]) * np.float32(x[i, j]))
                acc = np.float32(acc + product)
            out[i, r] = np.float32(acc + np.float32(bias[r]))
    return out


def dequantize_grouped(codes: np.ndarray, scales: np.ndarray, group: int) -> np.ndarray:
    """``float(code) * scale`` in f32, where column j uses the scale of j // group."""
    columns = np.arange(codes.shape[1]) // group
    return codes.astype(np.float32) * scales.astype(np.float32)[:, columns]


def pack_q4(codes: np.ndarray) -> np.ndarray:
    """Two codes per byte, stored as code + 8, the even column in the low half."""
    stored = codes.astype(np.int64) + 8
    if stored.min() < 0 or stored.max() > 15:
        raise ValueError("an int4 code is out of range")
    return stored[:, 0::2] + 16 * stored[:, 1::2]


def f16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits).astype(np.uint16).view(np.float16).astype(np.float32)


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def write_sum(out_dir: Path, prefix: str, weights: np.ndarray, x: np.ndarray, bias: np.ndarray,
              vector: bool) -> None:
    y = accumulate_f32(weights, x, bias)
    save(out_dir, f"{prefix}_x", x[0] if vector else x)
    save(out_dir, f"{prefix}_bias", bias)
    save(out_dir, f"{prefix}_y", y[0] if vector else y)


def spread_scales(rng: np.random.Generator, m: int, groups: int) -> np.ndarray:
    """Scales from 2^-9 to 2^4 where neighbouring groups are far apart."""
    exponents = (np.arange(m)[:, None] * 5 + np.arange(groups)[None, :] * 7) % 13 - 9
    return (rng.uniform(1.0, 2.0, size=(m, groups)) * 2.0**exponents).astype(np.float32)


def write_q8_grouped(out_dir: Path, rng: np.random.Generator, prefix: str, n: int, m: int, k: int,
                     group: int, vector: bool) -> None:
    q = random_codes(rng, (m, k))
    scale = spread_scales(rng, m, k // group)
    save_integers(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", scale)
    write_sum(out_dir, prefix, dequantize_grouped(q, scale, group), random_f32(rng, (n, k)),
              random_f32(rng, (m,)), vector)


def write_q4(out_dir: Path, rng: np.random.Generator, prefix: str, n: int, m: int, k: int,
             group: int, vector: bool) -> None:
    codes = rng.integers(-8, 7, size=(m, k), endpoint=True, dtype=np.int64)
    codes[0, :16] = np.arange(-8, 8)  # Every code, and different halves in each byte.
    scale_bits = spread_scales(rng, m, k // group).astype(np.float16).view(np.uint16).copy()
    x = random_f32(rng, (n, k))
    # The last group of the last row has a subnormal scale (1023 * 2^-24). Large
    # activations in that group make its share of the sum visible.
    scale_bits[-1, -1] = 0x03FF
    x[:, k - group :] *= np.float32(4096.0)
    save_integers(out_dir, f"{prefix}_q", pack_q4(codes))
    save_integers(out_dir, f"{prefix}_scale", scale_bits)
    weights = dequantize_grouped(codes, f16_bits_to_f32(scale_bits), group)
    write_sum(out_dir, prefix, weights, x, random_f32(rng, (m,)), vector)


def random_bf16_bits(rng: np.random.Generator, shape) -> np.ndarray:
    """Bit patterns of either sign with magnitudes from 2^-6 to 2^6."""
    sign = rng.integers(0, 2, size=shape, dtype=np.int64) << 15
    return sign | rng.integers(121 << 7, 133 << 7, size=shape, dtype=np.int64)


def write_bf16(out_dir: Path, rng: np.random.Generator, prefix: str, n: int, m: int, k: int,
               vector: bool) -> None:
    bits = random_bf16_bits(rng, (m, k))
    # 1 + 2^-7, -123.5, the two zeros, the smallest subnormal, 12288.
    special = np.array([0x3F81, 0xC2F7, 0x8000, 0x0000, 0x0001, 0x4640])[:k]
    bits[-1, : special.size] = special
    save_integers(out_dir, f"{prefix}_w", bits)
    write_sum(out_dir, prefix, bf16_bits_to_f32(bits), random_f32(rng, (n, k)),
              random_f32(rng, (m,)), vector)


def write_order_cases(out_dir: Path, rng: np.random.Generator) -> None:
    """Sums whose bits depend on the order of accumulation.

    Every activation is a power of two and every weight has at most 8
    significant bits, so all products are exact and a fused multiply-add gives
    the same bits as a separate one.
    """
    n, m, k = ORDER_SHAPE
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n, k))
    x = (signs * 2.0 ** rng.integers(0, 27, size=(n, k))).astype(np.float32)
    # Large and with low bits set, so that adding it first changes the rounding.
    bias = np.array([12345677.0, -7654321.0, 1048577.5], dtype=np.float32)
    q8 = random_codes(rng, (m, k))
    q4 = rng.integers(-8, 7, size=(m, k), endpoint=True, dtype=np.int64)
    scale = np.array([[1.0, 0.5], [2.0, 0.25], [0.125, 4.0]], dtype=np.float32)
    bits = random_bf16_bits(rng, (m, k))
    for vector in (True, False):
        suffix = "order" if vector else "gemm_order"
        tokens = x[:1] if vector else x

        prefix = f"q8g_{suffix}" if vector else f"q8g{suffix}"
        save_integers(out_dir, f"{prefix}_q", q8)
        save(out_dir, f"{prefix}_scale", scale)
        write_sum(out_dir, prefix, dequantize_grouped(q8, scale, ORDER_GROUP), tokens, bias, vector)

        prefix = f"q4_{suffix}" if vector else f"q4{suffix}"
        save_integers(out_dir, f"{prefix}_q", pack_q4(q4))
        save_integers(out_dir, f"{prefix}_scale", scale.astype(np.float16).view(np.uint16))
        write_sum(out_dir, prefix, dequantize_grouped(q4, scale, ORDER_GROUP), tokens, bias, vector)

        prefix = f"bf16_{suffix}" if vector else f"bf16{suffix}"
        save_integers(out_dir, f"{prefix}_w", bits)
        write_sum(out_dir, prefix, bf16_bits_to_f32(bits), tokens, bias, vector)


def write_rmsnorm_quant(out_dir: Path, label: str, x: np.ndarray, w: np.ndarray,
                        eps: float) -> None:
    x, w, eps32 = x.astype(np.float32), w.astype(np.float32), np.float32(eps)
    q, scale = quantize_act_reference(rmsnorm_reference(x, w, float(eps32)))
    prefix = f"rmsquant_{label}_n{x.shape[0]}"
    save(out_dir, f"{prefix}_x", x)
    save(out_dir, f"{prefix}_w", w)
    save(out_dir, f"{prefix}_eps", np.array([eps32], dtype=np.float32))
    save_integers(out_dir, f"{prefix}_q", q)
    save(out_dir, f"{prefix}_scale", np.array([scale], dtype=np.float32))


def distance_to_tie(x: np.ndarray, w: np.ndarray, eps: float) -> float:
    """How far the closest quotient of an RMSNorm-then-quantize case is from .5."""
    normed = rmsnorm_reference(x, w, float(np.float32(eps)))
    quotient = np.abs(f32(normed) / float(quantize_act_reference(normed)[1]))
    return float(np.min(np.abs(quotient - np.floor(quotient) - 0.5)))


def write_rmsnorm_quant_cases(out_dir: Path, rng: np.random.Generator) -> None:
    # The last bit of the f32 norm is not part of the contract, so the codes are
    # only well defined when no quotient is close to a tie.
    for label, n, size in (("normal", 37, 2.0), ("smallx", 16, 1e-3), ("large", 50, 1e4)):
        while True:
            x = random_f32(rng, (n,), -size, size)
            w = random_f32(rng, (n,), -1.5, 1.5)
            if distance_to_tie(x, w, RMS_EPS) > 1e-3:
                break
        write_rmsnorm_quant(out_dir, label, x, w, RMS_EPS)
    write_rmsnorm_quant(out_dir, "zero", np.zeros(17), random_f32(rng, (17,)), RMS_EPS)
    # mean(x^2) + eps = 1 + 3, so the norm divides by exactly 2 and the ties
    # survive every reasonable way to compute it.
    ties = tie_values()
    signs = np.where(np.arange(ties.size) % 3 == 0, -1.0, 1.0)
    write_rmsnorm_quant(out_dir, "ties", signs, 2.0 * ties, 3.0)


def generate(out_dir: Path, seed: int = SEED) -> None:
    """Write the complete kernel golden set to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.PCG64(seed))

    for m, k in GEMV_SHAPES:
        write_gemv(out_dir, rng, m, k)
    for n, m, k in GEMM_SHAPES:
        write_gemm(out_dir, rng, n, m, k)
    for m, k in GEMV_SHAPES:
        write_q8_gemv(out_dir, rng, m, k)
    for n, m, k in GEMM_SHAPES:
        write_q8_gemm(out_dir, rng, n, m, k)

    write_rmsnorm(out_dir, rng, "normal", random_f32(rng, (64,), -1.0, 1.0))
    write_rmsnorm(out_dir, rng, "large", np.linspace(-1e4, 1e4, 64, dtype=np.float32))
    write_rmsnorm(out_dir, rng, "zero", np.zeros(37, dtype=np.float32))
    write_rmsnorm(out_dir, rng, "single", random_f32(rng, (1,)))

    write_softmax(out_dir, "normal", random_f32(rng, (37,), -3.0, 3.0))
    write_softmax(out_dir, "large", np.linspace(-1e4, 1e4, 64, dtype=np.float32))
    write_softmax(out_dir, "uniform", np.zeros(16, dtype=np.float32))

    write_silu_mul(out_dir, rng, "normal", 37, -6.0, 6.0)
    write_silu_mul(out_dir, rng, "sat", 100, -60.0, 60.0)
    write_silu_mul(out_dir, rng, "single", 1, -6.0, 6.0)

    for n in (1, 37, 100):
        write_dot(out_dir, rng, n)
    write_axpy(out_dir, rng, 37, 0.75)
    write_axpy(out_dir, rng, 100, -2.0)
    write_axpy(out_dir, rng, 0, 1.5)

    write_rope(out_dir, rng)
    write_rope_table(out_dir)

    # Only append below this line: every golden depends on the random numbers
    # drawn before it.
    write_quantize_act(out_dir, "normal", random_f32(rng, (37,), -3.0, 3.0))
    write_quantize_act(out_dir, "ties", tie_values())
    write_quantize_act(out_dir, "division", reciprocal_sensitive_values(rng, 24))
    write_quantize_act(out_dir, "zero", np.array([0.0, -0.0] * 9, dtype=np.float32))
    unit = 2.0**-149  # The smallest subnormal f32.
    # The scale is one unit, so 190 / 1 has to be clamped to 127.
    clamped = np.array([190, -190, 128, -128, 127, -1, 0]) * unit
    write_quantize_act(out_dir, "clamp", clamped.astype(np.float32))
    # 63 / 127 of a unit rounds to a scale of zero.
    underflow = np.array([63, -63, 1, 0, -5]) * unit
    write_quantize_act(out_dir, "underflow", underflow.astype(np.float32))

    write_q8_dot_cases(out_dir, rng)
    for m, k, group in GROUP_GEMV_SHAPES:
        write_q8_grouped(out_dir, rng, f"q8g_g{group}_m{m}_k{k}", 1, m, k, group, vector=True)
        write_q4(out_dir, rng, f"q4_g{group}_m{m}_k{k}", 1, m, k, group, vector=True)
    for n, m, k, group in GROUP_GEMM_SHAPES:
        shape = f"g{group}_n{n}_m{m}_k{k}"
        write_q8_grouped(out_dir, rng, f"q8ggemm_{shape}", n, m, k, group, vector=False)
        write_q4(out_dir, rng, f"q4gemm_{shape}", n, m, k, group, vector=False)
    for m, k in BF16_GEMV_SHAPES:
        write_bf16(out_dir, rng, f"bf16_m{m}_k{k}", 1, m, k, vector=True)
    for n, m, k in BF16_GEMM_SHAPES:
        write_bf16(out_dir, rng, f"bf16gemm_n{n}_m{m}_k{k}", n, m, k, vector=False)
    write_order_cases(out_dir, rng)
    write_rmsnorm_quant_cases(out_dir, rng)


def compare_directories(expected: Path, actual: Path) -> list[str]:
    """Return one line per missing, extra or differing file (relative paths)."""
    expected = Path(expected)
    actual = Path(actual)
    expected_files = {
        path.relative_to(expected).as_posix()
        for path in expected.rglob("*")
        if path.is_file()
    }
    actual_files = {
        path.relative_to(actual).as_posix()
        for path in actual.rglob("*")
        if path.is_file()
    }
    differences = [f"missing: {name}" for name in sorted(expected_files - actual_files)]
    differences += [f"extra: {name}" for name in sorted(actual_files - expected_files)]
    for name in sorted(expected_files & actual_files):
        if (expected / name).read_bytes() != (actual / name).read_bytes():
            differences.append(f"differs: {name}")
    return differences


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=SEED, help="RNG seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default: %(default)s)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temporary directory and compare byte-for-byte",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.check:
        generate(args.out, args.seed)
        count = len(list(Path(args.out).glob("*.npy")))
        print(f"ref_kernel_golden: wrote {count} files to {args.out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        regenerated = Path(tmp) / "kernels"
        generate(regenerated, args.seed)
        differences = compare_directories(args.out, regenerated)
    if differences:
        print(f"kernel goldens at {args.out} are stale:")
        for line in differences:
            print(f"  {line}")
        return 1
    print("ref kernel goldens up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
