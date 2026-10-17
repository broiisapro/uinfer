"""Generate committed NumPy goldens for the scalar reference kernels.

The reference kernels are the oracle every hardware backend is checked
against, so their goldens must come from independent code. Every value here is
computed with NumPy in float64 from float32 inputs and only stored as float32
at the end; nothing is derived from the C++ implementation.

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
