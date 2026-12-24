#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "uinfer/tensor.h"
#include "uinfer/threadpool.h"

namespace uinfer {

/// Function-pointer table of one kernel backend. Exactly one instance exists
/// per compiled backend (see kernels_for); the model keeps a `const
/// KernelTable*` chosen once at load time. Every entry is stateless and
/// reentrant: kernels write only to their output buffers, never to globals,
/// so two threads may use the same table concurrently on different buffers.
///
/// Shapes and orientation: weight matrices are row-major `[out, in]` (the HF
/// orientation); `x` is a column of the operand matrix (`[in]` or `[K]` per
/// element), so `gemv_f32` computes `y[M] = W[M,K] x[K] + bias[M]`. Bias may
/// be nullptr, which means "no bias". Where a kernel takes a ThreadPool&, it
/// may split work across it, but must produce identical results for every
/// thread count (fixed sequential accumulation inside each reduction).
///
/// A backend counts as available when its f32 entries (gemv_f32, gemm_f32,
/// rmsnorm, rope, softmax, silu_mul, dot, axpy) are complete. Every entry for
/// another weight format may be null, and support is added backend by backend:
/// callers must check those entries for nullptr or use the model loader, which
/// rejects a combination the backend cannot run. The `accelerate` backend fills
/// f32 entries only (`--quant int8 --backend accelerate` is an error).
struct KernelTable {
  /// Backend identifier, exactly backend_name() of the matching Backend
  /// ("ref", "neon", "accelerate", "avx2", "sme").
  const char* name;

  /// y[M] = W[M,K] * x[K] + bias[M]. `W` is row-major `[M, K]`, `x` has K
  /// elements, `bias` is `[M]` or nullptr, `y` is `[M]`. Accumulation is f32
  /// in a fixed sequential order per output element (deterministic across
  /// thread counts). Work is partitioned over output rows.
  void (*gemv_f32)(const float* W, const float* x, const float* bias, float* y, int M, int K,
                   ThreadPool& pool);

  /// Y[N,M] = X[N,K] * W[M,K]^T + bias[M]. `X` is row-major `[N, K]` (N
  /// prompt tokens), `W` row-major `[M, K]`, `bias` `[M]` or nullptr, `Y`
  /// row-major `[N, M]`. Per output element the accumulation order is fixed
  /// and sequential in f32 (`Y[i,r] = sum_k X[i,k]*W[r,k] + bias[r]`). Work is
  /// partitioned over the M output rows so each weight row is reused across
  /// all N tokens.
  void (*gemm_f32)(const float* X, const float* W, const float* bias, float* Y, int N, int M, int K,
                   ThreadPool& pool);

  /// y[rows] = W * x[cols] + bias[rows] for an int8 weight matrix, computed
  /// with on-the-fly dequantization: the reference accumulates
  /// `sum_j (q[r*cols+j] * scale[r]) * x[j]` in f32 with the float conversion
  /// of each weight applied before the multiply. `x` is `[cols]`, `bias` is
  /// `[rows]` or nullptr, `y` is `[rows]`. Requires `W.group == 0`
  /// (per-output-row scales); Error otherwise. Work is partitioned over rows.
  void (*gemv_q8)(const QMatrix8& W, const float* x, const float* bias, float* y, ThreadPool& pool);

  /// Y[N,rows] = X[N,cols] * W^T + bias[rows] for an int8 matrix `W` with
  /// `M = W.rows`, `K = W.cols`; same dequantization and accumulation rules
  /// as gemv_q8, same layout as gemm_f32. Requires `W.group == 0`.
  void (*gemm_q8)(const float* X, const QMatrix8& W, const float* bias, float* Y, int N,
                  ThreadPool& pool);

  /// In-place RMSNorm: for i in [0, n),
  /// `y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`, with the mean of squares
  /// accumulated in double (or f32 or wider) and eps added before the square
  /// root (never after). `x`, `w`, `y` are `[n]`; `y` may alias `x` because
  /// the mean is computed before any output is written. All-zeros input
  /// yields all-zeros output (eps keeps the scale finite, the numerator is
  /// exactly 0). Single-threaded: n is one hidden row.
  void (*rmsnorm)(const float* x, const float* w, float* y, int n, float eps);

  /// Rotary position embedding, applied in place to one or more attention
  /// heads stored contiguously as `[n_heads, head_dim]`.
  ///
  /// Convention (Qwen2): non-interleaved rotate_half. For every head h and
  /// `i` in [0, head_dim/2):
  ///   v[h*hd + i]       = v0 * cos[i] - v1 * sin[i]
  ///   v[h*hd + i + hd/2] = v1 * cos[i] + v0 * sin[i]
  /// where `v0 = v[h*hd + i]`, `v1 = v[h*hd + i + hd/2]` (read before
  /// writing).
  ///
  /// `cos` and `sin` point at the precomputed table row for `pos` (0-based)
  /// and hold head_dim/2 entries each: `cos[i] = cos(pos * rope_theta^(-2i/head_dim))`,
  /// computed in double precision. `pos` is validated by the caller (RoPE
  /// tables cover [0, max_pos)). Single-threaded.
  void (*rope)(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin);

  /// Numerically stable in-place softmax over `x[0..n-1]`: subtract the row
  /// maximum, exponentiate, divide by the sum (accumulated in double or
  /// wider). Output is a probability distribution in f32. n >= 1.
  /// Single-threaded.
  void (*softmax)(float* x, int n);

  /// SwiGLU elementwise product: `out[i] = gate[i] * sigmoid(gate[i]) *
  /// up[i]` for i in [0, n). `out` may alias `gate` or `up`. Single-threaded.
  void (*silu_mul)(const float* gate, const float* up, float* out, int n);

  /// Dot product `sum_i a[i] * b[i]` with a fixed f32 sequential
  /// accumulation order (so `ref` is bit-reproducible; SIMD backends use
  /// their own fixed order). n >= 0. Returns 0.0f for n == 0.
  float (*dot)(const float* a, const float* b, int n);

  /// `y[i] += a * x[i]` for i in [0, n). `y` and `x` may alias. Supports
  /// n == 0.
  void (*axpy)(float a, const float* x, float* y, int n);

  // The entries below are null until a backend implements them. In all of them
  // `bias` is `[rows]` or nullptr, "added last" means after the whole sum, `N`
  // or `rows` of 0 writes nothing (an invalid matrix is still an Error),
  // outputs never alias inputs, and work is partitioned over the output rows of
  // W. Activations are finite and at most 1e34 in magnitude, so that a backend
  // may add up a group of `code * x` before it applies the scale; this is not
  // checked. "Tolerance" is what a backend may
  // differ from `ref`, as `|a - b| <= tol * max(1, sum_j |w_j * x_j|)` with the
  // named limit from thresholds.py, the dequantized weights `w_j` and, for the
  // entries that take int8 activations, `x_j = x_scale * xq[j]`.

  /// Quantizes one activation vector to symmetric int8 with a single scale:
  ///   *scale = max_i |x[i]| / 127, one f32 division;
  ///   q[i] = round_half_away_from_zero(x[i] / *scale), one f32 division, then
  ///          clamped to [-127, 127] (never -128).
  /// When `*scale` is 0 (n == 0, all x are zero, or the division underflows to
  /// zero) every q[i] is 0. `x` is `[n]` and must be finite, which is not
  /// checked; `q` is `[n]`; n >= 0 (Error otherwise). Every backend returns the same bits as `ref`,
  /// for `q` and for `*scale`. Multiplying by `1 / *scale` instead of dividing
  /// does not. Single-threaded.
  void (*quantize_act_q8)(const float* x, int n, int8_t* q, float* scale) = nullptr;

  /// y[rows] = W * x + bias with both sides in int8, for activations from
  /// quantize_act_q8. For every output row r:
  ///   sum = sum_j int32(W.q[r*cols + j]) * int32(xq[j]), exact in int32;
  ///   y[r] = (W.scale[r] * x_scale) * float(sum) + bias[r], in f32.
  /// `xq` is `[cols]` with values in [-127, 127]. `float(sum)` rounds to
  /// nearest. A backend may fuse the last multiply and add, which is the only
  /// permitted difference: the integer sum is the same on every backend, so
  /// intermediate results must not saturate or wrap. Tolerance:
  /// INT8_KERNEL_REL_TOL. `x_scale == 0` gives `y = bias` (without bias 0, of
  /// either sign).
  ///
  /// Requires `W.group == 0` and `W.cols <= 133144`, the largest count for
  /// which `cols * 127 * 127` fits in int32; Error otherwise.
  void (*gemv_q8_dot)(const QMatrix8& W, const int8_t* xq, float x_scale, const float* bias,
                      float* y, ThreadPool& pool) = nullptr;

  /// Y[N,rows]: gemv_q8_dot for every row of `Xq`. `Xq` is row-major
  /// `[N, cols]`, `x_scales` is `[N]` with one scale per row of `Xq` (each row
  /// was quantized on its own), `Y` is row-major `[N, rows]`:
  ///   Y[i, r] = (W.scale[r] * x_scales[i]) * float(sum_j W.q[r, j] * Xq[i, j])
  ///             + bias[r].
  /// Same exact int32 sum, tolerance and requirements as gemv_q8_dot.
  void (*gemm_q8_dot)(const int8_t* Xq, const float* x_scales, const QMatrix8& W, const float* bias,
                      float* Y, int N, ThreadPool& pool) = nullptr;

  /// y[rows] = W * x[cols] + bias[rows] for an int8 matrix with one scale per
  /// group of columns (see QMatrix8). The reference accumulates in f32, with j
  /// going up from 0 and the bias added last:
  ///   acc += (float(W.q[r*cols + j]) * W.scale[r * (cols / group) + j / group])
  ///          * x[j].
  /// Requires `W.group` 32, 64 or 128 and `W.cols % W.group == 0`; Error
  /// otherwise, also for group 0, which is gemv_q8's. Tolerance:
  /// INT8_KERNEL_REL_TOL.
  void (*gemv_q8g)(const QMatrix8& W, const float* x, const float* bias, float* y,
                   ThreadPool& pool) = nullptr;

  /// Y[N,rows] = X[N,cols] * W^T + bias[rows] for a grouped int8 matrix. Same
  /// formula, order, requirements and tolerance as gemv_q8g, same layout as
  /// gemm_f32.
  void (*gemm_q8g)(const float* X, const QMatrix8& W, const float* bias, float* Y, int N,
                   ThreadPool& pool) = nullptr;

  /// y[rows] = W * x[cols] + bias[rows] for a bf16 matrix. The reference widens
  /// every weight exactly to f32 (its 16 bits become the upper half) and then
  /// accumulates `w * x[j]` like gemv_f32: f32, j going up, bias added last.
  ///
  /// A backend may also round `x` to bf16 (nearest, ties to even) to use
  /// instructions that take bf16 on both sides, and may use the rounding of
  /// those instructions. The tolerance is therefore wider: BF16_KERNEL_REL_TOL.
  /// The result must still not depend on the number of threads.
  void (*gemv_bf16)(const QMatrixBF16& W, const float* x, const float* bias, float* y,
                    ThreadPool& pool) = nullptr;

  /// Y[N,rows] = X[N,cols] * W^T + bias[rows] for a bf16 matrix. Same rules and
  /// tolerance as gemv_bf16, same layout as gemm_f32.
  void (*gemm_bf16)(const float* X, const QMatrixBF16& W, const float* bias, float* Y, int N,
                    ThreadPool& pool) = nullptr;

  /// y[rows] = W * x[cols] + bias[rows] for an int4 matrix (see QMatrix4 for
  /// the packing). The reference accumulates in f32, with j going up from 0 and
  /// the bias added last:
  ///   acc += (float(n - 8) * f16_to_f32(scale)) * x[j],
  /// where `n` is the stored half (the low half of its byte for even j) and
  /// `scale` is `W.scale_f16[r * (cols / group) + j / group]`. Requires
  /// `W.group` 32, 64 or 128 and `W.cols % W.group == 0`; Error otherwise.
  /// Tolerance: KERNEL_REL_TOL.
  void (*gemv_q4)(const QMatrix4& W, const float* x, const float* bias, float* y,
                  ThreadPool& pool) = nullptr;

  /// Y[N,rows] = X[N,cols] * W^T + bias[rows] for an int4 matrix. Same formula,
  /// order, requirements and tolerance as gemv_q4, same layout as gemm_f32.
  void (*gemm_q4)(const float* X, const QMatrix4& W, const float* bias, float* Y, int N,
                  ThreadPool& pool) = nullptr;

  /// RMSNorm followed by quantize_act_q8 in one call, without storing the f32
  /// values in between. The reference computes exactly
  ///   rmsnorm(x, w, t, n, eps); quantize_act_q8(t, n, q, scale);
  /// with a temporary `t`. `x` and `w` are `[n]`, `q` is `[n]`, n >= 1 (Error
  /// otherwise); note that `eps` comes before `n` here. A backend may differ
  /// from the reference by at most 1 in each `q[i]` and by KERNEL_REL_TOL
  /// relative in `*scale`. An all-zero `x` gives `*scale == 0` and all-zero
  /// q, also when `eps` is 0.
  /// Single-threaded.
  void (*rmsnorm_quant_q8)(const float* x, const float* w, float eps, int n, int8_t* q,
                           float* scale) = nullptr;
};

/// Kernel backend selection. Ref is the scalar oracle and is always
/// available; Neon, Accelerate and Avx2 are hardware/vendor backends. Sme is an
/// experimental arm64 backend, built only with the CMake option UINFER_SME.
/// Metal names the graphics backend, which has no KernelTable (see metal.h). Auto resolves
/// through resolve_auto() and never selects Sme or Metal.
enum class Backend { Ref, Neon, Accelerate, Avx2, Sme, Metal, Auto };

/// Returns the table for `backend`, or nullptr when the backend is not
/// compiled into this binary, its f32 entries are not all filled yet, or the
/// CPU does not support it at runtime (Avx2 requires CPUID AVX2+FMA, Sme
/// requires FEAT_SME). Always nullptr for Backend::Metal.
/// Backends never alias another backend's entries: a table is either its own
/// or nullptr. `kernels_for(Backend::Ref)` always returns the ref table;
/// `kernels_for(Backend::Auto)` returns kernels_for(resolve_auto()) and can
/// therefore be nullptr too. The returned pointer is valid for the lifetime
/// of the process.
const KernelTable* kernels_for(Backend backend);

/// Canonical lowercase name: "ref", "neon", "accelerate", "avx2", "sme",
/// "metal", "auto". Returns a static string (never nullptr).
const char* backend_name(Backend backend);

/// Parses a backend name case-sensitively; returns std::nullopt for anything
/// that is not one of the seven names above. A name that parses does not have
/// to be available: check kernels_for().
std::optional<Backend> parse_backend(std::string_view name);

/// The backend that `Backend::Auto` selects in this process: the fastest
/// backend whose table is available here (Neon on arm64, then Avx2 on
/// x86_64 with AVX2+FMA, else Ref). This is the rule of FR-1.30; it differs
/// only while a hardware backend exists but is not implemented yet, where
/// Auto falls through to Ref instead of returning an unavailable backend.
Backend resolve_auto();

}  // namespace uinfer
