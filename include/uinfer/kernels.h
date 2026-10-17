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
/// A backend whose f32 entries are complete counts as available even while its
/// q8 entries are still null (q8 support is added backend by backend in Phase
/// 1); int8 callers must check `gemv_q8`/`gemm_q8` for nullptr or use the
/// model loader, which rejects the combination. The `accelerate` backend never
/// fills the q8 entries (`--quant int8 --backend accelerate` is an error).
struct KernelTable {
  /// Backend identifier, exactly backend_name() of the matching Backend
  /// ("ref", "neon", "accelerate", "avx2").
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
};

/// Kernel backend selection. Ref is the scalar oracle and is always
/// available; Neon, Accelerate and Avx2 are hardware/vendor backends. Auto
/// resolves through resolve_auto().
enum class Backend { Ref, Neon, Accelerate, Avx2, Auto };

/// Returns the table for `backend`, or nullptr when the backend is not
/// compiled into this binary, its f32 entries are not all filled yet, or the
/// CPU does not support it at runtime (Avx2 requires CPUID AVX2+FMA).
/// Backends never alias another backend's entries: a table is either its own
/// or nullptr. `kernels_for(Backend::Ref)` always returns the ref table;
/// `kernels_for(Backend::Auto)` returns kernels_for(resolve_auto()) and can
/// therefore be nullptr too. The returned pointer is valid for the lifetime
/// of the process.
const KernelTable* kernels_for(Backend backend);

/// Canonical lowercase name: "ref", "neon", "accelerate", "avx2", "auto".
/// Returns a static string (never nullptr).
const char* backend_name(Backend backend);

/// Parses a backend name case-sensitively; returns std::nullopt for anything
/// that is not one of the five names above.
std::optional<Backend> parse_backend(std::string_view name);

/// The backend that `Backend::Auto` selects in this process: the fastest
/// backend whose table is available here (Neon on arm64, then Avx2 on
/// x86_64 with AVX2+FMA, else Ref). This is the rule of FR-1.30; it differs
/// only while a hardware backend exists but is not implemented yet, where
/// Auto falls through to Ref instead of returning an unavailable backend.
Backend resolve_auto();

}  // namespace uinfer
