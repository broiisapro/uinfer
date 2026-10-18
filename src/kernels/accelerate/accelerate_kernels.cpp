// Apple Accelerate vendor baseline (f32 only).
//
// Threading: every entry ignores the ThreadPool argument. Accelerate's BLAS
// dispatches internally over its own threads (the pool argument cannot reach
// it), and the elementwise vDSP calls below run on the calling thread. This is
// safe under the kernel contract because output rows stay independent and the
// caller's parallel_for partition is still honored for row addressing; it does
// mean the pool's thread count has no effect on this backend.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <cmath>
#include <string>

#include <uinfer/error.h>

#include "../backends.h"

namespace uinfer {
namespace {

void AccGemvF32(const float* w, const float* x, const float* bias, float* y, int m, int k,
                ThreadPool& pool) {
  (void)pool;
  // y = W[M,K] * x[K], row-major; bias is added afterwards so cblas only sees
  // the pure matrix-vector product.
  cblas_sgemv(CblasRowMajor, CblasNoTrans, m, k, 1.0f, w, k, x, 1, 0.0f, y, 1);
  if (bias != nullptr) {
    for (int r = 0; r < m; ++r) {
      y[r] += bias[r];
    }
  }
}

void AccGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m, int k,
                ThreadPool& pool) {
  (void)pool;
  // Y[N,M] = X[N,K] * W[M,K]^T, all row-major: pass W with CblasTrans and
  // ldb = K so the same row-major weight layout is used as every other
  // backend. Bias is added afterwards.
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, k, 1.0f, x, k, w, k, 0.0f, y, m);
  if (bias != nullptr) {
    for (int i = 0; i < n; ++i) {
      float* row = y + static_cast<int64_t>(i) * m;
      for (int r = 0; r < m; ++r) {
        row[r] += bias[r];
      }
    }
  }
}

void AccRmsNorm(const float* x, const float* w, float* y, int n, float eps) {
  if (n < 1) {
    throw Error("rmsnorm: n must be >= 1, got " + std::to_string(n));
  }
  // The vDSP reduction helpers only accumulate in f32; the reference sum is in
  // double, so the reduction stays scalar and the vector work goes through
  // vDSP. Both vDSP calls are safe with y aliasing x (verified).
  double sum_squares = 0.0;
  for (int i = 0; i < n; ++i) {
    sum_squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float scale =
      static_cast<float>(1.0 / std::sqrt(sum_squares / static_cast<double>(n) + eps));
  vDSP_vmul(x, 1, w, 1, y, 1, static_cast<vDSP_Length>(n));
  vDSP_vsmul(y, 1, &scale, y, 1, static_cast<vDSP_Length>(n));
}

void AccRope(float* v, int n_heads, int head_dim, int pos, const float* cos, const float* sin) {
  (void)pos;
  // rotate_half has no vDSP equivalent; plain loop.
  const int half = head_dim / 2;
  for (int h = 0; h < n_heads; ++h) {
    float* head = v + static_cast<int64_t>(h) * head_dim;
    for (int i = 0; i < half; ++i) {
      const float v0 = head[i];
      const float v1 = head[i + half];
      head[i] = v0 * cos[i] - v1 * sin[i];
      head[i + half] = v1 * cos[i] + v0 * sin[i];
    }
  }
}

void AccSoftmax(float* x, int n) {
  if (n < 1) {
    throw Error("softmax: n must be >= 1, got " + std::to_string(n));
  }
  const vDSP_Length length = static_cast<vDSP_Length>(n);
  float max_value = 0.0f;
  vDSP_maxv(x, 1, &max_value, length);
  const float neg_max = -max_value;
  vDSP_vsadd(x, 1, &neg_max, x, 1, length);
  int count = n;
  vvexpf(x, x, &count);
  // Double-precision sum, as the contract requires; vDSP_sve only sums f32.
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]);
  }
  const float inv_sum = static_cast<float>(1.0 / sum);
  vDSP_vsmul(x, 1, &inv_sum, x, 1, length);
}

void AccSiluMul(const float* gate, const float* up, float* out, int n) {
  // vForce has no sigmoid; the exponential stays scalar (same expf as ref).
  for (int i = 0; i < n; ++i) {
    out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }
}

float AccDot(const float* a, const float* b, int n) {
  if (n < 0) {
    throw Error("dot: n must be >= 0, got " + std::to_string(n));
  }
  if (n == 0) {
    return 0.0f;
  }
  float result = 0.0f;
  vDSP_dotpr(a, 1, b, 1, &result, static_cast<vDSP_Length>(n));
  return result;
}

void AccAxpy(float a, const float* x, float* y, int n) {
  if (n < 0) {
    throw Error("axpy: n must be >= 0, got " + std::to_string(n));
  }
  if (n == 0) {
    return;
  }
  // y = a*x + y elementwise; safe when x and y alias (verified).
  vDSP_vsma(x, 1, &a, y, 1, y, 1, static_cast<vDSP_Length>(n));
}

}  // namespace

const KernelTable& accelerate_kernels() {
  // Complete f32 table; the q8 entries stay null forever (Accelerate has no
  // int8 path), which is how the model loader rejects
  // `--quant int8 --backend accelerate`.
  static const KernelTable table{
      .name = "accelerate",
      .gemv_f32 = AccGemvF32,
      .gemm_f32 = AccGemmF32,
      .gemv_q8 = nullptr,
      .gemm_q8 = nullptr,
      .rmsnorm = AccRmsNorm,
      .rope = AccRope,
      .softmax = AccSoftmax,
      .silu_mul = AccSiluMul,
      .dot = AccDot,
      .axpy = AccAxpy,
  };
  return table;
}

}  // namespace uinfer
