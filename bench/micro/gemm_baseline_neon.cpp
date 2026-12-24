#include "gemm_baseline.h"

#if UINFER_HAVE_NEON

#include <cstdint>

#include <arm_neon.h>

namespace uinfer::bench {
namespace {

constexpr int64_t kRowGrain = 16;

inline float HorizontalSum(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) {
  return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

}  // namespace

void NeonBaselineGemmF32(const float* x, const float* w, const float* bias, float* y, int n, int m,
                         int k, ThreadPool& pool) {
  pool.parallel_for(0, m, kRowGrain, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = w + r * k;
      const float b = (bias != nullptr) ? bias[r] : 0.0f;
      int i = 0;
      for (; i + 4 <= n; i += 4) {
        const float* x0 = x + static_cast<int64_t>(i) * k;
        const float* x1 = x0 + k;
        const float* x2 = x1 + k;
        const float* x3 = x2 + k;
        float32x4_t a00 = vdupq_n_f32(0.0f);
        float32x4_t a01 = vdupq_n_f32(0.0f);
        float32x4_t a02 = vdupq_n_f32(0.0f);
        float32x4_t a03 = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f);
        float32x4_t a11 = vdupq_n_f32(0.0f);
        float32x4_t a12 = vdupq_n_f32(0.0f);
        float32x4_t a13 = vdupq_n_f32(0.0f);
        float32x4_t a20 = vdupq_n_f32(0.0f);
        float32x4_t a21 = vdupq_n_f32(0.0f);
        float32x4_t a22 = vdupq_n_f32(0.0f);
        float32x4_t a23 = vdupq_n_f32(0.0f);
        float32x4_t a30 = vdupq_n_f32(0.0f);
        float32x4_t a31 = vdupq_n_f32(0.0f);
        float32x4_t a32 = vdupq_n_f32(0.0f);
        float32x4_t a33 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 16 <= k; j += 16) {
          const float32x4_t w0 = vld1q_f32(row + j);
          const float32x4_t w1 = vld1q_f32(row + j + 4);
          const float32x4_t w2 = vld1q_f32(row + j + 8);
          const float32x4_t w3 = vld1q_f32(row + j + 12);
          a00 = vfmaq_f32(a00, w0, vld1q_f32(x0 + j));
          a01 = vfmaq_f32(a01, w1, vld1q_f32(x0 + j + 4));
          a02 = vfmaq_f32(a02, w2, vld1q_f32(x0 + j + 8));
          a03 = vfmaq_f32(a03, w3, vld1q_f32(x0 + j + 12));
          a10 = vfmaq_f32(a10, w0, vld1q_f32(x1 + j));
          a11 = vfmaq_f32(a11, w1, vld1q_f32(x1 + j + 4));
          a12 = vfmaq_f32(a12, w2, vld1q_f32(x1 + j + 8));
          a13 = vfmaq_f32(a13, w3, vld1q_f32(x1 + j + 12));
          a20 = vfmaq_f32(a20, w0, vld1q_f32(x2 + j));
          a21 = vfmaq_f32(a21, w1, vld1q_f32(x2 + j + 4));
          a22 = vfmaq_f32(a22, w2, vld1q_f32(x2 + j + 8));
          a23 = vfmaq_f32(a23, w3, vld1q_f32(x2 + j + 12));
          a30 = vfmaq_f32(a30, w0, vld1q_f32(x3 + j));
          a31 = vfmaq_f32(a31, w1, vld1q_f32(x3 + j + 4));
          a32 = vfmaq_f32(a32, w2, vld1q_f32(x3 + j + 8));
          a33 = vfmaq_f32(a33, w3, vld1q_f32(x3 + j + 12));
        }
        float acc0 = HorizontalSum(a00, a01, a02, a03);
        float acc1 = HorizontalSum(a10, a11, a12, a13);
        float acc2 = HorizontalSum(a20, a21, a22, a23);
        float acc3 = HorizontalSum(a30, a31, a32, a33);
        for (int t = j; t < k; ++t) {
          acc0 += row[t] * x0[t];
          acc1 += row[t] * x1[t];
          acc2 += row[t] * x2[t];
          acc3 += row[t] * x3[t];
        }
        y[static_cast<int64_t>(i) * m + r] = acc0 + b;
        y[static_cast<int64_t>(i + 1) * m + r] = acc1 + b;
        y[static_cast<int64_t>(i + 2) * m + r] = acc2 + b;
        y[static_cast<int64_t>(i + 3) * m + r] = acc3 + b;
      }
      // Fewer than four tokens left: one row-dot per token.
      for (; i < n; ++i) {
        const float* xi = x + static_cast<int64_t>(i) * k;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f);
        float32x4_t acc3 = vdupq_n_f32(0.0f);
        int j = 0;
        for (; j + 16 <= k; j += 16) {
          acc0 = vfmaq_f32(acc0, vld1q_f32(row + j), vld1q_f32(xi + j));
          acc1 = vfmaq_f32(acc1, vld1q_f32(row + j + 4), vld1q_f32(xi + j + 4));
          acc2 = vfmaq_f32(acc2, vld1q_f32(row + j + 8), vld1q_f32(xi + j + 8));
          acc3 = vfmaq_f32(acc3, vld1q_f32(row + j + 12), vld1q_f32(xi + j + 12));
        }
        float acc = HorizontalSum(acc0, acc1, acc2, acc3);
        for (; j < k; ++j) {
          acc += row[j] * xi[j];
        }
        y[static_cast<int64_t>(i) * m + r] = acc + b;
      }
    }
  });
}

}  // namespace uinfer::bench

#endif  // UINFER_HAVE_NEON
